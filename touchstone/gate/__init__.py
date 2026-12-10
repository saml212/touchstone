# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 4: keep a task only if it passes every control and probe, then the solver."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..harness import (
    Harness,
    _exit_codes,
    _files,
    _reward_metrics,
    _reward_runs,
    _trial_errors,
    _verdict,
)
from ..ledger import LedgerStore, make_owner
from ..packs import Pack, builtin_lint_reasons, load_pack
from ..policy import ATTEMPTS, FAST_KILL_SEC, MAX_PASS_RATE, MIN_MUTANTS, SOLVER_K, overrides
from ..profiles import DEFAULT_PROFILE, get_profile
from .hook import GateHook, GateOptions, GatePhase, LedgerGateHook
from .probes import (
    ALTERNATE_PROBE,
    CHEAT_PROBE,
    NOP,
    ORACLE,
    _code_lines,
    _probe_mutants,
    _stress,
    metric_expectation_reasons,
    mutants,
    require_no_infra_error,
    wrong_probe_for,
)
from .record import Scorecard, _apply_gate_verdicts, read_manifest
from .solver import _filter_by_solver
from .triage import enforce_triage, run_triage

# A run that does nothing must fail. A task whose right answer is to refuse or report
# has to require a recorded note or state change, or it cannot be graded.
_NOP_HINT = " (doing nothing must fail; a refusal must leave a recorded note or state)"

ProbeStep = tuple[Callable[[Path], Any], Callable[..., Any]]
_GATE_PHASES = frozenset({"all", "fast", "heavy"})
_HEAVY_AND_SOLVER_KEYS = frozenset({"mutants", "alternate", "stress", "solver_passes"})
_PLACEHOLDER_TAG_RE = re.compile(
    r"<\s*[A-Za-z0-9_.-]*placeholder[A-Za-z0-9_.-]*(?:\s*:[^>\n]*)?\s*>"
    r"|\[\s*[A-Za-z0-9_.-]*placeholder[A-Za-z0-9_.-]*(?:\s*:[^\]\n]*)?\s*\]",
    re.IGNORECASE,
)
_STUB_MARKER_RE = re.compile(
    r"<\s*(?:TODO|TBD)(?:\s*:[^>\n]*)?\s*>"
    r"|\[\s*(?:TODO|TBD)(?:\s*:[^\]\n]*)?\s*\]"
    r"|^\s*(?:#\s*|//\s*|/\*\s*|<!--\s*)?(?:TODO|TBD)\s*(?::|$|-->|\*/)"
    r"|(?:[:=]|\b(?:is|are))\s+TBD\b"
)
_REWARD_REF_RE = re.compile(r"\breward\.(?:txt|json)\b")


def _control_reason(
    agent: str, why: str, error: str | None, exits: list[int | str] | None = None
) -> str:
    if exits:
        return f"{agent} exited {exits[0]} (solve.sh must run to the end and exit 0)"
    if error is not None:
        return f"{agent} raised: {error}"
    if not why:
        return ""
    hint = _NOP_HINT if agent == "nop" and why.startswith("scored ") else ""
    return f"{agent} {why}{hint}"


def _append_oracle_metric_reasons(
    task: Path,
    path: Path,
    metrics: dict[Any, list[dict[str, float]]],
    expected: Mapping[str, float],
    attempts: int,
    card: Scorecard,
    *,
    label: str = "oracle",
    suffix: str = "",
) -> None:
    if not expected:
        return
    for reason in metric_expectation_reasons(
        label, metrics.get((path, "oracle"), []), expected, attempts
    ):
        card.reasons[task].append(f"{reason}{suffix}")


def _judge_controls(
    tasks: list[Path],
    result: Any,
    attempts: int,
    card: Scorecard | None = None,
    *,
    oracle_metrics: Mapping[str, float] | Sequence[tuple[str, float]] = (),
) -> Scorecard:
    """Score the controls: oracle must exit 0 and score 1, nop must score 0 on every run."""
    runs, errors, exits = _reward_runs(result), _trial_errors(result), _exit_codes(result)
    metrics = _reward_metrics(result)
    expected = dict(oracle_metrics)
    out = card if card is not None else Scorecard({}, {})
    for t in tasks:
        path = t.resolve()
        out.scores.setdefault(t, {})
        out.reasons.setdefault(t, [])
        for a, want in (("oracle", 1), ("nop", 0)):
            out.scores[t][a], why = _verdict(runs.get((path, a), []), want, attempts)
            reason = _control_reason(a, why, errors.get((path, a)), exits.get((path, a)))
            if reason:
                out.reasons[t].append(reason)
        _append_oracle_metric_reasons(t, path, metrics, expected, attempts, out)
    return out


def _vendored_reasons(task: Path, pack: Path) -> list[str]:
    """Reasons for each pack library the task vendored but changed."""
    return load_pack(pack).vendored_reasons(task)


def _is_env_copy(task: Path, tests_dir: Path, path: Path) -> bool:
    rel = path.relative_to(tests_dir)
    if rel == Path("test.sh"):
        return False
    if path.parent == tests_dir and path.name == "Dockerfile":
        return True
    env_file = task / "environment" / rel
    return env_file.is_file() and env_file.read_bytes() == path.read_bytes()


def _authored_test_files(task: Path) -> list[Path]:
    tests_dir = task / "tests"
    if not tests_dir.is_dir():
        return []
    return [p for p in _files(tests_dir) if not _is_env_copy(task, tests_dir, p)]


def _precheck_scan_files(task: Path) -> list[Path]:
    files: list[Path] = []
    instr = task / "instruction.md"
    if instr.is_file():
        files.append(instr)
    sol_dir = task / "solution"
    if sol_dir.is_dir():
        files.extend(_files(sol_dir))
    files.extend(_authored_test_files(task))
    return files


def _first_placeholder(path: Path) -> tuple[int, str] | None:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return None
    for line_no, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        match = _PLACEHOLDER_TAG_RE.search(line) or _STUB_MARKER_RE.search(line)
        if match is not None:
            return line_no, match.group(0).strip()
    return None


def _placeholder_reasons(task: Path) -> list[str]:
    reasons: list[str] = []
    for path in _precheck_scan_files(task):
        found = _first_placeholder(path)
        if found is not None:
            line_no, marker = found
            rel = path.relative_to(task).as_posix()
            reasons.append(f"placeholder marker in {rel}:{line_no} ({marker})")
    return reasons


def _references_reward(path: Path) -> bool:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return False
    return any(_REWARD_REF_RE.search(line) for line in _code_lines(path))


def _invokes_other_test_file(code_text: str, others: list[Path]) -> bool:
    if "/tests" in code_text:
        return True
    return any(other.name in code_text or other.stem in code_text for other in others)


def _test_reward_reasons(task: Path) -> list[str]:
    test_sh = task / "tests" / "test.sh"
    if not test_sh.is_file():
        return []
    code = _code_lines(test_sh)
    if not code:
        return ["tests/test.sh is empty"]
    code_text = "\n".join(code)
    if _REWARD_REF_RE.search(code_text):
        return []
    others = [p for p in _authored_test_files(task) if p != test_sh]
    if _invokes_other_test_file(code_text, others) and any(_references_reward(p) for p in others):
        return []
    return ["tests/test.sh never references reward.txt or reward.json"]


def _solution_code_reasons(task: Path) -> list[str]:
    reasons: list[str] = []
    solve = task / "solution/solve.sh"
    if not solve.is_file():
        reasons.append("solution/solve.sh is missing")
    elif not _code_lines(solve):
        reasons.append("solution/solve.sh is empty")
    wrong = task / "solution/wrong.sh"
    if wrong.is_file() and not _code_lines(wrong):
        reasons.append("solution/wrong.sh is empty")
    return reasons


def _precheck_reasons(task: Path, loaded_pack: Pack | None) -> list[str]:
    """Cheap local checks run before any Harbor container starts."""
    reasons = builtin_lint_reasons(task)
    if loaded_pack is not None:
        reasons.extend(loaded_pack.vendored_reasons(task))
        reasons.extend(loaded_pack.lint_reasons(task))
    reasons.extend(_solution_code_reasons(task))
    reasons.extend(_placeholder_reasons(task))
    reasons.extend(_test_reward_reasons(task))
    return reasons


def _fast_probe_steps(
    attempts: int,
    wrong_metrics: Mapping[str, float] | Sequence[tuple[str, float]] = (),
    *,
    include_alternate: bool = False,
) -> list[ProbeStep]:
    wrong_probe = wrong_probe_for(dict(wrong_metrics))
    steps: list[ProbeStep] = [
        (wrong_probe.applies, partial(wrong_probe.run, attempts=attempts)),
        (CHEAT_PROBE.applies, partial(CHEAT_PROBE.run, attempts=attempts)),
    ]
    if include_alternate:
        steps.append((ALTERNATE_PROBE.applies, partial(ALTERNATE_PROBE.run, attempts=attempts)))
    return steps


def _heavy_probe_steps(
    attempts: int, stress: int, min_mutants: int = MIN_MUTANTS
) -> list[ProbeStep]:
    return [
        (mutants, partial(_probe_mutants, min_mutants=min_mutants)),
        (ALTERNATE_PROBE.applies, partial(ALTERNATE_PROBE.run, attempts=attempts)),
        (lambda t: stress > 0, partial(_stress, runs=stress)),
    ]


async def _run_probe_steps(
    tasks: list[Path], steps: list[ProbeStep], harness: Harness, card: Scorecard
) -> None:
    """Run probe steps in order, each only on tasks no earlier check failed and that
    have what the probe needs."""
    for applies, probe in steps:
        probed = [t for t in card.passing(tasks) if applies(t)]
        if probed:
            await probe(probed, harness, card)


def _judge_profiled_oracle(
    tasks: list[Path],
    result: Any,
    profile: str,
    job_dir: Path,
    card: Scorecard,
    *,
    oracle_metrics: Mapping[str, float] | Sequence[tuple[str, float]] = (),
) -> None:
    """Score the profiled-environment oracle control: must exit 0 and score 1."""
    runs, errors, exits = _reward_runs(result), _trial_errors(result), _exit_codes(result)
    metrics = _reward_metrics(result)
    expected = dict(oracle_metrics)
    label = f"{profile} oracle"
    suffix = f" ({profile}-oracle job: {job_dir})"
    for task in tasks:
        path = task.resolve()
        score, why = _verdict(runs.get((path, "oracle"), []), 1, 1)
        card.scores[task]["profiled_oracle"] = score
        reason = _control_reason(
            label, why, errors.get((path, "oracle")), exits.get((path, "oracle"))
        )
        if reason:
            card.reasons[task].append(f"{reason}{suffix}")
        _append_oracle_metric_reasons(
            task, path, metrics, expected, 1, card, label=label, suffix=suffix
        )


async def _run_profiled_oracle(
    probed: list[Path], harness: Harness, card: Scorecard
) -> None:
    """Run oracle once through the profiled container so hiding cannot break tasks."""
    active = get_profile(harness.profile)
    if not probed or not active.hide_eval_signals:
        return
    job_dir, result = await harness.run(probed, [ORACLE], 1, profile_env=True)
    require_no_infra_error(result.trial_results, "profiled-oracle", job_dir, allow_empty=False)
    _judge_profiled_oracle(
        probed, result, active.name, job_dir, card, oracle_metrics=active.oracle_metrics
    )


async def _run_controls(
    ready: list[Path],
    harness: Harness,
    card: Scorecard,
    attempts: int,
    *,
    include_alternate: bool = False,
) -> str | None:
    """Run controls (oracle, nop, plus profiled oracle under hiding profiles) and fast
    probes (wrong.sh, cheat.sh, plus optional alternate.sh) on tasks that passed pre-checks."""
    if not ready:
        return None
    active = get_profile(harness.profile)
    job_dir, result = await harness.run(ready, [ORACLE, NOP], attempts)
    require_no_infra_error(result.trial_results, "controls", job_dir, allow_empty=False)
    _judge_controls(ready, result, attempts, card, oracle_metrics=active.oracle_metrics)
    await _run_profiled_oracle(card.passing(ready), harness, card)
    steps = _fast_probe_steps(
        attempts, active.wrong_metrics, include_alternate=include_alternate
    )
    await _run_probe_steps(ready, steps, harness, card)
    return str(job_dir)


def _check_unique_names(tasks: list[Path]) -> None:
    names = [t.resolve().name for t in tasks]
    if any(not name for name in names) or len(set(names)) != len(tasks):
        raise ValueError("task names must be unique within one gate run")


def _check_failed_dir(tasks: list[Path], failed_dir: Path | None) -> None:
    if failed_dir is None:
        return
    target = failed_dir.resolve()
    for task in tasks:
        resolved = task.resolve()
        if resolved == target or resolved in target.parents:
            raise ValueError(f"failed_dir {failed_dir} cannot be inside task {task}")


def _check_numeric_args(
    attempts: int,
    solver_k: int,
    min_mutants: int,
    max_pass_rate: float,
    fast_kill_sec: float | None,
    concurrent: int | None,
) -> None:
    if min(attempts, solver_k) < 1:
        raise ValueError("attempts and solver_k must be at least 1")
    if min_mutants < 0:
        raise ValueError("min_mutants must be at least 0")
    if not 0.0 <= max_pass_rate <= 1.0:
        raise ValueError("max_pass_rate must be between 0 and 1")
    if fast_kill_sec is not None and fast_kill_sec < 0:
        raise ValueError("fast_kill_sec must be non-negative")
    if concurrent is not None and concurrent < 1:
        raise ValueError("concurrent must be at least 1")


def _check_phase_args(
    phase: str, solver: AgentConfig | None, probe_first: bool
) -> None:
    if phase not in _GATE_PHASES:
        raise ValueError(f"phase must be one of 'all', 'fast', 'heavy', got {phase!r}")
    if phase != "all" and (solver is not None or probe_first):
        raise ValueError(
            "phase='fast' and phase='heavy' cannot be combined with solver or probe_first"
        )


def _check_gate_args(
    tasks: list[Path],
    attempts: int,
    solver_k: int,
    min_mutants: int,
    failed_dir: Path | None,
    max_pass_rate: float,
    fast_kill_sec: float | None,
    concurrent: int | None,
    keep_on_drop: bool,
    *,
    phase: str = "all",
    solver: AgentConfig | None = None,
    probe_first: bool = False,
) -> None:
    _check_unique_names(tasks)
    _check_numeric_args(
        attempts, solver_k, min_mutants, max_pass_rate, fast_kill_sec, concurrent
    )
    _check_phase_args(phase, solver, probe_first)
    if keep_on_drop and failed_dir is not None:
        raise ValueError("Pass either --keep-on-drop or --failed-dir, not both.")
    _check_failed_dir(tasks, failed_dir)


async def _run_solver_stage(
    batch: list[Path],
    busy: dict[Path, str],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    hook: GateHook,
) -> tuple[dict[str, Any], dict[Path, str]]:
    if cfg.solver is None:
        return {}, {}
    passing = [t for t in card.passing(batch) if t not in busy]
    if not passing:
        return {}, {}
    need_solver, solver_busy, cached = await hook.claim_solver(passing, card)
    if not need_solver:
        return cached, solver_busy
    solved = await _filter_by_solver(
        need_solver,
        cfg.solver,
        cfg.solver_k,
        harness,
        card,
        max_pass_rate=cfg.max_pass_rate,
        fast_kill_sec=cfg.fast_kill_sec,
    )
    await hook.commit_solver(need_solver, card, solved)
    return {**cached, **solved}, solver_busy


async def _run_triage_stage(
    batch: list[Path],
    busy: dict[Path, str],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    meta: dict[str, Any],
    *,
    heavy_probes_run: bool = True,
) -> None:
    if cfg.solver is None:
        return
    survivors = [t for t in card.passing(batch) if t not in busy]
    if not survivors:
        return
    if cfg.triage is not None:
        await run_triage(
            survivors,
            cfg.triage,
            harness,
            card,
            meta,
            solver_k=cfg.solver_k,
            max_pass_rate=cfg.max_pass_rate,
            heavy_probes_run=heavy_probes_run,
            profile=cfg.profile,
        )
    enforce_triage(
        survivors,
        card,
        solver_k=cfg.solver_k,
        max_pass_rate=cfg.max_pass_rate,
        require_zero_audit=cfg.require_zero_audit,
    )


async def _finish_heavy(
    to_commit: list[Path],
    to_probe: list[Path],
    heavy: list[ProbeStep],
    harness: Harness,
    card: Scorecard,
    gate_job: str | None,
    hook: GateHook,
) -> None:
    await _run_probe_steps(to_probe, heavy, harness, card)
    await hook.commit_gate(to_commit, card, gate_job)


def _finalize_batch(
    batch: list[Path],
    cfg: GateOptions,
    card: Scorecard,
    meta: dict[str, Any],
    all_busy: dict[Path, str],
    hook: GateHook,
) -> dict[Path, dict[str, Any]]:
    non_busy = [t for t in batch if t not in all_busy]
    verdicts = {
        t: {"kept": False, "busy": True, "reason": reason, "job": ""}
        for t, reason in all_busy.items()
    }
    if non_busy:
        full_record = {**cfg.record, **meta}
        verdicts.update(
            _apply_gate_verdicts(
                non_busy,
                card,
                full_record,
                failed_dir=cfg.failed_dir,
                gate_policy=overrides(min_mutants=cfg.min_mutants),
                keep_on_drop=cfg.keep_on_drop,
            )
        )
    return hook.annotate(verdicts, batch)


async def _run_controls_stage(
    active: list[Path], cfg: GateOptions, harness: Harness, card: Scorecard, meta: dict[str, Any]
) -> tuple[list[Path], str | None]:
    for task in active:
        card.reasons[task] = _precheck_reasons(task, cfg.loaded_pack)
    ready = card.passing(active)
    gate_job = await _run_controls(
        ready,
        harness,
        card,
        cfg.attempts,
        include_alternate=cfg.include_alternate and cfg.phase == "fast",
    )
    if active:
        meta.update({"gate_job": gate_job, "attempts": cfg.attempts})
    return ready, gate_job


def _heavy_probes_already_run(cfg: GateOptions, active: list[Path]) -> bool:
    return not cfg.probe_first or not active


def _seed_heavy_from_manifest(
    active: list[Path], cfg: GateOptions, card: Scorecard, meta: dict[str, Any]
) -> str | None:
    gate_job: str | None = None
    for task in active:
        earlier = read_manifest(task)
        rewards = earlier.get("rewards")
        if isinstance(rewards, dict):
            card.scores[task].update(
                {k: v for k, v in rewards.items() if k not in _HEAVY_AND_SOLVER_KEYS}
            )
        if gate_job is None and earlier.get("gate_job") is not None:
            gate_job = str(earlier["gate_job"])
    if active:
        meta.update({"gate_job": gate_job, "attempts": cfg.attempts})
    return gate_job


async def _run_fast_phase(
    active: list[Path],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    meta: dict[str, Any],
    hook: GateHook,
) -> None:
    _, gate_job = await _run_controls_stage(active, cfg, harness, card, meta)
    await hook.commit_gate([t for t in active if card.reasons[t]], card, gate_job)
    await hook.release_gate([t for t in active if not card.reasons[t]])


async def _run_heavy_phase(
    active: list[Path],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    meta: dict[str, Any],
    hook: GateHook,
) -> None:
    gate_job = _seed_heavy_from_manifest(active, cfg, card, meta)
    heavy = _heavy_probe_steps(cfg.attempts, cfg.stress, cfg.min_mutants)
    await _finish_heavy(active, active, heavy, harness, card, gate_job, hook)


async def _run_full_phase(
    batch: list[Path],
    active: list[Path],
    busy: dict[Path, str],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    meta: dict[str, Any],
    hook: GateHook,
) -> dict[Path, str]:
    ready, gate_job = await _run_controls_stage(active, cfg, harness, card, meta)
    heavy = _heavy_probe_steps(cfg.attempts, cfg.stress, cfg.min_mutants)
    if not cfg.probe_first:
        await _finish_heavy(active, ready, heavy, harness, card, gate_job, hook)
    else:
        await hook.commit_gate([t for t in active if card.reasons[t]], card, gate_job)
    solved, solver_busy = await _run_solver_stage(batch, busy, cfg, harness, card, hook)
    meta.update(solved)
    all_busy = {**busy, **solver_busy}
    await _run_triage_stage(
        batch,
        all_busy,
        cfg,
        harness,
        card,
        meta,
        heavy_probes_run=_heavy_probes_already_run(cfg, active),
    )
    if cfg.probe_first:
        await hook.release_gate([t for t in active if card.reasons[t] or t in solver_busy])
        survivors = [t for t in card.passing(active) if t not in solver_busy]
        await _finish_heavy(survivors, survivors, heavy, harness, card, gate_job, hook)
    return all_busy


def _collect_batch_trial_refs(
    batch: list[Path],
    card: Scorecard,
    out: dict[Path, list[dict[str, Any]]],
) -> None:
    for task in batch:
        extras = card.extras.get(task) or {}
        if refs := extras.get("_solver_trial_refs") or extras.get("solver_trials"):
            out[task] = [dict(r) for r in refs]


async def _gate_batch(
    batch: list[Path], cfg: GateOptions, harness: Harness, hook: GateHook
) -> dict[Path, dict[str, Any]]:
    card = Scorecard(scores={t: {} for t in batch}, reasons={t: [] for t in batch})
    try:
        active, busy, meta = await hook.claim_gate(batch, card)
        if cfg.phase == "fast":
            await _run_fast_phase(active, cfg, harness, card, meta, hook)
            all_busy = busy
        elif cfg.phase == "heavy":
            await _run_heavy_phase(active, cfg, harness, card, meta, hook)
            all_busy = busy
        else:
            all_busy = await _run_full_phase(batch, active, busy, cfg, harness, card, meta, hook)
    finally:
        await hook.release_all()
    if cfg.trial_refs_out is not None:
        _collect_batch_trial_refs(batch, card, cfg.trial_refs_out)
    return _finalize_batch(batch, cfg, card, meta, all_busy, hook)


async def gate(
    tasks: list[Path],
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    record: dict[str, Any] | None = None,
    concurrent: int | None = 1,
    attempts: int = ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = SOLVER_K,
    stress: int = 0,
    pack: Path | None = None,
    *,
    failed_dir: Path | None = None,
    min_mutants: int = MIN_MUTANTS,
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
    probe_first: bool = False,
    phase: GatePhase = "all",
    include_alternate: bool = False,
    keep_on_drop: bool = False,
    triage: AgentConfig | None = None,
    require_zero_audit: bool = True,
    backend: Backend | None = None,
    ledger: LedgerStore | None = None,
    owner: str | None = None,
    profile: str = DEFAULT_PROFILE,
    trial_refs_out: dict[Path, list[dict[str, Any]]] | None = None,
) -> dict[Path, dict[str, Any]]:
    """Keep each task only if any pack library it vendors under tests/ is unchanged (given
    a pack directory; see tools/<name>.sha256) and any pack lint rules (lint/)
    report no findings; in every one of `attempts` runs, oracle exits 0, scores 1, nop
    scores 0 and nothing raises; the task's wrong attempt (solution/wrong.sh, when
    present) exits 0 and scores 0; the generic cheat attempt (cheat.sh) scores 0; no
    mutant (solution/mutants/*.sh, when present) scores above 0 and at least min_mutants
    run to the end; the alternate solution (solution/alternate.sh, when present) scores 1;
    and the reference solution scores 1 on `stress` further runs. When a solver is given,
    run it sequentially up to `solver_k` times, early-stopping and dropping any task that
    passes 2/2 cleanly under `fast_kill_sec` seconds or exceeds
    `floor(solver_k * max_pass_rate)` passes. With `probe_first`, run the solver before
    mutants, alternate.sh, and stress so easy duds fail fast. Use `phase="fast"` to run
    only pre-checks, controls, profiled-oracle, wrong.sh, and cheat.sh without committing
    a `done` gate ledger record, and `phase="heavy"` to finish mutants, alternate.sh, and
    stress and commit the full gate verdict. With `keep_on_drop`, leave dropped task
    directories on disk instead of deleting them (mutually exclusive with `failed_dir`).
    Write generation.json for each kept task.
    """
    _check_gate_args(
        tasks,
        attempts,
        solver_k,
        min_mutants,
        failed_dir,
        max_pass_rate,
        fast_kill_sec,
        concurrent,
        keep_on_drop,
        phase=phase,
        solver=solver,
        probe_first=probe_first,
    )
    active_profile = get_profile(profile).spec
    loaded_pack = load_pack(pack, load_lint=True) if pack is not None else None
    harness = Harness(
        env_type, jobs_dir, quiet, concurrent, backend=backend, profile=active_profile
    )
    cfg = GateOptions(
        attempts=attempts,
        solver=solver,
        solver_k=solver_k,
        stress=stress,
        pack=pack,
        loaded_pack=loaded_pack,
        failed_dir=failed_dir,
        min_mutants=min_mutants,
        max_pass_rate=max_pass_rate,
        fast_kill_sec=fast_kill_sec,
        probe_first=probe_first,
        phase=phase,
        include_alternate=include_alternate,
        keep_on_drop=keep_on_drop,
        triage=triage,
        require_zero_audit=require_zero_audit,
        record=dict(record or {}),
        profile=active_profile,
        trial_refs_out=trial_refs_out,
    )
    hook: GateHook = (
        LedgerGateHook(ledger, harness.active_backend(), owner or make_owner(), cfg)
        if ledger is not None
        else GateHook()
    )
    verdicts: dict[Path, dict[str, Any]] = {}
    for batch in hook.batches(tasks):
        verdicts.update(await _gate_batch(batch, cfg, harness, hook))
    return verdicts


def _seed_pre_gated_manifest(
    task: Path, cfg: GateOptions, card: Scorecard, meta: dict[str, Any], *, fast_only: bool
) -> None:
    earlier = read_manifest(task)
    rewards = earlier.get("rewards")
    skip = _HEAVY_AND_SOLVER_KEYS if fast_only else frozenset({"solver_passes"})
    if isinstance(rewards, dict):
        card.scores[task].update({k: v for k, v in rewards.items() if k not in skip})
    meta.update({"gate_job": earlier.get("gate_job"), "attempts": cfg.attempts})


async def _finish_pre_gated_heavy(
    task: Path,
    all_busy: dict[Path, str],
    cfg: GateOptions,
    harness: Harness,
    card: Scorecard,
    meta: dict[str, Any],
    hook: GateHook,
) -> None:
    if card.reasons[task] or task in all_busy:
        await hook.release_gate([task])
        return
    heavy = _heavy_probe_steps(cfg.attempts, cfg.stress, cfg.min_mutants)
    await _finish_heavy([task], [task], heavy, harness, card, meta.get("gate_job"), hook)


async def _prepare_pre_gated_card(
    task: Path,
    cfg: GateOptions,
    card: Scorecard,
    meta: dict[str, Any],
    hook: GateHook,
    *,
    heavy_pending: bool,
) -> tuple[dict[Path, str], bool]:
    if not heavy_pending:
        _seed_pre_gated_manifest(task, cfg, card, meta, fast_only=False)
        return {}, False
    active, busy, gate_meta = await hook.claim_gate([task], card)
    meta.update(gate_meta)
    if active:
        _seed_pre_gated_manifest(task, cfg, card, meta, fast_only=True)
    return busy, bool(active)


async def _measure_pre_gated_batch(
    task: Path,
    cfg: GateOptions,
    harness: Harness,
    hook: GateHook,
    *,
    heavy_pending: bool,
) -> dict[Path, dict[str, Any]]:
    card = Scorecard(scores={task: {}}, reasons={task: []})
    meta: dict[str, Any] = {}
    try:
        busy, need_heavy = await _prepare_pre_gated_card(
            task, cfg, card, meta, hook, heavy_pending=heavy_pending
        )
        solved, solver_busy = await _run_solver_stage([task], busy, cfg, harness, card, hook)
        meta.update(solved)
        all_busy = {**busy, **solver_busy}
        await _run_triage_stage(
            [task], all_busy, cfg, harness, card, meta, heavy_probes_run=not need_heavy
        )
        if need_heavy:
            await _finish_pre_gated_heavy(task, all_busy, cfg, harness, card, meta, hook)
    finally:
        await hook.release_all()
    if cfg.trial_refs_out is not None:
        _collect_batch_trial_refs([task], card, cfg.trial_refs_out)
    return _finalize_batch([task], cfg, card, meta, all_busy, hook)


async def measure_pre_gated_task(
    task: Path,
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    record: dict[str, Any] | None = None,
    concurrent: int | None = 1,
    attempts: int = ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = SOLVER_K,
    stress: int = 0,
    pack: Path | None = None,
    *,
    heavy_pending: bool = False,
    failed_dir: Path | None = None,
    min_mutants: int = MIN_MUTANTS,
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
    keep_on_drop: bool = False,
    triage: AgentConfig | None = None,
    require_zero_audit: bool = True,
    backend: Backend | None = None,
    ledger: LedgerStore | None = None,
    owner: str | None = None,
    profile: str = DEFAULT_PROFILE,
    trial_refs_out: dict[Path, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run fresh solver + triage (and pending heavy probes) on a task that already passed
    the model-free gate (e.g. after scouting)."""
    _check_gate_args(
        [task],
        attempts,
        solver_k,
        min_mutants,
        failed_dir,
        max_pass_rate,
        fast_kill_sec,
        concurrent,
        keep_on_drop,
        phase="all",
        solver=solver,
        probe_first=False,
    )
    active_profile = get_profile(profile).spec
    loaded_pack = load_pack(pack, load_lint=True) if pack is not None else None
    harness = Harness(
        env_type, jobs_dir, quiet, concurrent, backend=backend, profile=active_profile
    )
    cfg = GateOptions(
        attempts=attempts,
        solver=solver,
        solver_k=solver_k,
        stress=stress,
        pack=pack,
        loaded_pack=loaded_pack,
        failed_dir=failed_dir,
        min_mutants=min_mutants,
        max_pass_rate=max_pass_rate,
        fast_kill_sec=fast_kill_sec,
        probe_first=heavy_pending,
        phase="all",
        keep_on_drop=keep_on_drop,
        triage=triage,
        require_zero_audit=require_zero_audit,
        record=dict(record or {}),
        profile=active_profile,
        trial_refs_out=trial_refs_out,
    )
    hook: GateHook = (
        LedgerGateHook(ledger, harness.active_backend(), owner or make_owner(), cfg)
        if ledger is not None
        else GateHook()
    )
    verdicts = await _measure_pre_gated_batch(
        task, cfg, harness, hook, heavy_pending=heavy_pending
    )
    return verdicts[task]
