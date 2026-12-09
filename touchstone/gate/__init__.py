# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 4: keep a task only if it passes every control and probe, then the solver."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..harness import Harness, _exit_codes, _reward_runs, _trial_errors, _verdict
from ..ledger import LedgerStore, make_owner
from ..packs import Pack, builtin_lint_reasons, load_pack
from ..policy import ATTEMPTS, FAST_KILL_SEC, MAX_PASS_RATE, MIN_MUTANTS, SOLVER_K, overrides
from ..profiles import DEFAULT_PROFILE, get_profile
from .hook import GateHook, GateOptions, LedgerGateHook
from .probes import (
    ALTERNATE_PROBE,
    CHEAT_PROBE,
    NOP,
    ORACLE,
    WRONG_PROBE,
    _code_lines,
    _probe_mutants,
    _stress,
    mutants,
    require_no_infra_error,
)
from .record import Scorecard, _apply_gate_verdicts
from .solver import _filter_by_solver
from .triage import enforce_triage, run_triage

# A run that does nothing must fail. A task whose right answer is to refuse or report
# has to require a recorded note or state change, or it cannot be graded.
_NOP_HINT = " (doing nothing must fail; a refusal must leave a recorded note or state)"

ProbeStep = tuple[Callable[[Path], Any], Callable[..., Any]]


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


def _judge_controls(
    tasks: list[Path], result: Any, attempts: int, card: Scorecard | None = None
) -> Scorecard:
    """Score the controls: oracle must exit 0 and score 1, nop must score 0 on every run."""
    runs, errors, exits = _reward_runs(result), _trial_errors(result), _exit_codes(result)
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
    return out


def _vendored_reasons(task: Path, pack: Path) -> list[str]:
    """Reasons for each pack library the task vendored but changed."""
    return load_pack(pack).vendored_reasons(task)


def _precheck_reasons(task: Path, loaded_pack: Pack | None) -> list[str]:
    """Cheap local checks run before any Harbor container starts."""
    reasons = builtin_lint_reasons(task)
    if loaded_pack is not None:
        reasons.extend(loaded_pack.vendored_reasons(task))
        reasons.extend(loaded_pack.lint_reasons(task))
    solve = task / "solution/solve.sh"
    if not solve.is_file():
        reasons.append("solution/solve.sh is missing")
    elif not _code_lines(solve):
        reasons.append("solution/solve.sh is empty")
    wrong = task / "solution/wrong.sh"
    if wrong.is_file() and not _code_lines(wrong):
        reasons.append("solution/wrong.sh is empty")
    return reasons


def _fast_probe_steps(attempts: int) -> list[ProbeStep]:
    return [
        (WRONG_PROBE.applies, partial(WRONG_PROBE.run, attempts=attempts)),
        (CHEAT_PROBE.applies, partial(CHEAT_PROBE.run, attempts=attempts)),
    ]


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
    tasks: list[Path], result: Any, profile: str, job_dir: Path, card: Scorecard
) -> None:
    """Score the profiled-environment oracle control: must exit 0 and score 1."""
    runs, errors, exits = _reward_runs(result), _trial_errors(result), _exit_codes(result)
    label = f"{profile} oracle"
    for task in tasks:
        path = task.resolve()
        score, why = _verdict(runs.get((path, "oracle"), []), 1, 1)
        card.scores[task]["profiled_oracle"] = score
        reason = _control_reason(
            label, why, errors.get((path, "oracle")), exits.get((path, "oracle"))
        )
        if reason:
            card.reasons[task].append(f"{reason} ({profile}-oracle job: {job_dir})")


async def _run_profiled_oracle(
    probed: list[Path], harness: Harness, card: Scorecard
) -> None:
    """Run oracle once through the profiled container so hiding cannot break tasks."""
    if not probed or not get_profile(harness.profile).hide_eval_signals:
        return
    job_dir, result = await harness.run(probed, [ORACLE], 1, profile_env=True)
    require_no_infra_error(result.trial_results, "profiled-oracle", job_dir, allow_empty=False)
    _judge_profiled_oracle(probed, result, harness.profile, job_dir, card)


async def _run_controls(
    ready: list[Path], harness: Harness, card: Scorecard, attempts: int
) -> str | None:
    """Run controls (oracle, nop, plus profiled oracle under hiding profiles) and fast
    probes (wrong.sh, cheat.sh) on tasks that passed static pre-checks."""
    if not ready:
        return None
    job_dir, result = await harness.run(ready, [ORACLE, NOP], attempts)
    require_no_infra_error(result.trial_results, "controls", job_dir, allow_empty=False)
    _judge_controls(ready, result, attempts, card)
    await _run_profiled_oracle(card.passing(ready), harness, card)
    await _run_probe_steps(ready, _fast_probe_steps(attempts), harness, card)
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
) -> None:
    _check_unique_names(tasks)
    _check_numeric_args(
        attempts, solver_k, min_mutants, max_pass_rate, fast_kill_sec, concurrent
    )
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
    gate_job = await _run_controls(ready, harness, card, cfg.attempts)
    if active:
        meta.update({"gate_job": gate_job, "attempts": cfg.attempts})
    return ready, gate_job


async def _gate_batch(
    batch: list[Path], cfg: GateOptions, harness: Harness, hook: GateHook
) -> dict[Path, dict[str, Any]]:
    card = Scorecard(scores={t: {} for t in batch}, reasons={t: [] for t in batch})
    try:
        active, busy, meta = await hook.claim_gate(batch, card)
        ready, gate_job = await _run_controls_stage(active, cfg, harness, card, meta)
        heavy = _heavy_probe_steps(cfg.attempts, cfg.stress, cfg.min_mutants)
        if not cfg.probe_first:
            await _finish_heavy(active, ready, heavy, harness, card, gate_job, hook)
        else:
            await hook.commit_gate([t for t in active if card.reasons[t]], card, gate_job)
        solved, solver_busy = await _run_solver_stage(batch, busy, cfg, harness, card, hook)
        meta.update(solved)
        all_busy = {**busy, **solver_busy}
        await _run_triage_stage(batch, all_busy, cfg, harness, card, meta)
        if cfg.probe_first:
            await hook.release_gate([t for t in active if card.reasons[t] or t in solver_busy])
            survivors = [t for t in card.passing(active) if t not in solver_busy]
            await _finish_heavy(survivors, survivors, heavy, harness, card, gate_job, hook)
    finally:
        await hook.release_all()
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
    keep_on_drop: bool = False,
    triage: AgentConfig | None = None,
    require_zero_audit: bool = True,
    backend: Backend | None = None,
    ledger: LedgerStore | None = None,
    owner: str | None = None,
    profile: str = DEFAULT_PROFILE,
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
    mutants, alternate.sh, and stress so easy duds fail fast. With `keep_on_drop`, leave
    dropped task directories on disk instead of deleting them (mutually exclusive with
    `failed_dir`). Write generation.json for each kept task.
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
    )
    active_profile = get_profile(profile).name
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
        keep_on_drop=keep_on_drop,
        triage=triage,
        require_zero_audit=require_zero_audit,
        record=dict(record or {}),
        profile=active_profile,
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
