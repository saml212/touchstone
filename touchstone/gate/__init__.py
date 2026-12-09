# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 4: keep a task only if it passes every control and probe, then the solver."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from harbor.lint.rules import RuleSpec
from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..harness import Harness, _exit_codes, _reward_runs, _trial_errors, _verdict
from ..ledger import LedgerStore, make_owner
from ..packs import Pack, load_pack
from ..policy import ATTEMPTS, FAST_KILL_SEC, MAX_PASS_RATE, MIN_MUTANTS, SOLVER_K, overrides
from .infra import require_no_infra_error
from .ledger_gate import GateRunSpec, gate_with_ledger
from .probes import (
    ALTERNATE_PROBE,
    CHEAT_PROBE,
    NOP,
    ORACLE,
    WRONG_PROBE,
    _code_lines,
    _probe_mutants,
    _probe_red_team,
    _stress,
    mutants,
)
from .record import Scorecard, _apply_gate_verdicts
from .solver import _filter_by_solver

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


def _pack_precheck_reasons(
    task: Path, loaded_pack: Pack | None, lint_rules: Sequence[RuleSpec]
) -> list[str]:
    if loaded_pack is None:
        return []
    reasons = loaded_pack.vendored_reasons(task)
    if lint_rules:
        reasons.extend(loaded_pack.lint_reasons(task, rules=lint_rules))
    return reasons


def _precheck_reasons(
    task: Path,
    loaded_pack: Pack | None,
    lint_rules: Sequence[RuleSpec] = (),
) -> list[str]:
    """Cheap local checks run before any Harbor container starts."""
    reasons = _pack_precheck_reasons(task, loaded_pack, lint_rules)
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


async def _run_heavy_and_red_team(
    ready: list[Path],
    heavy: list[ProbeStep],
    red_team: AgentConfig | None,
    harness: Harness,
    card: Scorecard,
) -> dict[str, Any]:
    await _run_probe_steps(ready, heavy, harness, card)
    if red_team is None:
        return {}
    return await _probe_red_team(ready, red_team, harness, card)


async def _run_controls(
    ready: list[Path], harness: Harness, card: Scorecard, attempts: int
) -> str | None:
    """Run controls (oracle, nop) and fast probes (wrong.sh, cheat.sh) on tasks that
    passed static pre-checks."""
    if not ready:
        return None
    job_dir, result = await harness.run(ready, [ORACLE, NOP], attempts)
    require_no_infra_error(result.trial_results, "controls", job_dir, allow_empty=False)
    _judge_controls(ready, result, attempts, card)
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


async def _run_gate_direct(
    tasks: list[Path],
    loaded_pack: Pack | None,
    lint_rules: Sequence[RuleSpec],
    harness: Harness,
    *,
    record: dict[str, Any] | None,
    attempts: int,
    solver: AgentConfig | None,
    solver_k: int,
    stress: int,
    failed_dir: Path | None,
    min_mutants: int,
    max_pass_rate: float,
    fast_kill_sec: float | None,
    probe_first: bool,
    keep_on_drop: bool,
    red_team: AgentConfig | None = None,
) -> dict[Path, dict[str, Any]]:
    card = Scorecard(
        scores={t: {} for t in tasks},
        reasons={t: _precheck_reasons(t, loaded_pack, lint_rules) for t in tasks},
    )
    ready = card.passing(tasks)
    gate_job = await _run_controls(ready, harness, card, attempts)
    heavy = _heavy_probe_steps(attempts, stress, min_mutants)
    red_team_meta: dict[str, Any] = {}
    if not probe_first:
        red_team_meta = await _run_heavy_and_red_team(ready, heavy, red_team, harness, card)
    solved = (
        await _filter_by_solver(
            tasks,
            solver,
            solver_k,
            harness,
            card,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
        )
        if solver
        else {}
    )
    if probe_first:
        red_team_meta = await _run_heavy_and_red_team(ready, heavy, red_team, harness, card)
    full_record = {
        **(record or {}),
        "gate_job": gate_job,
        "attempts": attempts,
        **red_team_meta,
        **solved,
    }
    return _apply_gate_verdicts(
        tasks,
        card,
        full_record,
        failed_dir=failed_dir,
        gate_policy=overrides(min_mutants=min_mutants),
        keep_on_drop=keep_on_drop,
    )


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
    red_team: AgentConfig | None = None,
    backend: Backend | None = None,
    ledger: LedgerStore | None = None,
    owner: str | None = None,
) -> dict[Path, dict[str, Any]]:
    """Keep each task only if any pack library it vendors under tests/ is unchanged (given
    a pack directory; see tools/<name>.sha256) and any pack lint rules (lint/ or lint.py)
    report no findings; in every one of `attempts` runs, oracle exits 0, scores 1, nop
    scores 0 and nothing raises; the task's wrong attempt (solution/wrong.sh, when
    present) exits 0 and scores 0; the generic cheat attempt (cheat.sh) scores 0; no
    mutant (solution/mutants/*.sh, when present) scores above 0 and at least min_mutants
    run to the end; the alternate solution (solution/alternate.sh, when present) scores 1;
    and the reference solution scores 1 on `stress` further runs. When `red_team` is
    given, run that agent after the model-free probes with the adversarial prompt
    appended and drop any task whose verifier scores above 0 (crashed or ungraded trials
    are recorded without dropping the task). When a solver is given, run it sequentially
    up to `solver_k` times, early-stopping and dropping any task that passes 2/2 cleanly
    under `fast_kill_sec` seconds or exceeds `floor(solver_k * max_pass_rate)` passes.
    With `probe_first`, run the solver before mutants, alternate.sh, stress, and red-team
    so easy duds fail fast. With `keep_on_drop`, leave dropped task directories on disk
    instead of deleting them (mutually exclusive with `failed_dir`). Write generation.json
    for each kept task.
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
    loaded_pack = load_pack(pack) if pack is not None else None
    lint_rules = tuple(loaded_pack.load_lint_rules()) if loaded_pack is not None else ()
    harness = Harness(env_type, jobs_dir, quiet, concurrent, backend=backend)
    if ledger is not None:
        spec = GateRunSpec(
            attempts=attempts,
            solver=solver,
            solver_k=solver_k,
            stress=stress,
            pack=pack,
            failed_dir=failed_dir,
            min_mutants=min_mutants,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
            probe_first=probe_first,
            keep_on_drop=keep_on_drop,
            lint_rules=lint_rules,
            red_team=red_team,
            record=dict(record or {}),
            backend=harness.active_backend(),
            ledger=ledger,
            owner=owner or make_owner(),
        )
        return await gate_with_ledger(tasks, spec, loaded_pack, harness)
    return await _run_gate_direct(
        tasks,
        loaded_pack,
        lint_rules,
        harness,
        record=record,
        attempts=attempts,
        solver=solver,
        solver_k=solver_k,
        stress=stress,
        failed_dir=failed_dir,
        min_mutants=min_mutants,
        max_pass_rate=max_pass_rate,
        fast_kill_sec=fast_kill_sec,
        probe_first=probe_first,
        keep_on_drop=keep_on_drop,
        red_team=red_team,
    )
