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
from ..harness import Harness, _reward_runs, _trial_errors, _verdict
from ..ledger import LedgerStore, make_owner
from ..packs import load_pack
from ..policy import ATTEMPTS, MIN_MUTANTS, SOLVER_K, overrides
from .infra import require_no_infra_error
from .ledger_gate import GateRunSpec, gate_with_ledger
from .probes import (
    ALTERNATE_PROBE,
    CHEAT_PROBE,
    NOP,
    ORACLE,
    WRONG_PROBE,
    _probe_mutants,
    _stress,
    mutants,
)
from .record import Scorecard, _apply_gate_verdicts
from .solver import _filter_by_solver

# A run that does nothing must fail. A task whose right answer is to refuse or report
# has to require a recorded note or state change, or it cannot be graded.
_NOP_HINT = " (doing nothing must fail; a refusal must leave a recorded note or state)"


def _control_reason(agent: str, why: str, error: str | None) -> str:
    if error is not None:
        return f"{agent} raised: {error}"
    if not why:
        return ""
    hint = _NOP_HINT if agent == "nop" and why.startswith("scored ") else ""
    return f"{agent} {why}{hint}"


def _judge_controls(tasks: list[Path], result: Any, attempts: int) -> Scorecard:
    """Open the card with the controls: oracle must score 1 and nop 0 on every run."""
    runs, errors = _reward_runs(result), _trial_errors(result)
    card = Scorecard({}, {})
    for t in tasks:
        path = t.resolve()
        card.scores[t], card.reasons[t] = {}, []
        for a, want in (("oracle", 1), ("nop", 0)):
            card.scores[t][a], why = _verdict(runs.get((path, a), []), want, attempts)
            reason = _control_reason(a, why, errors.get((path, a)))
            if reason:
                card.reasons[t].append(reason)
    return card


def _vendored_reasons(task: Path, pack: Path) -> list[str]:
    """Reasons for each pack library the task vendored but changed."""
    return load_pack(pack).vendored_reasons(task)


async def _run_probes(
    tasks: list[Path],
    harness: Harness,
    card: Scorecard,
    attempts: int,
    stress: int,
    min_mutants: int = MIN_MUTANTS,
) -> None:
    """Run the model-free probes in order, each only on tasks no earlier check failed and
    that have what the probe needs."""
    steps: list[tuple[Callable[[Path], Any], Callable[..., Any]]] = [
        (WRONG_PROBE.applies, partial(WRONG_PROBE.run, attempts=attempts)),
        (CHEAT_PROBE.applies, partial(CHEAT_PROBE.run, attempts=attempts)),
        (mutants, partial(_probe_mutants, min_mutants=min_mutants)),
        (ALTERNATE_PROBE.applies, partial(ALTERNATE_PROBE.run, attempts=attempts)),
        (lambda t: stress > 0, partial(_stress, runs=stress)),
    ]
    for applies, probe in steps:
        probed = [t for t in card.passing(tasks) if applies(t)]
        if probed:
            await probe(probed, harness, card)


def _check_failed_dir(tasks: list[Path], failed_dir: Path | None) -> None:
    if failed_dir is None:
        return
    target = failed_dir.resolve()
    for task in tasks:
        resolved = task.resolve()
        if resolved == target or resolved in target.parents:
            raise ValueError(f"failed_dir {failed_dir} cannot be inside task {task}")


def _check_gate_args(
    tasks: list[Path],
    attempts: int,
    solver_k: int,
    min_mutants: int,
    failed_dir: Path | None,
) -> None:
    names = [t.resolve().name for t in tasks]
    if any(not name for name in names) or len(set(names)) != len(tasks):
        raise ValueError("task names must be unique within one gate run")
    if min(attempts, solver_k) < 1:
        raise ValueError("attempts and solver_k must be at least 1")
    if min_mutants < 0:
        raise ValueError("min_mutants must be at least 0")
    _check_failed_dir(tasks, failed_dir)


async def gate(
    tasks: list[Path],
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    record: dict[str, Any] | None = None,
    concurrent: int | None = None,
    attempts: int = ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = SOLVER_K,
    stress: int = 0,
    pack: Path | None = None,
    *,
    failed_dir: Path | None = None,
    min_mutants: int = MIN_MUTANTS,
    backend: Backend | None = None,
    ledger: LedgerStore | None = None,
    owner: str | None = None,
) -> dict[Path, dict[str, Any]]:
    """Keep each task only if any pack library it vendors under tests/ is unchanged (given
    a pack directory; see tools/<name>.sha256); in every one of `attempts` runs, oracle
    scores 1, nop scores 0 and nothing raises; the task's wrong attempt
    (solution/wrong.sh, when present) exits 0 and scores 0; the generic cheat attempt
    (cheat.sh) scores 0; no mutant (solution/mutants/*.sh, when present) scores above 0
    and at least min_mutants run to the end; the alternate solution
    (solution/alternate.sh, when present) scores 1; and the reference solution scores 1
    on `stress` further runs. Then, when a solver is given, drop any task it passes on
    all solver_k runs. Write generation.json for each kept task.
    """
    _check_gate_args(tasks, attempts, solver_k, min_mutants, failed_dir)
    loaded_pack = load_pack(pack) if pack is not None else None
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
            record=dict(record or {}),
            backend=harness.active_backend(),
            ledger=ledger,
            owner=owner or make_owner(),
        )
        return await gate_with_ledger(tasks, spec, loaded_pack, harness)
    job_dir, result = await harness.run(tasks, [ORACLE, NOP], attempts)
    require_no_infra_error(result.trial_results, "controls", job_dir, allow_empty=False)
    card = _judge_controls(tasks, result, attempts)
    for t in tasks if loaded_pack is not None else []:
        card.reasons[t] += loaded_pack.vendored_reasons(t)
    await _run_probes(tasks, harness, card, attempts, stress, min_mutants)
    solved = {}
    if solver:
        solved = await _filter_by_solver(tasks, solver, solver_k, harness, card)
    full_record = {
        **(record or {}),
        "gate_job": str(job_dir),
        "attempts": attempts,
        **solved,
    }
    return _apply_gate_verdicts(
        tasks,
        card,
        full_record,
        failed_dir=failed_dir,
        gate_policy=overrides(min_mutants=min_mutants),
    )
