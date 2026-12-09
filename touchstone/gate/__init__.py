# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 4: keep a task only if it passes every control and probe, then the solver."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..harness import Harness, _reward_runs, _trial_errors, _verdict
from ..policy import ATTEMPTS, SOLVER_K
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


def _pinned(sha_file: Path) -> tuple[str, str]:
    digest, _, name = sha_file.read_text().strip().partition(" ")
    return digest, name.strip().lstrip("*") or sha_file.stem


def _vendored_reasons(task: Path, pack: Path) -> list[str]:
    """Reasons for each pack library the task vendored but changed."""
    reasons = []
    for sha_file in sorted((pack / "tools").glob("*.sha256")):
        digest, name = _pinned(sha_file)
        vendored = task / "tests" / name
        if vendored.is_file() and hashlib.sha256(vendored.read_bytes()).hexdigest() != digest:
            reasons.append(f"tests/{name} differs from the pack's library")
    return reasons


async def _run_probes(
    tasks: list[Path], harness: Harness, card: Scorecard, attempts: int, stress: int
) -> None:
    """Run the model-free probes in order, each only on tasks no earlier check failed and
    that have what the probe needs."""
    steps: list[tuple[Callable[[Path], Any], Callable[..., Any]]] = [
        (WRONG_PROBE.applies, partial(WRONG_PROBE.run, attempts=attempts)),
        (CHEAT_PROBE.applies, partial(CHEAT_PROBE.run, attempts=attempts)),
        (mutants, _probe_mutants),
        (ALTERNATE_PROBE.applies, partial(ALTERNATE_PROBE.run, attempts=attempts)),
        (lambda t: stress > 0, partial(_stress, runs=stress)),
    ]
    for applies, probe in steps:
        probed = [t for t in card.passing(tasks) if applies(t)]
        if probed:
            await probe(probed, harness, card)


def _check_gate_args(tasks: list[Path], attempts: int, solver_k: int) -> None:
    names = [t.resolve().name for t in tasks]
    if any(not name for name in names) or len(set(names)) != len(tasks):
        raise ValueError("task names must be unique within one gate run")
    if min(attempts, solver_k) < 1:
        raise ValueError("attempts and solver_k must be at least 1")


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
) -> dict[Path, dict[str, Any]]:
    """Keep each task only if any pack library it vendors under tests/ is unchanged (given
    a pack directory; see tools/<name>.sha256); in every one of `attempts` runs, oracle
    scores 1, nop scores 0 and nothing raises; the task's wrong attempt
    (solution/wrong.sh, when present) exits 0 and scores 0; the generic cheat attempt
    (cheat.sh) scores 0; no mutant (solution/mutants/*.sh, when present) scores above 0
    and at least MIN_MUTANTS run to the end; the alternate solution
    (solution/alternate.sh, when present) scores 1; and the reference solution scores 1
    on `stress` further runs. Then, when a solver is given, drop any task it passes on
    all solver_k runs. Write generation.json for each kept task.
    """
    _check_gate_args(tasks, attempts, solver_k)
    harness = Harness(env_type, jobs_dir, quiet, concurrent)
    job, result = await harness.run(tasks, [ORACLE, NOP], attempts)
    card = _judge_controls(tasks, result, attempts)
    for t in tasks if pack else []:
        card.reasons[t] += _vendored_reasons(t, pack)
    await _run_probes(tasks, harness, card, attempts, stress)
    solved = {}
    if solver:
        solved = await _filter_by_solver(tasks, solver, solver_k, harness, card)
    full_record = {
        **(record or {}),
        "gate_job": str(job.job_dir),
        "attempts": attempts,
        **solved,
    }
    return _apply_gate_verdicts(tasks, card, full_record)
