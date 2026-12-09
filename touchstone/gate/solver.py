# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""The solver filter: drop a task a cheap solver passes on every run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harbor.models.trial.config import (
    AgentConfig,
)

from ..harness import (
    Harness,
    Key,
    _trial_key,
    _trial_reward,
)
from .record import Scorecard

# Harbor's SingleStepTrial still runs the verifier after AgentTimeoutError and
# NonZeroAgentExitCodeError; only timeout and safety refusal are valid solver failures.
_VALID_SOLVER_EXCEPTIONS = frozenset({"AgentTimeoutError", "AgentSafetyRefusalError"})


def _solver_trial_error(trial: Any) -> str | None:
    info = trial.exception_info
    if info is None or getattr(info, "exception_type", None) in _VALID_SOLVER_EXCEPTIONS:
        return None
    return info.exception_message or getattr(info, "exception_type", "error")


def _solver_graded_reward(trial: Any) -> float | None:
    """Return a solver trial's reward only if it ran without an agent/infra crash."""
    return None if _solver_trial_error(trial) is not None else _trial_reward(trial)


def _solver_passes(runs: list[float | None]) -> int:
    return sum(1 for r in runs if (r or 0) >= 1)


def _require_graded(trials: list[Any], job_dir: Path) -> None:
    """Raise if no solver trial reached grading cleanly (a missing key, say), so a
    solver that never ran cannot pass every task off as hard."""
    if any(_solver_graded_reward(t) is not None for t in trials):
        return
    first = next((err for t in trials if (err := _solver_trial_error(t))), None)
    why = f": {first}" if first else ""
    raise RuntimeError(f"solver never reached grading (job: {job_dir}){why}")


def _solver_task_runs(
    trials: list[Any],
) -> tuple[dict[Key, list[float | None]], dict[Key, str]]:
    runs: dict[Key, list[float | None]] = {}
    errors: dict[Key, str] = {}
    for trial in trials:
        key = _trial_key(trial)
        runs.setdefault(key, []).append(_solver_graded_reward(trial))
        err = _solver_trial_error(trial)
        if err is not None:
            errors.setdefault(key, err)
    return runs, errors


def _solver_drop_reason(
    task_runs: list[float | None],
    error: str | None,
    k: int,
    label: str,
    job_dir: Path,
) -> tuple[int, str]:
    passes = _solver_passes(task_runs)
    if passes >= k:
        return (
            passes,
            f"too easy: {label} passed {passes} of {k} runs (solver job: {job_dir})",
        )
    if any(r is not None and r < 1 for r in task_runs):
        return passes, ""
    if error is not None:
        return passes, f"solver raised: {error} (solver job: {job_dir})"
    graded = sum(1 for r in task_runs if r is not None)
    return passes, f"solver graded only {graded} of {k} runs (solver job: {job_dir})"


async def _filter_by_solver(
    tasks: list[Path], solver: AgentConfig, k: int, harness: Harness, card: Scorecard
) -> dict[str, Any]:
    """Run the solver k times on each task that passed the controls; drop any it
    passes every time. Return what generation.json records about the run."""
    survivors = card.passing(tasks)
    if not survivors:
        return {}
    job, result = await harness.run(survivors, [solver], k)
    _require_graded(result.trial_results, job.job_dir)
    runs, errors = _solver_task_runs(result.trial_results)
    agent_id = solver.name or solver.import_path or ""
    label = f"{agent_id} {solver.model_name or ''}".strip()
    for task in survivors:
        key = (task.resolve(), solver.name or "")
        passes, why = _solver_drop_reason(runs.get(key, []), errors.get(key), k, label, job.job_dir)
        card.scores[task]["solver_passes"] = passes
        if why:
            card.reasons[task].append(why)
    return {
        "solver": {"agent": agent_id or None, "model": solver.model_name, "k": k},
        "solver_job": str(job.job_dir),
    }
