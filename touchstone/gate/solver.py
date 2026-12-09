# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""The solver filter: run sequentially, early-stop on pass bar or fast-kill."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..harness import (
    Harness,
    _trial_key,
    _trial_reward,
)
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE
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


def _max_solver_passes(k: int, max_pass_rate: float) -> int:
    return math.floor(k * max_pass_rate + 1e-12)


def _timing_sec(timing: Any) -> float | None:
    start = getattr(timing, "started_at", None)
    end = getattr(timing, "finished_at", None)
    if isinstance(start, datetime) and isinstance(end, datetime):
        return max(0.0, (end - start).total_seconds())
    return None


def _trial_duration_sec(trial: Any) -> float | None:
    sec = _timing_sec(getattr(trial, "agent_execution", None))
    return _timing_sec(trial) if sec is None else sec


def _require_graded(trials: list[Any], job_dir: Path) -> None:
    """Raise if no solver trial reached grading cleanly (a missing key, say), so a
    solver that never ran cannot pass every task off as hard."""
    if any(_solver_graded_reward(t) is not None for t in trials):
        return
    first = next((err for t in trials if (err := _solver_trial_error(t))), None)
    why = f": {first}" if first else ""
    raise RuntimeError(f"solver never reached grading (job: {job_dir}){why}")


def _trial_ref(trial: Any, round_num: int, job_dir: Path) -> dict[str, Any]:
    info = getattr(trial, "exception_info", None)
    return {
        "round": round_num,
        "trial_id": str(getattr(trial, "trial_name", "") or f"round-{round_num}"),
        "trial_uri": getattr(trial, "trial_uri", None),
        "job": str(job_dir),
        "reward": _solver_graded_reward(trial),
        "agent_wall_sec": _trial_duration_sec(trial),
        "exception_type": getattr(info, "exception_type", None) if info is not None else None,
    }


def _record_solver_round(
    trials: list[Any],
    by_path: dict[Path, Path],
    runs: dict[Path, list[float | None]],
    durations: dict[Path, list[float | None]],
    errors: dict[Path, str],
    round_num: int,
    job_dir: Path,
    card: Scorecard,
) -> None:
    for trial in trials:
        task = by_path.get(_trial_key(trial)[0])
        if task is None:
            continue
        runs[task].append(_solver_graded_reward(trial))
        durations[task].append(_trial_duration_sec(trial))
        card.extras.setdefault(task, {}).setdefault("_solver_trial_refs", []).append(
            _trial_ref(trial, round_num, job_dir)
        )
        err = _solver_trial_error(trial)
        if err is not None:
            errors.setdefault(task, err)


def _is_fast_kill(
    round_num: int,
    task_runs: list[float | None],
    task_durations: list[float | None],
    fast_kill_sec: float | None,
) -> bool:
    if not fast_kill_sec or round_num != 2 or len(task_runs) != 2:
        return False
    fast = all(d is not None and d < fast_kill_sec for d in task_durations)
    return _solver_passes(task_runs) == 2 and fast


def _early_stop_reason(
    round_num: int,
    task_runs: list[float | None],
    task_durations: list[float | None],
    k: int,
    max_passes: int,
    fast_kill_sec: float | None,
    label: str,
    job_dir: Path,
) -> str:
    if _is_fast_kill(round_num, task_runs, task_durations, fast_kill_sec):
        return (
            f"too easy: {label} passed 2 of 2 runs under {fast_kill_sec:g}s "
            f"(fast-kill; solver job: {job_dir})"
        )
    passes = _solver_passes(task_runs)
    if passes > max_passes:
        return (
            f"too easy: {label} passed {passes} of {round_num} runs "
            f"(max {max_passes} of {k}; solver job: {job_dir})"
        )
    return ""


def _prune_early_stops(
    active: list[Path],
    round_num: int,
    runs: dict[Path, list[float | None]],
    durations: dict[Path, list[float | None]],
    k: int,
    max_passes: int,
    fast_kill_sec: float | None,
    label: str,
    job_dir: Path,
    card: Scorecard,
) -> list[Path]:
    still_active: list[Path] = []
    for task in active:
        why = _early_stop_reason(
            round_num,
            runs[task],
            durations[task],
            k,
            max_passes,
            fast_kill_sec,
            label,
            job_dir,
        )
        if why:
            card.scores[task]["solver_passes"] = _solver_passes(runs[task])
            card.reasons[task].append(why)
        else:
            still_active.append(task)
    return still_active


def _final_solver_reason(
    task_runs: list[float | None],
    error: str | None,
    k: int,
    max_passes: int,
    job_dir: Path,
) -> str:
    graded = sum(1 for r in task_runs if r is not None)
    failures = sum(1 for r in task_runs if r is not None and r < 1)
    need_failures = k - max_passes
    if (graded >= k) if need_failures == 0 else (failures >= need_failures):
        return ""
    if error is not None:
        return f"solver raised: {error} (solver job: {job_dir})"
    return f"solver graded only {graded} of {k} runs (solver job: {job_dir})"


def _finalize_solver_scores(
    active: list[Path],
    runs: dict[Path, list[float | None]],
    errors: dict[Path, str],
    k: int,
    max_passes: int,
    job_dir: Path,
    card: Scorecard,
) -> None:
    for task in active:
        card.scores[task]["solver_passes"] = _solver_passes(runs[task])
        why = _final_solver_reason(runs[task], errors.get(task), k, max_passes, job_dir)
        if why:
            card.reasons[task].append(why)


async def _filter_by_solver(
    tasks: list[Path],
    solver: AgentConfig,
    k: int,
    harness: Harness,
    card: Scorecard,
    *,
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
) -> dict[str, Any]:
    """Run the solver sequentially up to k times on each survivor, early-stopping any
    task that triggers fast-kill (2/2 clean passes under fast_kill_sec) or exceeds
    floor(k * max_pass_rate) passes. Return what generation.json records."""
    active = card.passing(tasks)
    if not active:
        return {}
    runs: dict[Path, list[float | None]] = {t: [] for t in active}
    durations: dict[Path, list[float | None]] = {t: [] for t in active}
    errors: dict[Path, str] = {}
    job_dirs: list[Path] = []
    max_passes = _max_solver_passes(k, max_pass_rate)
    agent_id = solver.name or solver.import_path or ""
    label = f"{agent_id} {solver.model_name or ''}".strip()
    round_num = 0
    while active and round_num < k:
        round_num += 1
        job_dir, result = await harness.run(active, [solver], 1)
        job_dirs.append(job_dir)
        if round_num == 1:
            _require_graded(result.trial_results, job_dir)
        _record_solver_round(
            result.trial_results,
            {t.resolve(): t for t in active},
            runs,
            durations,
            errors,
            round_num,
            job_dir,
            card,
        )
        active = _prune_early_stops(
            active,
            round_num,
            runs,
            durations,
            k,
            max_passes,
            fast_kill_sec,
            label,
            job_dir,
            card,
        )
    _finalize_solver_scores(active, runs, errors, k, max_passes, job_dirs[-1], card)
    return {
        "solver": {
            "agent": agent_id or None,
            "model": solver.model_name,
            "k": k,
            "max_pass_rate": max_pass_rate,
        },
        "solver_job": str(job_dirs[-1]),
        "solver_jobs": [str(d) for d in job_dirs],
    }
