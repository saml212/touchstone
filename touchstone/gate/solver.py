# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""The solver filter: run sequentially, early-stop on pass bar or fast-kill."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from harbor.models.trial.config import AgentConfig

from ..harness import (
    Harness,
    _trial_reward,
    trial_key,
)
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE
from .record import Scorecard

# Harbor's SingleStepTrial still runs the verifier after AgentTimeoutError and
# NonZeroAgentExitCodeError; only timeout and safety refusal are valid solver failures.
_VALID_SOLVER_EXCEPTIONS = frozenset({"AgentTimeoutError", "AgentSafetyRefusalError"})
_SHELL_TOOLS = frozenset({"run_command", "bash", "shell", "execute_command", "exec_command"})
_AGY_TOKEN_KEYS = (
    ("input_tokens", "input"),
    ("output_tokens", "output"),
    ("thinking_tokens", "thinking"),
    ("cache_read_tokens", "cache_read"),
    ("total_tokens", "total"),
)
_CLAUDE_TOKEN_KEYS = (
    ("input_tokens", "input"),
    ("output_tokens", "output"),
    ("cache_read_input_tokens", "cache_read"),
)
_ATIF_TOKEN_KEYS = (
    ("total_prompt_tokens", "input"),
    ("total_completion_tokens", "output"),
    ("total_cached_tokens", "cache_read"),
)


def solver_trial_error(trial: Any) -> str | None:
    """Return a solver trial's non-valid exception message, or None if clean/valid failure."""
    info = trial.exception_info
    if info is None or getattr(info, "exception_type", None) in _VALID_SOLVER_EXCEPTIONS:
        return None
    return info.exception_message or getattr(info, "exception_type", "error")


_solver_trial_error = solver_trial_error


def solver_graded_reward(trial: Any) -> float | None:
    """Return a solver trial's reward only if it ran without an agent/infra crash."""
    return None if solver_trial_error(trial) is not None else _trial_reward(trial)


_solver_graded_reward = solver_graded_reward


def solver_passes(runs: list[float | None]) -> int:
    """Count clean passes (reward >= 1) in a list of graded solver rewards."""
    return sum(1 for r in runs if (r or 0) >= 1)


_solver_passes = solver_passes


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


def require_graded(trials: list[Any], job_dir: Path) -> None:
    """Raise if no solver trial reached grading cleanly (a missing key, say), so a
    solver that never ran cannot pass every task off as hard."""
    if any(solver_graded_reward(t) is not None for t in trials):
        return
    first = next((err for t in trials if (err := solver_trial_error(t))), None)
    why = f": {first}" if first else ""
    raise RuntimeError(f"solver never reached grading (job: {job_dir}){why}")


_require_graded = require_graded


def _pos_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _nonneg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value >= 0 else None


def _extract_tokens(
    source: Any, key_map: tuple[tuple[str, str], ...]
) -> dict[str, int]:
    if not isinstance(source, Mapping):
        return {}
    tokens: dict[str, int] = {}
    for src_key, dst_key in key_map:
        val = _pos_int(source.get(src_key))
        if val is not None:
            tokens[dst_key] = val
    return tokens


def _merge_tokens(target: dict[str, int], extra: Mapping[str, int]) -> None:
    for key, val in extra.items():
        target.setdefault(key, val)


def _add_token_counts(totals: dict[str, int], extra: Mapping[str, int]) -> None:
    for key, val in extra.items():
        totals[key] = totals.get(key, 0) + val


def _trial_agent_dir(trial: Any) -> Path | None:
    uri = getattr(trial, "trial_uri", None)
    if not isinstance(uri, str) or not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    agent_dir = Path(unquote(parsed.path)) / "agent"
    return agent_dir if agent_dir.is_dir() else None


def _parse_json_line(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        obj = json.loads(stripped)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _iter_json_lines(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [obj for line in text.splitlines() if (obj := _parse_json_line(line)) is not None]


def _agy_step_key(su: Mapping[str, Any], seq: int) -> int | str:
    idx = su.get("step_index")
    return idx if isinstance(idx, int) else f"seq-{seq}"


def _record_agy_step(
    su: Mapping[str, Any],
    shell_by_step: dict[int | str, float],
    usage_by_step: dict[int | str, dict[str, int]],
    seq: int,
) -> None:
    if su.get("state") != "DONE":
        return
    step_key = _agy_step_key(su, seq)
    st = su.get("step_type")
    if st == "tool" and su.get("tool_name") in _SHELL_TOOLS:
        if (dur := _nonneg_float(su.get("duration_seconds"))) is not None:
            shell_by_step[step_key] = dur
        return
    if st == "agent_response":
        if usage := _extract_tokens(su.get("usage"), _AGY_TOKEN_KEYS):
            usage_by_step[step_key] = usage


def _sum_step_usage(usage_by_step: Mapping[int | str, dict[str, int]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for usage in usage_by_step.values():
        _add_token_counts(totals, usage)
    return totals


def _agy_result_event(obj: Mapping[str, Any]) -> tuple[bool, float | None, dict[str, int]]:
    if obj.get("event") != "result" or not isinstance(res := obj.get("result"), Mapping):
        return False, None, {}
    return True, _nonneg_float(res.get("duration_seconds")), _extract_tokens(
        res.get("usage"), _AGY_TOKEN_KEYS
    )


def _apply_agy_event(
    obj: Mapping[str, Any],
    seq: int,
    shell_by_step: dict[int | str, float],
    usage_by_step: dict[int | str, dict[str, int]],
    result_state: dict[str, Any],
) -> None:
    if obj.get("event") == "step_update" and isinstance(su := obj.get("step_update"), Mapping):
        _record_agy_step(su, shell_by_step, usage_by_step, seq)
        return
    is_res, wall, usage = _agy_result_event(obj)
    if is_res:
        result_state.update({"seen": True, "wall": wall, "usage": usage})


def _parse_agy_log(path: Path) -> tuple[float | None, float | None, dict[str, int]]:
    shell_by_step: dict[int | str, float] = {}
    usage_by_step: dict[int | str, dict[str, int]] = {}
    result_state: dict[str, Any] = {"seen": False, "wall": None, "usage": {}}
    for seq, obj in enumerate(_iter_json_lines(path)):
        _apply_agy_event(obj, seq, shell_by_step, usage_by_step, result_state)
    tokens = dict(result_state["usage"]) or _sum_step_usage(usage_by_step)
    has_shell = bool(shell_by_step) or result_state["seen"]
    shell_sec = sum(shell_by_step.values()) if has_shell else None
    return result_state["wall"], shell_sec, tokens


def _parse_trajectory_tokens(path: Path) -> dict[str, int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    metrics = data.get("final_metrics") if isinstance(data, Mapping) else None
    return _extract_tokens(metrics, _ATIF_TOKEN_KEYS)


def _claude_line_usage(obj: Mapping[str, Any]) -> tuple[bool, dict[str, int]]:
    kind = obj.get("type")
    if kind == "result":
        return True, _extract_tokens(obj.get("usage"), _CLAUDE_TOKEN_KEYS)
    if kind == "assistant":
        msg = obj.get("message")
        usage = msg.get("usage") if isinstance(msg, Mapping) else None
        return False, _extract_tokens(usage, _CLAUDE_TOKEN_KEYS)
    return False, {}


def _parse_claude_tokens(path: Path) -> dict[str, int]:
    summed: dict[str, int] = {}
    for obj in _iter_json_lines(path):
        is_result, usage = _claude_line_usage(obj)
        if is_result and usage:
            return usage
        if usage:
            _add_token_counts(summed, usage)
    return summed


def _agent_result_tokens(trial: Any) -> dict[str, int]:
    res = getattr(trial, "agent_result", None)
    if res is None:
        return {}
    raw = {
        "input": getattr(res, "n_input_tokens", None),
        "output": getattr(res, "n_output_tokens", None),
        "cache_read": getattr(res, "n_cache_tokens", None),
    }
    return {k: n for k, v in raw.items() if (n := _pos_int(v)) is not None}


def _collect_trial_metrics(trial: Any) -> tuple[float | None, float | None, dict[str, int]]:
    wall_sec = _trial_duration_sec(trial)
    shell_sec: float | None = None
    tokens = _agent_result_tokens(trial)
    agent_dir = _trial_agent_dir(trial)
    if agent_dir is None:
        return wall_sec, shell_sec, tokens
    agy_log = agent_dir / "agy.txt"
    if agy_log.is_file():
        log_wall, shell_sec, agy_tokens = _parse_agy_log(agy_log)
        wall_sec = log_wall if wall_sec is None else wall_sec
        _merge_tokens(tokens, agy_tokens)
    traj_log = agent_dir / "trajectory.json"
    if not tokens and traj_log.is_file():
        _merge_tokens(tokens, _parse_trajectory_tokens(traj_log))
    claude_log = agent_dir / "claude-code.txt"
    if not tokens and claude_log.is_file():
        _merge_tokens(tokens, _parse_claude_tokens(claude_log))
    return wall_sec, shell_sec, tokens


def _trial_record(
    trial: Any, round_num: int, job_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    info = getattr(trial, "exception_info", None)
    exc_type = getattr(info, "exception_type", None) if info is not None else None
    wall_sec, shell_sec, tokens = _collect_trial_metrics(trial)
    record: dict[str, Any] = {
        "round": round_num,
        "trial_id": str(getattr(trial, "trial_name", "") or f"round-{round_num}"),
        "job": str(job_dir),
        "reward": solver_graded_reward(trial),
        "agent_wall_sec": round(wall_sec, 2) if wall_sec is not None else None,
    }
    if exc_type:
        record["exception_type"] = exc_type
    if shell_sec is not None:
        record["shell_sec"] = round(shell_sec, 2)
    if tokens:
        record["tokens"] = tokens
    ref = {**record, "trial_uri": getattr(trial, "trial_uri", None)}
    return record, ref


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
        task = by_path.get(trial_key(trial)[0])
        if task is None:
            continue
        runs[task].append(solver_graded_reward(trial))
        durations[task].append(_trial_duration_sec(trial))
        record, ref = _trial_record(trial, round_num, job_dir)
        extras = card.extras.setdefault(task, {})
        extras.setdefault("solver_trials", []).append(record)
        extras.setdefault("_solver_trial_refs", []).append(ref)
        err = solver_trial_error(trial)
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
    return solver_passes(task_runs) == 2 and fast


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
    passes = solver_passes(task_runs)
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
            card.scores[task]["solver_passes"] = solver_passes(runs[task])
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
        card.scores[task]["solver_passes"] = solver_passes(runs[task])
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
            require_graded(result.trial_results, job_dir)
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
