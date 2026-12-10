# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""The solver filter: run sequentially, early-stop on pass bar or fast-kill."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from harbor.models.trial.config import AgentConfig

from ..harness import (
    Harness,
    _trial_reward,
    trial_key,
    trial_rewards,
)
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE
from .record import Scorecard

# Harbor's SingleStepTrial still runs the verifier after AgentTimeoutError and
# NonZeroAgentExitCodeError; only timeout is a valid solver failure. Safety refusals
# are void and never count as failures.
_VALID_SOLVER_EXCEPTIONS = frozenset({"AgentTimeoutError"})
_CONVENTION_ARTIFACT_SOURCES = frozenset({"/logs/artifacts", "C:/logs/artifacts"})
_CONVENTION_ARTIFACT_DESTS = frozenset(
    {"artifacts/logs/artifacts", "artifacts/C/logs/artifacts"}
)
_SHELL_TOOLS = frozenset(
    {
        "run_command",
        "run_shell_command",
        "bash",
        "bash_command",
        "execute_bash",
        "shell",
        "shell_command",
        "execute_command",
        "exec_command",
        "local_shell_call",
        "container.exec",
        "terminal",
    }
)
_SEC_DURATION_KEYS = (
    "duration_seconds",
    "duration_sec",
    "execution_time_sec",
    "wall_time_sec",
    "elapsed_sec",
)
_MS_DURATION_KEYS = ("duration_ms", "durationMs", "execution_time_ms", "elapsed_ms")
_NESTED_META_KEYS = ("metadata", "tool_metadata", "tool_result_metadata", "tool_use_result")
_SHELL_METRIC_KEYS = ("shell_sec", "shell_duration_sec", "command_duration_sec")
_COMMAND_ARG_KEYS = ("command", "cmd", "CommandLine", "keystrokes", "script", "input")
_BUILD_TEST_CMD_RE = re.compile(
    r"(?i)(?:^|[\s;&|()])(?:"
    r"pytest|py\.test|unittest|tox|nox|mypy|ruff|flake8|pylint"
    r"|cargo\s+(?:build|test|check|clippy|bench|run)"
    r"|go\s+(?:build|test|vet|run)"
    r"|make|cmake|ninja|meson|bazel|scons|ctest|autoreconf"
    r"|gcc|g\+\+|clang|clang\+\+|rustc|javac|tsc|dotnet\s+(?:build|test)"
    r"|mvn|gradle|gradlew|sbt|ant"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:test|run\s+(?:test|build|check|lint)|build)"
    r"|jest|vitest|mocha|rspec|phpunit|mix\s+(?:test|compile)"
    r"|python3?\s+-m\s+(?:pytest|unittest|compileall)"
    r"|(?:\./)?(?:test|build|check|verify)[A-Za-z0-9_.-]*\.sh"
    r")(?=$|[\s;&|()/\"'])"
)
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
_ATIF_STEP_TOKEN_KEYS = (
    ("prompt_tokens", "input"),
    ("completion_tokens", "output"),
    ("cached_tokens", "cache_read"),
)


@dataclass(frozen=True)
class _TrialTelemetry:
    wall_sec: float | None = None
    shell_sec: float | None = None
    steps: int | None = None
    shell_calls: int | None = None
    build_test_cycles: int | None = None
    tokens: dict[str, int] = field(default_factory=dict)


def _trial_dir(trial: Any) -> Path | None:
    uri = getattr(trial, "trial_uri", None)
    if not isinstance(uri, str) or not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    trial_dir = Path(unquote(parsed.path))
    return trial_dir if trial_dir.is_dir() else None


def _is_convention_artifact(entry: Mapping[str, Any]) -> bool:
    src = entry.get("source")
    if not isinstance(src, str) or src.rstrip("/") not in _CONVENTION_ARTIFACT_SOURCES:
        return False
    if entry.get("service") not in (None, "", "main"):
        return False
    dest = entry.get("destination")
    return not dest or (isinstance(dest, str) and dest.rstrip("/") in _CONVENTION_ARTIFACT_DESTS)


def _manifest_entries(data: Any) -> list[Any] | None:
    if isinstance(data, list):
        return data
    if not isinstance(data, Mapping):
        return None
    if isinstance(data.get("entries"), list):
        return list(data["entries"])
    return [data] if "status" in data else None


def _format_broken_artifact(entry: Mapping[str, Any]) -> str:
    label = str(entry.get("source") or entry.get("destination") or "<artifact>")
    service = entry.get("service")
    status = entry.get("status")
    if isinstance(service, str) and service and service != "main":
        return f"{label} (service={service}): status={status!r}"
    return f"{label}: status={status!r}"


def _check_manifest_entries(entries: list[Any]) -> str | None:
    broken: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            return "invalid artifacts/manifest.json: entry must be an object"
        if _is_convention_artifact(entry):
            continue
        if entry.get("status") != "ok":
            broken.append(_format_broken_artifact(entry))
    return f"artifact capture failed: {', '.join(broken)}" if broken else None


def artifact_capture_error(trial_dir: Path | None) -> str | None:
    """Return an error if a trial's artifacts/manifest.json records a failed capture."""
    if trial_dir is None:
        return None
    manifest = trial_dir / "artifacts" / "manifest.json"
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"unreadable artifacts/manifest.json: {exc}"
    entries = _manifest_entries(data)
    if entries is None:
        return "invalid artifacts/manifest.json: expected a list of entries"
    return _check_manifest_entries(entries)


def solver_trial_error(trial: Any) -> str | None:
    """Return a solver trial's non-valid exception or capture error, or None if clean."""
    info = getattr(trial, "exception_info", None)
    if info is not None and getattr(info, "exception_type", None) not in _VALID_SOLVER_EXCEPTIONS:
        return info.exception_message or getattr(info, "exception_type", "error")
    return artifact_capture_error(_trial_dir(trial))


_solver_trial_error = solver_trial_error


def solver_graded_reward(trial: Any) -> float | None:
    """Return a solver trial's reward only if it ran without an agent/infra crash."""
    return None if solver_trial_error(trial) is not None else _trial_reward(trial)


_solver_graded_reward = solver_graded_reward


def solver_graded_metrics(trial: Any) -> dict[str, float]:
    """Return all numeric verifier metrics only if the trial reached grading cleanly."""
    if solver_graded_reward(trial) is None:
        return {}
    return trial_rewards(trial)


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
    num = float(value)
    return num if math.isfinite(num) and num >= 0 else None


def _is_shell_tool(name: Any) -> bool:
    return isinstance(name, str) and name.strip().lower() in _SHELL_TOOLS


def _command_from_mapping(args: Mapping[str, Any]) -> str | None:
    for key in _COMMAND_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, list) and val:
            return " ".join(str(item) for item in val)
    return None


def _shell_command_text(args: Any) -> str | None:
    if isinstance(args, str):
        return args.strip() or None
    if isinstance(args, Mapping):
        return _command_from_mapping(args)
    return None


def _is_build_test_command(cmd: str) -> bool:
    return bool(_BUILD_TEST_CMD_RE.search(cmd))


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
    trial_dir = _trial_dir(trial)
    if trial_dir is None:
        return None
    agent_dir = trial_dir / "agent"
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


def _agy_tool_command(su: Mapping[str, Any]) -> str | None:
    for key in ("tool_input", "arguments", "input"):
        if (cmd := _shell_command_text(su.get(key))) is not None:
            return cmd
    return _command_from_mapping(su)


def _record_agy_tool(su: Mapping[str, Any], step_key: int | str, state: dict[str, Any]) -> None:
    if not _is_shell_tool(su.get("tool_name")):
        return
    state["shell_steps"].add(step_key)
    if (dur := _nonneg_float(su.get("duration_seconds"))) is not None:
        state["shell_by_step"][step_key] = dur
    if (cmd := _agy_tool_command(su)) is not None:
        state["cmd_steps"].add(step_key)
        if _is_build_test_command(cmd):
            state["build_steps"].add(step_key)


def _record_agy_step(su: Mapping[str, Any], state: dict[str, Any], seq: int) -> None:
    if su.get("state") != "DONE":
        return
    step_key = _agy_step_key(su, seq)
    state["done_steps"].add(step_key)
    st = su.get("step_type")
    if st == "tool":
        _record_agy_tool(su, step_key, state)
    elif st == "agent_response" and (usage := _extract_tokens(su.get("usage"), _AGY_TOKEN_KEYS)):
        state["usage_by_step"][step_key] = usage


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


def _apply_agy_event(obj: Mapping[str, Any], seq: int, state: dict[str, Any]) -> None:
    if obj.get("event") == "step_update" and isinstance(su := obj.get("step_update"), Mapping):
        _record_agy_step(su, state, seq)
        return
    is_res, wall, usage = _agy_result_event(obj)
    if is_res:
        state.update({"seen": True, "wall": wall, "usage": usage})


def _agy_shell_sec(state: Mapping[str, Any]) -> float | None:
    if state["shell_by_step"]:
        return sum(state["shell_by_step"].values())
    return 0.0 if state["seen"] and not state["shell_steps"] else None


def _agy_build_cycles(state: Mapping[str, Any]) -> int | None:
    if state["cmd_steps"]:
        return len(state["build_steps"])
    return 0 if state["seen"] and not state["shell_steps"] else None


def _parse_agy_log(path: Path) -> _TrialTelemetry:
    state: dict[str, Any] = {
        "done_steps": set(),
        "shell_steps": set(),
        "shell_by_step": {},
        "cmd_steps": set(),
        "build_steps": set(),
        "usage_by_step": {},
        "seen": False,
        "wall": None,
        "usage": {},
    }
    for seq, obj in enumerate(_iter_json_lines(path)):
        _apply_agy_event(obj, seq, state)
    tokens = dict(state["usage"]) or _sum_step_usage(state["usage_by_step"])
    has_steps = bool(state["done_steps"]) or state["seen"]
    steps = len(state["done_steps"]) if has_steps else None
    shell_calls = len(state["shell_steps"]) if has_steps else None
    return _TrialTelemetry(
        state["wall"],
        _agy_shell_sec(state),
        steps,
        shell_calls,
        _agy_build_cycles(state),
        tokens,
    )


def _first_nonneg(obj: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    return next((val for k in keys if (val := _nonneg_float(obj.get(k))) is not None), None)


def _direct_duration_sec(obj: Mapping[str, Any], *, allow_bare: bool = False) -> float | None:
    sec_keys = (*_SEC_DURATION_KEYS, "duration") if allow_bare else _SEC_DURATION_KEYS
    if (sec := _first_nonneg(obj, sec_keys)) is not None:
        return sec
    ms = _first_nonneg(obj, _MS_DURATION_KEYS)
    return ms / 1000.0 if ms is not None else None


def _nested_duration_sec(obj: Any, *, depth: int = 3) -> float | None:
    if depth <= 0 or not isinstance(obj, Mapping):
        return None
    if (sec := _direct_duration_sec(obj, allow_bare=True)) is not None:
        return sec
    for key in _NESTED_META_KEYS:
        if (nested := _nested_duration_sec(obj.get(key), depth=depth - 1)) is not None:
            return nested
    return None


def _step_obs_by_call(step: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    obs = step.get("observation")
    results = obs.get("results") if isinstance(obs, Mapping) else None
    if not isinstance(results, list):
        return {}
    return {
        cid: res
        for res in results
        if isinstance(res, Mapping) and isinstance(cid := res.get("source_call_id"), str) and cid
    }


def _terminus_command_duration(tc: Mapping[str, Any]) -> float | None:
    func = tc.get("function_name")
    if not isinstance(func, str) or func.strip().lower() != "bash_command":
        return None
    args = tc.get("arguments")
    return _nonneg_float(args.get("duration")) if isinstance(args, Mapping) else None


def _call_duration_sources(
    tc: Mapping[str, Any],
    obs_by_call: Mapping[str, Mapping[str, Any]],
    step_extra: Mapping[str, Any],
    *,
    single_call: bool,
) -> tuple[Any, ...]:
    cid = tc.get("tool_call_id")
    call_id = cid if isinstance(cid, str) else ""
    details = step_extra.get("tool_call_details")
    call_details = details.get(call_id) if call_id and isinstance(details, Mapping) else None
    obs_res = obs_by_call.get(call_id)
    obs_extra = obs_res.get("extra") if isinstance(obs_res, Mapping) else None
    return (obs_extra, call_details, tc.get("extra"), step_extra if single_call else None)


def _tool_call_duration_sec(
    tc: Mapping[str, Any],
    obs_by_call: Mapping[str, Mapping[str, Any]],
    step_extra: Mapping[str, Any],
    *,
    single_call: bool,
) -> float | None:
    for src in _call_duration_sources(tc, obs_by_call, step_extra, single_call=single_call):
        if (sec := _nested_duration_sec(src)) is not None:
            return sec
    return _terminus_command_duration(tc)


def _shell_call_durations(
    calls: list[Mapping[str, Any]],
    obs_by_call: Mapping[str, Mapping[str, Any]],
    step_extra: Mapping[str, Any],
) -> tuple[int, list[float]]:
    single = len(calls) == 1
    shell_calls = [tc for tc in calls if _is_shell_tool(tc.get("function_name"))]
    durations = [
        sec
        for tc in shell_calls
        if (sec := _tool_call_duration_sec(tc, obs_by_call, step_extra, single_call=single))
        is not None
    ]
    return len(shell_calls), durations


def _step_shell_stats(step: Mapping[str, Any]) -> tuple[int, list[float]]:
    if step.get("is_copied_context") is True:
        return 0, []
    raw_calls = step.get("tool_calls")
    if not isinstance(raw_calls, list):
        return 0, []
    calls = [tc for tc in raw_calls if isinstance(tc, Mapping)]
    if not calls:
        return 0, []
    raw_extra = step.get("extra")
    step_extra = raw_extra if isinstance(raw_extra, Mapping) else {}
    return _shell_call_durations(calls, _step_obs_by_call(step), step_extra)


def _sum_trajectory_shells(steps: list[Mapping[str, Any]]) -> tuple[int | None, list[float]]:
    if not steps:
        return None, []
    total_calls = 0
    durations: list[float] = []
    for step in steps:
        calls, durs = _step_shell_stats(step)
        total_calls += calls
        durations.extend(durs)
    return total_calls, durations


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _trajectory_wall_sec(steps: list[Mapping[str, Any]]) -> float | None:
    stamps = [dt for s in steps if (dt := _parse_iso_dt(s.get("timestamp"))) is not None]
    if len(stamps) < 2:
        return None
    first, last = stamps[0], stamps[-1]
    if (first.tzinfo is None) != (last.tzinfo is None):
        return None
    return max(0.0, (last - first).total_seconds())


def _trajectory_step_tokens(steps: list[Mapping[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for step in steps:
        if step.get("is_copied_context") is True:
            continue
        if usage := _extract_tokens(step.get("metrics"), _ATIF_STEP_TOKEN_KEYS):
            _add_token_counts(totals, usage)
    return totals


def _trajectory_shell_sec(
    shell_calls: int | None, durations: list[float], final_metrics: Any
) -> float | None:
    if durations:
        return sum(durations)
    extra = final_metrics.get("extra") if isinstance(final_metrics, Mapping) else None
    if isinstance(extra, Mapping) and (sec := _first_nonneg(extra, _SHELL_METRIC_KEYS)) is not None:
        return sec
    return 0.0 if shell_calls == 0 else None


def _count_step_build_cmds(step: Mapping[str, Any]) -> tuple[int, int]:
    if step.get("is_copied_context") is True:
        return 0, 0
    raw_calls = step.get("tool_calls")
    if not isinstance(raw_calls, list):
        return 0, 0
    cmds = [
        cmd
        for tc in raw_calls
        if isinstance(tc, Mapping)
        and _is_shell_tool(tc.get("function_name"))
        and (cmd := _shell_command_text(tc.get("arguments"))) is not None
    ]
    return len(cmds), sum(1 for cmd in cmds if _is_build_test_command(cmd))


def _trajectory_build_cycles(
    steps: list[Mapping[str, Any]], shell_calls: int | None
) -> int | None:
    if not steps:
        return None
    seen_cmds = 0
    cycles = 0
    for step in steps:
        n_cmds, n_build = _count_step_build_cmds(step)
        seen_cmds += n_cmds
        cycles += n_build
    if seen_cmds > 0:
        return cycles
    return 0 if shell_calls == 0 else None


def _parse_trajectory_log(path: Path) -> _TrialTelemetry:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _TrialTelemetry()
    if not isinstance(data, Mapping):
        return _TrialTelemetry()
    final_metrics = data.get("final_metrics")
    raw_steps = data.get("steps")
    steps = [s for s in raw_steps if isinstance(s, Mapping)] if isinstance(raw_steps, list) else []
    tokens = _extract_tokens(final_metrics, _ATIF_TOKEN_KEYS) or _trajectory_step_tokens(steps)
    total_steps = (
        _pos_int(final_metrics.get("total_steps")) if isinstance(final_metrics, Mapping) else None
    )
    if total_steps is None and steps:
        total_steps = len(steps)
    shell_calls, durations = _sum_trajectory_shells(steps)
    shell_sec = _trajectory_shell_sec(shell_calls, durations, final_metrics)
    build_cycles = _trajectory_build_cycles(steps, shell_calls)
    return _TrialTelemetry(
        _trajectory_wall_sec(steps), shell_sec, total_steps, shell_calls, build_cycles, tokens
    )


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


def _merge_telemetry(base: _TrialTelemetry, extra: _TrialTelemetry) -> _TrialTelemetry:
    tokens = dict(base.tokens)
    _merge_tokens(tokens, extra.tokens)
    return _TrialTelemetry(
        wall_sec=extra.wall_sec if base.wall_sec is None else base.wall_sec,
        shell_sec=extra.shell_sec if base.shell_sec is None else base.shell_sec,
        steps=extra.steps if base.steps is None else base.steps,
        shell_calls=extra.shell_calls if base.shell_calls is None else base.shell_calls,
        build_test_cycles=(
            extra.build_test_cycles
            if base.build_test_cycles is None
            else base.build_test_cycles
        ),
        tokens=tokens,
    )


def _collect_trial_metrics(trial: Any) -> _TrialTelemetry:
    tel = _TrialTelemetry(wall_sec=_trial_duration_sec(trial), tokens=_agent_result_tokens(trial))
    agent_dir = _trial_agent_dir(trial)
    if agent_dir is None:
        return tel
    if (agy_log := agent_dir / "agy.txt").is_file():
        tel = _merge_telemetry(tel, _parse_agy_log(agy_log))
    if (traj_log := agent_dir / "trajectory.json").is_file():
        tel = _merge_telemetry(tel, _parse_trajectory_log(traj_log))
    if not tel.tokens and (claude_log := agent_dir / "claude-code.txt").is_file():
        tel = _merge_telemetry(tel, _TrialTelemetry(tokens=_parse_claude_tokens(claude_log)))
    return tel


def _optional_trial_fields(
    tel: _TrialTelemetry,
    metrics: dict[str, float],
    exc_type: str | None,
    capture_err: str | None,
) -> dict[str, Any]:
    pairs: tuple[tuple[str, Any], ...] = (
        ("metrics", metrics or None),
        ("exception_type", exc_type or None),
        ("capture_error", capture_err or None),
        ("shell_sec", round(tel.shell_sec, 2) if tel.shell_sec is not None else None),
        ("steps", tel.steps),
        ("shell_calls", tel.shell_calls),
        ("build_test_cycles", tel.build_test_cycles),
        ("tokens", tel.tokens or None),
    )
    return {k: v for k, v in pairs if v is not None}


def trial_record(
    trial: Any, round_num: int, job_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``(public_record, full_ref)`` telemetry dicts for one solver trial."""
    info = getattr(trial, "exception_info", None)
    exc_type = getattr(info, "exception_type", None) if info is not None else None
    tdir = _trial_dir(trial)
    capture_err = artifact_capture_error(tdir)
    tel = _collect_trial_metrics(trial)
    record: dict[str, Any] = {
        "round": round_num,
        "trial_id": str(getattr(trial, "trial_name", "") or f"round-{round_num}"),
        "job": str(job_dir),
        "reward": solver_graded_reward(trial),
        "agent_wall_sec": round(tel.wall_sec, 2) if tel.wall_sec is not None else None,
        **_optional_trial_fields(tel, solver_graded_metrics(trial), exc_type, capture_err),
    }
    ref: dict[str, Any] = dict(record)
    uri = getattr(trial, "trial_uri", None)
    if isinstance(uri, str) and uri:
        ref["trial_uri"] = uri
    if tdir is not None:
        ref["trial_dir"] = str(tdir)
    return record, ref


_trial_record = trial_record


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
            **({"kwargs": dict(solver.kwargs)} if solver.kwargs else {}),
        },
        "solver_job": str(job_dirs[-1]),
        "solver_jobs": [str(d) for d in job_dirs],
    }
