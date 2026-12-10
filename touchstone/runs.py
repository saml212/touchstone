"""Detached run lifecycle, atomic progress tracking, status, wait, and stop."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult

from .backends import Backend, CommandRunner, HarborBackend, LocalBackend, run_subprocess
from .backends.base import env_with_docker_host
from .cleanup import remove_trial_leftovers, trial_project_prefixes
from .gate.record import read_manifest
from .ledger import LedgerStore, open_ledger
from .modes.engine import EngineOptions, EngineSummary, run_engine
from .modes.report import (
    build_benchmark_report,
    discover_dataset_tasks,
    write_bank_index,
    write_benchmark_report,
)
from .runfile import RunPlan, is_secret_key, load_run_file
from .settings import DEFAULT_LEDGER

RUN_DIR_NAME = ".touchstone"
RUN_META_FILE = "run.json"
PROGRESS_FILE = "progress.json"
RESULT_FILE = "result.json"
LOG_FILE = "run.log"
RUN_LOCK_FILE = "run.lock"
WORKER_LOCK_FILE = "worker.lock"
COMPOSE_LABEL_FILE = "compose-run-label.json"
RUN_CONTAINER_LABEL = "touchstone.run"
RUN_ID_ENV = "TOUCHSTONE_RUN_ID"

DEFAULT_STALL_SEC = 1800.0
_JOB_OUTPUT_GLOBS = ("*.log", "*/*.log", "*/agent/*", "*/agent/*/*")
STATUS_MAX_BYTES = 2048
_REASON_LIMIT = 64
_TOP_REASONS = 5
_ERROR_LIMIT = 160
_CONTROL_AGENTS = frozenset({"oracle", "nop"})
_PROBE_PREFIXES = ("wrong-", "cheat-", "mutant-", "alternate-")
_TERMINAL_STATES = frozenset({"goal_met", "limit_reached", "stopped", "crashed"})
_LIMIT_REASONS = frozenset({"max_tasks_reached", "time_budget_reached", "all_busy"})
_RATE_LIMIT_TERMS = ("rate limit", "rate-limit", "429", "too many requests", "quota", "overloaded")
_DISK_TERMS = ("free disk", "low disk", "disk floor", "disk space", "no space left")
_SIGN_IN_TERMS = (
    "sign in",
    "sign-in",
    "not logged in",
    "login required",
    "unauthorized",
    "authentication failed",
    "auth.json",
    "credentials",
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_LIMIT_REACHED = 2
EXIT_STOPPED = 3
DEFAULT_RUN_FILE = "touchstone-run.toml"


class RunAmbiguousError(ValueError):
    """Raised when auto-detect finds multiple Touchstone runs in the current directory."""

_KEPT_RATES_RE = re.compile(r"\[([^\]]+)\]\s*$")
_RATE_PAIR_RE = re.compile(r"([A-Za-z0-9_.-]+)=(\d+)/(\d+)")
_HARDEN_DIR_RE = re.compile(r"-h(\d+)$")
_MOVED_SUFFIX_RE = re.compile(r"\s*\(moved to [^)]+\)\s*$")
_DROP_PREFIX_RE = re.compile(r"^Dropped(?:\s+\([^)]+\))?:\s*")


def new_run_id() -> str:
    """Return a short sortable unique run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _run_dir_for_out(out: Path) -> Path:
    return out / RUN_DIR_NAME


def _as_run_dir(path: Path | str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.name == RUN_DIR_NAME:
        return candidate
    nested = candidate / RUN_DIR_NAME
    if nested.is_dir():
        return nested
    if (candidate / PROGRESS_FILE).is_file() or (candidate / RUN_META_FILE).is_file():
        return candidate
    return nested


def _display_path(path: Path | str) -> str:
    raw = Path(path)
    try:
        rel = raw.resolve().relative_to(Path.cwd().resolve())
        return "." if not rel.parts else rel.as_posix()
    except (OSError, ValueError):
        return str(raw)


_SECRET_VALUE_RE = re.compile(
    r"(?i)(?:bearer\s+[^\s'\"]+|sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})"
)


def _redact_secrets(text: str, *, environ: Mapping[str, str] | None = None) -> str:
    """Scrub secret env var values and common API token patterns before logging/persisting."""
    if not text:
        return text
    cleaned = _SECRET_VALUE_RE.sub("[REDACTED]", text)
    env = os.environ if environ is None else environ
    for key, val in env.items():
        if len(val) >= 8 and is_secret_key(key) and val in cleaned:
            cleaned = cleaned.replace(val, "[REDACTED]")
    return cleaned


def _truncate(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 3)].rstrip() + "..."


def _normalize_drop_reason(message: str) -> str:
    body = _DROP_PREFIX_RE.sub("", message.strip())
    body = _MOVED_SUFFIX_RE.sub("", body).strip()
    if ": " in body:
        body = body.split(": ", 1)[1].strip()
    if body.startswith("condition not met"):
        return "condition not met"
    return _truncate(body or "dropped", _REASON_LIMIT)


def _parse_kept_rates(message: str) -> dict[str, tuple[int, int]]:
    match = _KEPT_RATES_RE.search(message)
    if match is None:
        return {}
    return {
        alias: (int(passes), int(runs))
        for alias, passes, runs in _RATE_PAIR_RE.findall(match.group(1))
    }


def _wait_cause_for_text(text: str) -> str | None:
    low = text.lower()
    if any(term in low for term in _RATE_LIMIT_TERMS):
        return "rate_limit"
    if any(term in low for term in _DISK_TERMS):
        return "disk"
    if any(term in low for term in _SIGN_IN_TERMS):
        return "sign_in"
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    return _wait_cause_for_text(str(exc)) == "rate_limit"


def _goal_for_options(opts: EngineOptions) -> int | None:
    if opts.target_kept is not None:
        return opts.target_kept
    return opts.max_kept


def _limits_for_options(opts: EngineOptions) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    if opts.max_tasks is not None:
        limits["max_tasks"] = opts.max_tasks
    if opts.max_minutes is not None:
        limits["max_minutes"] = opts.max_minutes
    if opts.max_kept is not None and opts.mode == "factory":
        limits["max_kept"] = opts.max_kept
    return limits


def _classify_state(stopped_reason: str, *, kept: int, goal: int | None) -> tuple[str, int]:
    if stopped_reason in ("target_reached", "max_kept_reached"):
        return "goal_met", EXIT_OK
    if stopped_reason == "interrupted":
        return "stopped", EXIT_STOPPED
    if stopped_reason in _LIMIT_REASONS:
        return "limit_reached", EXIT_LIMIT_REACHED
    if stopped_reason in ("error", "consecutive_solver_errors", "consecutive_triage_errors"):
        return "crashed", EXIT_ERROR
    if goal is not None and kept >= goal:
        return "goal_met", EXIT_OK
    if goal is not None and kept < goal:
        return "limit_reached", EXIT_LIMIT_REACHED
    return "goal_met", EXIT_OK


def _extract_existing_models(existing: Sequence[Path]) -> dict[str, dict[str, int]]:
    models: dict[str, dict[str, int]] = {}
    for task in existing:
        raw = read_manifest(task).get("model_results")
        if not isinstance(raw, Mapping):
            continue
        _merge_manifest_models(models, raw)
    return models


def _merge_manifest_models(
    models: dict[str, dict[str, int]], raw: Mapping[str, Any]
) -> None:
    for alias, entry in raw.items():
        if not isinstance(alias, str) or not isinstance(entry, Mapping):
            continue
        runs = int(entry.get("runs", 0) or 0)
        if runs <= 0:
            continue
        bucket = models.setdefault(alias, {"passes": 0, "runs": 0})
        bucket["passes"] += int(entry.get("passes", 0) or 0)
        bucket["runs"] += runs


def _backend_container_runtime(backend: Backend | None) -> tuple[str | None, str | None]:
    if isinstance(backend, LocalBackend):
        return "docker", backend.docker_host
    if isinstance(backend, HarborBackend):
        if backend.env_type == EnvironmentType.DOCKER:
            return "docker", None
        if backend.env_type == EnvironmentType.PODMAN:
            return "podman", None
    return None, None


def _compose_label_path(run_dir: Path, run_id: str) -> Path:
    path = run_dir / COMPOSE_LABEL_FILE
    payload = {"services": {"main": {"labels": {RUN_CONTAINER_LABEL: run_id}}}}
    _write_json_atomic(path, payload)
    return path


def _with_run_label(config: JobConfig, compose_path: Path | None) -> JobConfig:
    if compose_path is None:
        return config
    existing = list(config.environment.extra_docker_compose or ())
    if compose_path in existing:
        return config
    env = config.environment.model_copy(
        update={"extra_docker_compose": [*existing, compose_path]}
    )
    return config.model_copy(update={"environment": env})


_STAGE_PREFIXES = (
    ("survey-", "survey"),
    ("author-", "author"),
    ("harden-", "harden"),
    ("triage-", "triage"),
)


def _stage_from_names(names: tuple[str, str]) -> str | None:
    for prefix, stage in _STAGE_PREFIXES:
        if any(name.startswith(prefix) for name in names):
            return stage
    if any(name.startswith(_PROBE_PREFIXES) for name in names):
        return "gate"
    return None


def _infer_stage(config: JobConfig) -> str:
    task_path = config.tasks[0].path if config.tasks else None
    if task_path is not None:
        if stage := _stage_from_names((task_path.name, task_path.parent.name)):
            return stage
    agent_names = {a.name or a.import_path or "" for a in config.agents}
    return "gate" if agent_names and agent_names <= _CONTROL_AGENTS else "eval"


def _infer_round(config: JobConfig, stage: str) -> int:
    task_path = config.tasks[0].path if config.tasks else None
    if task_path is not None:
        if match := _HARDEN_DIR_RE.search(task_path.parent.name):
            return int(match.group(1))
        if stage == "harden":
            return 1
    return 0


class _ObservingBackend:
    """Backend wrapper that tracks active stages, labels containers, and waits out rate limits."""

    def __init__(
        self,
        inner: Backend,
        tracker: ProgressTracker,
        *,
        compose_path: Path | None = None,
        rate_limit_retries: int = 3,
        backoff_sec: float = 2.0,
    ) -> None:
        self._inner = inner
        self._tracker = tracker
        self._compose_path = compose_path
        self._rate_limit_retries = rate_limit_retries
        self._backoff_sec = backoff_sec
        self.name = inner.name

    def arch(self) -> str:
        return self._inner.arch()

    def preflight(self) -> None:
        self._inner.preflight()

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        stage = _infer_stage(config)
        round_num = _infer_round(config, stage)
        job_id = config.job_name or uuid.uuid4().hex[:8]
        prepared = _with_run_label(config, self._compose_path)
        job_dir = prepared.jobs_dir / config.job_name if config.job_name else None
        self._tracker.job_started(job_id, stage, round_num, job_dir)
        try:
            return await self._run_with_rate_limit_wait(prepared, job_id)
        finally:
            self._tracker.job_finished(job_id)

    async def _run_with_rate_limit_wait(
        self, config: JobConfig, job_id: str
    ) -> tuple[Path, JobResult]:
        attempt = 0
        while True:
            try:
                return await self._inner.run(config)
            except Exception as exc:
                if attempt >= self._rate_limit_retries or not _is_rate_limit_error(exc):
                    raise
                delay = self._backoff_sec * (2**attempt)
                attempt += 1
                await self._wait_rate_limit(job_id, delay)

    async def _wait_rate_limit(self, job_id: str, delay: float) -> None:
        self._tracker.adjust_wait("rate_limit", 1)
        try:
            await asyncio.sleep(delay)
        finally:
            self._tracker.adjust_wait("rate_limit", -1)
            self._tracker.touch_job(job_id)


def _format_models(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    formatted: dict[str, dict[str, Any]] = {}
    for alias in sorted(k for k in raw if isinstance(k, str)):
        entry = raw[alias]
        if not isinstance(entry, Mapping):
            continue
        runs = int(entry.get("runs", 0) or 0)
        passes = int(entry.get("passes", 0) or 0)
        rate = round(passes / runs, 3) if runs > 0 else 0.0
        formatted[alias] = {"passes": passes, "runs": runs, "rate": rate}
    return formatted


def _compact_reasons(reasons: Mapping[str, Any]) -> dict[str, int]:
    pairs = [
        (_truncate(str(k), _REASON_LIMIT), int(v))
        for k, v in reasons.items()
        if isinstance(v, int) and not isinstance(v, bool) and v > 0
    ]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    if len(pairs) <= _TOP_REASONS:
        return dict(pairs)
    top = dict(pairs[:_TOP_REASONS])
    top["other"] = sum(count for _, count in pairs[_TOP_REASONS:])
    return top


def _build_dropped_block(
    *,
    fence: int,
    gate: int,
    condition: int,
    triage: int,
    reasons: Mapping[str, Any],
) -> dict[str, Any]:
    total = fence + gate + condition + triage
    block: dict[str, Any] = {"total": total}
    counts = (("fence", fence), ("gate", gate), ("condition", condition), ("triage", triage))
    for key, val in counts:
        if val > 0:
            block[key] = val
    block["reasons"] = _compact_reasons(reasons)
    return block


class ProgressTracker:
    """Writes atomic progress snapshots for one live engine run."""

    def __init__(
        self,
        opts: EngineOptions,
        state: Any,
        existing: Sequence[Path],
    ) -> None:
        assert opts.progress_file is not None
        self.progress_file = opts.progress_file
        self.run_dir = opts.progress_file.parent
        self._opts = opts
        self._state = state
        prior = _read_json_dict(self.progress_file) or {}
        meta = _read_json_dict(self.run_dir / RUN_META_FILE) or {}
        self.run_id = (
            os.environ.get(RUN_ID_ENV)
            or str(meta.get("run_id") or prior.get("run_id") or "")
            or new_run_id()
        )
        now = time.time()
        self._started_at = float(prior.get("started_at") or meta.get("started_at") or now)
        self._seq = int(prior.get("seq", 0) or 0)
        self._existing_tasks = [str(p) for p in existing]
        self._models: dict[str, dict[str, int]] = _extract_existing_models(existing)
        self._drop_reasons: dict[str, int] = {}
        self._active_jobs: dict[str, dict[str, Any]] = {}
        self._waiting: dict[str, int] = {}
        self._event_wait: str | None = None
        self._slot_waiting = 0
        self._finished = False
        self._compose_path: Path | None = None
        self._write_snapshot("running")

    def bind_options(self, opts: EngineOptions) -> EngineOptions:
        self._opts = opts
        updates: dict[str, Any] = {"on_event": self._wrap_event(opts.on_event)}
        if opts.backend is not None and not isinstance(opts.backend, _ObservingBackend):
            runtime, _ = _backend_container_runtime(opts.backend)
            if runtime is not None:
                self._compose_path = _compose_label_path(self.run_dir, self.run_id)
                self._record_backend_meta(opts.backend)
            if isinstance(opts.backend, HarborBackend) and opts.env_type is None:
                updates["env_type"] = opts.backend.env_type
            updates["backend"] = _ObservingBackend(
                opts.backend, self, compose_path=self._compose_path
            )
        bound = replace(opts, **updates)
        self._opts = bound
        return bound

    def bind_runtime(self, rt: Any) -> None:
        pool = getattr(rt, "slot_pool", None)
        if pool is not None:
            self._wrap_slot_pool(pool)
        self._record_backend_meta(getattr(rt, "backend", None))

    def _record_backend_meta(self, backend: Any) -> None:
        inner = backend._inner if isinstance(backend, _ObservingBackend) else backend
        runtime, docker_host = _backend_container_runtime(inner)
        if runtime is None:
            return
        _update_run_meta(
            self.run_dir,
            run_id=self.run_id,
            container_runtime=runtime,
            docker_host=docker_host,
        )

    def _bump_slot_waiting(self, delta: int) -> None:
        self._slot_waiting = max(0, self._slot_waiting + delta)
        self.flush()

    @contextlib.asynccontextmanager
    async def _tracked_slot(
        self,
        pool: Any,
        orig_acquire: Callable[..., Any],
        slots: int,
        *,
        agent: str | None = None,
        model: str | None = None,
    ) -> AsyncIterator[int]:
        waiting = bool(pool.would_wait(slots, agent=agent, model=model))
        if waiting:
            self._bump_slot_waiting(1)
        try:
            async with orig_acquire(slots, agent=agent, model=model) as granted:
                if waiting:
                    waiting = False
                    self._bump_slot_waiting(-1)
                yield granted
        finally:
            if waiting:
                self._bump_slot_waiting(-1)

    def _wrap_slot_pool(self, pool: Any) -> None:
        orig_acquire = pool.acquire

        def _acquire(
            slots: int = 1, *, agent: str | None = None, model: str | None = None
        ) -> Any:
            return self._tracked_slot(pool, orig_acquire, slots, agent=agent, model=model)

        pool.acquire = _acquire

    def _wrap_event(
        self, inner: Callable[[str], None] | None
    ) -> Callable[[str], None]:
        def on_event(message: str) -> None:
            self.handle_event(message)
            if inner is not None:
                inner(message)

        return on_event

    def handle_event(self, message: str) -> None:
        if message.startswith("Kept"):
            self._record_kept_event(message)
        elif message.startswith("Dropped"):
            reason = _normalize_drop_reason(message)
            self._drop_reasons[reason] = self._drop_reasons.get(reason, 0) + 1
            self._event_wait = None
        elif wait := _wait_cause_for_text(message):
            self._event_wait = wait
        elif message.startswith(("Hardened", "Ledger hit")):
            self._event_wait = None
        self.flush()

    def _record_kept_event(self, message: str) -> None:
        self._event_wait = None
        for alias, (passes, runs) in _parse_kept_rates(message).items():
            bucket = self._models.setdefault(alias, {"passes": 0, "runs": 0})
            bucket["passes"] += passes
            bucket["runs"] += runs

    def job_started(
        self, job_id: str, stage: str, round_num: int, job_dir: Path | None = None
    ) -> None:
        now = time.time()
        self._active_jobs[job_id] = {
            "id": job_id,
            "stage": stage,
            "round": round_num,
            "job_dir": str(job_dir.absolute()) if job_dir is not None else None,
            "started_at": now,
            "updated_at": now,
        }
        self.flush()

    def touch_job(self, job_id: str) -> None:
        if job := self._active_jobs.get(job_id):
            job["updated_at"] = time.time()
            self.flush()

    def job_finished(self, job_id: str) -> None:
        if self._active_jobs.pop(job_id, None) is not None:
            self.flush()

    def adjust_wait(self, cause: str, delta: int) -> None:
        nxt = max(0, self._waiting.get(cause, 0) + delta)
        if nxt:
            self._waiting[cause] = nxt
        else:
            self._waiting.pop(cause, None)
        self.flush()

    def flush(self) -> None:
        if not self._finished:
            self._write_snapshot("running")

    def finish(self, summary: EngineSummary) -> None:
        self._finished = True
        self._active_jobs.clear()
        self._waiting.clear()
        self._slot_waiting = 0
        self._event_wait = None
        goal = _goal_for_options(self._opts)
        state, exit_code = _classify_state(
            summary.stopped_reason, kept=summary.total_kept, goal=goal
        )
        _write_mode_outputs(self._opts)
        payload = self._build_snapshot(
            state,
            stopped_reason=summary.stopped_reason,
            exit_code=exit_code,
        )
        _write_result_file(self.run_dir, payload)
        _write_json_atomic(self.progress_file, payload)

    def record_exception(self, exc: BaseException) -> None:
        self._finished = True
        self._active_jobs.clear()
        self._waiting.clear()
        self._slot_waiting = 0
        interrupted = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
        state = "stopped" if interrupted else "crashed"
        reason = "interrupted" if interrupted else "error"
        exit_code = EXIT_STOPPED if interrupted else EXIT_ERROR
        raw_err = _redact_secrets(str(exc) or type(exc).__name__)
        error_text = "" if interrupted else _truncate(raw_err, _ERROR_LIMIT)
        payload = self._build_snapshot(
            state,
            stopped_reason=reason,
            error=error_text,
            exit_code=exit_code,
        )
        _write_result_file(self.run_dir, payload)
        _write_json_atomic(self.progress_file, payload)

    def _waiting_snapshot(self) -> dict[str, int]:
        out = {k: v for k, v in self._waiting.items() if v > 0}
        if self._slot_waiting > 0:
            out["slot"] = self._slot_waiting
        if self._event_wait and self._event_wait not in out:
            out[self._event_wait] = 1
        return out

    def _kept_task_paths(self) -> list[str]:
        added = [str(p) for p in self._state.kept_tasks]
        return [*self._existing_tasks, *added]

    def _build_snapshot(
        self,
        state: str,
        *,
        stopped_reason: str = "",
        error: str = "",
        exit_code: int | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        now = time.time()
        pgid = _safe_pgid()
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "state": state,
            "mode": self._opts.mode,
            "out": str(self._opts.out),
            "pid": os.getpid(),
            "pgid": pgid,
            "started_at": self._started_at,
            "updated_at": now,
            "seq": self._seq,
            "goal": _goal_for_options(self._opts),
            "kept": self._state.total_kept,
            "existing_kept": self._state.existing_kept,
            "added_kept": self._state.added_kept,
            "attempted": self._state.attempted,
            "limits": _limits_for_options(self._opts),
            "dropped": _build_dropped_block(
                fence=self._state.dropped_fence,
                gate=self._state.dropped_gate,
                condition=self._state.dropped_condition,
                triage=self._state.dropped_triage,
                reasons=self._drop_reasons,
            ),
            "models": _format_models(self._models),
            "active_jobs": list(self._active_jobs.values()),
            "waiting": self._waiting_snapshot(),
            "kept_tasks": self._kept_task_paths(),
            "stopped_reason": stopped_reason,
        }
        if error:
            payload["error"] = error
        if exit_code is not None:
            payload["exit_code"] = exit_code
        return payload

    def _write_snapshot(
        self,
        state: str,
        *,
        stopped_reason: str = "",
        error: str = "",
        exit_code: int | None = None,
    ) -> dict[str, Any]:
        payload = self._build_snapshot(
            state, stopped_reason=stopped_reason, error=error, exit_code=exit_code
        )
        _write_json_atomic(self.progress_file, payload)
        return payload


def open_progress_tracker(
    opts: EngineOptions, state: Any, existing: Sequence[Path]
) -> ProgressTracker:
    """Create a progress tracker for an engine run with ``opts.progress_file``."""
    return ProgressTracker(opts, state, existing)


def _safe_pgid() -> int | None:
    try:
        return os.getpgid(0)
    except OSError:
        return None


def _opt_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _str_val(doc: Mapping[str, Any], key: str) -> str:
    val = doc.get(key)
    return "" if val is None else str(val)


def _int_val(doc: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = doc.get(key)
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else default


def _write_result_file(run_dir: Path, snapshot: Mapping[str, Any]) -> Path:
    goal = _opt_int(snapshot.get("goal"))
    kept = _int_val(snapshot, "kept")
    result: dict[str, Any] = {
        "run_id": _str_val(snapshot, "run_id"),
        "state": _str_val(snapshot, "state"),
        "mode": _str_val(snapshot, "mode"),
        "out": _str_val(snapshot, "out"),
        "stopped_reason": _str_val(snapshot, "stopped_reason"),
        "exit_code": _int_val(snapshot, "exit_code", EXIT_OK),
        "kept": kept,
        "goal": goal,
        "remaining": max(0, goal - kept) if goal is not None else None,
        "attempted": _int_val(snapshot, "attempted"),
        "limits": dict(snapshot.get("limits", {})),
        "kept_tasks": list(snapshot.get("kept_tasks", ())),
        "models": dict(snapshot.get("models", {})),
        "dropped": dict(snapshot.get("dropped", {})),
        "updated_at": _format_updated_at(snapshot, time.time()),
    }
    if error := _str_val(snapshot, "error"):
        result["error"] = error
    path = run_dir / RESULT_FILE
    _write_json_atomic(path, result)
    return path


def _is_zombie_pid(pid: int) -> bool:
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            text = proc_stat.read_text(encoding="utf-8", errors="replace")
            after_comm = text.rsplit(")", 1)[-1].strip()
            return after_comm.startswith("Z")
        except OSError:
            return False
    res = run_subprocess(["ps", "-p", str(pid), "-o", "state="], timeout=3)
    return res.returncode == 0 and res.stdout.strip().startswith("Z")


def _direct_child_alive(pid: int) -> bool | None:
    try:
        waited, _ = os.waitpid(pid, os.WNOHANG)
    except OSError:
        return None
    return waited == 0


def _pgid_matches(pid: int, expected_pgid: int | None) -> bool:
    if expected_pgid is None or expected_pgid <= 0 or expected_pgid != pid:
        return True
    try:
        return os.getpgid(pid) == expected_pgid
    except PermissionError:
        return True
    except OSError:
        return False


def _is_pid_alive(pid: int | None, *, expected_pgid: int | None = None) -> bool:
    if pid is None or pid <= 0:
        return False
    direct = _direct_child_alive(pid)
    if direct is not None:
        return direct and _pgid_matches(pid, expected_pgid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _is_zombie_pid(pid) and _pgid_matches(pid, expected_pgid)


def _try_probe_lock_handle(handle: Any) -> tuple[bool | None, str]:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        return (True, "") if exc.errno in (errno.EACCES, errno.EAGAIN) else (None, "")
    try:
        return None, handle.read().strip()
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _probe_worker_lock(run_dir: Path, expected_pid: int | None) -> bool | None:
    lock_path = run_dir / WORKER_LOCK_FILE
    if not lock_path.is_file():
        return None
    try:
        with lock_path.open("r+", encoding="utf-8") as handle:
            locked, raw = _try_probe_lock_handle(handle)
    except OSError:
        return None
    if locked is True:
        return True
    return False if expected_pid is not None and raw == str(expected_pid) else None


def _is_run_alive(
    run_dir: Path,
    meta: Mapping[str, Any] | None,
    progress: Mapping[str, Any] | None,
) -> bool:
    prog_map, meta_map = progress or {}, meta or {}
    pid = _opt_int(prog_map.get("pid")) or _opt_int(meta_map.get("pid"))
    pgid = _opt_int(prog_map.get("pgid")) or _opt_int(meta_map.get("pgid"))
    lock_state = _probe_worker_lock(run_dir, pid)
    if lock_state is not None:
        return lock_state
    return _is_pid_alive(pid, expected_pgid=pgid)


def _summarize_in_progress(active_jobs: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for job in active_jobs:
        if not isinstance(job, Mapping):
            continue
        stage = str(job.get("stage") or "work")
        rnd = int(job.get("round", 0) or 0)
        key = f"{stage}:r{rnd}" if rnd > 0 else stage
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _last_output_at(job_dir: Any) -> float:
    """Return when a job last wrote a log or agent transcript on this machine (0 if never)."""
    if not isinstance(job_dir, str) or not job_dir:
        return 0.0
    root = Path(job_dir)
    latest = 0.0
    for pattern in _JOB_OUTPUT_GLOBS:
        for path in root.glob(pattern):
            with contextlib.suppress(OSError):
                latest = max(latest, path.lstat().st_mtime)
    return latest


def _stalled_entry(job: Any, *, now: float, stall_after_sec: float) -> dict[str, Any] | None:
    if not isinstance(job, Mapping):
        return None
    updated = job.get("updated_at") or job.get("started_at")
    if isinstance(updated, bool) or not isinstance(updated, (int, float)):
        return None
    if now - float(updated) < stall_after_sec:
        return None
    idle = int(max(0.0, now - max(float(updated), _last_output_at(job.get("job_dir")))))
    if idle < stall_after_sec:
        return None
    return {
        "stage": str(job.get("stage") or "work"),
        "round": int(job.get("round", 0) or 0),
        "idle_sec": idle,
    }


def _find_stalled(
    active_jobs: Sequence[Any], *, now: float, stall_after_sec: float
) -> list[dict[str, Any]]:
    stalled = [
        entry
        for job in active_jobs
        if (entry := _stalled_entry(job, now=now, stall_after_sec=stall_after_sec)) is not None
    ]
    stalled.sort(key=lambda item: -item["idle_sec"])
    return stalled[:5]


def _format_kept_fraction(kept: int, goal: int | None) -> str:
    return f"{kept}/{goal}" if isinstance(goal, int) else str(kept)


def _next_for_running(
    out_label: str, waiting: Mapping[str, int], stalled: Sequence[Any], run_dir: Path
) -> str:
    if waiting.get("sign_in"):
        return "Sign in or refresh credentials, then run: touchstone check"
    if waiting.get("disk"):
        return f"Free disk space on the backend; watch with: touchstone wait {out_label} --json"
    if stalled:
        log = _display_path(run_dir / LOG_FILE)
        return (
            f"A job has been quiet for a while; long jobs end at their own time limit. Check {log} "
            f"or keep waiting: touchstone wait {out_label} --timeout 300 --json"
        )
    return f"touchstone wait {out_label} --timeout 300 --json"


def _next_action(
    *,
    state: str,
    out_label: str,
    run_dir: Path,
    kept: int,
    goal: int | None,
    stopped_reason: str,
    waiting: Mapping[str, int],
    stalled: Sequence[Any],
    error: str,
) -> str:
    if state == "running":
        return _next_for_running(out_label, waiting, stalled, run_dir)
    if state == "goal_met":
        return f"touchstone inspect {out_label}"
    frac = _format_kept_fraction(kept, goal)
    if state == "limit_reached":
        why = f" ({stopped_reason})" if stopped_reason else ""
        return (
            f"Limit reached{why} with {frac} kept; raise limits and resume or inspect: "
            f"touchstone inspect {out_label}"
        )
    if state == "stopped":
        return (
            f"Stopped with {frac} kept; re-run the run file to resume or inspect: "
            f"touchstone inspect {out_label}"
        )
    if _wait_cause_for_text(error) == "sign_in":
        return "Crashed on credentials; sign in and re-run the run file to resume."
    log = _display_path(run_dir / LOG_FILE)
    return f"Crashed; check {log} and re-run the run file to resume."


def _format_task_paths(raw_tasks: Sequence[Any]) -> list[str]:
    return [_display_path(Path(item)) for item in raw_tasks if isinstance(item, str) and item]


def _fit_status_budget(status: dict[str, Any], out_path: Path) -> dict[str, Any]:
    encoded = json.dumps({"version": 1, **status}, separators=(",", ":")).encode("utf-8")
    if len(encoded) < STATUS_MAX_BYTES:
        return status
    compact = dict(status)
    raw_tasks = compact.get("kept_tasks") or []
    compact["kept_tasks"] = [_rel_to_out(t, out_path) for t in raw_tasks]
    encoded = json.dumps({"version": 1, **compact}, separators=(",", ":")).encode("utf-8")
    if len(encoded) < STATUS_MAX_BYTES:
        return compact
    while len(compact["kept_tasks"]) > 1:
        compact["kept_tasks"] = compact["kept_tasks"][:-1]
        compact["kept_tasks_truncated"] = True
        encoded = json.dumps({"version": 1, **compact}, separators=(",", ":")).encode("utf-8")
        if len(encoded) < STATUS_MAX_BYTES:
            return compact
    return compact


def _rel_to_out(raw_task: str, out_path: Path) -> str:
    try:
        return Path(raw_task).resolve().relative_to(out_path.resolve()).as_posix()
    except (OSError, ValueError):
        return Path(raw_task).name


def _normalize_waiting(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(k): int(v)
        for k, v in raw.items()
        if isinstance(v, int) and not isinstance(v, bool) and v > 0
    }


def _normalize_dropped_field(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"total": 0, "reasons": {}}
    return _build_dropped_block(
        fence=int(raw.get("fence", 0) or 0),
        gate=int(raw.get("gate", 0) or 0),
        condition=int(raw.get("condition", 0) or 0),
        triage=int(raw.get("triage", 0) or 0),
        reasons=raw.get("reasons") if isinstance(raw.get("reasons"), Mapping) else {},
    )


def _reconcile_state(
    raw_state: str,
    run_dir: Path,
    meta: Mapping[str, Any] | None,
    progress: Mapping[str, Any],
) -> tuple[str, str]:
    stopped_reason = str(progress.get("stopped_reason") or "")
    if raw_state != "running":
        return raw_state, stopped_reason
    if _is_run_alive(run_dir, meta, progress):
        return "running", stopped_reason
    return "crashed", stopped_reason or "process_exited"


def _format_updated_at(doc: Mapping[str, Any], fallback: float) -> str:
    raw = doc.get("updated_at") or doc.get("started_at") or fallback
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _iso_utc(float(raw))
    return str(raw)


def _first_str(doc: Mapping[str, Any], meta: Mapping[str, Any], key: str, default: str = "") -> str:
    return str(doc.get(key) or meta.get(key) or default)


def _raw_models_map(doc: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = doc.get("models")
    return raw if isinstance(raw, Mapping) else {}


def _active_jobs_for(doc: Mapping[str, Any], state: str) -> list[Any]:
    if state != "running":
        return []
    raw = doc.get("active_jobs")
    return raw if isinstance(raw, list) else []


def _assemble_status(
    *,
    resolved_dir: Path,
    doc: Mapping[str, Any],
    meta: Mapping[str, Any],
    state: str,
    stopped_reason: str,
    now_ts: float,
    stall_after_sec: float,
) -> dict[str, Any]:
    out_path = Path(_first_str(doc, meta, "out", str(resolved_dir.parent)))
    out_label = _display_path(out_path)
    kept = int(doc.get("kept", 0) or 0)
    goal = _opt_int(doc.get("goal"))
    active_list = _active_jobs_for(doc, state)
    waiting = _normalize_waiting(doc.get("waiting")) if state == "running" else {}
    stalled = _find_stalled(active_list, now=now_ts, stall_after_sec=stall_after_sec)
    error = _truncate(str(doc.get("error") or ""), _ERROR_LIMIT)
    status: dict[str, Any] = {
        "run_id": _first_str(doc, meta, "run_id"),
        "state": state,
        "mode": _first_str(doc, meta, "mode", "benchmark"),
        "out": out_label,
        "kept": kept,
        "goal": goal,
        "attempted": int(doc.get("attempted", 0) or 0),
        "dropped": _normalize_dropped_field(doc.get("dropped")),
        "in_progress": _summarize_in_progress(active_list),
        "models": _format_models(_raw_models_map(doc)),
        "waiting": waiting,
        "stalled": stalled,
        "kept_tasks": _format_task_paths(doc.get("kept_tasks") or ()),
        "stopped_reason": stopped_reason,
        "updated_at": _format_updated_at(doc, now_ts),
        "next": _next_action(
            state=state,
            out_label=out_label,
            run_dir=resolved_dir,
            kept=kept,
            goal=goal,
            stopped_reason=stopped_reason,
            waiting=waiting,
            stalled=stalled,
            error=error,
        ),
    }
    if error:
        status["error"] = error
    if state != "running":
        status["exit_code"] = _status_exit_code(state, doc.get("exit_code"))
    return _fit_status_budget(status, out_path)


def read_status(
    run_dir: Path | str,
    *,
    stall_after_sec: float = DEFAULT_STALL_SEC,
    now: float | None = None,
) -> dict[str, Any]:
    """Read a compact, read-only status summary from a run folder."""
    resolved_dir = _as_run_dir(run_dir)
    progress = _read_json_dict(resolved_dir / PROGRESS_FILE)
    meta = _read_json_dict(resolved_dir / RUN_META_FILE)
    if progress is None and meta is None:
        raise FileNotFoundError(f"No Touchstone run found at {resolved_dir}")
    doc = progress or meta or {}
    raw_state = str(doc.get("state") or "running")
    state, stopped_reason = _reconcile_state(raw_state, resolved_dir, meta, doc)
    return _assemble_status(
        resolved_dir=resolved_dir,
        doc=doc,
        meta=meta or {},
        state=state,
        stopped_reason=stopped_reason,
        now_ts=time.time() if now is None else float(now),
        stall_after_sec=stall_after_sec,
    )


def _status_exit_code(state: str, raw_code: Any) -> int:
    if isinstance(raw_code, int) and not isinstance(raw_code, bool):
        return raw_code
    if state == "goal_met":
        return EXIT_OK
    if state == "limit_reached":
        return EXIT_LIMIT_REACHED
    if state == "stopped":
        return EXIT_STOPPED
    return EXIT_ERROR


def _plan_goal(plan: RunPlan) -> int | None:
    return plan.count if plan.mode == "benchmark" else plan.max_kept


def _has_run_files(run_dir: Path) -> bool:
    return (run_dir / PROGRESS_FILE).is_file() or (run_dir / RUN_META_FILE).is_file()


def _discover_cwd_runs(cwd: Path) -> list[Path]:
    found: list[Path] = []
    try:
        children = sorted(cwd.iterdir())
    except OSError:
        return found
    for child in children:
        if child.is_dir() and not child.name.startswith("."):
            candidate = child / RUN_DIR_NAME
            if _has_run_files(candidate):
                found.append(candidate)
    return found


def _select_ambiguous_run(candidates: Sequence[Path]) -> Path:
    running = [c for c in candidates if _is_candidate_running(c)]
    if len(running) == 1:
        return running[0]
    names = ", ".join(c.parent.name for c in candidates)
    raise RunAmbiguousError(f"Multiple Touchstone runs found ({names}); pass a run directory.")


def _is_candidate_running(run_dir: Path) -> bool:
    try:
        return read_status(run_dir)["state"] == "running"
    except (OSError, ValueError):
        return False


def _resolve_default_run_dir(cwd: Path) -> Path:
    direct = cwd / RUN_DIR_NAME
    if _has_run_files(direct):
        return direct
    run_file = cwd / DEFAULT_RUN_FILE
    if run_file.is_file():
        candidate = load_run_file(run_file).out.expanduser() / RUN_DIR_NAME
        if _has_run_files(candidate):
            return candidate
    found = _discover_cwd_runs(cwd)
    if not found:
        raise FileNotFoundError("No Touchstone run found in the current directory.")
    return found[0] if len(found) == 1 else _select_ambiguous_run(found)


def resolve_run_dir(run: Path | str | None = None, *, cwd: Path | None = None) -> Path:
    """Resolve a run folder from a run dir, output dir, run file, or cwd auto-detect."""
    if run is None:
        return _resolve_default_run_dir(cwd or Path.cwd())
    path = Path(run).expanduser()
    if path.is_file():
        run_dir = load_run_file(path).out.expanduser() / RUN_DIR_NAME
    else:
        run_dir = _as_run_dir(path)
    if not _has_run_files(run_dir):
        raise FileNotFoundError(f"No Touchstone run found at {run_dir}")
    return run_dir


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _acquire_worker_lock(run_dir: Path) -> Any | None:
    lock_path = run_dir / WORKER_LOCK_FILE
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def _release_worker_lock(handle: Any | None) -> None:
    if handle is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


@contextlib.contextmanager
def claim_foreground_run(run_dir: Path) -> Iterator[None]:
    """Acquire ``worker.lock`` for a foreground run, refusing duplicate active runs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(run_dir / RUN_LOCK_FILE):
        meta = _read_json_dict(run_dir / RUN_META_FILE)
        progress = _read_json_dict(run_dir / PROGRESS_FILE)
        if (meta or progress) and _is_run_alive(run_dir, meta, progress):
            raise RuntimeError(f"A Touchstone run is already active in {run_dir}.")
        handle = _acquire_worker_lock(run_dir)
        if handle is None:
            raise RuntimeError(f"A Touchstone run is already active in {run_dir}.")
    try:
        yield
    finally:
        _release_worker_lock(handle)


def _start_payload(
    *,
    run_id: str,
    run_dir: Path,
    out_dir: Path,
    run_file: Path,
    pid: int,
    attached: bool,
    resumed: bool,
) -> dict[str, Any]:
    out_label = _display_path(out_dir)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "out": out_label,
        "run_file": str(run_file),
        "pid": pid,
        "state": "running",
        "attached": attached,
        "resumed": resumed,
        "status_command": f"touchstone status {out_label} --json",
        "wait_command": f"touchstone wait {out_label} --timeout 300 --json",
        "stop_command": f"touchstone stop {out_label}",
    }


def _seed_initial_progress(
    *,
    run_dir: Path,
    run_id: str,
    mode: str,
    out_dir: Path,
    goal: int | None,
    pid: int,
    prior: Mapping[str, Any] | None,
) -> None:
    existing = discover_dataset_tasks(out_dir)
    now = time.time()
    prev = prior or {}
    payload: dict[str, Any] = {
        "run_id": run_id,
        "state": "running",
        "mode": mode,
        "out": str(out_dir),
        "pid": pid,
        "pgid": pid,
        "started_at": float(prev.get("started_at") or now),
        "updated_at": now,
        "seq": _int_val(prev, "seq") + 1,
        "goal": goal,
        "kept": len(existing),
        "existing_kept": len(existing),
        "added_kept": 0,
        "attempted": _int_val(prev, "attempted"),
        "limits": dict(prev.get("limits", {})),
        "dropped": _normalize_dropped_field(prev.get("dropped")),
        "models": _format_models(_extract_existing_models(existing)),
        "active_jobs": [],
        "waiting": {},
        "kept_tasks": [str(p) for p in existing],
        "stopped_reason": "",
    }
    _write_json_atomic(run_dir / PROGRESS_FILE, payload)


def _spawn_detached_worker(
    run_file: Path, run_dir: Path, run_id: str, *, resumed: bool, env: Mapping[str, str] | None
) -> int:
    log_path = run_dir / LOG_FILE
    child_env = dict(os.environ if env is None else env)
    child_env[RUN_ID_ENV] = run_id
    cmd = [
        sys.executable,
        "-m",
        "touchstone.runs",
        "--run-file",
        str(run_file),
        "--run-id",
        run_id,
    ]
    with open(os.devnull, "rb") as devnull, log_path.open("ab") as log_file:
        if resumed:
            banner = f"\n--- resumed {run_id} at {_iso_utc(time.time())} ---\n"
            log_file.write(banner.encode("utf-8"))
            log_file.flush()
        proc = subprocess.Popen(
            cmd,
            stdin=devnull,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=child_env,
        )
    return proc.pid


def _attach_if_alive(
    run_dir: Path,
    out_dir: Path,
    run_file: Path,
    meta: Mapping[str, Any] | None,
    progress: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not (meta or progress) or not _is_run_alive(run_dir, meta, progress):
        return None
    prog_map, meta_map = progress or {}, meta or {}
    return _start_payload(
        run_id=_first_str(prog_map, meta_map, "run_id"),
        run_dir=run_dir,
        out_dir=out_dir,
        run_file=run_file,
        pid=_int_val(prog_map, "pid") or _int_val(meta_map, "pid"),
        attached=True,
        resumed=False,
    )


def _update_run_meta(
    run_dir: Path,
    *,
    run_id: str,
    docker_host: str | None = None,
    container_runtime: str | None = None,
    **fields: Any,
) -> None:
    meta_path = run_dir / RUN_META_FILE
    prior = _read_json_dict(meta_path) or {}
    updated: dict[str, Any] = {
        **prior,
        **fields,
        "run_id": run_id,
        "started_at": float(prior.get("started_at") or time.time()),
        "docker_label": f"{RUN_CONTAINER_LABEL}={run_id}",
    }
    if container_runtime:
        updated["container_runtime"] = container_runtime
    if docker_host:
        updated["docker_host"] = docker_host
    _write_json_atomic(meta_path, updated)


def _clean_up_after_crash(
    run_id: str, meta_map: Mapping[str, Any], prog_map: Mapping[str, Any]
) -> None:
    """Remove what a worker left in Docker if it died while still marked running."""
    if prog_map.get("state") == "running":
        with contextlib.suppress(RuntimeError, OSError, subprocess.SubprocessError):
            _maybe_reap_containers(run_id, meta_map, prog_map, None)


def start_detached(
    run_file: Path | str,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Start a run in a detached process, or attach to it if already running."""
    run_file_path = Path(run_file).expanduser().resolve()
    if not run_file_path.is_file():
        raise FileNotFoundError(f"Run file not found: {run_file_path}")
    plan = load_run_file(run_file_path)
    out_dir = plan.out.expanduser()
    mode, goal = plan.mode, _plan_goal(plan)
    run_dir = _run_dir_for_out(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(run_dir / RUN_LOCK_FILE):
        meta = _read_json_dict(run_dir / RUN_META_FILE)
        progress = _read_json_dict(run_dir / PROGRESS_FILE)
        if attached := _attach_if_alive(run_dir, out_dir, run_file_path, meta, progress):
            return attached
        meta_map, prog_map = meta or {}, progress or {}
        resumed = bool(meta or progress or discover_dataset_tasks(out_dir))
        run_id = _first_str(meta_map, prog_map, "run_id") or new_run_id()
        resumes = _int_val(meta_map, "resumes") + (1 if resumed else 0)
        _clean_up_after_crash(run_id, meta_map, prog_map)
        pid = _spawn_detached_worker(run_file_path, run_dir, run_id, resumed=resumed, env=env)
        _update_run_meta(
            run_dir,
            run_id=run_id,
            run_file=str(run_file_path),
            out=str(out_dir),
            mode=mode,
            pid=pid,
            pgid=pid,
            resumes=resumes,
        )
        _seed_initial_progress(
            run_dir=run_dir,
            run_id=run_id,
            mode=mode,
            out_dir=out_dir,
            goal=goal,
            pid=pid,
            prior=progress,
        )
    return _start_payload(
        run_id=run_id,
        run_dir=run_dir,
        out_dir=out_dir,
        run_file=run_file_path,
        pid=pid,
        attached=False,
        resumed=resumed,
    )


def _open_run_ledger(
    base_opts: EngineOptions, run_dir: Path, settings: Any
) -> tuple[LedgerStore | None, bool]:
    if base_opts.ledger is not None:
        return base_opts.ledger, False
    if settings.ledger.url != DEFAULT_LEDGER:
        from .cli.common import open_settings_ledger

        return open_settings_ledger(settings), True
    local_url = f"sqlite:///{run_dir.resolve() / 'ledger.db'}"
    return open_ledger(local_url), True


def _prepare_run_options(
    base_opts: EngineOptions, plan: RunPlan, run_dir: Path
) -> tuple[EngineOptions, LedgerStore | None]:
    from .cli import common as _cli

    need_backend = base_opts.backend is None
    need_ledger = base_opts.ledger is None
    if not need_backend and not need_ledger:
        return replace(base_opts, progress_file=run_dir / PROGRESS_FILE), None
    settings = _cli.load_cli_settings(
        backend=plan.backend,
        env_type=base_opts.env_type,
        ledger=plan.ledger,
    )
    backend = (
        _cli.prepare_backend(plan.backend, base_opts.env_type, settings=settings)
        if need_backend
        else base_opts.backend
    )
    assert backend is not None
    eff_env = _cli.effective_env_type(backend, base_opts.env_type)
    ledger, opened = _open_run_ledger(base_opts, run_dir, settings)
    opts = replace(
        base_opts,
        env_type=eff_env,
        backend=backend,
        ledger=ledger,
        progress_file=run_dir / PROGRESS_FILE,
    )
    return opts, (ledger if opened else None)


def _write_mode_outputs(opts: EngineOptions) -> None:
    if opts.mode == "benchmark" and opts.target_kept is not None:
        report = build_benchmark_report(
            opts.out,
            opts.targets,
            opts.condition,
            target_count=opts.target_kept,
            profile=opts.profile,
        )
        write_benchmark_report(opts.out, report)
    elif opts.mode == "factory":
        write_bank_index(
            opts.out,
            targets=opts.targets,
            condition=opts.condition,
            profile=opts.profile,
        )


def _startup_failure_fields(exc: BaseException) -> tuple[str, str, int, str]:
    if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)):
        return "stopped", "interrupted", EXIT_STOPPED, ""
    raw_err = _redact_secrets(str(exc) or type(exc).__name__)
    return "crashed", "error", EXIT_ERROR, _truncate(raw_err, _ERROR_LIMIT)


def _write_startup_failure(
    run_dir: Path,
    run_id: str,
    opts: EngineOptions,
    exc: BaseException,
    *,
    start_seq: int = -1,
) -> None:
    prior = _read_json_dict(run_dir / PROGRESS_FILE) or {}
    if prior.get("state") in _TERMINAL_STATES and _int_val(prior, "seq") > start_seq:
        return
    state, reason, exit_code, error_text = _startup_failure_fields(exc)
    payload: dict[str, Any] = {
        **prior,
        "run_id": run_id,
        "state": state,
        "mode": opts.mode,
        "out": str(opts.out),
        "pid": os.getpid(),
        "pgid": _safe_pgid(),
        "updated_at": time.time(),
        "seq": _int_val(prior, "seq") + 1,
        "goal": _goal_for_options(opts),
        "active_jobs": [],
        "waiting": {},
        "stopped_reason": reason,
        "exit_code": exit_code,
    }
    if error_text:
        payload["error"] = error_text
    _write_json_atomic(run_dir / PROGRESS_FILE, payload)
    _write_result_file(run_dir, payload)


async def _run_engine_with_sigterm(opts: EngineOptions) -> EngineSummary:
    task = asyncio.create_task(run_engine(opts))
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, task.cancel)
            installed.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        return await task
    finally:
        for sig in installed:
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)


def _record_worker_meta(
    run_dir: Path, run_id: str, run_file: Path, opts: EngineOptions
) -> None:
    runtime, docker_host = _backend_container_runtime(opts.backend)
    _update_run_meta(
        run_dir,
        run_id=run_id,
        run_file=str(run_file),
        out=str(opts.out),
        mode=opts.mode,
        pid=os.getpid(),
        pgid=_safe_pgid(),
        container_runtime=runtime,
        docker_host=docker_host,
    )


def _ignore_sighup() -> None:
    if hasattr(signal, "SIGHUP"):
        with contextlib.suppress(OSError, ValueError):
            signal.signal(signal.SIGHUP, signal.SIG_IGN)


def _resolve_active_run_id(run_id: str | None, meta: Mapping[str, Any]) -> str:
    return run_id or os.environ.get(RUN_ID_ENV) or _str_val(meta, "run_id") or new_run_id()


def execute_run(
    run_file: Path | str,
    *,
    run_id: str | None = None,
    detach_signals: bool = False,
) -> int:
    """Run a Touchstone run file in the current process with progress tracking and locking."""
    if detach_signals:
        _ignore_sighup()
    run_file_path = Path(run_file).expanduser().resolve()
    plan = load_run_file(run_file_path)
    base_opts = plan.engine_options()
    run_dir = _run_dir_for_out(base_opts.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = _acquire_worker_lock(run_dir)
    if lock_handle is None:
        return EXIT_OK
    meta = _read_json_dict(run_dir / RUN_META_FILE) or {}
    start_seq = _int_val(_read_json_dict(run_dir / PROGRESS_FILE) or {}, "seq")
    active_run_id = _resolve_active_run_id(run_id, meta)
    os.environ[RUN_ID_ENV] = active_run_id
    opened_ledger: LedgerStore | None = None
    try:
        opts, opened_ledger = _prepare_run_options(base_opts, plan, run_dir)
        _record_worker_meta(run_dir, active_run_id, run_file_path, opts)
        asyncio.run(_run_engine_with_sigterm(opts))
        return _int_val(read_status(run_dir), "exit_code", EXIT_OK)
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        _write_startup_failure(run_dir, active_run_id, base_opts, exc, start_seq=start_seq)
        return EXIT_STOPPED
    except BaseException as exc:
        _write_startup_failure(run_dir, active_run_id, base_opts, exc, start_seq=start_seq)
        print(f"Run {active_run_id} failed: {_redact_secrets(str(exc))}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        if opened_ledger is not None:
            opened_ledger.close()
        _release_worker_lock(lock_handle)


def _meaningful_fingerprint(status: Mapping[str, Any]) -> str:
    dropped = status.get("dropped") if isinstance(status.get("dropped"), Mapping) else {}
    core = {
        "state": status.get("state"),
        "kept": status.get("kept"),
        "dropped_total": dropped.get("total", 0),
        "in_progress": status.get("in_progress"),
        "models": status.get("models"),
        "waiting": status.get("waiting"),
        # Leave out idle_sec: it grows every second and would end every wait at once.
        "stalled": [(job["stage"], job["round"]) for job in status.get("stalled") or ()],
        "stopped_reason": status.get("stopped_reason"),
        "kept_tasks": status.get("kept_tasks"),
    }
    return json.dumps(core, sort_keys=True, separators=(",", ":"))


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout < 0:
        raise ValueError("timeout must be a non-negative finite number.")
    return float(timeout)


def wait_for_change(
    run_dir: Path | str,
    timeout: float = 300.0,
    *,
    poll_interval: float = 0.25,
    stall_after_sec: float = DEFAULT_STALL_SEC,
) -> dict[str, Any]:
    """Wait until the run's meaningful status changes, it terminates, or timeout expires."""
    limit = _validate_timeout(timeout)
    before = read_status(run_dir, stall_after_sec=stall_after_sec)
    if before["state"] != "running":
        return {**before, "changed": False, "timed_out": False}
    if limit == 0:
        return {**before, "changed": False, "timed_out": True}
    before_fp = _meaningful_fingerprint(before)
    deadline = time.monotonic() + limit
    current = before
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(poll_interval, remaining))
        current = read_status(run_dir, stall_after_sec=stall_after_sec)
        if _meaningful_fingerprint(current) != before_fp:
            return {**current, "changed": True, "timed_out": False}
    return {**current, "changed": False, "timed_out": True}


def _is_other_pgid_alive(pgid: int | None) -> bool:
    if pgid is None or pgid <= 0 or pgid == _safe_pgid():
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _send_stop_signal(pid: int | None, pgid: int | None, sig: signal.Signals) -> None:
    if pgid is not None and pgid > 0 and pgid != _safe_pgid():
        try:
            os.killpg(pgid, sig)
            return
        except ProcessLookupError:
            pass
    if pid is not None and pid > 0 and pid != os.getpid():
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)


def _still_running(run_dir: Path, pid: int | None, pgid: int | None) -> bool:
    if _is_pid_alive(pid):
        return True
    if _is_other_pgid_alive(pgid):
        return True
    return _probe_worker_lock(run_dir, pid) is True


def _wait_until_dead(run_dir: Path, pid: int | None, pgid: int | None, limit_sec: float) -> bool:
    deadline = time.monotonic() + max(0.0, limit_sec)
    while _still_running(run_dir, pid, pgid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _terminate_run_processes(
    run_dir: Path, pid: int | None, pgid: int | None, grace_sec: float
) -> None:
    _send_stop_signal(pid, pgid, signal.SIGTERM)
    if _wait_until_dead(run_dir, pid, pgid, grace_sec):
        return
    _send_stop_signal(pid, pgid, signal.SIGKILL)
    if not _wait_until_dead(run_dir, pid, pgid, 2.0):
        raise RuntimeError(f"Failed to stop process {pid} (pgid={pgid}).")


def _list_run_containers(
    run_id: str, *, runtime: str, env: Mapping[str, str], runner: CommandRunner
) -> list[str]:
    listed = runner(
        [runtime, "ps", "-aq", "--filter", f"label={RUN_CONTAINER_LABEL}={run_id}"],
        env=env,
        timeout=15,
    )
    if listed.returncode != 0:
        return []
    return [line.strip() for line in listed.stdout.splitlines() if line.strip()]


def _reap_run_containers(
    run_id: str,
    *,
    runtime: str,
    docker_host: str | None,
    runner: CommandRunner,
) -> list[str]:
    if not run_id:
        return []
    env = env_with_docker_host(docker_host)
    ids = _list_run_containers(run_id, runtime=runtime, env=env, runner=runner)
    if not ids:
        return []
    removed = runner([runtime, "rm", "-f", *ids], env=env, timeout=30)
    if removed.returncode == 0:
        return ids
    leftover = _list_run_containers(run_id, runtime=runtime, env=env, runner=runner)
    if not leftover:
        return ids
    detail = (removed.stderr or removed.stdout).strip() or f"exit {removed.returncode}"
    raise RuntimeError(
        f"Failed to remove container(s) {', '.join(leftover)} for run {run_id}: {detail}"
    )


def _mark_stopped(run_dir: Path, meta: Mapping[str, Any]) -> None:
    progress = _read_json_dict(run_dir / PROGRESS_FILE) or {}
    if progress.get("state") in ("goal_met", "limit_reached"):
        return
    updated: dict[str, Any] = {
        **progress,
        "run_id": _first_str(progress, meta, "run_id"),
        "state": "stopped",
        "mode": _first_str(progress, meta, "mode", "benchmark"),
        "out": _first_str(progress, meta, "out", str(run_dir.parent)),
        "updated_at": time.time(),
        "seq": _int_val(progress, "seq") + 1,
        "active_jobs": [],
        "waiting": {},
        "stopped_reason": "interrupted",
        "exit_code": EXIT_STOPPED,
    }
    _write_json_atomic(run_dir / PROGRESS_FILE, updated)
    _write_result_file(run_dir, updated)


def _stop_target_ids(
    prog_map: Mapping[str, Any], meta_map: Mapping[str, Any]
) -> tuple[int | None, int | None, str]:
    pid = _opt_int(prog_map.get("pid")) or _opt_int(meta_map.get("pid"))
    pgid = _opt_int(prog_map.get("pgid")) or _opt_int(meta_map.get("pgid")) or pid
    return pid, pgid, _first_str(prog_map, meta_map, "run_id")


def _maybe_reap_containers(
    run_id: str,
    meta_map: Mapping[str, Any],
    prog_map: Mapping[str, Any],
    runner: CommandRunner | None,
) -> list[str]:
    runtime = _str_val(meta_map, "container_runtime")
    if runtime not in ("docker", "podman") and runner is None:
        return []
    runtime, run = runtime or "docker", runner or run_subprocess
    docker_host = _str_val(meta_map, "docker_host") or None
    labelled = _reap_run_containers(run_id, runtime=runtime, docker_host=docker_host, runner=run)
    # The run label only reaches the agent's container, so find graders by trial name.
    jobs = _active_jobs_for(prog_map, "running")
    prefixes = trial_project_prefixes(
        job.get("job_dir") for job in jobs if isinstance(job, Mapping)
    )
    env = env_with_docker_host(docker_host)
    return labelled + remove_trial_leftovers(prefixes, runtime=runtime, env=env, runner=run)


def _has_active_worker(
    run_dir: Path, prog_map: Mapping[str, Any], pid: int | None, pgid: int | None
) -> bool:
    if _probe_worker_lock(run_dir, pid) is True:
        return True
    if prog_map.get("state") in _TERMINAL_STATES:
        return False
    return _still_running(run_dir, pid, pgid)


def _stop_locked(
    resolved_dir: Path, *, grace_sec: float, runner: CommandRunner | None
) -> tuple[bool, list[str]]:
    progress = _read_json_dict(resolved_dir / PROGRESS_FILE)
    meta = _read_json_dict(resolved_dir / RUN_META_FILE)
    if progress is None and meta is None:
        raise FileNotFoundError(f"No Touchstone run found at {resolved_dir}")
    meta_map, prog_map = meta or {}, progress or {}
    pid, pgid, run_id = _stop_target_ids(prog_map, meta_map)
    was_running = _has_active_worker(resolved_dir, prog_map, pid, pgid)
    if was_running:
        _terminate_run_processes(resolved_dir, pid, pgid, grace_sec)
    containers_removed = _maybe_reap_containers(run_id, meta_map, prog_map, runner)
    if was_running or prog_map.get("state") == "running":
        _mark_stopped(resolved_dir, meta_map)
    return was_running, containers_removed


def stop(
    run_dir: Path | str,
    *,
    grace_sec: float = 5.0,
    runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Stop a running Touchstone run, leaving no child process or container behind."""
    resolved_dir = _as_run_dir(run_dir)
    if not _has_run_files(resolved_dir):
        raise FileNotFoundError(f"No Touchstone run found at {resolved_dir}")
    with _exclusive_lock(resolved_dir / RUN_LOCK_FILE):
        was_running, containers_removed = _stop_locked(
            resolved_dir, grace_sec=grace_sec, runner=runner
        )
    return {
        **read_status(resolved_dir),
        "was_running": was_running,
        "containers_removed": containers_removed,
    }


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touchstone.runs")
    parser.add_argument("--run-file", required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    return execute_run(args.run_file, run_id=args.run_id, detach_signals=True)


if __name__ == "__main__":
    raise SystemExit(_worker_main())
