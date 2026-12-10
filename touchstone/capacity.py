"""Backend capacity sizing, disk floor gating, per-agent limits, and live run controls."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import shlex
import shutil
import sys
import tempfile
import tomllib
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from harbor.models.environment_type import EnvironmentType

from .agents import AGENT_ALIASES
from .backends import Backend, HarborBackend, LocalBackend, RemoteSSHBackend
from .backends.base import env_with_docker_host
from .backends.ssh import _REMOTE_PATH_EXPORT

if TYPE_CHECKING:
    from .modes.pool import SlotPool

DEFAULT_CONCURRENT = 4
DEFAULT_TRIAL_CPUS = 1.0
DEFAULT_TRIAL_MEMORY_MB = 2048
DISK_FLOOR_MB = 5120
DEFAULT_DISK_POLL_SEC = 5.0
DEFAULT_CONTROL_POLL_SEC = 0.5
CONTROL_FILENAME = "control.json"
DEFAULT_CLOUD_AUTO_CONCURRENT = 16
CLOUD_AUTO_CONCURRENT: dict[str, int] = {
    "ec2": 16,
    "modal": 16,
    "daytona": 16,
    "e2b": 16,
    "gke": 16,
    "runloop": 16,
}

LimitKey = tuple[str, str | None]
ConcurrentSpec = int | Literal["auto"]

_ALIAS_BY_IMPORT_PATH: dict[str, str] = {path: alias for alias, path in AGENT_ALIASES.items()}
_LOCAL_HARBOR_ENVS = frozenset({EnvironmentType.DOCKER, EnvironmentType.PODMAN})
_NON_CLOUD_HARBOR_ENVS = _LOCAL_HARBOR_ENVS | frozenset({EnvironmentType.APPLE_CONTAINER})
_ALLOWED_SET_KEYS = frozenset({"n_concurrent"})

_ACTIVE_DISK_GATE: ContextVar[DiskGate | None] = ContextVar("_ACTIVE_DISK_GATE", default=None)
_DEFAULT_DISK_GATES: dict[tuple[Path, int], DiskGate] = {}


@dataclass(frozen=True)
class AgentLimit:
    """Concurrency cap for one agent or one agent:model pair."""

    agent: str
    model: str | None = None
    limit: int = 1

    @property
    def key(self) -> LimitKey:
        return (self.agent, self.model)

    @property
    def label(self) -> str:
        return f"{self.agent}:{self.model}" if self.model else self.agent


@dataclass(frozen=True)
class BackendResources:
    """Measured CPU, memory, and optional free disk on a backend."""

    cpus: float
    memory_mb: int
    source: str
    free_disk_mb: int | None = None


@dataclass(frozen=True)
class TrialResources:
    """Per-trial resource reservation used when sizing concurrency."""

    cpus: float = DEFAULT_TRIAL_CPUS
    memory_mb: int = DEFAULT_TRIAL_MEMORY_MB
    storage_mb: int | None = None


@dataclass(frozen=True)
class ConcurrencyDecision:
    """Resolved concurrency count, mode, and optional user-facing explanation."""

    concurrent: int
    mode: Literal["default", "explicit", "auto"]
    reason: str
    message: str | None = None


DEFAULT_TRIAL_RESOURCES = TrialResources()


def canonical_agent_name(agent: str | None) -> str:
    """Normalize an agent name or Touchstone alias import path to its canonical identifier."""
    if not agent:
        return ""
    cleaned = agent.strip()
    return _ALIAS_BY_IMPORT_PATH.get(cleaned, cleaned)


def _parse_positive_int(raw: str, label: str) -> int:
    cleaned = raw.strip()
    if not cleaned.isascii() or not cleaned.isdigit():
        raise ValueError(f"{label} must be a positive integer, got {raw!r}.")
    value = int(cleaned)
    if value < 1:
        raise ValueError(f"{label} must be at least 1, got {raw!r}.")
    return value


def _split_limit_target(raw_target: str) -> tuple[str, str | None]:
    cleaned = raw_target.strip()
    if not cleaned or cleaned.endswith(":"):
        raise ValueError(f"Invalid --limit target {raw_target!r}: expected agent[:model]=N.")
    parts = cleaned.split(":")
    if len(parts) == 1:
        return canonical_agent_name(parts[0]), None
    if "." in parts[0] and parts[1].isidentifier():
        agent = canonical_agent_name(f"{parts[0].strip()}:{parts[1].strip()}")
        return agent, ":".join(parts[2:]).strip() or None
    agent = canonical_agent_name(parts[0])
    model = ":".join(parts[1:]).strip()
    if not agent or not model:
        raise ValueError(f"Invalid --limit target {raw_target!r}: expected agent[:model]=N.")
    return agent, model


def _normalize_agent_limit(entry: AgentLimit) -> AgentLimit:
    canon = canonical_agent_name(entry.agent)
    if not canon:
        raise ValueError("Agent limit must specify a non-empty agent name.")
    if isinstance(entry.limit, bool) or not isinstance(entry.limit, int) or entry.limit < 1:
        raise ValueError(f"Agent limit for {canon!r} must be an integer >= 1.")
    model = entry.model.strip() if entry.model and entry.model.strip() else None
    return AgentLimit(agent=canon, model=model, limit=entry.limit)


def parse_agent_limit(raw: str) -> AgentLimit:
    """Parse one ``--limit agent[:model]=N`` specification."""
    if "=" not in raw:
        raise ValueError(f"Invalid --limit {raw!r}: expected agent[:model]=N.")
    lhs, rhs = raw.rsplit("=", 1)
    agent, model = _split_limit_target(lhs)
    limit = _parse_positive_int(rhs, f"--limit for {lhs.strip()!r}")
    return AgentLimit(agent=agent, model=model, limit=limit)


def parse_agent_limits(raw_specs: Sequence[str]) -> tuple[AgentLimit, ...]:
    """Parse repeatable ``--limit`` specs and reject duplicates."""
    parsed = tuple(parse_agent_limit(item) for item in raw_specs)
    return validate_agent_limits(parsed)


def validate_agent_limits(limits: Sequence[AgentLimit]) -> tuple[AgentLimit, ...]:
    """Validate normalized ``AgentLimit`` entries and reject duplicate keys."""
    seen: set[LimitKey] = set()
    normalized: list[AgentLimit] = []
    for entry in limits:
        item = _normalize_agent_limit(entry)
        if item.key in seen:
            raise ValueError(f"Duplicate --limit for {item.label!r}.")
        seen.add(item.key)
        normalized.append(item)
    return tuple(normalized)


def parse_concurrent(raw: str | int | None) -> tuple[ConcurrentSpec, bool]:
    """Parse CLI ``--n-concurrent`` into ``(value, explicit)``."""
    if raw is None:
        return DEFAULT_CONCURRENT, False
    if isinstance(raw, bool):
        raise ValueError("--n-concurrent must be a positive integer or 'auto'.")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError("--n-concurrent must be at least 1.")
        return raw, True
    cleaned = raw.strip().lower()
    if cleaned == "auto":
        return "auto", False
    if cleaned.isascii() and cleaned.isdigit() and int(cleaned) >= 1:
        return int(cleaned), True
    raise ValueError("--n-concurrent must be a positive integer or 'auto'.")


def validate_concurrent_option(value: ConcurrentSpec) -> ConcurrentSpec:
    """Validate an ``EngineOptions.concurrent`` value (positive int or ``'auto'``)."""
    if value == "auto":
        return "auto"
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("--n-concurrent must be a positive integer or 'auto'.")
    return value


def _existing_ancestor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def free_disk_mb(path: Path) -> int | None:
    """Return free disk space in MiB for the filesystem holding ``path``, or ``None``."""
    try:
        return shutil.disk_usage(_existing_ancestor(path)).free // (1024 * 1024)
    except OSError:
        return None


def _default_disk_warn(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class DiskGate:
    """Pauses trial starts while free disk at ``path`` is below ``floor_mb``."""

    def __init__(
        self,
        path: Path,
        *,
        floor_mb: int = DISK_FLOOR_MB,
        poll_sec: float | None = None,
        on_wait: Callable[[str], None] | None = None,
        free_mb_fn: Callable[[Path], int | None] | None = None,
    ) -> None:
        if floor_mb < 0:
            raise ValueError("Disk floor must be non-negative.")
        self.path = path.resolve()
        self.floor_mb = floor_mb
        eff_poll = DEFAULT_DISK_POLL_SEC if poll_sec is None else poll_sec
        self._poll_sec = max(0.001, eff_poll)
        self._on_wait = on_wait
        self._free_mb_fn = free_mb_fn
        self._waiting = False
        self.last_free_mb: int | None = None

    @property
    def is_waiting(self) -> bool:
        return self._waiting

    def _read_free_mb(self) -> int | None:
        if self._free_mb_fn is not None:
            return self._free_mb_fn(self.path)
        return free_disk_mb(self.path)

    def _notify_low(self, free_mb: int) -> None:
        if self._waiting:
            return
        self._waiting = True
        msg = (
            f"Waiting for free disk in {self.path}: "
            f"{free_mb / 1024:.1f} GiB free, need at least {self.floor_mb / 1024:.1f} GiB."
        )
        emit = _default_disk_warn if self._on_wait is None else self._on_wait
        emit(msg)

    async def wait_if_low(self) -> None:
        """Wait until free disk at ``self.path`` reaches ``self.floor_mb``."""
        if self.floor_mb <= 0:
            return
        while True:
            free_mb = self._read_free_mb()
            self.last_free_mb = free_mb
            if free_mb is None or free_mb >= self.floor_mb:
                self._waiting = False
                return
            self._notify_low(free_mb)
            await asyncio.sleep(self._poll_sec)


@contextlib.contextmanager
def active_disk_gate(gate: DiskGate | None) -> Any:
    """Bind ``gate`` as the current task's active ``DiskGate`` so ``Harness.run`` reuses it."""
    if gate is None:
        yield
        return
    token = _ACTIVE_DISK_GATE.set(gate)
    try:
        yield
    finally:
        _ACTIVE_DISK_GATE.reset(token)


async def check_disk_floor(jobs_dir: Path, *, floor_mb: int = DISK_FLOOR_MB) -> None:
    """Wait until ``jobs_dir`` has at least ``floor_mb`` free MiB before starting a trial."""
    if (active := _ACTIVE_DISK_GATE.get()) is not None:
        await active.wait_if_low()
        return
    key = (jobs_dir.resolve(), floor_mb)
    gate = _DEFAULT_DISK_GATES.get(key)
    if gate is None:
        gate = DiskGate(jobs_dir, floor_mb=floor_mb)
        _DEFAULT_DISK_GATES[key] = gate
    await gate.wait_if_low()


def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) and num > 0 else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _task_env_table(path: Path) -> Mapping[str, Any]:
    toml_path = path if path.is_file() else (path / "task.toml")
    if not toml_path.is_file():
        return {}
    try:
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    env_tbl = data.get("environment")
    return env_tbl if isinstance(env_tbl, Mapping) else {}


def _max_optional(current: Any, candidate: Any) -> Any:
    if candidate is None:
        return current
    return candidate if current is None else max(current, candidate)


def read_trial_resources(paths: Sequence[Path | None]) -> TrialResources:
    """Read declared ``[environment]`` resources from task directories, defaulting safely."""
    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    for path in paths:
        if path is None:
            continue
        env_tbl = _task_env_table(path)
        cpus = _max_optional(cpus, _positive_float(env_tbl.get("cpus")))
        memory_mb = _max_optional(memory_mb, _positive_int(env_tbl.get("memory_mb")))
        storage_mb = _max_optional(storage_mb, _positive_int(env_tbl.get("storage_mb")))
    return TrialResources(
        cpus=cpus if cpus is not None else DEFAULT_TRIAL_CPUS,
        memory_mb=memory_mb if memory_mb is not None else DEFAULT_TRIAL_MEMORY_MB,
        storage_mb=storage_mb,
    )


def capacity_for_resources(
    resources: BackendResources,
    trial: TrialResources = DEFAULT_TRIAL_RESOURCES,
    *,
    disk_floor_mb: int = DISK_FLOOR_MB,
) -> int:
    """Compute how many trials fit in ``resources`` given per-trial ``trial`` reservations."""
    by_cpu = int(resources.cpus // trial.cpus)
    by_mem = resources.memory_mb // trial.memory_mb
    fits = min(by_cpu, by_mem)
    if trial.storage_mb is not None and resources.free_disk_mb is not None:
        usable = max(0, resources.free_disk_mb - disk_floor_mb)
        fits = min(fits, usable // trial.storage_mb)
    return max(1, fits)


def _parse_cpu_mem_tokens(line: str) -> tuple[float, int] | None:
    cleaned = line.strip()
    if cleaned.startswith("DOCKER="):
        cleaned = cleaned.removeprefix("DOCKER=").strip()
    parts = cleaned.split()
    if len(parts) != 2:
        return None
    try:
        cpus = float(parts[0])
        mem_bytes = int(parts[1])
    except ValueError:
        return None
    if not math.isfinite(cpus) or cpus <= 0 or mem_bytes < 1024 * 1024:
        return None
    return cpus, mem_bytes // (1024 * 1024)


def _parse_disk_line(line: str) -> int | None:
    if not line.startswith("DISK="):
        return None
    raw_kb = line.removeprefix("DISK=").strip()
    return int(raw_kb) // 1024 if raw_kb.isdigit() else None


def _parse_probe_stdout(stdout: str) -> tuple[float, int, int | None] | None:
    cpu_mem: tuple[float, int] | None = None
    disk_mb: int | None = None
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if (parsed_disk := _parse_disk_line(line)) is not None:
            disk_mb = parsed_disk
        elif cpu_mem is None and line:
            cpu_mem = _parse_cpu_mem_tokens(line)
    if cpu_mem is None:
        return None
    return cpu_mem[0], cpu_mem[1], disk_mb


def _is_local_container_backend(backend: Backend) -> bool:
    if isinstance(backend, LocalBackend):
        return True
    return isinstance(backend, HarborBackend) and backend.env_type in _LOCAL_HARBOR_ENVS


def _probe_local_docker(
    backend: LocalBackend, jobs_dir: Path | None
) -> BackendResources | None:
    from .backends import local as local_mod

    runner = local_mod.run_subprocess if backend._runner is None else backend._runner
    env = env_with_docker_host(backend.docker_host)
    res = runner(
        ["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
        env=env,
        timeout=10,
    )
    if res.returncode != 0:
        return None
    parsed = _parse_probe_stdout(res.stdout)
    if parsed is None:
        return None
    disk_mb = free_disk_mb(jobs_dir) if jobs_dir is not None else None
    return BackendResources(parsed[0], parsed[1], "local Docker", disk_mb)


def _probe_harbor_local(
    backend: HarborBackend, jobs_dir: Path | None
) -> BackendResources | None:
    fmt = (
        "{{.Host.CPUs}} {{.Host.MemTotal}}"
        if backend.env_type == EnvironmentType.PODMAN
        else "{{.NCPU}} {{.MemTotal}}"
    )
    res = backend._runner([backend.env_type.value, "info", "--format", fmt], timeout=10)
    if res.returncode != 0:
        return None
    parsed = _parse_probe_stdout(res.stdout)
    if parsed is None:
        return None
    disk_mb = free_disk_mb(jobs_dir) if jobs_dir is not None else None
    return BackendResources(parsed[0], parsed[1], f"local {backend.env_type.value}", disk_mb)


def _probe_ssh_docker(backend: RemoteSSHBackend) -> BackendResources | None:
    parts = [_REMOTE_PATH_EXPORT]
    if backend.docker_host:
        parts.append(f"export DOCKER_HOST={shlex.quote(backend.docker_host)}")
    parts.extend([
        "docker info --format 'DOCKER={{.NCPU}} {{.MemTotal}}'",
        'df -Pk "${HOME:-/}" 2>/dev/null | awk \'NR==2 {print "DISK=" $4}\' || true',
    ])
    res = backend._runner(backend._ssh_cmd("; ".join(parts)), timeout=15)
    if res.returncode != 0:
        return None
    parsed = _parse_probe_stdout(res.stdout)
    if parsed is None:
        return None
    return BackendResources(parsed[0], parsed[1], f"{backend.name} Docker", parsed[2])


def probe_backend_resources(
    backend: Backend, *, jobs_dir: Path | None = None
) -> BackendResources | None:
    """Probe CPU, memory, and free disk from ``backend``, or ``None`` if unavailable."""
    if isinstance(backend, LocalBackend):
        return _probe_local_docker(backend, jobs_dir)
    if isinstance(backend, HarborBackend) and backend.env_type in _LOCAL_HARBOR_ENVS:
        return _probe_harbor_local(backend, jobs_dir)
    if isinstance(backend, RemoteSSHBackend):
        return _probe_ssh_docker(backend)
    return None


def cloud_auto_concurrency(backend: Backend) -> tuple[int, str] | None:
    """Return ``(concurrency, reason)`` for cloud Harbor backends, or ``None``."""
    if not isinstance(backend, HarborBackend) or backend.env_type in _NON_CLOUD_HARBOR_ENVS:
        return None
    if (
        backend.env_type == EnvironmentType.EC2
        and backend._env_kwargs.get("launch_mode", "ephemeral") == "attach"
    ):
        return 1, "ec2 attach mode supports 1 concurrent trial"
    fixed = CLOUD_AUTO_CONCURRENT.get(backend.name, DEFAULT_CLOUD_AUTO_CONCURRENT)
    return fixed, f"fixed cloud default for {backend.name}"


def _format_resources(resources: BackendResources) -> str:
    mem_gib = resources.memory_mb / 1024
    return f"{resources.source} has {resources.cpus:g} CPUs, {mem_gib:.1f} GiB RAM"


def _format_trial_reservation(trial: TrialResources) -> str:
    base = f"{trial.cpus:g} CPU / {trial.memory_mb / 1024:.1f} GiB per trial"
    if trial.storage_mb is None:
        return base
    return f"{base}, {trial.storage_mb / 1024:.1f} GiB storage"


def _resolve_auto_concurrency(
    backend: Backend,
    *,
    jobs_dir: Path | None,
    task_paths: Sequence[Path | None],
    disk_floor_mb: int,
) -> ConcurrencyDecision:
    if (cloud := cloud_auto_concurrency(backend)) is not None:
        count, reason = cloud
        msg = f"Concurrency: {count} (auto: {reason})"
        return ConcurrencyDecision(count, "auto", reason, message=msg)
    resources = probe_backend_resources(backend, jobs_dir=jobs_dir)
    if resources is None:
        reason = f"could not detect {backend.name} CPU/memory; using default {DEFAULT_CONCURRENT}"
        msg = f"Concurrency: {DEFAULT_CONCURRENT} (auto: {reason})"
        return ConcurrencyDecision(DEFAULT_CONCURRENT, "auto", reason, message=msg)
    trial = read_trial_resources(task_paths)
    count = capacity_for_resources(resources, trial, disk_floor_mb=disk_floor_mb)
    reason = f"{_format_resources(resources)}; {_format_trial_reservation(trial)}"
    msg = f"Concurrency: {count} (auto: {reason})"
    return ConcurrencyDecision(count, "auto", reason, message=msg)


def _resolve_default_concurrency(
    backend: Backend,
    *,
    jobs_dir: Path | None,
    task_paths: Sequence[Path | None],
    disk_floor_mb: int,
) -> ConcurrencyDecision:
    if not _is_local_container_backend(backend):
        return ConcurrencyDecision(DEFAULT_CONCURRENT, "default", "default concurrency 4")
    resources = probe_backend_resources(backend, jobs_dir=jobs_dir)
    if resources is None:
        return ConcurrencyDecision(DEFAULT_CONCURRENT, "default", "default concurrency 4")
    trial = read_trial_resources(task_paths)
    fits = capacity_for_resources(resources, trial, disk_floor_mb=disk_floor_mb)
    if fits < DEFAULT_CONCURRENT:
        reason = f"lowered from default {DEFAULT_CONCURRENT}: {_format_resources(resources)}"
        msg = f"Concurrency: {fits} ({reason})"
        return ConcurrencyDecision(fits, "default", reason, message=msg)
    return ConcurrencyDecision(DEFAULT_CONCURRENT, "default", "default concurrency 4")


def resolve_concurrency(
    concurrent: ConcurrentSpec = DEFAULT_CONCURRENT,
    *,
    backend: Backend,
    explicit: bool = False,
    jobs_dir: Path | None = None,
    task_paths: Sequence[Path | None] = (),
    disk_floor_mb: int = DISK_FLOOR_MB,
) -> ConcurrencyDecision:
    """Resolve effective concurrency for default, explicit, or ``'auto'`` modes."""
    validated = validate_concurrent_option(concurrent)
    if validated == "auto":
        return _resolve_auto_concurrency(
            backend, jobs_dir=jobs_dir, task_paths=task_paths, disk_floor_mb=disk_floor_mb
        )
    if explicit or validated != DEFAULT_CONCURRENT:
        return ConcurrencyDecision(validated, "explicit", f"explicit --n-concurrent {validated}")
    return _resolve_default_concurrency(
        backend, jobs_dir=jobs_dir, task_paths=task_paths, disk_floor_mb=disk_floor_mb
    )


def build_slot_pool(
    capacity: int,
    *,
    limits: Sequence[AgentLimit] = (),
    jobs_dir: Path | None = None,
    floor_mb: int = DISK_FLOOR_MB,
    on_event: Callable[[str], None] | None = None,
) -> SlotPool:
    """Create a ``SlotPool`` wired with per-agent limits and a ``DiskGate``."""
    from .modes.pool import SlotPool

    disk_gate = DiskGate(jobs_dir, floor_mb=floor_mb, on_wait=on_event) if jobs_dir else None
    return SlotPool(capacity, limits=limits, disk_gate=disk_gate)


def parse_set_assignments(items: Sequence[str]) -> dict[str, int]:
    """Parse ``KEY=VALUE`` assignments for ``touchstone set``."""
    if not items:
        raise ValueError("Pass at least one KEY=VALUE setting (e.g. n_concurrent=8).")
    parsed: dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Invalid setting {raw!r}: expected KEY=VALUE (e.g. n_concurrent=8).")
        key, value = raw.split("=", 1)
        clean_key = key.strip()
        if clean_key not in _ALLOWED_SET_KEYS:
            allowed = ", ".join(sorted(_ALLOWED_SET_KEYS))
            raise ValueError(f"Unknown setting {clean_key!r}. Allowed settings: {allowed}.")
        if clean_key in parsed:
            raise ValueError(f"Duplicate setting {clean_key!r}.")
        parsed[clean_key] = _parse_positive_int(value, clean_key)
    return parsed


def write_control(run_dir: Path, *, n_concurrent: int) -> Path:
    """Atomically write ``control.json`` inside ``run_dir``."""
    if isinstance(n_concurrent, bool) or not isinstance(n_concurrent, int) or n_concurrent < 1:
        raise ValueError("n_concurrent must be an integer >= 1.")
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / CONTROL_FILENAME
    payload = {
        "version": 1,
        "n_concurrent": n_concurrent,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    raw = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".control-", suffix=".tmp", dir=run_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(raw)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target


def read_control(run_dir: Path) -> dict[str, Any] | None:
    """Read and validate ``control.json`` from ``run_dir``, or return ``None``."""
    target = run_dir / CONTROL_FILENAME
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    raw_conc = data.get("n_concurrent")
    if isinstance(raw_conc, bool) or not isinstance(raw_conc, int) or raw_conc < 1:
        return None
    return data


def _read_control_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


async def _apply_control_update(
    run_dir: Path,
    pool: SlotPool,
    on_event: Callable[[str], None] | None,
) -> None:
    data = read_control(run_dir)
    if data is None:
        return
    new_cap = int(data["n_concurrent"])
    old_cap = await pool.resize(new_cap)
    if old_cap != new_cap and on_event is not None:
        on_event(f"Concurrency resized: {old_cap} -> {new_cap}")


async def _poll_control_file(
    control_path: Path,
    pool: SlotPool,
    *,
    poll_sec: float,
    on_event: Callable[[str], None] | None,
) -> None:
    last_raw = _read_control_bytes(control_path)
    while True:
        await asyncio.sleep(poll_sec)
        current_raw = _read_control_bytes(control_path)
        if current_raw is not None and current_raw != last_raw:
            last_raw = current_raw
            await _apply_control_update(control_path.parent, pool, on_event)


def prepare_pool_for_run(
    concurrent: ConcurrentSpec,
    *,
    backend: Backend,
    explicit: bool = False,
    limits: Sequence[AgentLimit] = (),
    jobs_dir: Path | None = None,
    task_paths: Sequence[Path | None] = (),
    floor_mb: int = DISK_FLOOR_MB,
    on_event: Callable[[str], None] | None = None,
) -> tuple[int, SlotPool]:
    """Resolve concurrency, emit any sizing message, and build the run's ``SlotPool``."""
    decision = resolve_concurrency(
        concurrent,
        backend=backend,
        explicit=explicit,
        jobs_dir=jobs_dir,
        task_paths=task_paths,
        disk_floor_mb=floor_mb,
    )
    if decision.message and on_event is not None:
        on_event(decision.message)
    pool = build_slot_pool(
        decision.concurrent,
        limits=limits,
        jobs_dir=jobs_dir,
        floor_mb=floor_mb,
        on_event=on_event,
    )
    return decision.concurrent, pool


@contextlib.asynccontextmanager
async def watch_run_control(
    out_dir: Path,
    pool: SlotPool,
    *,
    poll_sec: float | None = None,
    on_event: Callable[[str], None] | None = None,
) -> AsyncIterator[None]:
    """Watch ``out_dir/.touchstone/control.json`` and apply live ``SlotPool.resize()``."""
    control_path = out_dir / ".touchstone" / CONTROL_FILENAME
    eff_poll = DEFAULT_CONTROL_POLL_SEC if poll_sec is None else poll_sec
    task = asyncio.create_task(
        _poll_control_file(control_path, pool, poll_sec=max(0.005, eff_poll), on_event=on_event)
    )
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
