"""Remote Docker host execution backend over SSH + rsync."""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import shlex
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harbor.agents.agent_auth_resolution import PROVIDERS, provider_aliases
from harbor.agents.factory import AgentFactory
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult
from harbor.models.task.id import LocalTaskId
from harbor.models.trial.config import AgentConfig, ServiceVolumeConfig, TaskConfig
from harbor.models.trial.result import TrialResult

from touchstone.backends.base import (
    CommandResult,
    CommandRunner,
    normalize_arch,
    run_subprocess,
)

DEFAULT_REMOTE_ROOT = "~/touchstone-runs"
_AGY_HOST_IMPORT_PATH = "touchstone.agents.agy_host:AgyHost"
_REMOTE_PATH_EXPORT = 'export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"'
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_AGENT_DEFAULT_PROVIDER: dict[str, str] = {
    "claude-code": "anthropic",
    "codex": "openai",
    "gemini-cli": "gemini",
}
_MODEL_PREFIX_PROVIDER: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("gemini", "gemini"),
    ("deepseek", "deepseek"),
)
_SRC_EXCLUDES = (".git", ".venv", "__pycache__", "jobs", ".touchstone", "*.pyc")
_RSYNC_BATCH_SIZE = 200


def _installed_harbor_version() -> str:
    try:
        return importlib.metadata.version("harbor")
    except importlib.metadata.PackageNotFoundError:
        return "0.28.0"


DEFAULT_HARBOR_VERSION = _installed_harbor_version()


def _canonical_provider(provider: str | None) -> str | None:
    if not provider:
        return None
    cleaned = provider.strip().lower()
    return provider_aliases().get(cleaned, cleaned)


def _infer_provider(agent: AgentConfig) -> str | None:
    model = (agent.model_name or "").strip()
    if "/" in model:
        return _canonical_provider(model.split("/", 1)[0])
    lower_model = model.lower()
    for prefix, provider in _MODEL_PREFIX_PROVIDER:
        if lower_model.startswith(prefix):
            return provider
    return _canonical_provider(_AGENT_DEFAULT_PROVIDER.get((agent.name or "").lower()))


def _connection_env_names(conn: Any) -> set[str]:
    names: set[str] = set()
    if conn.api_key_source_name:
        names.add(conn.api_key_source_name)
    if conn.base_url_source_name:
        names.add(conn.base_url_source_name)
    provider = _canonical_provider(conn.provider)
    access = PROVIDERS.get(provider) if provider else None
    if access is not None:
        names.update(access.extra_env_names)
    return names


def _resolve_harbor_agent_env_names(
    agent: AgentConfig,
    env: Mapping[str, str],
) -> set[str] | None:
    if not agent.name:
        return None
    try:
        agent_cls = AgentFactory.get_agent_class(agent.name)
    except Exception:
        return None
    if getattr(agent_cls, "MODEL_CONNECTION", None) is None:
        return set()

    def _lookup(*names: str) -> tuple[str, str] | None:
        return next(((name, env[name]) for name in names if env.get(name)), None)

    try:
        conn = agent_cls.resolve_model_connection_config(
            agent.model_name,
            _lookup,
            skip_model_parsing=agent.skip_model_parsing,
            explicit_env=agent.env or None,
            base_url=agent.base_url,
            model_api_key_name=agent.model_api_key_name,
            model_api_format=agent.model_api_format,
        )
    except Exception:
        return None
    return _connection_env_names(conn)


def _fallback_agent_env_names(agent: AgentConfig) -> set[str]:
    names: set[str] = set()
    if agent.model_api_key_name:
        names.add(agent.model_api_key_name)
    provider = _infer_provider(agent)
    access = PROVIDERS.get(provider) if provider else None
    if access is not None:
        names.update(access.api_key_candidate_names)
        names.update(access.base_url_candidate_names)
        names.update(access.extra_env_names)
    return names


def _agent_env_names(agent: AgentConfig, env: Mapping[str, str]) -> set[str]:
    resolved = _resolve_harbor_agent_env_names(agent, env)
    if resolved is not None:
        if agent.model_api_key_name:
            resolved.add(agent.model_api_key_name)
        return resolved
    return _fallback_agent_env_names(agent)


def _validated_env_value(key: str, env: Mapping[str, str]) -> str | None:
    if not _ENV_NAME_RE.match(key):
        raise ValueError(f"Invalid environment variable name to forward: {key!r}")
    value = env.get(key)
    if not value:
        return None
    if "\n" in value or "\r" in value:
        raise ValueError(f"Cannot forward multiline environment variable {key!r} over stdin")
    return value


def resolve_forwarded_env(
    agents: list[AgentConfig],
    extra_names: tuple[str, ...] = (),
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Collect only the environment variables needed by ``agents`` and ``extra_names``."""
    env = os.environ if environ is None else environ
    wanted: set[str] = set(extra_names)
    for agent in agents:
        wanted.update(_agent_env_names(agent, env))

    forwarded: dict[str, str] = {}
    for key in sorted(wanted):
        value = _validated_env_value(key, env)
        if value is not None:
            forwarded[key] = value
    return forwarded


def _parse_probe_output(stdout: str) -> tuple[str | None, str | None]:
    remote_home: str | None = None
    remote_arch: str | None = None
    for line in stdout.splitlines():
        if line.startswith("HOME="):
            remote_home = line.removeprefix("HOME=").strip() or None
        elif line.startswith("ARCH="):
            remote_arch = line.removeprefix("ARCH=").strip() or None
    return remote_home, remote_arch


def _parse_host_list(raw_hosts: Any) -> tuple[str, ...]:
    if not isinstance(raw_hosts, (list, tuple)) or not raw_hosts:
        raise ValueError("[backend.ssh].hosts must be a non-empty list of host strings")
    cleaned: list[str] = []
    for item in raw_hosts:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("[backend.ssh].hosts entries must be non-empty strings")
        cleaned.append(item.strip())
    return tuple(dict.fromkeys(cleaned))


def _parse_hosts(opts: dict[str, Any]) -> tuple[str, ...]:
    raw_host = opts.pop("host", None)
    raw_hosts = opts.pop("hosts", None)
    if raw_host is not None and raw_hosts is not None:
        raise ValueError("[backend.ssh] accepts either 'host' or 'hosts', not both")
    if raw_hosts is not None:
        return _parse_host_list(raw_hosts)
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise ValueError("[backend.ssh] requires a non-empty 'host' or 'hosts'")
    return (raw_host.strip(),)


def _validate_remote_root(remote_root: str) -> str:
    cleaned = remote_root.rstrip("/") or "/"
    if cleaned.startswith("~") and cleaned != "~" and not cleaned.startswith("~/"):
        raise ValueError(
            "[backend.ssh] remote_root only supports absolute paths, '~', or '~/...': "
            f"{remote_root!r}"
        )
    return cleaned


def _remap_trial_result(
    trial: TrialResult,
    trial_dir: Path,
    task_map: Mapping[str, Path],
) -> TrialResult:
    updated = trial.model_copy(deep=True)
    if updated.config.task.path is not None:
        remote_key = str(updated.config.task.path).rstrip("/")
        if remote_key in task_map:
            updated.config.task.path = task_map[remote_key]
    if isinstance(updated.task_id, LocalTaskId):
        remote_key = str(updated.task_id.path).rstrip("/")
        if remote_key in task_map:
            updated.task_id = LocalTaskId(path=task_map[remote_key])
    updated.trial_uri = trial_dir.resolve().as_uri()
    return updated


def _validate_job_name(job_name: str) -> None:
    if not job_name or "/" in job_name or "\\" in job_name or ".." in job_name:
        raise ValueError(f"Unsafe job_name for remote SSH staging: {job_name!r}")


class RemoteSSHBackend:
    """Runs Harbor jobs on one or more remote Docker hosts via SSH + rsync."""

    def __init__(
        self,
        options: Mapping[str, Any] | None = None,
        *,
        runner: CommandRunner = run_subprocess,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        opts = dict(options or {})
        self.hosts: tuple[str, ...] = _parse_hosts(opts)
        self.host: str = self.hosts[0]
        self.name: str = (
            f"ssh:{self.hosts[0]}" if len(self.hosts) == 1 else f"ssh:{len(self.hosts)}-hosts"
        )
        self.remote_root: str = _validate_remote_root(
            str(opts.pop("remote_root", DEFAULT_REMOTE_ROOT))
        )
        self.docker_host: str | None = opts.pop("docker_host", None)
        self.forward_env: tuple[str, ...] = tuple(opts.pop("forward_env", ()))
        self.ssh_options: tuple[str, ...] = tuple(opts.pop("ssh_options", ()))
        self.delete: bool | None = opts.pop("delete", None)
        self.keep_remote_on_error: bool = bool(opts.pop("keep_remote_on_error", False))
        self.harbor_version: str = str(opts.pop("harbor_version", DEFAULT_HARBOR_VERSION))
        raw_arch = opts.pop("arch", None)
        self._arch_override: str | None = normalize_arch(raw_arch) if raw_arch else None
        if opts:
            unknown = ", ".join(sorted(opts))
            raise ValueError(f"Unknown option(s) in [backend.ssh]: {unknown}")

        self._runner = runner
        self._environ = environ
        self._remote_homes: dict[str, str] = {}
        self._detected_arch: str | None = None
        self._pool_lock = threading.Lock()
        self._in_flight: dict[str, int] = {h: 0 for h in self.hosts}
        self._rr_cursor = 0

    def _acquire_host(self) -> str:
        with self._pool_lock:
            min_load = min(self._in_flight.values())
            count = len(self.hosts)
            for offset in range(count):
                idx = (self._rr_cursor + offset) % count
                candidate = self.hosts[idx]
                if self._in_flight[candidate] == min_load:
                    self._in_flight[candidate] += 1
                    self._rr_cursor = (idx + 1) % count
                    return candidate
        return self.hosts[0]

    def _release_host(self, host: str) -> None:
        with self._pool_lock:
            self._in_flight[host] = max(0, self._in_flight[host] - 1)

    def _ssh_prefix(self) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            *self.ssh_options,
        ]

    def _ssh_cmd(self, host: str, remote_script: str) -> list[str]:
        return [*self._ssh_prefix(), host, remote_script]

    def _rsync_cmd(
        self,
        sources: list[str],
        dest: str,
        *,
        excludes: tuple[str, ...] = (),
    ) -> list[str]:
        cmd = ["rsync", "-az", "-e", shlex.join(self._ssh_prefix())]
        for pattern in excludes:
            cmd.extend(["--exclude", pattern])
        cmd.extend(sources)
        cmd.append(dest)
        return cmd

    def _run_checked(
        self,
        host: str,
        cmd: list[str],
        label: str,
        *,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        res = self._runner(cmd, stdin=stdin, timeout=timeout)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            raise RuntimeError(f"{label} failed on {host}: {detail}")
        return res

    def _docker_host_export(self) -> str:
        if not self.docker_host:
            return ""
        return f"export DOCKER_HOST={shlex.quote(self.docker_host)}"

    def _probe_host(self, host: str) -> str:
        parts = [_REMOTE_PATH_EXPORT]
        if docker_export := self._docker_host_export():
            parts.append(docker_export)
        parts.extend(
            [
                'printf "HOME=%s\\n" "$HOME"',
                "arch=$(docker info --format '{{.OSType}}/{{.Architecture}}') || exit 2",
                'printf "ARCH=%s\\n" "$arch"',
                "command -v uvx >/dev/null 2>&1 || { echo 'uvx not found on PATH' >&2; exit 127; }",
                (
                    "command -v rsync >/dev/null 2>&1 "
                    "|| { echo 'rsync not found on PATH' >&2; exit 127; }"
                ),
            ]
        )
        res = self._run_checked(
            host,
            self._ssh_cmd(host, "; ".join(parts)),
            "SSH preflight",
            timeout=20,
        )
        remote_home, remote_arch = _parse_probe_output(res.stdout)
        if not remote_arch:
            raise RuntimeError(f"SSH preflight on {host} did not report Docker architecture")
        if remote_home:
            self._remote_homes[host] = remote_home
        return normalize_arch(remote_arch)

    def preflight(self) -> None:
        first_arch: str | None = None
        for host in self.hosts:
            host_arch = self._probe_host(host)
            if first_arch is None:
                first_arch = host_arch
            elif host_arch != first_arch:
                raise RuntimeError(
                    "SSH host pool has mixed Docker architectures: "
                    f"{self.hosts[0]}={first_arch}, {host}={host_arch}"
                )
        self._detected_arch = first_arch

    def arch(self) -> str:
        if self._arch_override is not None:
            return self._arch_override
        if self._detected_arch is None:
            self._detected_arch = self._probe_host(self.hosts[0])
        return self._detected_arch

    def _resolved_remote_root(self, host: str) -> str:
        if not self.remote_root.startswith("~"):
            return self.remote_root
        remote_home = self._remote_homes.get(host)
        if remote_home is None:
            self._probe_host(host)
            remote_home = self._remote_homes.get(host)
        if not remote_home:
            raise RuntimeError(f"Could not resolve remote $HOME on {host}")
        if self.remote_root == "~":
            return remote_home
        return f"{remote_home}/{self.remote_root[2:]}"

    def _needs_touchstone_src(self, config: JobConfig) -> bool:
        return any((agent.import_path or "").startswith("touchstone.") for agent in config.agents)

    def _needs_agy(self, config: JobConfig) -> bool:
        return any((agent.import_path or "") == _AGY_HOST_IMPORT_PATH for agent in config.agents)

    def _stage_touchstone_src(self, host: str, run_dir: str) -> str:
        repo_root = Path(__file__).resolve().parents[2]
        remote_src = f"{run_dir}/touchstone-src"
        self._run_checked(
            host,
            self._ssh_cmd(host, f"mkdir -p {shlex.quote(remote_src)}"),
            "Create remote touchstone-src dir",
            timeout=20,
        )
        self._run_checked(
            host,
            self._rsync_cmd(
                [f"{repo_root}/"],
                f"{host}:{remote_src}/",
                excludes=_SRC_EXCLUDES,
            ),
            "Sync touchstone source",
        )
        return remote_src

    def _resolve_local_tasks(
        self,
        tasks: list[TaskConfig],
    ) -> list[tuple[int, TaskConfig, Path | None]]:
        resolved: list[tuple[int, TaskConfig, Path | None]] = []
        for idx, task_cfg in enumerate(tasks):
            if task_cfg.path is None:
                resolved.append((idx, task_cfg, None))
                continue
            local_path = Path(task_cfg.path).resolve()
            if not local_path.exists():
                raise FileNotFoundError(f"Task path not found: {local_path}")
            if not local_path.name:
                raise ValueError(f"Task path has no directory name: {local_path}")
            resolved.append((idx, task_cfg, local_path))
        return resolved

    def _stage_unique_tasks(
        self,
        host: str,
        local_paths: list[Path],
        run_dir: str,
    ) -> None:
        for start in range(0, len(local_paths), _RSYNC_BATCH_SIZE):
            batch = [str(p) for p in local_paths[start : start + _RSYNC_BATCH_SIZE]]
            self._run_checked(
                host,
                self._rsync_cmd(batch, f"{host}:{run_dir}/inputs/tasks/"),
                f"Upload {len(batch)} task(s)",
            )

    def _stage_indexed_tasks(
        self,
        host: str,
        indexed: list[tuple[int, Path]],
        run_dir: str,
    ) -> None:
        parents = " ".join(shlex.quote(f"{run_dir}/inputs/tasks/{idx:03d}") for idx, _ in indexed)
        self._run_checked(
            host,
            self._ssh_cmd(host, f"mkdir -p {parents}"),
            "Create remote task dirs",
            timeout=20,
        )
        for idx, local_path in indexed:
            remote_dir = f"{run_dir}/inputs/tasks/{idx:03d}/{local_path.name}"
            self._run_checked(
                host,
                self._rsync_cmd([f"{local_path}/"], f"{host}:{remote_dir}/"),
                f"Upload task {local_path.name}",
            )

    def _stage_tasks(
        self,
        host: str,
        tasks: list[TaskConfig],
        run_dir: str,
    ) -> tuple[list[TaskConfig], dict[str, Path]]:
        resolved = self._resolve_local_tasks(tasks)
        local_entries = [(idx, p) for idx, _, p in resolved if p is not None]
        names = [p.name for _, p in local_entries]
        all_unique = len(set(names)) == len(names)

        if local_entries and all_unique:
            self._stage_unique_tasks(host, [p for _, p in local_entries], run_dir)
        elif local_entries:
            self._stage_indexed_tasks(host, local_entries, run_dir)

        remote_tasks: list[TaskConfig] = []
        task_map: dict[str, Path] = {}
        for idx, task_cfg, local_path in resolved:
            if local_path is None:
                remote_tasks.append(task_cfg.model_copy(deep=True))
                continue
            remote_dir = (
                f"{run_dir}/inputs/tasks/{local_path.name}"
                if all_unique
                else f"{run_dir}/inputs/tasks/{idx:03d}/{local_path.name}"
            )
            task_map[remote_dir] = local_path
            remote_tasks.append(task_cfg.model_copy(update={"path": Path(remote_dir)}))
        return remote_tasks, task_map

    def _stage_one_mount(
        self,
        host: str,
        idx: int,
        mount: ServiceVolumeConfig,
        run_dir: str,
    ) -> ServiceVolumeConfig:
        if mount.get("type", "bind") != "bind":
            return dict(mount)  # type: ignore[return-value]
        local_src = Path(mount["source"]).resolve()
        if not local_src.exists():
            raise FileNotFoundError(f"Mount source not found: {local_src}")
        remote_parent = f"{run_dir}/inputs/mounts/{idx:03d}"
        self._run_checked(
            host,
            self._ssh_cmd(host, f"mkdir -p {shlex.quote(remote_parent)}"),
            "Create remote mount dir",
            timeout=20,
        )
        remote_src = f"{remote_parent}/{local_src.name}"
        if local_src.is_dir():
            self._run_checked(
                host,
                self._rsync_cmd([f"{local_src}/"], f"{host}:{remote_src}/"),
                f"Upload mount directory {local_src.name}",
            )
            return {**mount, "source": remote_src}
        self._run_checked(
            host,
            self._rsync_cmd([str(local_src)], f"{host}:{remote_src}"),
            f"Upload mount file {local_src.name}",
        )
        return {**mount, "source": remote_src}

    def _stage_mounts(
        self,
        host: str,
        mounts: list[ServiceVolumeConfig] | None,
        run_dir: str,
    ) -> list[ServiceVolumeConfig] | None:
        if not mounts:
            return None
        return [
            self._stage_one_mount(host, idx, mount, run_dir)
            for idx, mount in enumerate(mounts)
        ]

    def _build_remote_config(
        self,
        config: JobConfig,
        run_dir: str,
        remote_tasks: list[TaskConfig],
        remote_mounts: list[ServiceVolumeConfig] | None,
    ) -> JobConfig:
        remote_cfg = config.model_copy(deep=True)
        remote_cfg.jobs_dir = Path(f"{run_dir}/jobs")
        remote_cfg.tasks = remote_tasks
        env_updates: dict[str, Any] = {
            "type": EnvironmentType.DOCKER,
            "import_path": None,
            "mounts": remote_mounts,
        }
        if self.delete is not None:
            env_updates["delete"] = self.delete
        remote_cfg.environment = remote_cfg.environment.model_copy(update=env_updates)
        return remote_cfg

    def _build_remote_harbor_script(
        self,
        config_path: str,
        forwarded_keys: list[str],
        touchstone_src: str | None,
        *,
        pid_file: str,
        require_agy: bool = False,
    ) -> str:
        lines = ["set -e", _REMOTE_PATH_EXPORT]
        if docker_export := self._docker_host_export():
            lines.append(docker_export)
        if require_agy:
            lines.append(
                'command -v agy >/dev/null 2>&1 || [ -x "$HOME/.local/bin/agy" ] '
                "|| { echo 'agy CLI not found on remote host' >&2; exit 127; }"
            )
        for key in forwarded_keys:
            lines.append(f'IFS= read -r _tsk && export {key}="$_tsk"')
        if forwarded_keys:
            lines.append("unset _tsk")
        lines.append(f"printf '%s\\n' \"$$\" > {shlex.quote(pid_file)}")
        uvx_cmd = ["uvx", "--from", f"harbor=={self.harbor_version}"]
        if touchstone_src is not None:
            uvx_cmd.extend(["--with", touchstone_src])
        uvx_cmd.extend(["harbor", "run", "--config", config_path, "-y"])
        lines.append(f"exec {shlex.join(uvx_cmd)} </dev/null")
        return "\n".join(lines)

    def _try_pull_logs(
        self,
        host: str,
        local_jobs_dir: Path,
        job_name: str,
        run_dir: str,
    ) -> Path | None:
        local_job_dir = Path(local_jobs_dir).resolve() / job_name
        local_job_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = self._runner(
                self._rsync_cmd([f"{host}:{run_dir}/jobs/{job_name}/"], f"{local_job_dir}/")
            )
            return local_job_dir if res.returncode == 0 else None
        except Exception:
            return None

    def _pull_and_remap(
        self,
        host: str,
        local_jobs_dir: Path,
        job_name: str,
        run_dir: str,
        task_map: Mapping[str, Path],
    ) -> tuple[Path, JobResult]:
        local_job_dir = Path(local_jobs_dir).resolve() / job_name
        local_job_dir.mkdir(parents=True, exist_ok=True)
        self._run_checked(
            host,
            self._rsync_cmd([f"{host}:{run_dir}/jobs/{job_name}/"], f"{local_job_dir}/"),
            "Pull remote job results",
        )
        result_file = local_job_dir / "result.json"
        if not result_file.is_file():
            raise RuntimeError(f"Remote job did not produce {result_file}")
        job_result = JobResult.model_validate_json(result_file.read_text(encoding="utf-8"))
        trials: list[TrialResult] = []
        for child in sorted(local_job_dir.iterdir()):
            trial_file = child / "result.json"
            if child.is_dir() and trial_file.is_file():
                trial = TrialResult.model_validate_json(trial_file.read_text(encoding="utf-8"))
                trials.append(_remap_trial_result(trial, child, task_map))
        job_result.trial_results = trials
        return local_job_dir, job_result

    def _terminate_remote(self, host: str, run_dir: str) -> None:
        pid_file = shlex.quote(f"{run_dir}/harbor.pid")
        script = (
            f"if [ -f {pid_file} ]; then "
            f'p=$(cat {pid_file}); kill -TERM "$p" 2>/dev/null || true; '
            "fi"
        )
        try:
            self._runner(self._ssh_cmd(host, script), timeout=15)
        except Exception:
            pass

    def _cleanup_remote(self, host: str, run_dir: str) -> None:
        try:
            self._runner(self._ssh_cmd(host, f"rm -rf {shlex.quote(run_dir)}"), timeout=20)
        except Exception:
            pass

    def _handle_run_failure(
        self,
        host: str,
        config: JobConfig,
        run_dir: str,
        exc: Exception,
    ) -> tuple[bool, str]:
        self._terminate_remote(host, run_dir)
        pulled_dir = self._try_pull_logs(host, config.jobs_dir, config.job_name, run_dir)
        should_cleanup = pulled_dir is not None and not self.keep_remote_on_error
        note = (
            f"logs pulled to {pulled_dir}"
            if should_cleanup
            else f"remote run preserved at {host}:{run_dir}"
        )
        return should_cleanup, f"{exc} ({note})"

    def _run_sync(
        self,
        config: JobConfig,
        host: str,
        active_run: dict[str, str],
    ) -> tuple[Path, JobResult]:
        _validate_job_name(config.job_name)
        resolved_root = self._resolved_remote_root(host)
        run_dir = f"{resolved_root}/runs/{config.job_name}"
        active_run["host"] = host
        active_run["run_dir"] = run_dir
        self._run_checked(
            host,
            self._ssh_cmd(
                host,
                "mkdir -p "
                f"{shlex.quote(f'{run_dir}/inputs/tasks')} "
                f"{shlex.quote(f'{run_dir}/inputs/mounts')} "
                f"{shlex.quote(f'{run_dir}/jobs')}",
            ),
            "Create remote run directory",
            timeout=20,
        )
        cleanup = True
        try:
            remote_tasks, task_map = self._stage_tasks(host, config.tasks, run_dir)
            remote_mounts = self._stage_mounts(host, config.environment.mounts, run_dir)
            touchstone_src = (
                self._stage_touchstone_src(host, run_dir)
                if self._needs_touchstone_src(config)
                else None
            )
            remote_cfg = self._build_remote_config(config, run_dir, remote_tasks, remote_mounts)
            remote_cfg_path = f"{run_dir}/job-config.json"
            self._run_checked(
                host,
                self._ssh_cmd(host, f"cat > {shlex.quote(remote_cfg_path)}"),
                "Upload remote JobConfig",
                stdin=remote_cfg.model_dump_json(indent=2),
                timeout=30,
            )
            forwarded = resolve_forwarded_env(config.agents, self.forward_env, self._environ)
            script = self._build_remote_harbor_script(
                remote_cfg_path,
                list(forwarded),
                touchstone_src,
                pid_file=f"{run_dir}/harbor.pid",
                require_agy=self._needs_agy(config),
            )
            stdin_payload = "".join(f"{val}\n" for val in forwarded.values()) if forwarded else None
            try:
                self._run_checked(
                    host,
                    self._ssh_cmd(host, script),
                    "Remote harbor run",
                    stdin=stdin_payload,
                )
            except Exception as exc:
                cleanup, message = self._handle_run_failure(host, config, run_dir, exc)
                raise RuntimeError(message) from exc
            return self._pull_and_remap(host, config.jobs_dir, config.job_name, run_dir, task_map)
        finally:
            if cleanup:
                self._cleanup_remote(host, run_dir)

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        host = self._acquire_host()
        active_run: dict[str, str] = {}
        try:
            return await asyncio.to_thread(self._run_sync, config, host, active_run)
        except asyncio.CancelledError:
            if "run_dir" in active_run:
                self._terminate_remote(active_run["host"], active_run["run_dir"])
            raise
        finally:
            self._release_host(host)
