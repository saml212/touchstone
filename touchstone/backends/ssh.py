"""Remote Docker host execution backend over SSH + rsync."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harbor.agents.agent_auth_resolution import PROVIDERS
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
DEFAULT_HARBOR_VERSION = "0.28.0"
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


def _infer_provider(agent: AgentConfig) -> str | None:
    model = (agent.model_name or "").strip()
    if "/" in model:
        return model.split("/", 1)[0].lower()
    lower_model = model.lower()
    for prefix, provider in _MODEL_PREFIX_PROVIDER:
        if lower_model.startswith(prefix):
            return provider
    return _AGENT_DEFAULT_PROVIDER.get((agent.name or "").lower())


def _agent_env_names(agent: AgentConfig) -> list[str]:
    names: list[str] = []
    if agent.model_api_key_name:
        names.append(agent.model_api_key_name)
    provider = _infer_provider(agent)
    access = PROVIDERS.get(provider) if provider else None
    if access is not None:
        names.extend(access.api_key_candidate_names)
        names.extend(access.base_url_candidate_names)
        names.extend(access.extra_env_names)
    return names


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
        wanted.update(_agent_env_names(agent))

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
    """Runs one Harbor job at a time on a remote Docker host via SSH + rsync."""

    def __init__(
        self,
        options: Mapping[str, Any] | None = None,
        *,
        runner: CommandRunner = run_subprocess,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        opts = dict(options or {})
        host = opts.pop("host", None)
        if not isinstance(host, str) or not host.strip():
            raise ValueError("[backend.ssh] requires a non-empty 'host'")
        self.host: str = host.strip()
        self.name: str = f"ssh:{self.host}"
        self.remote_root: str = str(opts.pop("remote_root", DEFAULT_REMOTE_ROOT)).rstrip("/")
        self.docker_host: str | None = opts.pop("docker_host", None)
        self.forward_env: tuple[str, ...] = tuple(opts.pop("forward_env", ()))
        self.ssh_options: tuple[str, ...] = tuple(opts.pop("ssh_options", ()))
        self.delete: bool | None = opts.pop("delete", None)
        self.harbor_version: str = str(opts.pop("harbor_version", DEFAULT_HARBOR_VERSION))
        raw_arch = opts.pop("arch", None)
        self._arch_override: str | None = normalize_arch(raw_arch) if raw_arch else None
        if opts:
            unknown = ", ".join(sorted(opts))
            raise ValueError(f"Unknown option(s) in [backend.ssh]: {unknown}")

        self._runner = runner
        self._environ = environ
        self._remote_home: str | None = None
        self._detected_arch: str | None = None

    def _ssh_prefix(self) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            *self.ssh_options,
        ]

    def _ssh_cmd(self, remote_script: str) -> list[str]:
        return [*self._ssh_prefix(), self.host, remote_script]

    def _rsync_cmd(self, source: str, dest: str, *, excludes: tuple[str, ...] = ()) -> list[str]:
        cmd = ["rsync", "-az", "-e", shlex.join(self._ssh_prefix())]
        for pattern in excludes:
            cmd.extend(["--exclude", pattern])
        cmd.extend([source, dest])
        return cmd

    def _run_checked(
        self,
        cmd: list[str],
        label: str,
        *,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        res = self._runner(cmd, stdin=stdin, timeout=timeout)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            raise RuntimeError(f"{label} failed on {self.host}: {detail}")
        return res

    def _docker_host_export(self) -> str:
        if not self.docker_host:
            return ""
        return f"export DOCKER_HOST={shlex.quote(self.docker_host)}"

    def _probe_remote(self) -> None:
        parts = [_REMOTE_PATH_EXPORT]
        if docker_export := self._docker_host_export():
            parts.append(docker_export)
        parts.extend(
            [
                'printf "HOME=%s\\n" "$HOME"',
                "arch=$(docker info --format '{{.OSType}}/{{.Architecture}}') || exit 2",
                'printf "ARCH=%s\\n" "$arch"',
                "command -v uvx >/dev/null 2>&1 || { echo 'uvx not found on PATH' >&2; exit 127; }",
            ]
        )
        res = self._run_checked(
            self._ssh_cmd("; ".join(parts)),
            "SSH preflight",
            timeout=20,
        )
        remote_home, remote_arch = _parse_probe_output(res.stdout)
        if not remote_arch:
            raise RuntimeError(f"SSH preflight on {self.host} did not report Docker architecture")
        self._remote_home = remote_home
        self._detected_arch = normalize_arch(remote_arch)

    def preflight(self) -> None:
        self._probe_remote()

    def arch(self) -> str:
        if self._arch_override is not None:
            return self._arch_override
        if self._detected_arch is None:
            self._probe_remote()
        assert self._detected_arch is not None
        return self._detected_arch

    def _resolved_remote_root(self) -> str:
        if not self.remote_root.startswith("~"):
            return self.remote_root
        if self._remote_home is None:
            self._probe_remote()
        if not self._remote_home:
            raise RuntimeError(f"Could not resolve remote $HOME on {self.host}")
        if self.remote_root == "~":
            return self._remote_home
        return f"{self._remote_home}/{self.remote_root[2:]}"

    def _needs_touchstone_src(self, config: JobConfig) -> bool:
        return any((agent.import_path or "").startswith("touchstone.") for agent in config.agents)

    def _stage_touchstone_src(self, resolved_root: str) -> str:
        repo_root = Path(__file__).resolve().parents[2]
        remote_src = f"{resolved_root}/touchstone-src"
        self._run_checked(
            self._ssh_cmd(f"mkdir -p {shlex.quote(remote_src)}"),
            "Create remote touchstone-src dir",
            timeout=20,
        )
        self._run_checked(
            self._rsync_cmd(
                f"{repo_root}/",
                f"{self.host}:{remote_src}/",
                excludes=_SRC_EXCLUDES,
            ),
            "Sync touchstone source",
        )
        return remote_src

    def _stage_tasks(
        self,
        tasks: list[TaskConfig],
        run_dir: str,
    ) -> tuple[list[TaskConfig], dict[str, Path]]:
        remote_tasks: list[TaskConfig] = []
        task_map: dict[str, Path] = {}
        for idx, task_cfg in enumerate(tasks):
            if task_cfg.path is None:
                remote_tasks.append(task_cfg.model_copy(deep=True))
                continue
            local_path = Path(task_cfg.path).resolve()
            if not local_path.exists():
                raise FileNotFoundError(f"Task path not found: {local_path}")
            remote_dir = f"{run_dir}/inputs/tasks/{idx:03d}-{local_path.name}"
            self._run_checked(
                self._rsync_cmd(f"{local_path}/", f"{self.host}:{remote_dir}/"),
                f"Upload task {local_path.name}",
            )
            task_map[remote_dir] = local_path
            remote_tasks.append(task_cfg.model_copy(update={"path": Path(remote_dir)}))
        return remote_tasks, task_map

    def _stage_one_mount(
        self,
        idx: int,
        mount: ServiceVolumeConfig,
        run_dir: str,
    ) -> ServiceVolumeConfig:
        if mount.get("type", "bind") != "bind":
            return dict(mount)  # type: ignore[return-value]
        local_src = Path(mount["source"]).resolve()
        if not local_src.exists():
            raise FileNotFoundError(f"Mount source not found: {local_src}")
        if local_src.is_dir():
            remote_src = f"{run_dir}/inputs/mounts/{idx:03d}-{local_src.name}"
            self._run_checked(
                self._rsync_cmd(f"{local_src}/", f"{self.host}:{remote_src}/"),
                f"Upload mount directory {local_src.name}",
            )
            return {**mount, "source": remote_src}
        remote_parent = f"{run_dir}/inputs/mounts/{idx:03d}"
        self._run_checked(
            self._ssh_cmd(f"mkdir -p {shlex.quote(remote_parent)}"),
            "Create remote mount file dir",
            timeout=20,
        )
        remote_src = f"{remote_parent}/{local_src.name}"
        self._run_checked(
            self._rsync_cmd(str(local_src), f"{self.host}:{remote_src}"),
            f"Upload mount file {local_src.name}",
        )
        return {**mount, "source": remote_src}

    def _stage_mounts(
        self,
        mounts: list[ServiceVolumeConfig] | None,
        run_dir: str,
    ) -> list[ServiceVolumeConfig] | None:
        if not mounts:
            return None
        return [self._stage_one_mount(idx, mount, run_dir) for idx, mount in enumerate(mounts)]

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
    ) -> str:
        lines = ["set -e", _REMOTE_PATH_EXPORT]
        if docker_export := self._docker_host_export():
            lines.append(docker_export)
        for key in forwarded_keys:
            lines.append(f'IFS= read -r _tsk && export {key}="$_tsk"')
        if forwarded_keys:
            lines.append("unset _tsk")
        uvx_cmd = ["uvx", "--from", f"harbor=={self.harbor_version}"]
        if touchstone_src is not None:
            uvx_cmd.extend(["--with", touchstone_src])
        uvx_cmd.extend(["harbor", "run", "--config", config_path, "-y"])
        lines.append(f"exec {shlex.join(uvx_cmd)} </dev/null")
        return "\n".join(lines)

    def _pull_and_remap(
        self,
        local_jobs_dir: Path,
        job_name: str,
        run_dir: str,
        task_map: Mapping[str, Path],
    ) -> tuple[Path, JobResult]:
        local_job_dir = Path(local_jobs_dir).resolve() / job_name
        local_job_dir.mkdir(parents=True, exist_ok=True)
        self._run_checked(
            self._rsync_cmd(
                f"{self.host}:{run_dir}/jobs/{job_name}/",
                f"{local_job_dir}/",
            ),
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

    def _cleanup_remote(self, run_dir: str) -> None:
        try:
            self._runner(self._ssh_cmd(f"rm -rf {shlex.quote(run_dir)}"), timeout=20)
        except Exception:
            pass

    def _run_sync(self, config: JobConfig) -> tuple[Path, JobResult]:
        _validate_job_name(config.job_name)
        resolved_root = self._resolved_remote_root()
        run_dir = f"{resolved_root}/runs/{config.job_name}"
        self._run_checked(
            self._ssh_cmd(
                "mkdir -p "
                f"{shlex.quote(f'{run_dir}/inputs/tasks')} "
                f"{shlex.quote(f'{run_dir}/inputs/mounts')} "
                f"{shlex.quote(f'{run_dir}/jobs')}"
            ),
            "Create remote run directory",
            timeout=20,
        )
        try:
            remote_tasks, task_map = self._stage_tasks(config.tasks, run_dir)
            remote_mounts = self._stage_mounts(config.environment.mounts, run_dir)
            touchstone_src = (
                self._stage_touchstone_src(resolved_root)
                if self._needs_touchstone_src(config)
                else None
            )
            remote_cfg = self._build_remote_config(config, run_dir, remote_tasks, remote_mounts)
            remote_cfg_path = f"{run_dir}/job-config.json"
            self._run_checked(
                self._ssh_cmd(f"cat > {shlex.quote(remote_cfg_path)}"),
                "Upload remote JobConfig",
                stdin=remote_cfg.model_dump_json(indent=2),
                timeout=30,
            )
            forwarded = resolve_forwarded_env(config.agents, self.forward_env, self._environ)
            script = self._build_remote_harbor_script(
                remote_cfg_path,
                list(forwarded),
                touchstone_src,
            )
            stdin_payload = "".join(f"{val}\n" for val in forwarded.values()) if forwarded else None
            self._run_checked(
                self._ssh_cmd(script),
                "Remote harbor run",
                stdin=stdin_payload,
            )
            return self._pull_and_remap(config.jobs_dir, config.job_name, run_dir, task_map)
        finally:
            self._cleanup_remote(run_dir)

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        return await asyncio.to_thread(self._run_sync, config)
