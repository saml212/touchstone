"""Remote Docker host execution backend over SSH + rsync."""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import shlex
import sys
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
from harbor.utils.env import resolve_embedded_env_vars

from touchstone.agents.auth import (
    CHATGPT_AUTH_FILE_ENV,
    CHATGPT_TOKEN_DIR_ENV,
    CODEX_AUTH_JSON_PATH_ENV,
    CODEX_FORCE_AUTH_JSON_ENV,
    DEFAULT_CHATGPT_AUTH_FILE,
    chatgpt_auth_file_path,
    codex_auth_file_path,
    is_chatgpt_model,
    is_codex_agent,
    require_auth_file,
    uses_codex_auth_file,
)
from touchstone.backends.base import (
    CommandResult,
    CommandRunner,
    normalize_arch,
    run_subprocess,
)
from touchstone.profiles.env import PROFILED_IMPORT_PATH

DEFAULT_REMOTE_ROOT = "~/touchstone-runs"
_REMOTE_PATH_EXPORT = 'export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"'
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SRC_EXCLUDES = (".git", ".venv", "__pycache__", "jobs", ".touchstone", "*.pyc")
_CHATGPT_BASE_URL_ENVS = ("CHATGPT_API_BASE", "OPENAI_CHATGPT_API_BASE")
_CHATGPT_AUTH_KEYS = frozenset({CHATGPT_TOKEN_DIR_ENV, CHATGPT_AUTH_FILE_ENV})
_CODEX_AUTH_KEYS = frozenset({CODEX_AUTH_JSON_PATH_ENV, CODEX_FORCE_AUTH_JSON_ENV})

try:
    DEFAULT_HARBOR_VERSION = importlib.metadata.version("harbor")
except importlib.metadata.PackageNotFoundError:
    DEFAULT_HARBOR_VERSION = "0.28.0"


def _connection_env_names(conn: Any) -> set[str]:
    names = {k for k in (conn.api_key_source_name, conn.base_url_source_name) if k}
    raw_provider = (conn.provider or "").strip().lower()
    access = PROVIDERS.get(provider_aliases().get(raw_provider, raw_provider))
    if access is not None:
        names.update(access.extra_env_names)
    return names


def _effective_agent_env(agent: AgentConfig, env: Mapping[str, str]) -> dict[str, str]:
    if not agent.env:
        return dict(env)
    merged = dict(env)
    for key, value in agent.env.items():
        merged[key] = resolve_embedded_env_vars(value, env.get)
    return merged


def _needs_chatgpt_auth(agent: AgentConfig) -> bool:
    if is_codex_agent(agent):
        return False
    if (agent.kwargs or {}).get("llm_backend", "litellm") != "litellm":
        return False
    return is_chatgpt_model(agent.model_name, skip_model_parsing=agent.skip_model_parsing)


def _harbor_agent_env_names(agent: AgentConfig, env: Mapping[str, str]) -> set[str]:
    names = {agent.model_api_key_name} if agent.model_api_key_name else set()
    try:
        agent_cls = AgentFactory.get_agent_class_from_config(agent)
    except Exception:
        return names
    if getattr(agent_cls, "MODEL_CONNECTION", None) is None:
        return names

    def _lookup(*keys: str) -> tuple[str, str] | None:
        return next(((k, env[k]) for k in keys if env.get(k)), None)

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
        return names
    return names | _connection_env_names(conn)


def _agent_env_names(agent: AgentConfig, env: Mapping[str, str]) -> set[str]:
    if _needs_chatgpt_auth(agent):
        names = {k for k in _CHATGPT_BASE_URL_ENVS if env.get(k)}
        return names | ({agent.model_api_key_name} if agent.model_api_key_name else set())
    if is_codex_agent(agent) and uses_codex_auth_file(_effective_agent_env(agent, env)):
        return {"OPENAI_BASE_URL"} if env.get("OPENAI_BASE_URL") else set()
    return _harbor_agent_env_names(agent, env)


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
    """Forward only the env vars Harbor resolves for ``agents`` plus ``extra_names``."""
    env = os.environ if environ is None else environ
    wanted = set(extra_names)
    for agent in agents:
        wanted.update(_agent_env_names(agent, env))
    forwarded: dict[str, str] = {}
    for key in sorted(wanted):
        if (value := _validated_env_value(key, env)) is not None:
            forwarded[key] = value
    return forwarded


def _parse_probe_output(stdout: str) -> tuple[str | None, str | None]:
    vals = dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)
    return vals.get("HOME", "").strip() or None, vals.get("ARCH", "").strip() or None


def _validate_remote_root(remote_root: str) -> str:
    cleaned = remote_root.rstrip("/") or "/"
    if cleaned.startswith("~") and cleaned != "~" and not cleaned.startswith("~/"):
        raise ValueError(
            "[backend.ssh] remote_root only supports absolute paths, '~', or '~/...': "
            f"{remote_root!r}"
        )
    return cleaned


def _validate_job_name(job_name: str) -> None:
    if not job_name or "/" in job_name or "\\" in job_name or ".." in job_name:
        raise ValueError(f"Unsafe job_name for remote SSH staging: {job_name!r}")


def _abort_if_cancelled(active_run: Mapping[str, str] | None) -> None:
    if active_run and "cancelled" in active_run:
        raise RuntimeError("SSH run cancelled")


def _resolve_chatgpt_stage_file(
    agents: list[AgentConfig], env: Mapping[str, str], home: Path | None
) -> Path | None:
    for agent in agents:
        if not _needs_chatgpt_auth(agent):
            continue
        path = chatgpt_auth_file_path(_effective_agent_env(agent, env), home=home)
        return require_auth_file(
            path,
            f"ChatGPT subscription auth file is missing or empty at {path}; "
            f"sign in interactively or set {CHATGPT_TOKEN_DIR_ENV} before running over SSH.",
        )
    return None


def _resolve_codex_stage_file(
    agents: list[AgentConfig], env: Mapping[str, str], home: Path | None
) -> Path | None:
    for agent in agents:
        if not is_codex_agent(agent):
            continue
        path = codex_auth_file_path(_effective_agent_env(agent, env), home=home)
        if path is None:
            continue
        return require_auth_file(
            path,
            f"Codex auth file is missing or empty at {path}; "
            f"run `codex login` or point {CODEX_AUTH_JSON_PATH_ENV} to a valid auth.json.",
        )
    return None


def _staged_auth_override_keys(auth_env: Mapping[str, str]) -> frozenset[str]:
    keys: set[str] = set()
    if CHATGPT_TOKEN_DIR_ENV in auth_env:
        keys.update(_CHATGPT_AUTH_KEYS)
    if CODEX_AUTH_JSON_PATH_ENV in auth_env:
        keys.update(_CODEX_AUTH_KEYS)
    return frozenset(keys)


def _rewrite_agent_auth_env(
    agents: list[AgentConfig], auth_env: Mapping[str, str]
) -> list[AgentConfig]:
    override_keys = _staged_auth_override_keys(auth_env)
    if not override_keys:
        return agents
    rewritten: list[AgentConfig] = []
    for agent in agents:
        if not agent.env or not (override_keys & set(agent.env)):
            rewritten.append(agent)
            continue
        updated_env = {k: v for k, v in agent.env.items() if k not in override_keys}
        rewritten.append(agent.model_copy(update={"env": updated_env}))
    return rewritten


def _remap_trial_result(
    trial: TrialResult, trial_dir: Path, task_map: Mapping[str, Path]
) -> TrialResult:
    updated = trial.model_copy(deep=True)
    if updated.config.task.path is not None:
        key = str(updated.config.task.path).rstrip("/")
        updated.config.task.path = task_map.get(key, updated.config.task.path)
    if isinstance(updated.task_id, LocalTaskId):
        key = str(updated.task_id.path).rstrip("/")
        updated.task_id = LocalTaskId(path=task_map.get(key, updated.task_id.path))
    updated.trial_uri = trial_dir.resolve().as_uri()
    return updated


class RemoteSSHBackend:
    """Runs Harbor jobs on a remote Docker host via SSH + rsync."""

    def __init__(
        self,
        options: Mapping[str, Any] | None = None,
        *,
        runner: CommandRunner = run_subprocess,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> None:
        opts = dict(options or {})
        raw_host = opts.pop("host", None)
        if not isinstance(raw_host, str) or not raw_host.strip():
            raise ValueError("[backend.ssh] requires a non-empty 'host'")
        self.host: str = raw_host.strip()
        self.name: str = f"ssh:{self.host}"
        self.remote_root: str = _validate_remote_root(
            str(opts.pop("remote_root", DEFAULT_REMOTE_ROOT))
        )
        self.docker_host: str | None = opts.pop("docker_host", None)
        self.forward_env: tuple[str, ...] = tuple(opts.pop("forward_env", ()))
        self.ssh_options: tuple[str, ...] = tuple(opts.pop("ssh_options", ()))
        self.delete: bool | None = opts.pop("delete", None)
        self.harbor_version: str = str(opts.pop("harbor_version", DEFAULT_HARBOR_VERSION))
        raw_arch = opts.pop("arch", None)
        self._arch_override: str | None = normalize_arch(raw_arch) if raw_arch else None
        if opts:
            raise ValueError(f"Unknown option(s) in [backend.ssh]: {', '.join(sorted(opts))}")

        self._ssh_base: list[str] = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
            *self.ssh_options,
        ]
        self._runner = runner
        self._environ = environ
        self._home = home
        self._remote_home: str | None = None
        self._detected_arch: str | None = None

    def _ssh_cmd(self, remote_script: str) -> list[str]:
        return [*self._ssh_base, self.host, remote_script]

    def _rsync_cmd(
        self, source: str, dest: str, *, excludes: tuple[str, ...] = ()
    ) -> list[str]:
        cmd = ["rsync", "-az", "-e", shlex.join(self._ssh_base)]
        for pattern in excludes:
            cmd.extend(["--exclude", pattern])
        return [*cmd, source, dest]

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

    def _mkdir_remote(self, dirs: list[str], label: str) -> None:
        quoted = " ".join(shlex.quote(d) for d in dirs)
        self._run_checked(self._ssh_cmd(f"mkdir -p {quoted}"), label, timeout=20)

    def _upload_path(self, local: Path, remote_parent: str) -> str:
        self._mkdir_remote([remote_parent], f"Create {remote_parent}")
        remote_dst = f"{remote_parent}/{local.name}"
        src, dst = (
            (f"{local}/", f"{self.host}:{remote_dst}/")
            if local.is_dir()
            else (str(local), f"{self.host}:{remote_dst}")
        )
        self._run_checked(self._rsync_cmd(src, dst), f"Upload {local.name}")
        return remote_dst

    def _probe_host(self) -> str:
        parts = [_REMOTE_PATH_EXPORT]
        if self.docker_host:
            parts.append(f"export DOCKER_HOST={shlex.quote(self.docker_host)}")
        parts.extend([
            'printf "HOME=%s\\n" "$HOME"',
            "arch=$(docker info --format '{{.OSType}}/{{.Architecture}}') || exit 2",
            'printf "ARCH=%s\\n" "$arch"',
            "command -v uvx >/dev/null 2>&1 || { echo 'uvx not found on PATH' >&2; exit 127; }",
            "command -v rsync >/dev/null 2>&1 || { echo 'rsync not found on PATH' >&2; exit 127; }",
        ])
        res = self._run_checked(self._ssh_cmd("; ".join(parts)), "SSH preflight", timeout=20)
        remote_home, remote_arch = _parse_probe_output(res.stdout)
        if not remote_arch:
            raise RuntimeError(f"SSH preflight on {self.host} did not report Docker architecture")
        if remote_home:
            self._remote_home = remote_home
        return normalize_arch(remote_arch)

    def preflight(self) -> None:
        self._detected_arch = self._probe_host()

    def arch(self) -> str:
        if self._arch_override is not None:
            return self._arch_override
        if self._detected_arch is None:
            self._detected_arch = self._probe_host()
        return self._detected_arch

    def _resolved_remote_root(self) -> str:
        if not self.remote_root.startswith("~"):
            return self.remote_root
        if self._remote_home is None:
            self._probe_host()
        if not self._remote_home:
            raise RuntimeError(f"Could not resolve remote $HOME on {self.host}")
        return (
            self._remote_home
            if self.remote_root == "~"
            else f"{self._remote_home}/{self.remote_root[2:]}"
        )

    def _stage_tasks(
        self, tasks: list[TaskConfig], run_dir: str
    ) -> tuple[list[TaskConfig], dict[str, Path]]:
        remote_tasks: list[TaskConfig] = []
        task_map: dict[str, Path] = {}
        for idx, cfg in enumerate(tasks):
            if cfg.path is None:
                remote_tasks.append(cfg.model_copy(deep=True))
                continue
            local_path = Path(cfg.path).resolve()
            if not local_path.exists():
                raise FileNotFoundError(f"Task path not found: {local_path}")
            if not local_path.name:
                raise ValueError(f"Task path has no directory name: {local_path}")
            remote_dir = self._upload_path(local_path, f"{run_dir}/inputs/tasks/{idx:03d}")
            task_map[remote_dir] = local_path
            remote_tasks.append(cfg.model_copy(update={"path": Path(remote_dir)}))
        return remote_tasks, task_map

    def _stage_one_mount(
        self, idx: int, mount: ServiceVolumeConfig, run_dir: str
    ) -> ServiceVolumeConfig:
        if mount.get("type", "bind") != "bind":
            return dict(mount)  # type: ignore[return-value]
        local_src = Path(mount["source"]).resolve()
        if not local_src.exists():
            raise FileNotFoundError(f"Mount source not found: {local_src}")
        remote_src = self._upload_path(local_src, f"{run_dir}/inputs/mounts/{idx:03d}")
        return {**mount, "source": remote_src}

    def _needs_touchstone_src(self, config: JobConfig) -> bool:
        return (config.environment.import_path or "").startswith("touchstone.") or any(
            (a.import_path or "").startswith("touchstone.") for a in config.agents
        )

    def _remote_env_updates(
        self, config: JobConfig, remote_mounts: list[ServiceVolumeConfig] | None
    ) -> dict[str, Any]:
        if config.environment.import_path == PROFILED_IMPORT_PATH:
            updates: dict[str, Any] = {
                "type": None,
                "import_path": PROFILED_IMPORT_PATH,
                "kwargs": {**config.environment.kwargs, "inner_type": EnvironmentType.DOCKER.value},
                "mounts": remote_mounts,
            }
        else:
            updates = {
                "type": EnvironmentType.DOCKER,
                "import_path": None,
                "mounts": remote_mounts,
            }
        if self.delete is not None:
            updates["delete"] = self.delete
        return updates

    def _stage_one_auth_file(
        self,
        local_file: Path,
        auth_root: str,
        remote_dir: str,
        remote_file: str,
        label: str,
    ) -> None:
        self._run_checked(
            self._ssh_cmd(
                f"umask 077 && mkdir -p {shlex.quote(auth_root)} {shlex.quote(remote_dir)} "
                f"&& chmod 700 {shlex.quote(auth_root)} {shlex.quote(remote_dir)}"
            ),
            f"Create remote {label} auth dir",
            timeout=20,
        )
        self._run_checked(
            self._rsync_cmd(str(local_file), f"{self.host}:{remote_file}"),
            f"Upload {label} auth file",
        )
        self._run_checked(
            self._ssh_cmd(f"chmod 600 {shlex.quote(remote_file)}"),
            f"Secure {label} auth file",
            timeout=20,
        )

    def _stage_auth_files(
        self,
        agents: list[AgentConfig],
        run_dir: str,
        active_run: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        env = os.environ if self._environ is None else self._environ
        auth_root = f"{run_dir}/auth"
        auth_env: dict[str, str] = {}
        chatgpt_file = _resolve_chatgpt_stage_file(agents, env, self._home)
        if chatgpt_file is not None:
            _abort_if_cancelled(active_run)
            remote_dir = f"{auth_root}/chatgpt"
            remote_file = f"{remote_dir}/{chatgpt_file.name}"
            self._stage_one_auth_file(chatgpt_file, auth_root, remote_dir, remote_file, "ChatGPT")
            auth_env[CHATGPT_TOKEN_DIR_ENV] = remote_dir
            if chatgpt_file.name != DEFAULT_CHATGPT_AUTH_FILE:
                auth_env[CHATGPT_AUTH_FILE_ENV] = chatgpt_file.name
        codex_file = _resolve_codex_stage_file(agents, env, self._home)
        if codex_file is not None:
            _abort_if_cancelled(active_run)
            remote_dir = f"{auth_root}/codex"
            remote_file = f"{remote_dir}/auth.json"
            self._stage_one_auth_file(codex_file, auth_root, remote_dir, remote_file, "Codex")
            auth_env[CODEX_AUTH_JSON_PATH_ENV] = remote_file
        return auth_env

    def _stage_inputs(
        self,
        config: JobConfig,
        run_dir: str,
        *,
        auth_env: Mapping[str, str] | None = None,
    ) -> tuple[str, str | None, dict[str, Path]]:
        self._mkdir_remote([f"{run_dir}/jobs"], "Create remote run dir")
        remote_tasks, task_map = self._stage_tasks(config.tasks, run_dir)
        mounts = config.environment.mounts
        remote_mounts = (
            [self._stage_one_mount(i, m, run_dir) for i, m in enumerate(mounts)]
            if mounts
            else None
        )
        touchstone_src: str | None = None
        if self._needs_touchstone_src(config):
            repo_root = Path(__file__).resolve().parents[2]
            touchstone_src = f"{run_dir}/touchstone-src"
            self._mkdir_remote([touchstone_src], "Create remote touchstone-src dir")
            self._run_checked(
                self._rsync_cmd(
                    f"{repo_root}/", f"{self.host}:{touchstone_src}/", excludes=_SRC_EXCLUDES
                ),
                "Sync touchstone source",
            )
        remote_cfg = config.model_copy(deep=True)
        remote_cfg.agents = _rewrite_agent_auth_env(remote_cfg.agents, auth_env or {})
        remote_cfg.jobs_dir = Path(f"{run_dir}/jobs")
        remote_cfg.tasks = remote_tasks
        env_updates = self._remote_env_updates(config, remote_mounts)
        remote_cfg.environment = remote_cfg.environment.model_copy(update=env_updates)
        remote_cfg_path = f"{run_dir}/job-config.json"
        self._run_checked(
            self._ssh_cmd(f"cat > {shlex.quote(remote_cfg_path)}"),
            "Upload remote JobConfig",
            stdin=remote_cfg.model_dump_json(indent=2),
            timeout=30,
        )
        return remote_cfg_path, touchstone_src, task_map

    def _build_remote_script(
        self,
        config_path: str,
        forwarded_keys: list[str],
        touchstone_src: str | None,
        pid_file: str,
        auth_env: Mapping[str, str] | None = None,
    ) -> str:
        lines = ["set -e", _REMOTE_PATH_EXPORT]
        if self.docker_host:
            lines.append(f"export DOCKER_HOST={shlex.quote(self.docker_host)}")
        lines.extend(f'IFS= read -r _v && export {key}="$_v"' for key in forwarded_keys)
        if forwarded_keys:
            lines.append("unset _v")
        for key, value in sorted((auth_env or {}).items()):
            lines.append(f"export {key}={shlex.quote(value)}")
        lines.append(f'printf "%s\\n" "$$" > {shlex.quote(pid_file)}')
        uvx = ["uvx", "--from", f"harbor=={self.harbor_version}"]
        if touchstone_src is not None:
            uvx.extend(["--with", touchstone_src])
        uvx.extend(["harbor", "run", "--config", config_path, "-y"])
        lines.append(f"exec {shlex.join(uvx)} </dev/null")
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
            self._rsync_cmd(f"{self.host}:{run_dir}/jobs/{job_name}/", f"{local_job_dir}/"),
            "Pull remote job results",
        )
        result_file = local_job_dir / "result.json"
        if not result_file.is_file():
            raise RuntimeError(f"Remote job did not produce {result_file}")
        job_result = JobResult.model_validate_json(result_file.read_text(encoding="utf-8"))
        job_result.trial_results = [
            _remap_trial_result(
                TrialResult.model_validate_json((child / "result.json").read_text("utf-8")),
                child,
                task_map,
            )
            for child in sorted(local_job_dir.iterdir())
            if child.is_dir() and (child / "result.json").is_file()
        ]
        return local_job_dir, job_result

    def _terminate_remote(self, run_dir: str) -> None:
        pid_file = shlex.quote(f"{run_dir}/harbor.pid")
        script = (
            f"if [ -f {pid_file} ]; then "
            f'kill -TERM "$(cat {pid_file})" 2>/dev/null || true; fi'
        )
        try:
            self._runner(self._ssh_cmd(script), timeout=15)
        except Exception:
            pass

    def _warn_cleanup_failed(self, run_dir: str, detail: str) -> None:
        print(
            f"WARNING: failed to clean up remote path {self.host}:{run_dir}: {detail}. "
            f"Remove {run_dir} on {self.host} manually.",
            file=sys.stderr,
        )

    def _cleanup_remote(self, run_dir: str) -> None:
        try:
            res = self._runner(self._ssh_cmd(f"rm -rf {shlex.quote(run_dir)}"), timeout=20)
        except Exception as exc:
            self._warn_cleanup_failed(run_dir, str(exc))
            return
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            self._warn_cleanup_failed(run_dir, detail)

    def _handle_run_failure(
        self, config: JobConfig, run_dir: str, exc: Exception
    ) -> tuple[bool, str]:
        self._terminate_remote(run_dir)
        local_job_dir = Path(config.jobs_dir).resolve() / config.job_name
        local_job_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = self._runner(
                self._rsync_cmd(
                    f"{self.host}:{run_dir}/jobs/{config.job_name}/", f"{local_job_dir}/"
                )
            )
            pulled = res.returncode == 0
        except Exception:
            pulled = False
        note = (
            f"logs pulled to {local_job_dir}"
            if pulled
            else f"remote run preserved at {self.host}:{run_dir}"
        )
        return pulled, f"{exc} ({note})"

    def _run_harbor(
        self,
        config: JobConfig,
        run_dir: str,
        remote_cfg_path: str,
        touchstone_src: str | None,
        auth_env: Mapping[str, str] | None = None,
    ) -> None:
        forwarded = resolve_forwarded_env(config.agents, self.forward_env, self._environ)
        if override_keys := _staged_auth_override_keys(auth_env or {}):
            forwarded = {k: v for k, v in forwarded.items() if k not in override_keys}
        script = self._build_remote_script(
            remote_cfg_path, list(forwarded), touchstone_src, f"{run_dir}/harbor.pid", auth_env
        )
        stdin_payload = "".join(f"{v}\n" for v in forwarded.values()) if forwarded else None
        self._run_checked(self._ssh_cmd(script), "Remote harbor run", stdin=stdin_payload)

    def _run_sync(self, config: JobConfig, active_run: dict[str, str]) -> tuple[Path, JobResult]:
        _validate_job_name(config.job_name)
        _abort_if_cancelled(active_run)
        run_dir = f"{self._resolved_remote_root()}/runs/{config.job_name}"
        _abort_if_cancelled(active_run)
        active_run["run_dir"] = run_dir
        cleanup = True
        auth_env: dict[str, str] = {}
        try:
            auth_env = self._stage_auth_files(config.agents, run_dir, active_run)
            _abort_if_cancelled(active_run)
            remote_cfg_path, touchstone_src, task_map = self._stage_inputs(
                config, run_dir, auth_env=auth_env
            )
            _abort_if_cancelled(active_run)
            try:
                self._run_harbor(config, run_dir, remote_cfg_path, touchstone_src, auth_env)
            except Exception as exc:
                if "cancelled" in active_run:
                    cleanup = False
                    raise
                cleanup, message = self._handle_run_failure(config, run_dir, exc)
                raise RuntimeError(message) from exc
            _abort_if_cancelled(active_run)
            return self._pull_and_remap(config.jobs_dir, config.job_name, run_dir, task_map)
        finally:
            if cleanup:
                self._cleanup_remote(run_dir)
            elif auth_env:
                self._cleanup_remote(f"{run_dir}/auth")

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        active_run: dict[str, str] = {}
        try:
            return await asyncio.to_thread(self._run_sync, config, active_run)
        except asyncio.CancelledError:
            active_run["cancelled"] = "1"
            if run_dir := active_run.get("run_dir"):
                self._terminate_remote(run_dir)
                self._cleanup_remote(run_dir)
            raise
