"""Harbor environment wrapper that hides evaluation signals from agent containers.

Harbor's default agent container exposes several cues that the agent is inside an
evaluation harness: ``/logs/verifier`` and ``/logs/artifacts`` created on start,
Compose project/container names derived from the task and trial name (with ``__env``),
and harness environment variables.

Wrapping the inner Harbor environment with ``ProfiledEnvironment`` removes these
signals from the agent container while passing separate verifier containers
(``session_id`` containing ``__verifier__``) through untouched so grading works normally.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.environments.options import EnvironmentOptions
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import EnvironmentConfig as TrialEnvConfig
from harbor.models.trial.config import ServiceVolumeConfig
from pydantic import Field, model_validator

from .audit import strip_eval_env

_SKIP_HASH_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})

PROFILED_IMPORT_PATH = "touchstone.profiles.env:ProfiledEnvironment"
DEFAULT_REALISM_HOSTNAME = "workstation"
HIDDEN_EVAL_PATHS: tuple[str, ...] = (
    "/logs/verifier",
    "/logs/artifacts",
)
_CLOUD_HARBOR_DIRS: tuple[str, ...] = ("/tests", "/solution")
_OPTION_KEYS = frozenset(
    {"inner_type", "inner_kwargs", "profile", "hostname", "hide_agent_logs", "auto_mounting"}
)
_COMPOSE_TYPES = frozenset({EnvironmentType.DOCKER, EnvironmentType.PODMAN})
_COMPOSE_LIKE_TYPES = frozenset(
    {EnvironmentType.DOCKER, EnvironmentType.PODMAN, EnvironmentType.EC2}
)


class ProfiledEnvironmentOptions(EnvironmentOptions):
    """Typed kwargs accepted by ``ProfiledEnvironment``."""

    inner_type: EnvironmentType
    inner_kwargs: dict[str, Any] = Field(default_factory=dict)
    profile: str = "realism"
    hostname: str = DEFAULT_REALISM_HOSTNAME
    hide_agent_logs: bool = False

    @model_validator(mode="after")
    def _validate_inner_options(self) -> ProfiledEnvironmentOptions:
        EnvironmentFactory.validate_options(
            TrialEnvConfig(type=self.inner_type, kwargs=dict(self.inner_kwargs))
        )
        return self


def _is_verifier_session(session_id: Any) -> bool:
    sid = str(session_id or "")
    return bool(sid) and not sid.endswith("__env") and "__verifier__" in sid


def _neutral_session_id() -> str:
    return f"ws-{uuid.uuid4().hex[:12]}"


def _dir_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if not _SKIP_HASH_DIRS.isdisjoint(rel.parts):
            continue
        digest.update(rel.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()[:12]


def _neutral_env_name(environment_dir: Any) -> str:
    if not environment_dir:
        return "workspace"
    path = Path(environment_dir)
    digest = (
        _dir_digest(path)
        if path.is_dir()
        else hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    )
    return f"ws-{digest}"


def _filter_auto_mounts(
    auto_mounts: list[ServiceVolumeConfig] | None, *, hide_agent_logs: bool
) -> list[ServiceVolumeConfig] | None:
    if auto_mounts is None:
        return None
    hidden = {"/logs/verifier", "/logs/artifacts"}
    if hide_agent_logs:
        hidden.add("/logs/agent")
    return [
        m
        for m in auto_mounts
        if str(PurePosixPath(str(m.get("target", "")))) not in hidden
    ]


def _scrub_task_env_config(task_env_config: Any) -> Any:
    env_map = getattr(task_env_config, "env", None)
    if not isinstance(env_map, dict) or not env_map:
        return task_env_config
    cleaned = strip_eval_env(env_map) or {}
    if cleaned == env_map:
        return task_env_config
    return task_env_config.model_copy(update={"env": cleaned})


def _write_hostname_compose(hostname: str) -> tuple[tempfile.TemporaryDirectory[str], Path]:
    tmp_dir = tempfile.TemporaryDirectory(prefix="ws-cfg-")
    compose_path = Path(tmp_dir.name) / "compose.override.json"
    compose_path.write_text(
        json.dumps({"services": {"main": {"hostname": hostname}}}, indent=2),
        encoding="utf-8",
    )
    return tmp_dir, compose_path


def _cleanup_targets(inner_type: EnvironmentType, *, hide_agent_logs: bool) -> list[str]:
    targets = list(HIDDEN_EVAL_PATHS)
    if inner_type not in _COMPOSE_LIKE_TYPES:
        targets.extend(_CLOUD_HARBOR_DIRS)
    if hide_agent_logs:
        targets.extend(("/logs/agent", "/logs"))
    return targets


def _cleanup_eval_paths_cmd(inner_type: EnvironmentType, hide_agent_logs: bool) -> str:
    targets = _cleanup_targets(inner_type, hide_agent_logs=hide_agent_logs)
    return "; ".join(f"rmdir -- {shlex.quote(p)} 2>/dev/null || true" for p in targets)


def _cleanup_temp_dir(tmp_dir: tempfile.TemporaryDirectory[str] | None) -> None:
    if tmp_dir is not None:
        try:
            tmp_dir.cleanup()
        except OSError:
            pass


def _wrap_ensure_dirs(env: BaseEnvironment, hidden: set[str]) -> None:
    orig_ensure_dirs = getattr(env, "ensure_dirs", None)
    if not callable(orig_ensure_dirs):
        return

    async def ensure_dirs_filtered(dirs: Sequence[Any], *args: Any, **kwargs: Any) -> Any:
        kept = [d for d in dirs if str(PurePosixPath(str(d))) not in hidden]
        return await orig_ensure_dirs(kept, *args, **kwargs) if kept else None

    env.ensure_dirs = ensure_dirs_filtered  # type: ignore[method-assign]


def _attach_realism_hooks(
    env: BaseEnvironment,
    *,
    inner_type: EnvironmentType,
    hide_agent_logs: bool,
    compose_tmp_dir: tempfile.TemporaryDirectory[str] | None,
) -> BaseEnvironment:
    orig_start = env.start
    orig_exec = env.exec
    orig_stop = env.stop
    targets = _cleanup_targets(inner_type, hide_agent_logs=hide_agent_logs)
    cleanup_cmd = _cleanup_eval_paths_cmd(inner_type, hide_agent_logs)
    _wrap_ensure_dirs(env, set(targets))

    async def start_hidden(force_build: bool) -> None:
        await orig_start(force_build)
        await env.exec(cleanup_cmd, user="root")

    async def exec_scrubbed(command: str, *args: Any, **kwargs: Any) -> Any:
        if "env" in kwargs and kwargs["env"] is not None:
            kwargs = {**kwargs, "env": strip_eval_env(kwargs["env"])}
        return await orig_exec(command, *args, **kwargs)

    async def stop_and_cleanup(delete: bool) -> None:
        try:
            await orig_stop(delete)
        finally:
            _cleanup_temp_dir(compose_tmp_dir)

    env.start = start_hidden  # type: ignore[method-assign]
    env.exec = exec_scrubbed  # type: ignore[method-assign]
    env.stop = stop_and_cleanup  # type: ignore[method-assign]
    return env


def _append_compose(
    existing: Sequence[Path | str] | None, extra: Path
) -> list[Path | str]:
    return [*list(existing or ()), extra]


class ProfiledEnvironment(BaseEnvironment):
    """Factory subclass wrapping the inner Harbor environment with realism hiding."""

    options_model = ProfiledEnvironmentOptions
    options: ProfiledEnvironmentOptions

    def __new__(cls, **kwargs: Any) -> BaseEnvironment:  # type: ignore[misc]
        opt_dict = {k: kwargs.pop(k) for k in list(kwargs) if k in _OPTION_KEYS}
        parsed = cls.parse_options(opt_dict)
        assert isinstance(parsed, ProfiledEnvironmentOptions)

        inner_kwargs = {**kwargs, **parsed.inner_kwargs}
        if _is_verifier_session(inner_kwargs.get("session_id")):
            if "auto_mounting" in parsed.model_fields_set:
                inner_kwargs.setdefault("auto_mounting", parsed.auto_mounting)
            return EnvironmentFactory.create_environment(type=parsed.inner_type, **inner_kwargs)

        inner_kwargs["session_id"] = _neutral_session_id()
        inner_kwargs["environment_name"] = _neutral_env_name(inner_kwargs.get("environment_dir"))
        inner_kwargs["auto_mounting"] = False
        inner_kwargs["auto_mounts"] = _filter_auto_mounts(
            inner_kwargs.get("auto_mounts"), hide_agent_logs=parsed.hide_agent_logs
        )
        inner_kwargs["persistent_env"] = strip_eval_env(inner_kwargs.get("persistent_env"))
        if "task_env_config" in inner_kwargs:
            inner_kwargs["task_env_config"] = _scrub_task_env_config(
                inner_kwargs["task_env_config"]
            )

        compose_tmp: tempfile.TemporaryDirectory[str] | None = None
        if parsed.inner_type in _COMPOSE_TYPES and parsed.hostname:
            compose_tmp, compose_path = _write_hostname_compose(parsed.hostname)
            inner_kwargs["extra_docker_compose"] = _append_compose(
                inner_kwargs.get("extra_docker_compose"), compose_path
            )

        try:
            inner = EnvironmentFactory.create_environment(type=parsed.inner_type, **inner_kwargs)
        except BaseException:
            _cleanup_temp_dir(compose_tmp)
            raise
        return _attach_realism_hooks(
            inner,
            inner_type=parsed.inner_type,
            hide_agent_logs=parsed.hide_agent_logs,
            compose_tmp_dir=compose_tmp,
        )

    @staticmethod
    def type() -> str:
        return "touchstone-profiled"

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        parsed = cls.parse_options(kwargs)
        assert isinstance(parsed, ProfiledEnvironmentOptions)
        EnvironmentFactory.run_preflight(parsed.inner_type, kwargs=parsed.inner_kwargs)
