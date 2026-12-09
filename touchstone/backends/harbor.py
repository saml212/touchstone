"""Harbor EnvironmentType execution backend (EC2, Modal, Daytona, Podman, ...)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import harbor.job
from harbor.environments.factory import EnvironmentFactory
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import EnvironmentConfig, ServiceVolumeConfig

from touchstone.backends import ec2_guard
from touchstone.backends.base import ARCH_ALIASES, CommandRunner, normalize_arch, run_subprocess
from touchstone.profiles.env import PROFILED_IMPORT_PATH

PRIVILEGED_IMPORT_PATH = "touchstone.backends.privileged:PrivilegedUploadEnvironment"
AGY_HOST_IMPORT_PATH = "touchstone.agents.agy_host:AgyHost"
_GRAVITON_RE = re.compile(r"^(?:a1|[a-z]+\d+g)")
_DEFAULT_EC2_INSTANCE_TYPE = "m7i-flex.large"
EC2_START_TIMEOUT_MULTIPLIER = 8.0


def _platform_to_arch(platform: Any) -> str | None:
    if not isinstance(platform, str):
        return None
    parts = [p.strip().lower() for p in platform.split("/") if p.strip()]
    return normalize_arch(platform) if any(part in ARCH_ALIASES for part in parts) else None


def _check_ec2_credentials(kwargs: Mapping[str, Any]) -> None:
    import boto3

    session = boto3.Session(
        profile_name=kwargs.get("aws_profile"),
        region_name=kwargs.get("region"),
    )
    if session.get_credentials() is None:
        raise RuntimeError(
            "AWS credentials not found for EC2 backend. "
            "Configure AWS_PROFILE, AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, SSO, or an IAM role."
        )


def ec2_instance_arch(instance_type: str | None) -> str:
    """Infer container architecture from an AWS EC2 instance type."""
    family = (instance_type or _DEFAULT_EC2_INSTANCE_TYPE).lower().split(".", 1)[0]
    return "linux/arm64" if _GRAVITON_RE.match(family) else "linux/amd64"


def _validate_ec2_mode(launch_mode: Any, kwargs: Mapping[str, Any]) -> None:
    if launch_mode not in {"ephemeral", "attach"}:
        raise ValueError("EC2 launch_mode must be 'ephemeral' or 'attach'.")
    if launch_mode == "ephemeral" and not kwargs.get("ami_id"):
        raise ValueError("EC2 launch_mode='ephemeral' requires ami_id.")
    if launch_mode == "attach" and not kwargs.get("instance_id"):
        raise ValueError("EC2 launch_mode='attach' requires instance_id.")


def _validate_ec2_options(kwargs: Mapping[str, Any]) -> None:
    launch_mode = kwargs.get("launch_mode", "ephemeral")
    _validate_ec2_mode(launch_mode, kwargs)
    if (
        launch_mode == "ephemeral"
        and kwargs.get("use_public_ip") is False
        and not kwargs.get("subnet_id")
    ):
        raise ValueError("EC2 use_public_ip=False requires subnet_id.")
    ssh_key = kwargs.get("ssh_key_path")
    if ssh_key is not None and not Path(str(ssh_key)).expanduser().is_file():
        raise FileNotFoundError(f"EC2 ssh_key_path not found: {ssh_key}")


def _is_ephemeral_ec2(env_type: EnvironmentType, opts: Mapping[str, Any]) -> bool:
    return env_type == EnvironmentType.EC2 and opts.get("launch_mode", "ephemeral") == "ephemeral"


def _parse_optional_bool(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"Option '{name}' must be a boolean, got {value!r}.")
    return value


def _resolve_keep_instances(
    env_type: EnvironmentType, opts: dict[str, Any], delete: bool | None
) -> tuple[bool, bool | None]:
    if env_type != EnvironmentType.EC2:
        return False, delete
    raw_keep = opts.pop("keep_instances", False)
    if not isinstance(raw_keep, bool):
        raise ValueError(f"Option 'keep_instances' must be a boolean, got {raw_keep!r}.")
    if raw_keep and delete is None:
        return True, False
    if delete is False and not raw_keep and _is_ephemeral_ec2(env_type, opts):
        raise ValueError(
            "EC2 'delete = false' conflicts with Touchstone's instance guard; "
            "set 'keep_instances = true' in [backend.ec2] to leave instances running."
        )
    return raw_keep, delete


def _parse_start_timeout_multiplier(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("start_timeout_multiplier must be a positive number")
    return float(value)


def _mounts_to_uploads(mounts: list[ServiceVolumeConfig]) -> list[dict[str, Any]]:
    uploads: list[dict[str, Any]] = []
    for mount in mounts:
        mount_type = mount.get("type", "bind")
        if mount_type != "bind":
            raise ValueError(
                f"Cloud backends only support bind mounts via upload wrapper, got {mount_type!r}"
            )
        uploads.append(
            {
                "source": str(Path(mount["source"]).resolve()),
                "target": mount["target"],
                "read_only": bool(mount.get("read_only", False)),
            }
        )
    return uploads


class HarborBackend:
    """Runs Harbor jobs on any built-in Harbor ``EnvironmentType``."""

    def __init__(
        self,
        env_type: EnvironmentType,
        options: Mapping[str, Any] | None = None,
        *,
        runner: CommandRunner = run_subprocess,
    ) -> None:
        self.env_type = env_type
        self.name: str = env_type.value
        opts = dict(options or {})
        raw_arch = opts.pop("arch", None)
        self._arch_override: str | None = normalize_arch(raw_arch) if raw_arch else None
        delete = _parse_optional_bool(opts.pop("delete", None), "delete")
        self.force_build: bool | None = _parse_optional_bool(
            opts.pop("force_build", None), "force_build"
        )
        # Touchstone terminates every ephemeral EC2 instance a run launched when the run ends;
        # keep_instances = true in [backend.ec2] leaves them running for debugging.
        self.keep_instances, self.delete = _resolve_keep_instances(env_type, opts, delete)
        # An ephemeral EC2 trial boots a VM and installs Docker before the task's own build
        # starts, so the task's build_timeout_sec is stretched by this factor there.
        default_multiplier = (
            EC2_START_TIMEOUT_MULTIPLIER if _is_ephemeral_ec2(env_type, opts) else None
        )
        self.start_timeout_multiplier: float | None = _parse_start_timeout_multiplier(
            opts.pop("start_timeout_multiplier", default_multiplier)
        )
        self._env_kwargs: dict[str, Any] = opts
        self._cached_arch: str | None = None
        self._runner = runner

    def _validate_options(self, kwargs: Mapping[str, Any]) -> None:
        EnvironmentFactory.validate_options(
            EnvironmentConfig(type=self.env_type, kwargs=dict(kwargs))
        )
        if self.env_type == EnvironmentType.EC2:
            _validate_ec2_options(kwargs)

    def _detect_local_engine_arch(self, binary: str) -> str:
        res = self._runner(
            [binary, "info", "--format", "{{.OSType}}/{{.Architecture}}"],
            timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            raise RuntimeError(f"{binary} daemon is not usable: {detail}")
        return normalize_arch(res.stdout.strip().splitlines()[0])

    def arch(self) -> str:
        if self._arch_override is not None:
            return self._arch_override
        if self._cached_arch is not None:
            return self._cached_arch
        if self.env_type == EnvironmentType.EC2:
            return ec2_instance_arch(self._env_kwargs.get("instance_type"))
        if self.env_type == EnvironmentType.APPLE_CONTAINER:
            return "linux/arm64"
        if self.env_type in (EnvironmentType.DOCKER, EnvironmentType.PODMAN):
            self._cached_arch = self._detect_local_engine_arch(self.env_type.value)
            return self._cached_arch
        return _platform_to_arch(self._env_kwargs.get("platform")) or "linux/amd64"

    def preflight(self) -> None:
        self._validate_options(self._env_kwargs)
        try:
            EnvironmentFactory.run_preflight(self.env_type, kwargs=self._env_kwargs)
        except SystemExit as exc:
            raise RuntimeError(str(exc)) from None
        if self.env_type == EnvironmentType.EC2:
            _check_ec2_credentials(self._env_kwargs)

    def _check_concurrency(self, config: JobConfig, merged_kwargs: Mapping[str, Any]) -> None:
        if (
            self.env_type == EnvironmentType.EC2
            and merged_kwargs.get("launch_mode", "ephemeral") == "attach"
            and config.n_concurrent_trials > 1
        ):
            raise ValueError(
                "EC2 launch_mode='attach' is unsafe with n_concurrent_trials > 1 "
                "(concurrent trials share /logs/* on the host). Use launch_mode='ephemeral', "
                "n_concurrent_trials=1, or backend='ssh'."
            )

    def _check_agent_compatibility(self, config: JobConfig) -> None:
        if self.env_type == EnvironmentType.DOCKER:
            return
        if any((agent.import_path or "") == AGY_HOST_IMPORT_PATH for agent in config.agents):
            raise ValueError(
                f"Agent 'agy-host' requires Docker ('local' or 'ssh' backend) and is not "
                f"supported on backend '{self.name}'. Use a Harbor in-container agent instead."
            )

    def _merged_inner_kwargs(self, env_cfg: EnvironmentConfig) -> dict[str, Any]:
        if env_cfg.import_path == PROFILED_IMPORT_PATH:
            return {**self._env_kwargs, **dict(env_cfg.kwargs.get("inner_kwargs") or {})}
        return {**self._env_kwargs, **env_cfg.kwargs}

    def _prepare_config(self, config: JobConfig) -> JobConfig:
        prepared = config.model_copy(deep=True)
        merged_kwargs = self._merged_inner_kwargs(prepared.environment)
        self._validate_options(merged_kwargs)
        self._check_concurrency(prepared, merged_kwargs)
        self._check_agent_compatibility(prepared)

        updates: dict[str, Any] = {}
        if self.delete is not None:
            updates["delete"] = self.delete
        if self.force_build is not None:
            updates["force_build"] = self.force_build

        inner_env_cfg = prepared.environment.model_copy(
            update={**updates, "type": self.env_type, "import_path": None, "kwargs": merged_kwargs}
        )
        EnvironmentFactory.validate_resource_policies(inner_env_cfg)

        mounts = prepared.environment.mounts
        if mounts:
            updates["type"] = None
            updates["import_path"] = PRIVILEGED_IMPORT_PATH
            updates["mounts"] = None
            updates["kwargs"] = {
                "inner_type": self.env_type.value,
                "inner_kwargs": merged_kwargs,
                "uploads": _mounts_to_uploads(mounts),
            }
        elif prepared.environment.import_path == PROFILED_IMPORT_PATH:
            profile_kw = {
                **prepared.environment.kwargs,
                "inner_type": self.env_type.value,
                "inner_kwargs": merged_kwargs,
            }
            updates["type"] = None
            updates["import_path"] = PROFILED_IMPORT_PATH
            updates["kwargs"] = profile_kw
        else:
            updates["type"] = self.env_type
            updates["import_path"] = None
            updates["kwargs"] = merged_kwargs

        prepared.environment = prepared.environment.model_copy(update=updates)
        if prepared.environment_build_timeout_multiplier is None:
            prepared.environment_build_timeout_multiplier = self.start_timeout_multiplier
        return prepared

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        if self.env_type != EnvironmentType.EC2:
            return await self._start(self._prepare_config(config))
        return await self._run_ec2(config)

    async def _start(self, prepared: JobConfig) -> tuple[Path, JobResult]:
        job = await harbor.job.Job.create(prepared)
        result = await job.run()
        return Path(job.job_dir), result

    def _with_ec2_tags(self, env_cfg: EnvironmentConfig, run_id: str) -> EnvironmentConfig:
        tagged_kw = ec2_guard.tagged(self._merged_inner_kwargs(env_cfg), run_id)
        if env_cfg.import_path == PROFILED_IMPORT_PATH:
            return env_cfg.model_copy(
                update={"kwargs": {**env_cfg.kwargs, "inner_kwargs": tagged_kw}}
            )
        return env_cfg.model_copy(update={"kwargs": tagged_kw})

    async def _run_ec2(self, config: JobConfig) -> tuple[Path, JobResult]:
        """Tag ephemeral EC2 instances with this run's id and terminate them when it ends."""
        kwargs = self._merged_inner_kwargs(config.environment)
        if kwargs.get("launch_mode", "ephemeral") != "ephemeral":
            return await self._start(self._prepare_config(config))
        run_id = ec2_guard.new_run_id()
        env = self._with_ec2_tags(config.environment, run_id)
        prepared = self._prepare_config(config.model_copy(update={"environment": env}))
        if self.keep_instances:
            return await self._start(prepared)
        return await ec2_guard.run_guarded(run_id, kwargs, lambda: self._start(prepared))
