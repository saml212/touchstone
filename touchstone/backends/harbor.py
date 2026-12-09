"""Harbor EnvironmentType execution backend (EC2, Modal, Daytona, Podman, ...)."""

from __future__ import annotations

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

from touchstone.backends.base import CommandRunner, normalize_arch, run_subprocess

PRIVILEGED_IMPORT_PATH = "touchstone.backends.privileged:PrivilegedUploadEnvironment"
_GRAVITON_RE = re.compile(r"^(?:a1|[a-z]+\d+g)")
_DEFAULT_EC2_INSTANCE_TYPE = "m7i-flex.large"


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
        self.delete: bool | None = opts.pop("delete", None)
        self.force_build: bool | None = opts.pop("force_build", None)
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
        platform = self._env_kwargs.get("platform")
        return normalize_arch(str(platform)) if platform else "linux/amd64"

    def preflight(self) -> None:
        self._validate_options(self._env_kwargs)
        try:
            EnvironmentFactory.run_preflight(self.env_type, kwargs=self._env_kwargs)
        except SystemExit as exc:
            raise RuntimeError(str(exc)) from None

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

    def _prepare_config(self, config: JobConfig) -> JobConfig:
        prepared = config.model_copy(deep=True)
        merged_kwargs = {**self._env_kwargs, **prepared.environment.kwargs}
        self._validate_options(merged_kwargs)
        self._check_concurrency(prepared, merged_kwargs)

        updates: dict[str, Any] = {}
        if self.delete is not None:
            updates["delete"] = self.delete
        if self.force_build is not None:
            updates["force_build"] = self.force_build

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
        else:
            updates["type"] = self.env_type
            updates["import_path"] = None
            updates["kwargs"] = merged_kwargs

        prepared.environment = prepared.environment.model_copy(update=updates)
        return prepared

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        prepared = self._prepare_config(config)
        job = await harbor.job.Job.create(prepared)
        result = await job.run()
        return Path(job.job_dir), result
