"""Harbor environment wrapper that uploads read-only host mounts after start.

Harbor's cloud providers rewrite host bind mounts to empty VM directories via
``self_bind_mount``. Wrapping the inner environment with this class passes
``mounts=[]`` to the provider, uploads each local directory or file after
``start()``, and marks read-only targets non-writable.
"""

from __future__ import annotations

import contextlib
import logging
import shlex
from collections.abc import Generator, Sequence
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID

from harbor.environments.base import (
    BaseEnvironment,
    EnvironmentPath,
    ExecResult,
    OutputCallback,
)
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.factory import EnvironmentFactory
from harbor.environments.options import EnvironmentOptions
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import (
    EnvironmentConfig as TaskEnvConfig,
)
from harbor.models.task.config import (
    HealthcheckConfig,
    NetworkPolicy,
    TaskOS,
)
from harbor.models.trial.config import EnvironmentConfig as TrialEnvConfig
from harbor.models.trial.paths import TrialPaths
from pydantic import BaseModel, Field, model_validator

_OPTION_KEYS = frozenset({"inner_type", "inner_kwargs", "uploads", "auto_mounting"})


class PrivilegedUploadItem(BaseModel):
    """One host path to upload into a running cloud environment."""

    source: str
    target: str
    read_only: bool = True


class PrivilegedUploadOptions(EnvironmentOptions):
    """Typed kwargs accepted by ``PrivilegedUploadEnvironment``."""

    inner_type: EnvironmentType
    inner_kwargs: dict[str, Any] = Field(default_factory=dict)
    uploads: list[PrivilegedUploadItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_inner_options(self) -> PrivilegedUploadOptions:
        EnvironmentFactory.validate_options(
            TrialEnvConfig(type=self.inner_type, kwargs=dict(self.inner_kwargs))
        )
        return self


class PrivilegedUploadEnvironment(BaseEnvironment):
    """Delegates to a Harbor cloud environment and uploads mounted host files."""

    options_model = PrivilegedUploadOptions
    options: PrivilegedUploadOptions

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: TaskEnvConfig,
        logger: logging.Logger | None = None,
        **kwargs: Any,
    ) -> None:
        opt_dict = {k: kwargs.pop(k) for k in list(kwargs) if k in _OPTION_KEYS}
        parsed = type(self).parse_options(opt_dict)
        assert isinstance(parsed, PrivilegedUploadOptions)
        self.options = parsed

        inner_runtime = {k: v for k, v in kwargs.items() if k != "mounts"}
        inner_kwargs = dict(self.options.inner_kwargs)
        if (
            "auto_mounting" in self.options.model_fields_set
            and "auto_mounting" not in inner_kwargs
        ):
            inner_kwargs["auto_mounting"] = self.options.auto_mounting
        self._inner = EnvironmentFactory.create_environment(
            type=self.options.inner_type,
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            logger=logger,
            mounts=[],
            **inner_runtime,
            **inner_kwargs,
        )
        self.options = self.options.model_copy(
            update={"auto_mounting": self._inner.auto_mounting}
        )
        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            logger=logger,
            mounts=[],
            auto_mounting=self._inner.auto_mounting,
            **inner_runtime,
        )

    @staticmethod
    def type() -> str:
        return "privileged-upload"

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        parsed = cls.parse_options(kwargs)
        assert isinstance(parsed, PrivilegedUploadOptions)
        for item in parsed.uploads:
            if not Path(item.source).exists():
                raise FileNotFoundError(f"Privileged mount source not found: {item.source}")
        EnvironmentFactory.run_preflight(parsed.inner_type, kwargs=parsed.inner_kwargs)

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return self._inner.capabilities

    @property
    def os(self) -> TaskOS:
        return self._inner.os

    @property
    def context_id(self) -> UUID | None:  # type: ignore[override]
        return self._inner.context_id

    @context_id.setter
    def context_id(self, value: UUID | None) -> None:
        self._inner.context_id = value

    @property
    def auto_mounting(self) -> bool:  # type: ignore[override]
        return self._inner.auto_mounting

    @auto_mounting.setter
    def auto_mounting(self, value: bool) -> None:
        self._inner.auto_mounting = value

    @property
    def default_user(self) -> str | int | None:  # type: ignore[override]
        return self._inner.default_user

    @default_user.setter
    def default_user(self, value: str | int | None) -> None:
        self._inner.default_user = value

    def _validate_definition(self) -> None:
        self._inner._validate_definition()

    def _validate_resource_mode_support(self) -> None:
        self._inner._validate_resource_mode_support()

    async def _upload_item(self, item: PrivilegedUploadItem) -> None:
        source = Path(item.source)
        if source.is_dir():
            await self._inner.ensure_dirs([item.target])
            await self._inner.upload_dir(source, item.target)
            return
        if source.is_file():
            parent = str(PurePosixPath(item.target).parent)
            await self._inner.ensure_dirs([parent])
            await self._inner.upload_file(source, item.target)
            return
        raise FileNotFoundError(f"Privileged mount source not found: {source}")

    async def _lock_read_only_targets(self) -> None:
        targets = [item.target for item in self.options.uploads if item.read_only]
        if not targets:
            return
        quoted = " ".join(shlex.quote(target) for target in targets)
        result = await self._inner.exec(f"chmod -R a-w {quoted}", user="root")
        if result.return_code != 0:
            output = result.stderr or result.stdout or "no output"
            raise RuntimeError(f"Failed to mark privileged uploads read-only: {output}")

    async def start(self, force_build: bool) -> None:
        await self._inner.start(force_build)
        for item in self.options.uploads:
            await self._upload_item(item)
        await self._lock_read_only_targets()

    async def stop(self, delete: bool) -> None:
        await self._inner.stop(delete)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self._inner.exec(
            command,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=user,
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self._inner.upload_file(source_path, target_path)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self._inner.upload_dir(source_dir, target_dir)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._inner.download_file(source_path, target_path)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await self._inner.download_dir(source_dir, target_dir)

    async def download_dir_with_exclusions(
        self,
        *,
        source_dir: str,
        target_dir: Path | str,
        exclude: list[str],
    ) -> None:
        await self._inner.download_dir_with_exclusions(
            source_dir=source_dir,
            target_dir=target_dir,
            exclude=exclude,
        )

    async def download_dir_filtered(
        self,
        *,
        source_dir: str,
        target_dir: Path | str,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        protect: Sequence[str] | None = None,
    ) -> None:
        await self._inner.download_dir_filtered(
            source_dir=source_dir,
            target_dir=target_dir,
            include=include,
            exclude=exclude,
            protect=protect,
        )

    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        return await self._inner.is_dir(path, user=user)

    async def is_file(self, path: str, user: str | int | None = None) -> bool:
        return await self._inner.is_file(path, user=user)

    def is_path_mounted(self, environment_path: EnvironmentPath, host_path: Path) -> bool:
        return self._inner.is_path_mounted(environment_path, host_path)

    async def prepare_logs_for_host(self) -> None:
        await self._inner.prepare_logs_for_host()

    async def ensure_dirs(
        self,
        dirs: Sequence[EnvironmentPath],
        *,
        chmod: bool = True,
    ) -> ExecResult | None:
        return await self._inner.ensure_dirs(dirs, chmod=chmod)

    async def reset_dirs(
        self,
        *,
        remove_dirs: Sequence[EnvironmentPath],
        create_dirs: Sequence[EnvironmentPath],
        chmod_dirs: Sequence[EnvironmentPath] | None = None,
    ) -> ExecResult:
        return await self._inner.reset_dirs(
            remove_dirs=remove_dirs,
            create_dirs=create_dirs,
            chmod_dirs=chmod_dirs,
        )

    async def empty_dirs(
        self,
        dirs: Sequence[EnvironmentPath],
        *,
        chmod: bool = True,
    ) -> ExecResult | None:
        return await self._inner.empty_dirs(dirs, chmod=chmod)

    async def service_exec(
        self,
        command: str,
        *,
        service: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self._inner.service_exec(
            command,
            service=service,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=user,
        )

    async def service_download_file(
        self,
        source_path: str,
        target_path: Path | str,
        *,
        service: str | None = None,
    ) -> None:
        await self._inner.service_download_file(source_path, target_path, service=service)

    async def service_download_dir(
        self,
        source_dir: str,
        target_dir: Path | str,
        *,
        service: str | None = None,
    ) -> None:
        await self._inner.service_download_dir(source_dir, target_dir, service=service)

    async def service_download_dir_with_exclusions(
        self,
        *,
        source_dir: str,
        target_dir: Path | str,
        exclude: list[str],
        service: str | None = None,
    ) -> None:
        await self._inner.service_download_dir_with_exclusions(
            source_dir=source_dir,
            target_dir=target_dir,
            exclude=exclude,
            service=service,
        )

    async def service_is_dir(
        self,
        path: str,
        *,
        service: str | None = None,
        user: str | int | None = None,
    ) -> bool:
        return await self._inner.service_is_dir(path, service=service, user=user)

    async def stop_service(self, service: str) -> None:
        await self._inner.stop_service(service)

    async def run_healthcheck(self, healthcheck: HealthcheckConfig | None = None) -> None:
        await self._inner.run_healthcheck(healthcheck)

    async def set_network_policy(self, network_policy: NetworkPolicy) -> None:
        await self._inner.set_network_policy(network_policy)

    @contextlib.contextmanager
    def with_default_user(self, user: str | int | None) -> Generator[None, None, None]:
        with self._inner.with_default_user(user):
            yield

    @contextlib.contextmanager
    def scoped_exec_env(self, env: dict[str, str]) -> Generator[None, None, None]:
        with self._inner.scoped_exec_env(env):
            yield

    @contextlib.contextmanager
    def scoped_output_callback(
        self, callback: OutputCallback | None
    ) -> Generator[None, None, None]:
        with self._inner.scoped_output_callback(callback):
            yield
