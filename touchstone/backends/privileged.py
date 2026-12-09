"""Harbor environment wrapper that uploads read-only host mounts after start.

Harbor's cloud providers rewrite host bind mounts to empty VM directories via
``self_bind_mount``. Wrapping the inner environment with this class passes
``mounts=[]`` to the provider, uploads each local directory or file after
``start()``, and marks read-only targets non-writable.
"""

from __future__ import annotations

import shlex
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.environments.options import EnvironmentOptions
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import EnvironmentConfig as TrialEnvConfig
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


async def _upload_item(env: BaseEnvironment, item: PrivilegedUploadItem) -> None:
    source = Path(item.source)
    if source.is_dir():
        await env.ensure_dirs([item.target])
        await env.upload_dir(source, item.target)
        return
    if source.is_file():
        await env.ensure_dirs([str(PurePosixPath(item.target).parent)])
        await env.upload_file(source, item.target)
        return
    raise FileNotFoundError(f"Privileged mount source not found: {source}")


async def _lock_read_only(env: BaseEnvironment, uploads: list[PrivilegedUploadItem]) -> None:
    targets = [item.target for item in uploads if item.read_only]
    if not targets:
        return
    quoted = " ".join(shlex.quote(target) for target in targets)
    result = await env.exec(f"chmod -R a-w {quoted}", user="root")
    if result.return_code != 0:
        output = result.stderr or result.stdout or "no output"
        raise RuntimeError(f"Failed to mark privileged uploads read-only: {output}")


def _attach_uploads(env: BaseEnvironment, uploads: list[PrivilegedUploadItem]) -> BaseEnvironment:
    orig_start = env.start

    async def start_with_uploads(force_build: bool) -> None:
        await orig_start(force_build)
        for item in uploads:
            await _upload_item(env, item)
        await _lock_read_only(env, uploads)

    env.start = start_with_uploads  # type: ignore[method-assign]
    return env


class PrivilegedUploadEnvironment(BaseEnvironment):
    """Factory subclass returning the inner Harbor environment with post-start uploads."""

    options_model = PrivilegedUploadOptions
    options: PrivilegedUploadOptions

    def __new__(cls, **kwargs: Any) -> BaseEnvironment:  # type: ignore[misc]
        opt_dict = {k: kwargs.pop(k) for k in list(kwargs) if k in _OPTION_KEYS}
        parsed = cls.parse_options(opt_dict)
        assert isinstance(parsed, PrivilegedUploadOptions)

        inner_kwargs = {k: v for k, v in kwargs.items() if k != "mounts"}
        inner_kwargs.update(parsed.inner_kwargs)
        if "auto_mounting" in parsed.model_fields_set:
            inner_kwargs.setdefault("auto_mounting", parsed.auto_mounting)
        inner_kwargs["mounts"] = []
        inner = EnvironmentFactory.create_environment(type=parsed.inner_type, **inner_kwargs)
        return _attach_uploads(inner, parsed.uploads)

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
