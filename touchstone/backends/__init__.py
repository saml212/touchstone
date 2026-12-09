"""Execution backends for running Harbor ``JobConfig`` objects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harbor.models.environment_type import EnvironmentType

from touchstone.backends.base import (
    Backend,
    CommandResult,
    CommandRunner,
    normalize_arch,
    run_subprocess,
)
from touchstone.backends.harbor import HarborBackend
from touchstone.backends.local import LocalBackend
from touchstone.backends.privileged import PrivilegedUploadEnvironment
from touchstone.backends.ssh import RemoteSSHBackend
from touchstone.settings import Settings, load_settings

__all__ = [
    "Backend",
    "CommandResult",
    "CommandRunner",
    "HarborBackend",
    "LocalBackend",
    "PrivilegedUploadEnvironment",
    "RemoteSSHBackend",
    "load_backend",
    "normalize_arch",
    "run_subprocess",
]


def load_backend(
    name: str | None = None,
    *,
    settings: Settings | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    runner: CommandRunner = run_subprocess,
) -> Backend:
    """Build the active ``Backend`` from settings and an optional name override."""
    resolved = load_settings(backend=name) if settings is None else settings
    active = name.strip() if name is not None and name.strip() else resolved.backend
    options = resolved.options_for(active)
    if extra_kwargs:
        options.update(extra_kwargs)

    if active == "local":
        return LocalBackend(options, runner=runner)
    if active == "ssh":
        return RemoteSSHBackend(options, runner=runner)
    try:
        env_type = EnvironmentType(active)
    except ValueError:
        raise ValueError(
            f"Unknown backend {active!r}. Expected 'local', 'ssh', or a Harbor environment type."
        ) from None
    return HarborBackend(env_type, options, runner=runner)
