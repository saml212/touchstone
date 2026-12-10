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
    "backend_name_for_env_type",
    "load_backend",
    "normalize_arch",
    "resolve_backend_name",
    "run_subprocess",
]


def backend_name_for_env_type(env_type: Any) -> str | None:
    """Map a Harbor ``EnvironmentType`` (or string) onto a Touchstone backend name."""
    if env_type is None:
        return None
    raw = str(getattr(env_type, "value", env_type)).strip().lower()
    if not raw:
        return None
    return "local" if raw == "docker" else raw


def resolve_backend_name(
    backend: str | None, env_type: EnvironmentType | None
) -> str | None:
    """Resolve --backend / --env-type flags into a backend name override (or None)."""
    if backend is not None and env_type is not None:
        raise ValueError("Pass either --backend or --env-type, not both.")
    if backend is not None:
        return backend
    return backend_name_for_env_type(env_type)


def load_backend(
    name: str | None = None,
    *,
    settings: Settings | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    runner: CommandRunner | None = None,
) -> Backend:
    """Build the active ``Backend`` from settings and an optional name override."""
    resolved = load_settings(backend=name) if settings is None else settings
    active = name.strip() if name is not None and name.strip() else resolved.backend
    options = resolved.options_for(active)
    if extra_kwargs:
        options.update(extra_kwargs)

    if active == "local":
        return LocalBackend(options, runner=runner)
    resolved_runner = run_subprocess if runner is None else runner
    if active == "ssh":
        return RemoteSSHBackend(options, runner=resolved_runner)
    try:
        env_type = EnvironmentType(active)
    except ValueError:
        raise ValueError(
            f"Unknown backend {active!r}. Expected 'local', 'ssh', or a Harbor environment type."
        ) from None
    return HarborBackend(env_type, options, runner=resolved_runner)
