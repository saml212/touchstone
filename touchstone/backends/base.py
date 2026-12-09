"""Backend protocol, subprocess runner abstraction, and shared helpers."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult

ARCH_ALIASES: dict[str, str] = {
    "x86_64": "amd64",
    "x64": "amd64",
    "amd64": "amd64",
    "aarch64": "arm64",
    "arm64": "arm64",
    "arm64v8": "arm64",
}


class Backend(Protocol):
    """Execution backend that runs a Harbor ``JobConfig``."""

    name: str

    def arch(self) -> str:
        """Return target container architecture, e.g. ``'linux/amd64'``."""
        ...

    def preflight(self) -> None:
        """Fail fast with a clear error if this backend is not usable."""
        ...

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        """Execute a Harbor job and return ``(job_dir, job_result)``."""
        ...


@dataclass(frozen=True)
class CommandResult:
    """Result of invoking a single external command."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    """Injectable subprocess runner so tests can fake external commands."""

    def __call__(
        self,
        cmd: list[str],
        *,
        stdin: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult: ...


def run_subprocess(
    cmd: list[str],
    *,
    stdin: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> CommandResult:
    """Default ``CommandRunner`` backed by ``subprocess.run``."""
    try:
        proc = subprocess.run(
            cmd,
            input=stdin,
            text=True,
            capture_output=True,
            env=dict(env) if env is not None else None,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        return CommandResult(returncode=127, stderr=str(exc))
    except subprocess.TimeoutExpired as exc:
        return CommandResult(returncode=124, stderr=f"Command timed out after {exc.timeout}s")
    return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def normalize_arch(raw: str) -> str:
    """Normalize an ``os/arch`` string such as ``linux/aarch64`` -> ``linux/arm64``."""
    cleaned = raw.strip().lower()
    if "/" not in cleaned:
        return f"linux/{ARCH_ALIASES.get(cleaned, cleaned)}"
    os_name, arch_part = cleaned.split("/", 1)
    arch_part = arch_part.split("/", 1)[0]
    return f"{os_name}/{ARCH_ALIASES.get(arch_part, arch_part)}"


_DOCKER_HOST_LOCK = threading.Lock()
_DOCKER_HOST_REFS = 0
_DOCKER_HOST_SET_BY_US = False


def _acquire_docker_host(docker_host: str) -> bool:
    global _DOCKER_HOST_REFS, _DOCKER_HOST_SET_BY_US
    with _DOCKER_HOST_LOCK:
        current = os.environ.get("DOCKER_HOST")
        if not current:
            os.environ["DOCKER_HOST"] = docker_host
            _DOCKER_HOST_SET_BY_US = True
            _DOCKER_HOST_REFS = 1
            return True
        if _DOCKER_HOST_SET_BY_US and current == docker_host:
            _DOCKER_HOST_REFS += 1
            return True
        return False


def _release_docker_host() -> None:
    global _DOCKER_HOST_REFS, _DOCKER_HOST_SET_BY_US
    with _DOCKER_HOST_LOCK:
        _DOCKER_HOST_REFS = max(0, _DOCKER_HOST_REFS - 1)
        if _DOCKER_HOST_REFS == 0:
            _DOCKER_HOST_SET_BY_US = False
            os.environ.pop("DOCKER_HOST", None)


@contextlib.contextmanager
def docker_host_env(docker_host: str | None) -> Generator[None, None, None]:
    """Set ``DOCKER_HOST`` for the duration of a call only when unset (concurrency-safe)."""
    if not docker_host or not _acquire_docker_host(docker_host):
        yield
        return
    try:
        yield
    finally:
        _release_docker_host()


def env_with_docker_host(
    docker_host: str | None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return an env mapping with ``DOCKER_HOST`` applied only when unset."""
    env = dict(os.environ if base_env is None else base_env)
    if docker_host and not env.get("DOCKER_HOST"):
        env["DOCKER_HOST"] = docker_host
    return env
