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

_ARCH_ALIASES: dict[str, str] = {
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
        mapped = _ARCH_ALIASES.get(cleaned, cleaned)
        return f"linux/{mapped}"
    os_name, arch_part = cleaned.split("/", 1)
    arch_part = arch_part.split("/", 1)[0]
    mapped = _ARCH_ALIASES.get(arch_part, arch_part)
    return f"{os_name}/{mapped}"


_DOCKER_HOST_LOCK = threading.Lock()
_managed_docker_host: str | None = None
_managed_refcount = 0


def _acquire_docker_host(docker_host: str) -> bool:
    global _managed_docker_host, _managed_refcount
    with _DOCKER_HOST_LOCK:
        if _managed_refcount > 0:
            if _managed_docker_host != docker_host:
                raise RuntimeError(
                    "Cannot run concurrent local Docker jobs with conflicting docker_host "
                    f"({_managed_docker_host!r} vs {docker_host!r})"
                )
            _managed_refcount += 1
            return True
        if os.environ.get("DOCKER_HOST"):
            return False
        os.environ["DOCKER_HOST"] = docker_host
        _managed_docker_host = docker_host
        _managed_refcount = 1
        return True


def _release_docker_host() -> None:
    global _managed_docker_host, _managed_refcount
    with _DOCKER_HOST_LOCK:
        _managed_refcount -= 1
        if _managed_refcount == 0:
            os.environ.pop("DOCKER_HOST", None)
            _managed_docker_host = None


@contextlib.contextmanager
def docker_host_env(docker_host: str | None) -> Generator[None, None, None]:
    """Refcounted ``DOCKER_HOST`` guard safe for concurrent in-process jobs."""
    if not docker_host:
        yield
        return
    acquired = _acquire_docker_host(docker_host)
    try:
        yield
    finally:
        if acquired:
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
