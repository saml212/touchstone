"""Local Docker execution backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import harbor.job
from harbor.environments.factory import EnvironmentFactory
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import EnvironmentConfig

from touchstone.backends.base import (
    CommandRunner,
    docker_host_env,
    env_with_docker_host,
    normalize_arch,
    run_subprocess,
)
from touchstone.profiles.env import PROFILED_IMPORT_PATH


class LocalBackend:
    """Runs Harbor jobs against the local Docker daemon (Docker Desktop, Colima, Linux)."""

    name: str = "local"

    def __init__(
        self,
        options: Mapping[str, Any] | None = None,
        *,
        runner: CommandRunner | None = None,
    ) -> None:
        opts = dict(options or {})
        self.docker_host: str | None = opts.pop("docker_host", None)
        self.delete: bool | None = opts.pop("delete", None)
        raw_arch = opts.pop("arch", None)
        self._arch: str | None = normalize_arch(raw_arch) if raw_arch else None
        self._env_kwargs: dict[str, Any] = opts
        self._runner: CommandRunner | None = runner

    def _detect_arch(self) -> str:
        env = env_with_docker_host(self.docker_host)
        runner = run_subprocess if self._runner is None else self._runner
        res = runner(
            ["docker", "info", "--format", "{{.OSType}}/{{.Architecture}}"],
            env=env,
            timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            hint = f" (DOCKER_HOST={env['DOCKER_HOST']})" if env.get("DOCKER_HOST") else ""
            raise RuntimeError(f"Local Docker daemon is not usable{hint}: {detail}")
        return normalize_arch(res.stdout.strip().splitlines()[0])

    def arch(self) -> str:
        if self._arch is None:
            self._arch = self._detect_arch()
        return self._arch

    def preflight(self) -> None:
        EnvironmentFactory.validate_options(
            EnvironmentConfig(type=EnvironmentType.DOCKER, kwargs=self._env_kwargs)
        )
        detected = self._detect_arch()
        if self._arch is None:
            self._arch = detected

    def _prepare_config(self, config: JobConfig) -> JobConfig:
        prepared = config.model_copy(deep=True)
        if prepared.environment.import_path == PROFILED_IMPORT_PATH:
            raw_kw = dict(prepared.environment.kwargs)
            inner_kw = {**self._env_kwargs, **dict(raw_kw.get("inner_kwargs") or {})}
            raw_kw["inner_type"] = EnvironmentType.DOCKER.value
            raw_kw["inner_kwargs"] = inner_kw
            updates: dict[str, Any] = {"kwargs": raw_kw}
        else:
            merged_kwargs = {**self._env_kwargs, **prepared.environment.kwargs}
            updates = {"kwargs": merged_kwargs}
            if prepared.environment.import_path is None:
                updates["type"] = EnvironmentType.DOCKER
        if self.delete is not None:
            updates["delete"] = self.delete
        prepared.environment = prepared.environment.model_copy(update=updates)
        return prepared

    async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
        prepared = self._prepare_config(config)
        with docker_host_env(self.docker_host):
            job = await harbor.job.Job.create(prepared)
            result = await job.run()
        return Path(job.job_dir), result
