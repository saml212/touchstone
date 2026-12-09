"""Offline tests for execution backends, PrivilegedUploadEnvironment, EC2, and SSH."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import boto3
import pytest
from botocore.stub import Stubber
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.ec2 import EC2Environment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult, JobStats
from harbor.models.task.config import EnvironmentConfig as TaskEnvConfig
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.id import LocalTaskId
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    ResourceMode,
    TaskConfig,
    TrialConfig,
)
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import AgentInfo, TrialResult
from harbor.models.verifier.result import VerifierResult

from touchstone.backends import (
    CommandResult,
    HarborBackend,
    LocalBackend,
    PrivilegedUploadEnvironment,
    RemoteSSHBackend,
    ec2_guard,
    load_backend,
    normalize_arch,
)
from touchstone.backends.check import main as check_main
from touchstone.backends.check import run_backend_check, write_smoke_task
from touchstone.backends.harbor import PRIVILEGED_IMPORT_PATH, ec2_instance_arch
from touchstone.backends.ssh import resolve_forwarded_env
from touchstone.settings import Settings


def _fake_trial_result(task_path: Path, trial_dir: Path, reward: float = 1.0) -> TrialResult:
    return TrialResult(
        task_name=task_path.name,
        trial_name=trial_dir.name,
        trial_uri=trial_dir.as_uri(),
        task_id=LocalTaskId(path=task_path),
        task_checksum="abc123",
        config=TrialConfig(
            task=TaskConfig(path=task_path),
            agent=AgentConfig(name="oracle"),
        ),
        agent_info=AgentInfo(name="oracle", version="1.0"),
        verifier_result=VerifierResult(rewards={"reward": reward}),
    )


def _fake_job_result(trials: list[TrialResult]) -> JobResult:
    now = datetime.now(UTC)
    return JobResult(
        id=uuid4(),
        started_at=now,
        finished_at=now,
        n_total_trials=len(trials),
        stats=JobStats.from_trial_results(trials, n_total_trials=len(trials)),
        trial_results=trials,
    )


class _SpyRunner:
    """Deterministic fake CommandRunner recording every invocation."""

    def __init__(self, handler: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def __call__(
        self,
        cmd: list[str],
        *,
        stdin: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.calls.append({"cmd": list(cmd), "stdin": stdin, "env": env, "timeout": timeout})
        if self._handler is not None:
            return self._handler(cmd, stdin=stdin, env=env, timeout=timeout)
        return CommandResult(returncode=0)


class _FakeInnerEnv(BaseEnvironment):
    """Minimal fake BaseEnvironment to verify PrivilegedUploadEnvironment delegation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_mounts = kwargs.get("mounts")
        self.init_kwargs = dict(kwargs)
        self.events: list[tuple[Any, ...]] = []
        self.exec_return_code = 0
        super().__init__(*args, **kwargs)

    @staticmethod
    def type() -> str:
        return "fake-cloud"

    @classmethod
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        return EnvironmentResourceCapabilities(
            cpu_limit=True,
            memory_limit=True,
            fractional_cpus=True,
        )

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            docker_compose=True,
            disable_internet=True,
            mounted=True,
        )

    async def ensure_dirs(
        self,
        dirs: Any,
        *,
        chmod: bool = True,
    ) -> ExecResult | None:
        self.events.append(("ensure_dirs", list(dirs), chmod))
        return await super().ensure_dirs(dirs, chmod=chmod)

    def _validate_definition(self) -> None:
        self.events.append(("validate_definition",))

    async def start(self, force_build: bool) -> None:
        self.events.append(("start", force_build))

    async def stop(self, delete: bool) -> None:
        self.events.append(("stop", delete))

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.events.append(("upload_file", str(source_path), target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        self.events.append(("upload_dir", str(source_dir), target_dir))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        self.events.append(("download_file", source_path, str(target_path)))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        self.events.append(("download_dir", source_dir, str(target_dir)))

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.events.append(
            ("exec", command, user, self._resolve_user(user), self._merge_env(env))
        )
        return ExecResult(return_code=self.exec_return_code, stdout="ok")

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
        self.events.append(("service_exec", service, command))
        return ExecResult(return_code=0, stdout="svc")

    async def stop_service(self, service: str) -> None:
        self.events.append(("stop_service", service))


class TestLoadBackend:
    def test_load_local_ssh_and_cloud(self) -> None:
        settings = Settings(
            backend="local",
            backend_options={
                "local": {"docker_host": "unix:///colima.sock"},
                "ssh": {"host": "user@docker-host.example"},
                "ec2": {"region": "us-west-2", "ami_id": "ami-123"},
            },
        )
        local = load_backend(settings=settings)
        assert isinstance(local, LocalBackend)
        assert local.docker_host == "unix:///colima.sock"

        ssh = load_backend("ssh", settings=settings)
        assert isinstance(ssh, RemoteSSHBackend)
        assert ssh.name == "ssh:user@docker-host.example"

        ec2 = load_backend("ec2", settings=settings, extra_kwargs={"instance_type": "c7g.large"})
        assert isinstance(ec2, HarborBackend)
        assert ec2.name == "ec2"
        assert ec2.arch() == "linux/arm64"

    def test_unknown_backend_raises(self) -> None:
        settings = Settings(backend="not-a-backend")
        with pytest.raises(ValueError, match="Unknown backend"):
            load_backend(settings=settings)


class TestLocalBackend:
    def test_preflight_normalizes_arch_and_respects_docker_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DOCKER_HOST", raising=False)
        spy = _SpyRunner(lambda *a, **kw: CommandResult(0, stdout="linux/aarch64\n"))
        backend = LocalBackend({"docker_host": "unix:///custom.sock"}, runner=spy)
        backend.preflight()
        assert backend.arch() == "linux/arm64"
        assert spy.calls[0]["env"]["DOCKER_HOST"] == "unix:///custom.sock"

        # Existing DOCKER_HOST must win over [backend.local] docker_host.
        monkeypatch.setenv("DOCKER_HOST", "unix:///existing.sock")
        backend2 = LocalBackend({"docker_host": "unix:///custom.sock"}, runner=spy)
        backend2.preflight()
        assert spy.calls[1]["env"]["DOCKER_HOST"] == "unix:///existing.sock"

    def test_preflight_error_when_docker_unreachable(self) -> None:
        spy = _SpyRunner(lambda *a, **kw: CommandResult(1, stderr="Cannot connect to daemon"))
        backend = LocalBackend(runner=spy)
        with pytest.raises(RuntimeError, match="Cannot connect to daemon"):
            backend.preflight()

    async def test_run_calls_harbor_job_create_and_sets_docker_host_only_when_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harbor.job

        monkeypatch.delenv("DOCKER_HOST", raising=False)
        observed: dict[str, Any] = {}
        expected_dir = tmp_path / "jobs" / "j1"
        expected_result = _fake_job_result([])

        class FakeJob:
            job_dir = expected_dir

            async def run(self) -> JobResult:
                observed["run_docker_host"] = os.environ.get("DOCKER_HOST")
                return expected_result

        async def fake_create(config: JobConfig) -> FakeJob:
            observed["config"] = config
            observed["create_docker_host"] = os.environ.get("DOCKER_HOST")
            return FakeJob()

        monkeypatch.setattr(harbor.job.Job, "create", fake_create)

        backend = LocalBackend({"docker_host": "unix:///from-file.sock", "delete": False})
        cfg = JobConfig(job_name="j1", jobs_dir=tmp_path / "jobs")
        job_dir, result = await backend.run(cfg)

        assert job_dir == expected_dir
        assert result is expected_result
        assert observed["create_docker_host"] == "unix:///from-file.sock"
        assert observed["run_docker_host"] == "unix:///from-file.sock"
        assert observed["config"].environment.type == EnvironmentType.DOCKER
        assert observed["config"].environment.delete is False
        # Caller's config is not mutated and DOCKER_HOST is restored.
        assert cfg.environment.delete is True
        assert "DOCKER_HOST" not in os.environ

    async def test_run_does_not_override_existing_docker_host(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harbor.job

        monkeypatch.setenv("DOCKER_HOST", "unix:///env-wins.sock")
        seen_hosts: list[str | None] = []

        class FakeJob:
            job_dir = tmp_path / "j2"

            async def run(self) -> JobResult:
                seen_hosts.append(os.environ.get("DOCKER_HOST"))
                return _fake_job_result([])

        async def fake_create(config: JobConfig) -> FakeJob:
            seen_hosts.append(os.environ.get("DOCKER_HOST"))
            return FakeJob()

        monkeypatch.setattr(harbor.job.Job, "create", fake_create)
        backend = LocalBackend({"docker_host": "unix:///file-loses.sock"})
        await backend.run(JobConfig(job_name="j2", jobs_dir=tmp_path))
        assert seen_hosts == ["unix:///env-wins.sock", "unix:///env-wins.sock"]

    async def test_concurrent_runs_refcount_docker_host_and_reject_conflicts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harbor.job

        monkeypatch.delenv("DOCKER_HOST", raising=False)
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        second_started = asyncio.Event()
        observed_after_first_exit: list[str | None] = []

        class _Job:
            def __init__(self, name: str) -> None:
                self.job_dir = tmp_path / name
                self._name = name

            async def run(self) -> JobResult:
                if self._name == "first":
                    first_entered.set()
                    await release_first.wait()
                elif self._name == "second":
                    second_started.set()
                    await asyncio.sleep(0.05)
                    observed_after_first_exit.append(os.environ.get("DOCKER_HOST"))
                return _fake_job_result([])

        async def fake_create(config: JobConfig) -> _Job:
            return _Job(config.job_name)

        monkeypatch.setattr(harbor.job.Job, "create", fake_create)
        backend = LocalBackend({"docker_host": "unix:///shared.sock"})

        t1 = asyncio.create_task(backend.run(JobConfig(job_name="first", jobs_dir=tmp_path)))
        await first_entered.wait()

        # Conflicting docker_host fails closed while first is active.
        other = LocalBackend({"docker_host": "unix:///other.sock"})
        with pytest.raises(RuntimeError, match="conflicting docker_host"):
            await other.run(JobConfig(job_name="conflict", jobs_dir=tmp_path))

        # Same docker_host refcounts safely: first exiting does not wipe second's DOCKER_HOST.
        t2 = asyncio.create_task(backend.run(JobConfig(job_name="second", jobs_dir=tmp_path)))
        await second_started.wait()
        release_first.set()
        await t1
        await t2
        assert observed_after_first_exit == ["unix:///shared.sock"]
        assert "DOCKER_HOST" not in os.environ


class TestHarborCloudBackend:
    @pytest.mark.parametrize(
        ("instance_type", "expected"),
        [
            ("m7i-flex.large", "linux/amd64"),
            ("c7i.xlarge", "linux/amd64"),
            ("t3.large", "linux/amd64"),
            ("g5.xlarge", "linux/amd64"),
            ("g6.xlarge", "linux/amd64"),
            ("m7g.large", "linux/arm64"),
            ("c7gn.xlarge", "linux/arm64"),
            ("t4g.medium", "linux/arm64"),
            ("r8gd.2xlarge", "linux/arm64"),
            ("g5g.xlarge", "linux/arm64"),
            ("is4gen.medium", "linux/arm64"),
            ("im4gn.large", "linux/arm64"),
            ("hpc7g.4xlarge", "linux/arm64"),
            ("a1.medium", "linux/arm64"),
        ],
    )
    def test_ec2_arch_inference(self, instance_type: str, expected: str) -> None:
        assert ec2_instance_arch(instance_type) == expected

    def test_ec2_option_validation_via_harbor_factory(self) -> None:
        # Missing required region rejected by Harbor's EC2Options.
        with pytest.raises(ValueError, match="region"):
            HarborBackend(EnvironmentType.EC2, {"ami_id": "ami-123"}).preflight()

        # Unknown kwarg rejected by Harbor's extra='forbid' EC2Options.
        with pytest.raises(ValueError, match="Unknown option 'bogus_flag'"):
            HarborBackend(
                EnvironmentType.EC2,
                {"region": "us-west-2", "ami_id": "ami-123", "bogus_flag": True},
            ).preflight()

        # Ephemeral without ami_id rejected.
        with pytest.raises(ValueError, match="ami_id"):
            HarborBackend(EnvironmentType.EC2, {"region": "us-west-2"}).preflight()

        # Attach without instance_id rejected.
        with pytest.raises(ValueError, match="instance_id"):
            HarborBackend(
                EnvironmentType.EC2, {"region": "us-west-2", "launch_mode": "attach"}
            ).preflight()

        # use_public_ip=False without subnet_id rejected.
        with pytest.raises(ValueError, match="subnet_id"):
            HarborBackend(
                EnvironmentType.EC2,
                {"region": "us-west-2", "ami_id": "ami-123", "use_public_ip": False},
            ).preflight()

        # Touchstone-owned 'arch' option is stripped before Harbor's extra='forbid' options.
        ec2_with_arch = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-123", "arch": "linux/arm64"},
        )
        assert ec2_with_arch.arch() == "linux/arm64"
        ec2_with_arch._validate_options(ec2_with_arch._env_kwargs)

        modal_with_arch = HarborBackend(
            EnvironmentType.MODAL,
            {"arch": "linux/arm64", "region": "us-east"},
        )
        assert modal_with_arch.arch() == "linux/arm64"
        modal_with_arch._validate_options(modal_with_arch._env_kwargs)

        # Non-arch platform values (e.g. OS names) fall back to linux/amd64.
        cua = HarborBackend(EnvironmentType.CUA_CLOUD, {"platform": "ubuntu"})
        assert cua.arch() == "linux/amd64"

    def test_ec2_preflight_checks_aws_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(EnvironmentFactory, "run_preflight", lambda *a, **kw: None)

        class _NoCredsSession:
            def __init__(self, **kw: Any) -> None:
                pass

            def get_credentials(self) -> None:
                return None

        monkeypatch.setattr(boto3, "Session", _NoCredsSession)
        backend = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-123"},
        )
        with pytest.raises(RuntimeError, match="AWS credentials not found"):
            backend.preflight()

        class _HasCredsSession:
            def __init__(self, **kw: Any) -> None:
                pass

            def get_credentials(self) -> object:
                return object()

        monkeypatch.setattr(boto3, "Session", _HasCredsSession)
        backend.preflight()

    @pytest.mark.parametrize(
        "env_type",
        [EnvironmentType.PODMAN, EnvironmentType.APPLE_CONTAINER, EnvironmentType.EC2],
    )
    async def test_agy_host_rejected_on_non_docker_backends(
        self, env_type: EnvironmentType, tmp_path: Path
    ) -> None:
        opts = (
            {"region": "us-west-2", "ami_id": "ami-123"}
            if env_type == EnvironmentType.EC2
            else {}
        )
        backend = HarborBackend(env_type, opts)
        cfg = JobConfig(
            job_name="agy-check",
            jobs_dir=tmp_path,
            agents=[AgentConfig(import_path="touchstone.agents.agy_host:AgyHost")],
        )
        with pytest.raises(ValueError, match="agy-host"):
            await backend.run(cfg)

    async def test_wrapped_mounts_still_validate_inner_resource_policies(
        self, tmp_path: Path
    ) -> None:
        src_dir = tmp_path / "material"
        src_dir.mkdir()
        backend = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-123"},
        )
        cfg = JobConfig(
            job_name="fractional-cpu",
            jobs_dir=tmp_path,
            environment=EnvironmentConfig(
                override_cpus=0.5,
                cpu_enforcement_policy=ResourceMode.LIMIT,
                mounts=[
                    {
                        "type": "bind",
                        "source": str(src_dir),
                        "target": "/privileged/material",
                        "read_only": True,
                    }
                ],
            ),
        )
        with pytest.raises(ValueError, match="fractional|whole|integer|cpu"):
            await backend.run(cfg)

    async def test_ec2_rejects_attach_with_concurrency_gt_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harbor.job

        called = False

        async def fake_create(config: JobConfig) -> Any:
            nonlocal called
            called = True
            return SimpleNamespace(job_dir=tmp_path, run=lambda: _fake_job_result([]))

        monkeypatch.setattr(harbor.job.Job, "create", fake_create)
        backend = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "launch_mode": "attach", "instance_id": "i-abc123"},
        )
        with pytest.raises(ValueError, match="launch_mode='attach'"):
            await backend.run(JobConfig(n_concurrent_trials=2, jobs_dir=tmp_path))
        assert called is False

        # n_concurrent_trials=1 is allowed.
        async def ok_create(config: JobConfig) -> Any:
            class _J:
                job_dir = tmp_path

                async def run(self) -> JobResult:
                    return _fake_job_result([])

            return _J()

        monkeypatch.setattr(harbor.job.Job, "create", ok_create)
        job_dir, _ = await backend.run(JobConfig(n_concurrent_trials=1, jobs_dir=tmp_path))
        assert job_dir == tmp_path

    async def test_cloud_wraps_mounts_with_privileged_upload_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harbor.job

        captured: list[JobConfig] = []
        reaped_filters: list[list[dict[str, Any]]] = []

        class _FakeEC2Client:
            def get_paginator(self, _name: str) -> Any:
                def paginate(Filters: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    reaped_filters.append(Filters)
                    return [{"Reservations": []}]

                return SimpleNamespace(paginate=paginate)

        async def fake_create(config: JobConfig) -> Any:
            captured.append(config)

            class _J:
                job_dir = tmp_path / config.job_name

                async def run(self) -> JobResult:
                    return _fake_job_result([])

            return _J()

        monkeypatch.setattr(harbor.job.Job, "create", fake_create)
        monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: _FakeEC2Client())
        backend = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-123", "instance_type": "m7i-flex.large"},
        )
        # Without mounts: direct EC2 type.
        await backend.run(JobConfig(job_name="plain", jobs_dir=tmp_path))
        assert captured[0].environment.type == EnvironmentType.EC2
        assert captured[0].environment.import_path is None
        assert captured[0].environment.kwargs["region"] == "us-west-2"
        assert captured[0].environment.kwargs["tags"]["project"] == "touchstone"
        assert captured[0].environment.kwargs["tags"]["touchstone:run"]

        # With mounts: wrapped with PrivilegedUploadEnvironment.
        src_dir = tmp_path / "material"
        src_dir.mkdir()
        cfg = JobConfig(
            job_name="mounted",
            jobs_dir=tmp_path,
            environment=EnvironmentConfig(
                mounts=[
                    {
                        "type": "bind",
                        "source": str(src_dir),
                        "target": "/privileged/material",
                        "read_only": True,
                    }
                ]
            ),
        )
        await backend.run(cfg)
        env_cfg = captured[1].environment
        assert env_cfg.type is None
        assert env_cfg.import_path == PRIVILEGED_IMPORT_PATH
        assert env_cfg.mounts is None
        assert env_cfg.kwargs["inner_type"] == "ec2"
        assert env_cfg.kwargs["inner_kwargs"]["ami_id"] == "ami-123"
        assert env_cfg.kwargs["inner_kwargs"]["tags"]["project"] == "touchstone"
        assert env_cfg.kwargs["inner_kwargs"]["tags"]["touchstone:run"]
        assert len(reaped_filters) == 2
        assert env_cfg.kwargs["uploads"] == [
            {
                "source": str(src_dir.resolve()),
                "target": "/privileged/material",
                "read_only": True,
            }
        ]

    async def test_ec2_environment_boto3_calls_with_stubber(self, tmp_path: Path) -> None:
        env_dir = tmp_path / "env"
        env_dir.mkdir()
        (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
        trial_dir = tmp_path / "trial"
        trial_dir.mkdir()

        ec2_env = EC2Environment(
            environment_dir=env_dir,
            environment_name="demo",
            session_id="demo__1__env",
            trial_paths=TrialPaths(trial_dir=trial_dir),
            task_env_config=TaskEnvConfig(),
            region="us-west-2",
            ami_id="ami-0123456789abcdef0",
            instance_type="m7i-flex.large",
        )
        client = boto3.client(
            "ec2",
            region_name="us-west-2",
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
        )
        stubber = Stubber(client)
        stubber.add_response(
            "run_instances",
            {"Instances": [{"InstanceId": "i-0123456789abcdef0"}]},
        )
        stubber.add_response(
            "describe_instances",
            {
                "Reservations": [
                    {
                        "Instances": [
                            {
                                "InstanceId": "i-0123456789abcdef0",
                                "PublicIpAddress": "203.0.113.10",
                            }
                        ]
                    }
                ]
            },
        )
        stubber.activate()
        ec2_env._ec2_client = client
        try:
            instance_id = await ec2_env._launch_instance()
            assert instance_id == "i-0123456789abcdef0"
            ec2_env.instance_id = instance_id
            await ec2_env._resolve_host()
            assert ec2_env._host == "203.0.113.10"
            stubber.assert_no_pending_responses()
        finally:
            stubber.deactivate()


class TestPrivilegedUploadEnvironment:
    async def test_uploads_dirs_and_files_and_delegates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = tmp_path / "env"
        env_dir.mkdir()
        (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
        trial_dir = tmp_path / "trial"
        trial_dir.mkdir()

        mat_dir = tmp_path / "material"
        mat_dir.mkdir()
        (mat_dir / "notes.txt").write_text("hello")
        helper_file = tmp_path / "scigrade.py"
        helper_file.write_text("VALUE = 1\n")

        created_inners: list[_FakeInnerEnv] = []

        def fake_create_env(
            type: EnvironmentType,
            environment_dir: Path,
            environment_name: str,
            session_id: str,
            trial_paths: TrialPaths,
            task_env_config: TaskEnvConfig,
            logger: Any = None,
            **kwargs: Any,
        ) -> _FakeInnerEnv:
            assert type == EnvironmentType.EC2
            inner = _FakeInnerEnv(
                environment_dir=environment_dir,
                environment_name=environment_name,
                session_id=session_id,
                trial_paths=trial_paths,
                task_env_config=task_env_config,
                logger=logger,
                **kwargs,
            )
            created_inners.append(inner)
            return inner

        monkeypatch.setattr(EnvironmentFactory, "create_environment", fake_create_env)

        wrapper = PrivilegedUploadEnvironment(
            environment_dir=env_dir,
            environment_name="author",
            session_id="author__1__env",
            trial_paths=TrialPaths(trial_dir=trial_dir),
            task_env_config=TaskEnvConfig(),
            inner_type="ec2",
            inner_kwargs={"region": "us-west-2"},
            uploads=[
                {"source": str(mat_dir), "target": "/privileged/material", "read_only": True},
                {
                    "source": str(helper_file),
                    "target": "/privileged/helpers/scigrade.py",
                    "read_only": True,
                },
            ],
        )
        inner = created_inners[0]
        assert inner.init_mounts == []
        assert wrapper.capabilities.docker_compose is True

        ctx_id = uuid4()
        wrapper.context_id = ctx_id
        assert inner.context_id == ctx_id

        await wrapper.start(force_build=False)
        assert ("start", False) in inner.events
        ensure_mat_idx = inner.events.index(("ensure_dirs", ["/privileged/material"], True))
        upload_mat_idx = inner.events.index(("upload_dir", str(mat_dir), "/privileged/material"))
        assert ensure_mat_idx < upload_mat_idx
        ensure_helper_idx = inner.events.index(("ensure_dirs", ["/privileged/helpers"], True))
        upload_helper_idx = inner.events.index(
            ("upload_file", str(helper_file), "/privileged/helpers/scigrade.py")
        )
        assert ensure_helper_idx < upload_helper_idx
        chmod_calls = [
            ev for ev in inner.events if ev[0] == "exec" and "chmod -R a-w" in str(ev[1])
        ]
        assert len(chmod_calls) == 1
        assert chmod_calls[0][2] == "root"
        assert "/privileged/material" in chmod_calls[0][1]
        assert "/privileged/helpers/scigrade.py" in chmod_calls[0][1]

        with wrapper.with_default_user("student"), wrapper.scoped_exec_env({"API_KEY": "secret"}):
            await wrapper.exec("whoami")
        exec_call = [ev for ev in inner.events if ev[0] == "exec" and ev[1] == "whoami"][0]
        assert exec_call[3] == "student"
        assert exec_call[4] == {"API_KEY": "secret"}

        await wrapper.service_exec("pg_isready", service="db")
        await wrapper.stop_service("main")
        await wrapper.stop(delete=True)
        assert ("service_exec", "db", "pg_isready") in inner.events
        assert ("stop_service", "main") in inner.events
        assert ("stop", True) in inner.events

    def test_preflight_checks_missing_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[Any] = []
        monkeypatch.setattr(
            EnvironmentFactory, "run_preflight", lambda *a, **kw: called.append((a, kw))
        )
        with pytest.raises(FileNotFoundError, match="Privileged mount source not found"):
            PrivilegedUploadEnvironment.preflight(
                {
                    "inner_type": "ec2",
                    "inner_kwargs": {"region": "us-west-2"},
                    "uploads": [{"source": str(tmp_path / "missing"), "target": "/privileged/x"}],
                }
            )
        assert called == []

    def test_validate_options_delegates_to_inner_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown option 'bogus_inner'"):
            EnvironmentFactory.validate_options(
                EnvironmentConfig(
                    import_path=PRIVILEGED_IMPORT_PATH,
                    kwargs={
                        "inner_type": "ec2",
                        "inner_kwargs": {"region": "us-west-2", "bogus_inner": True},
                        "uploads": [],
                    },
                )
            )

    def test_create_environment_from_config_forwards_runtime_args_and_properties(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = tmp_path / "env"
        env_dir.mkdir()
        (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
        trial_dir = tmp_path / "trial"
        trial_dir.mkdir()
        created_inners: list[_FakeInnerEnv] = []

        def fake_create_env(**kwargs: Any) -> _FakeInnerEnv:
            kwargs.pop("type")
            inner = _FakeInnerEnv(**kwargs)
            created_inners.append(inner)
            return inner

        monkeypatch.setattr(EnvironmentFactory, "create_environment", fake_create_env)
        env_cfg = EnvironmentConfig(
            import_path=PRIVILEGED_IMPORT_PATH,
            override_cpus=0.5,
            override_memory_mb=1024,
            env={"FOO": "bar"},
            kwargs={
                "inner_type": "modal",
                "inner_kwargs": {"auto_mounting": True},
                "uploads": [],
            },
        )
        wrapper = EnvironmentFactory.create_environment_from_config(
            env_cfg,
            environment_dir=env_dir,
            environment_name="author",
            session_id="author__1__env",
            trial_paths=TrialPaths(trial_dir=trial_dir),
            task_env_config=TaskEnvConfig(cpus=0.5),
            network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        )
        assert isinstance(wrapper, PrivilegedUploadEnvironment)
        inner = created_inners[0]
        assert inner.init_kwargs["override_cpus"] == 0.5
        assert inner.init_kwargs["override_memory_mb"] == 1024
        assert inner.init_kwargs["persistent_env"] == {"FOO": "bar"}
        assert inner.auto_mounting is True
        assert wrapper.auto_mounting is True
        wrapper.default_user = "student"
        assert inner.default_user == "student"


class _FakeSSHHandler:
    def __init__(self, uploaded_config: dict[str, Any], run_call: dict[str, Any]) -> None:
        self._uploaded = uploaded_config
        self._run_call = run_call

    def _handle_ssh(self, cmd: list[str], stdin: str | None) -> CommandResult:
        script = cmd[-1]
        if "ARCH=" in script:
            return CommandResult(0, stdout="HOME=/home/runner\nARCH=linux/aarch64\n")
        if script.startswith("cat > "):
            assert stdin is not None
            self._uploaded["raw"] = stdin
            self._uploaded["data"] = json.loads(stdin)
            return CommandResult(0)
        if "harbor run --config" in script:
            self._run_call["cmd"] = cmd
            self._run_call["stdin"] = stdin
        return CommandResult(0)

    def _handle_rsync(self, cmd: list[str]) -> CommandResult:
        src, dst = cmd[-2], cmd[-1]
        if not (src.startswith("user@docker-host.example:") and "/jobs/" in src):
            return CommandResult(0)
        local_dest = Path(dst.rstrip("/"))
        local_dest.mkdir(parents=True, exist_ok=True)
        remote_task = Path(self._uploaded["data"]["tasks"][0]["path"])
        remote_trial_dir = Path("/home/runner/touchstone-runs/runs/j-ssh/jobs/j-ssh/my-task__abc")
        trial = _fake_trial_result(remote_task, remote_trial_dir, reward=1.0)
        trial_local = local_dest / trial.trial_name
        trial_local.mkdir(parents=True, exist_ok=True)
        (trial_local / "result.json").write_text(trial.model_dump_json())
        job_res = _fake_job_result([trial])
        (local_dest / "result.json").write_text(job_res.model_dump_json(exclude={"trial_results"}))
        return CommandResult(0)

    def __call__(
        self,
        cmd: list[str],
        *,
        stdin: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if cmd[0] == "ssh":
            return self._handle_ssh(cmd, stdin)
        if cmd[0] == "rsync":
            return self._handle_rsync(cmd)
        return CommandResult(1, stderr=f"unexpected command: {cmd}")


class TestRemoteSSHBackend:
    def test_resolve_forwarded_env_only_needed_keys(self) -> None:
        env = {
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "OPENAI_API_KEY": "sk-openai-unused",
            "EXTRA_FLAG": "yes",
            "UNRELATED_SECRET": "do-not-leak",
        }
        agents = [AgentConfig(name="claude-code", model_name="anthropic/claude-sonnet-4-6")]
        forwarded = resolve_forwarded_env(agents, extra_names=("EXTRA_FLAG",), environ=env)
        assert forwarded == {"ANTHROPIC_API_KEY": "sk-ant-secret", "EXTRA_FLAG": "yes"}

        # Claude Code with ANTHROPIC_AUTH_TOKEN and custom base URL.
        auth_token_env = {
            "ANTHROPIC_AUTH_TOKEN": "tok-ant-proxy",
            "ANTHROPIC_BASE_URL": "https://proxy.example/anthropic",
            "OPENAI_API_KEY": "sk-openai-unused",
        }
        assert resolve_forwarded_env(agents, environ=auth_token_env) == {
            "ANTHROPIC_AUTH_TOKEN": "tok-ant-proxy",
            "ANTHROPIC_BASE_URL": "https://proxy.example/anthropic",
        }

        # Terminus-2 with DeepSeek forwards only DeepSeek vars, not OpenAI.
        ds_env = {
            "DEEPSEEK_API_KEY": "sk-ds",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "OPENAI_API_KEY": "sk-openai-unused",
        }
        ds_agents = [AgentConfig(name="terminus-2", model_name="deepseek/deepseek-v4-pro")]
        assert resolve_forwarded_env(ds_agents, environ=ds_env) == {
            "DEEPSEEK_API_KEY": "sk-ds",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
        }

        # Codex forwards CODEX_API_KEY + OPENAI_BASE_URL.
        codex_env = {
            "CODEX_API_KEY": "sk-codex",
            "OPENAI_BASE_URL": "https://oai.example/v1",
            "ANTHROPIC_API_KEY": "sk-ant-unused",
        }
        assert resolve_forwarded_env(
            [AgentConfig(name="codex", model_name="openai/o4-mini")],
            environ=codex_env,
        ) == {"CODEX_API_KEY": "sk-codex", "OPENAI_BASE_URL": "https://oai.example/v1"}

        # Custom import_path agent with provider alias google -> gemini.
        custom_agents = [
            AgentConfig(import_path="custom.pkg:MyAgent", model_name="google/gemini-2.5-pro")
        ]
        assert resolve_forwarded_env(
            custom_agents,
            environ={"GEMINI_API_KEY": "sk-gem", "OPENAI_API_KEY": "unused"},
        ) == {"GEMINI_API_KEY": "sk-gem"}

        # Oracle and nop need no model API keys.
        no_keys = resolve_forwarded_env(
            [AgentConfig(name="oracle"), AgentConfig(name="nop")],
            environ=env,
        )
        assert no_keys == {}

    def test_ssh_option_validation_and_multi_host_pool_preflight(self) -> None:
        with pytest.raises(ValueError, match="either 'host' or 'hosts'"):
            RemoteSSHBackend({"host": "u@a", "hosts": ["u@b"]})
        with pytest.raises(ValueError, match="non-empty list"):
            RemoteSSHBackend({"hosts": []})
        with pytest.raises(ValueError, match="remote_root"):
            RemoteSSHBackend({"host": "u@a", "remote_root": "~other/runs"})

        # Mixed-architecture pool fails preflight.
        def mixed_arch(cmd: list[str], **kw: Any) -> CommandResult:
            host = cmd[-2]
            arch = "linux/x86_64" if host == "u@amd64" else "linux/aarch64"
            return CommandResult(0, stdout=f"HOME=/home/u\nARCH={arch}\n")

        mixed = RemoteSSHBackend({"hosts": ["u@amd64", "u@arm64"]}, runner=_SpyRunner(mixed_arch))
        with pytest.raises(RuntimeError, match="mixed Docker architectures"):
            mixed.preflight()

        # Uniform-architecture pool passes preflight and checks both uvx and rsync.
        uniform_spy = _SpyRunner(
            lambda cmd, **kw: CommandResult(0, stdout="HOME=/home/u\nARCH=linux/x86_64\n")
        )
        pool = RemoteSSHBackend({"hosts": ["u@ec2-1", "u@ec2-2"]}, runner=uniform_spy)
        assert pool.name == "ssh:2-hosts"
        pool.preflight()
        assert pool.arch() == "linux/amd64"
        assert len(uniform_spy.calls) == 2
        assert "command -v rsync" in uniform_spy.calls[0]["cmd"][-1]
        assert "command -v uvx" in uniform_spy.calls[0]["cmd"][-1]

    def test_preflight_extracts_home_arch_and_exports_docker_host(self) -> None:
        spy = _SpyRunner(
            lambda cmd, **kw: CommandResult(0, stdout="HOME=/home/dev\nARCH=linux/aarch64\n")
        )
        backend = RemoteSSHBackend(
            {
                "host": "user@docker-host.example",
                "docker_host": "unix:///colima/docker.sock",
            },
            runner=spy,
        )
        backend.preflight()
        assert backend.arch() == "linux/arm64"
        cmd = spy.calls[0]["cmd"]
        assert cmd[:10] == [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "user@docker-host.example",
        ]
        assert "DOCKER_HOST=unix:///colima/docker.sock" in cmd[10]

    async def test_run_end_to_end_stages_forwards_secrets_on_stdin_and_remaps(
        self, tmp_path: Path
    ) -> None:
        task_dir = write_smoke_task(tmp_path / "my-task")
        mount_dir = tmp_path / "material"
        mount_dir.mkdir()
        (mount_dir / "doc.md").write_text("notes")
        mount_file = tmp_path / "scigrade.py"
        mount_file.write_text("X = 1\n")
        jobs_dir = tmp_path / "jobs"

        uploaded_config: dict[str, Any] = {}
        run_call: dict[str, Any] = {}
        spy = _SpyRunner(_FakeSSHHandler(uploaded_config, run_call))
        backend = RemoteSSHBackend(
            {
                "host": "user@docker-host.example",
                "remote_root": "~/touchstone-runs",
                "docker_host": "unix:///path/to/.colima/default/docker.sock",
            },
            runner=spy,
            environ={
                "ANTHROPIC_API_KEY": "sk-ant-topsecret",
                "OPENAI_API_KEY": "sk-openai-should-not-forward",
            },
        )
        cfg = JobConfig(
            job_name="j-ssh",
            jobs_dir=jobs_dir,
            agents=[AgentConfig(name="claude-code", model_name="anthropic/claude-sonnet-4-6")],
            tasks=[TaskConfig(path=task_dir)],
            environment=EnvironmentConfig(
                mounts=[
                    {
                        "type": "bind",
                        "source": str(mount_dir),
                        "target": "/privileged/material",
                        "read_only": True,
                    },
                    {
                        "type": "bind",
                        "source": str(mount_file),
                        "target": "/privileged/helpers/scigrade.py",
                        "read_only": True,
                    },
                ]
            ),
        )

        job_dir, job_result = await backend.run(cfg)

        # Remote paths are absolute (expanded ~), preserve task basename, and hold no secrets.
        assert "sk-ant-topsecret" not in uploaded_config["raw"]
        assert uploaded_config["data"]["jobs_dir"] == "/home/runner/touchstone-runs/runs/j-ssh/jobs"
        assert (
            uploaded_config["data"]["tasks"][0]["path"]
            == "/home/runner/touchstone-runs/runs/j-ssh/inputs/tasks/my-task"
        )
        mounts = uploaded_config["data"]["environment"]["mounts"]
        assert (
            mounts[0]["source"]
            == "/home/runner/touchstone-runs/runs/j-ssh/inputs/mounts/000/material"
        )
        assert mounts[1]["source"].endswith("/scigrade.py")

        # Secret forwarded ONLY on stdin, closes stdin with </dev/null, records PID, pins harbor.
        joined_argv = shlex.join(run_call["cmd"])
        assert "uvx --from harbor==0.28.0 harbor run --config" in run_call["cmd"][-1]
        assert "</dev/null" in run_call["cmd"][-1]
        assert "harbor.pid" in run_call["cmd"][-1]
        assert "sk-ant-topsecret" not in joined_argv
        assert "sk-openai-should-not-forward" not in (run_call["stdin"] or "")
        assert run_call["stdin"] == "sk-ant-topsecret\n"

        # Results pulled back and remapped to local paths + local trial_uri.
        assert job_dir == (jobs_dir / "j-ssh").resolve()
        assert len(job_result.trial_results) == 1
        trial = job_result.trial_results[0]
        assert trial.config.task.path == task_dir.resolve()
        assert isinstance(trial.task_id, LocalTaskId)
        assert trial.task_id.path == task_dir.resolve()
        assert trial.trial_uri == (job_dir / "my-task__abc").resolve().as_uri()

        # Remote cleanup ran at the end.
        assert spy.calls[-1]["cmd"][0] == "ssh"
        assert "rm -rf /home/runner/touchstone-runs/runs/j-ssh" in spy.calls[-1]["cmd"][-1]

    async def test_stage_tasks_batches_unique_twins_and_preserves_dot_and_duplicates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Batching 10 unique twin tasks uses ONE single rsync call and preserves basenames.
        twins_root = tmp_path / "twins"
        twin_dirs = [write_smoke_task(twins_root / f"task-m{i}") for i in range(10)]
        spy = _SpyRunner()
        backend = RemoteSSHBackend({"host": "ci@box", "remote_root": "/tmp/ts"}, runner=spy)
        remote_tasks, task_map = backend._stage_tasks(
            "ci@box",
            [TaskConfig(path=p) for p in twin_dirs],
            "/tmp/ts/runs/j-twins",
        )
        rsync_calls = [c for c in spy.calls if c["cmd"][0] == "rsync"]
        assert len(rsync_calls) == 1
        assert [Path(t.path).name for t in remote_tasks if t.path] == [
            f"task-m{i}" for i in range(10)
        ]
        assert task_map["/tmp/ts/runs/j-twins/inputs/tasks/task-m0"] == twin_dirs[0].resolve()

        # 2. Path(".") resolves to the actual directory name (not "0-").
        dot_task = write_smoke_task(tmp_path / "dot-task")
        monkeypatch.chdir(dot_task)
        dot_spy = _SpyRunner()
        dot_backend = RemoteSSHBackend({"host": "ci@box", "remote_root": "/tmp/ts"}, runner=dot_spy)
        dot_remote, _ = dot_backend._stage_tasks(
            "ci@box", [TaskConfig(path=Path("."))], "/tmp/ts/runs/j-dot"
        )
        assert str(dot_remote[0].path) == "/tmp/ts/runs/j-dot/inputs/tasks/dot-task"

        # 3. Duplicate basenames stage under indexed subdirs while still preserving exact basename.
        dup_a = write_smoke_task(tmp_path / "dir_a" / "shared-name")
        dup_b = write_smoke_task(tmp_path / "dir_b" / "shared-name")
        dup_spy = _SpyRunner()
        dup_backend = RemoteSSHBackend({"host": "ci@box", "remote_root": "/tmp/ts"}, runner=dup_spy)
        dup_remote, dup_map = dup_backend._stage_tasks(
            "ci@box",
            [TaskConfig(path=dup_a), TaskConfig(path=dup_b)],
            "/tmp/ts/runs/j-dup",
        )
        assert [str(t.path) for t in dup_remote] == [
            "/tmp/ts/runs/j-dup/inputs/tasks/000/shared-name",
            "/tmp/ts/runs/j-dup/inputs/tasks/001/shared-name",
        ]
        assert [Path(t.path).name for t in dup_remote if t.path] == ["shared-name", "shared-name"]
        assert dup_map["/tmp/ts/runs/j-dup/inputs/tasks/000/shared-name"] == dup_a.resolve()
        assert dup_map["/tmp/ts/runs/j-dup/inputs/tasks/001/shared-name"] == dup_b.resolve()

    async def test_multi_host_pool_spreads_runs_across_hosts(self, tmp_path: Path) -> None:
        task_dir = write_smoke_task(tmp_path / "pool-task")
        hosts_used: list[str] = []

        def pool_handler(cmd: list[str], stdin: str | None = None, **kw: Any) -> CommandResult:
            if cmd[0] == "ssh":
                host, script = cmd[-2], cmd[-1]
                if "ARCH=" in script:
                    return CommandResult(0, stdout="HOME=/home/ubuntu\nARCH=linux/x86_64\n")
                if "harbor run --config" in script:
                    hosts_used.append(host)
                return CommandResult(0)
            if cmd[0] == "rsync" and "/jobs/" in cmd[-2]:
                local_dest = Path(cmd[-1].rstrip("/"))
                local_dest.mkdir(parents=True, exist_ok=True)
                job_res = _fake_job_result([])
                (local_dest / "result.json").write_text(
                    job_res.model_dump_json(exclude={"trial_results"})
                )
            return CommandResult(0)

        backend = RemoteSSHBackend(
            {"hosts": ["ubuntu@ec2-1", "ubuntu@ec2-2"], "remote_root": "/tmp/ts"},
            runner=_SpyRunner(pool_handler),
        )
        for i in range(4):
            cfg = JobConfig(
                job_name=f"j-pool-{i}",
                jobs_dir=tmp_path / "jobs",
                agents=[AgentConfig(name="oracle")],
                tasks=[TaskConfig(path=task_dir)],
            )
            await backend.run(cfg)
        assert hosts_used == ["ubuntu@ec2-1", "ubuntu@ec2-2", "ubuntu@ec2-1", "ubuntu@ec2-2"]

    async def test_run_failure_pulls_logs_uses_per_run_src_and_respects_keep_remote(
        self, tmp_path: Path
    ) -> None:
        task_dir = write_smoke_task(tmp_path / "t1")

        def failing_runner(cmd: list[str], **kw: Any) -> CommandResult:
            if cmd[0] == "ssh" and "ARCH=" in cmd[-1]:
                return CommandResult(0, stdout="HOME=/home/ci\nARCH=linux/x86_64\n")
            if cmd[0] == "ssh" and "harbor run --config" in cmd[-1]:
                return CommandResult(1, stderr="remote boom")
            return CommandResult(0)

        spy = _SpyRunner(failing_runner)
        backend = RemoteSSHBackend({"host": "ci@box", "remote_root": "/tmp/ts"}, runner=spy)
        cfg = JobConfig(
            job_name="j-fail",
            jobs_dir=tmp_path / "jobs",
            agents=[AgentConfig(import_path="touchstone.agents.agy_host:AgyHost")],
            tasks=[TaskConfig(path=task_dir)],
        )
        with pytest.raises(RuntimeError, match="remote boom.*logs pulled to"):
            await backend.run(cfg)

        # Per-run touchstone-src (not shared root) and remote agy check were injected.
        harbor_cmds = [
            c["cmd"][-1]
            for c in spy.calls
            if c["cmd"][0] == "ssh" and "harbor run --config" in c["cmd"][-1]
        ]
        assert len(harbor_cmds) == 1
        assert "--with /tmp/ts/runs/j-fail/touchstone-src" in harbor_cmds[0]
        assert "command -v agy" in harbor_cmds[0]

        # Termination + log pull ran BEFORE remote cleanup.
        kill_idx = next(
            i
            for i, c in enumerate(spy.calls)
            if c["cmd"][0] == "ssh" and "kill -TERM" in c["cmd"][-1]
        )
        pull_idx = next(
            i
            for i, c in enumerate(spy.calls)
            if c["cmd"][0] == "rsync" and "/jobs/j-fail/" in c["cmd"][-2]
        )
        rm_idx = next(
            i
            for i, c in enumerate(spy.calls)
            if c["cmd"][0] == "ssh" and "rm -rf /tmp/ts/runs/j-fail" in c["cmd"][-1]
        )
        assert kill_idx < pull_idx < rm_idx

        # If log pull fails (or keep_remote_on_error=True), remote run_dir is preserved.
        def pull_fails_runner(cmd: list[str], **kw: Any) -> CommandResult:
            if cmd[0] == "ssh" and "harbor run --config" in cmd[-1]:
                return CommandResult(1, stderr="remote boom")
            if cmd[0] == "rsync" and "/jobs/" in cmd[-2]:
                return CommandResult(1, stderr="pull failed")
            return CommandResult(0)

        keep_spy = _SpyRunner(pull_fails_runner)
        keep_backend = RemoteSSHBackend(
            {"host": "ci@box", "remote_root": "/tmp/ts"},
            runner=keep_spy,
        )
        with pytest.raises(
            RuntimeError, match="remote run preserved at ci@box:/tmp/ts/runs/j-keep"
        ):
            await keep_backend.run(
                JobConfig(
                    job_name="j-keep",
                    jobs_dir=tmp_path / "jobs",
                    agents=[AgentConfig(name="oracle")],
                    tasks=[TaskConfig(path=task_dir)],
                )
            )
        assert not any(
            c["cmd"][0] == "ssh" and "rm -rf" in c["cmd"][-1] for c in keep_spy.calls
        )

    async def test_run_cancellation_terminates_remote_pid(self, tmp_path: Path) -> None:
        import threading

        task_dir = write_smoke_task(tmp_path / "t-cancel")
        entered_harbor = threading.Event()
        release_harbor = threading.Event()

        def blocking_runner(cmd: list[str], **kw: Any) -> CommandResult:
            if cmd[0] == "ssh" and "harbor run --config" in cmd[-1]:
                entered_harbor.set()
                release_harbor.wait(timeout=5.0)
                return CommandResult(143, stderr="terminated")
            return CommandResult(0)

        spy = _SpyRunner(blocking_runner)
        backend = RemoteSSHBackend({"host": "ci@box", "remote_root": "/tmp/ts"}, runner=spy)
        task = asyncio.create_task(
            backend.run(
                JobConfig(
                    job_name="j-cancel",
                    jobs_dir=tmp_path / "jobs",
                    agents=[AgentConfig(name="oracle")],
                    tasks=[TaskConfig(path=task_dir)],
                )
            )
        )
        for _ in range(100):
            if entered_harbor.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered_harbor.is_set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_harbor.set()
        assert any(
            c["cmd"][0] == "ssh" and "kill -TERM" in c["cmd"][-1] and "j-cancel" in c["cmd"][-1]
            for c in spy.calls
        )


class TestBackendCheck:
    async def test_run_backend_check_passes_and_fails(self, tmp_path: Path) -> None:
        class _PassingBackend:
            name = "fake"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                pass

            async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
                task_path = config.tasks[0].path
                assert task_path is not None
                trial = _fake_trial_result(task_path, tmp_path / "trial", reward=1.0)
                return tmp_path, _fake_job_result([trial])

        arch, reward = await run_backend_check(_PassingBackend())
        assert (arch, reward) == ("linux/amd64", 1.0)

        class _FailingBackend(_PassingBackend):
            async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
                task_path = config.tasks[0].path
                assert task_path is not None
                trial = _fake_trial_result(task_path, tmp_path / "trial", reward=0.0)
                return tmp_path, _fake_job_result([trial])

        with pytest.raises(RuntimeError, match="expected reward 1.0"):
            await run_backend_check(_FailingBackend())

    def test_check_main_cli(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class _Ok:
            name = "local"

            def arch(self) -> str:
                return "linux/arm64"

            def preflight(self) -> None:
                pass

            async def run(self, config: JobConfig) -> tuple[Path, JobResult]:
                task_path = config.tasks[0].path
                assert task_path is not None
                trial = _fake_trial_result(task_path, Path("/tmp/t"), reward=1.0)
                return Path("/tmp"), _fake_job_result([trial])

        monkeypatch.setattr("touchstone.backends.check.load_backend", lambda name: _Ok())
        rc = check_main(["--backend", "local"])
        assert rc == 0
        assert "OK: backend=local arch=linux/arm64 oracle_reward=1" in capsys.readouterr().out

    def test_check_select_backend_merges_host_identity_and_toml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from touchstone.backends.check import _parse_args, _select_backend

        monkeypatch.delenv("TOUCHSTONE_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "touchstone.toml").write_text(
            '[backend.ssh]\nhosts = ["a@h1", "a@h2"]\nremote_root = "~/custom"\n'
        )
        args = _parse_args(
            ["--backend", "ssh", "--host", "ubuntu@ec2-test", "-i", "~/.ssh/test.pem"]
        )
        selected = _select_backend(args)
        assert isinstance(selected, RemoteSSHBackend)
        assert selected.hosts == ("ubuntu@ec2-test",)
        assert selected.remote_root == "~/custom"
        assert selected.ssh_options == ("-i", "~/.ssh/test.pem")

        bad = _parse_args(["--backend", "local", "--host", "ubuntu@ec2-test"])
        with pytest.raises(ValueError, match="--backend ssh"):
            _select_backend(bad)


def test_normalize_arch_variants() -> None:
    assert normalize_arch("linux/x86_64") == "linux/amd64"
    assert normalize_arch("linux/aarch64") == "linux/arm64"
    assert normalize_arch("arm64") == "linux/arm64"
    assert normalize_arch("linux/arm64/v8") == "linux/arm64"
