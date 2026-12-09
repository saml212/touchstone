"""The EC2 guard: every ephemeral instance a run launches is tagged and terminated on exit."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import boto3
import pytest
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.trial.config import EnvironmentConfig

from touchstone.backends import ec2_guard
from touchstone.backends.ec2_guard import ec2_client as _real_ec2_client
from touchstone.backends.harbor import PRIVILEGED_IMPORT_PATH, HarborBackend


class FakeEC2:
    def __init__(self, live: list[str], *, on_paginate: Any = None) -> None:
        self.live = list(live)
        self.filters: list[dict[str, Any]] | None = None
        self.terminated: list[str] = []
        self.calls = 0
        self._on_paginate = on_paginate

    def get_paginator(self, _name: str) -> Any:
        def paginate(Filters: list[dict[str, Any]]) -> list[dict[str, Any]]:
            self.calls += 1
            self.filters = Filters
            if self._on_paginate is not None:
                self._on_paginate()
            return [{"Reservations": [{"Instances": [{"InstanceId": i} for i in self.live]}]}]

        return NS(paginate=paginate)

    def terminate_instances(self, InstanceIds: list[str]) -> None:
        self.terminated += InstanceIds


def test_tags_keep_the_users_tags_and_add_project_and_run() -> None:
    out = ec2_guard.tagged({"region": "r", "tags": {"owner": "me"}}, "run1")
    assert out["tags"] == {"project": "touchstone", "owner": "me", "touchstone:run": "run1"}
    assert out["region"] == "r"


def test_user_tags_cannot_override_project_or_run_tag() -> None:
    out = ec2_guard.tagged(
        {"region": "r", "tags": {"owner": "me", "project": "other", "touchstone:run": "fake"}},
        "run1",
    )
    assert out["tags"] == {"owner": "me", "project": "touchstone", "touchstone:run": "run1"}

    with pytest.raises(ValueError, match="mapping"):
        ec2_guard.tagged({"region": "r", "tags": "bad"}, "run1")
    with pytest.raises(ValueError, match="run_id"):
        ec2_guard.tagged({"region": "r"}, "")


def test_terminate_run_filters_on_both_project_and_run_tags() -> None:
    client = FakeEC2(["i-1", "i-2"])
    assert ec2_guard.terminate_run(client, "run1") == ["i-1", "i-2"]
    assert client.terminated == ["i-1", "i-2"]
    assert client.filters is not None
    assert {"Name": "tag:project", "Values": ["touchstone"]} in client.filters
    assert {"Name": "tag:touchstone:run", "Values": ["run1"]} in client.filters

    for bad_id in ("", "   "):
        with pytest.raises(ValueError, match="run_id"):
            ec2_guard.live_instances(client, bad_id)
        with pytest.raises(ValueError, match="run_id"):
            ec2_guard.terminate_run(client, bad_id)


def test_terminate_run_does_nothing_when_nothing_is_left() -> None:
    client = FakeEC2([])
    assert ec2_guard.terminate_run(client, "run1") == []
    assert client.terminated == []


def test_ec2_client_configures_timeouts_and_standard_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}

    class _FakeSession:
        def __init__(self, *, profile_name: str | None = None, region_name: str | None = None):
            observed["profile_name"] = profile_name
            observed["region_name"] = region_name

        def client(self, service: str, *, config: Any = None) -> str:
            observed["service"] = service
            observed["config"] = config
            return "fake-client"

    monkeypatch.setattr(boto3, "Session", _FakeSession)
    client = _real_ec2_client({"region": "us-west-2", "aws_profile": "dev"})
    assert client == "fake-client"
    assert observed["service"] == "ec2"
    assert observed["region_name"] == "us-west-2"
    assert observed["profile_name"] == "dev"
    assert observed["config"].connect_timeout == 10
    assert observed["config"].read_timeout == 30
    assert observed["config"].retries == {"max_attempts": 10, "mode": "standard"}


def _ec2_backend(
    monkeypatch: pytest.MonkeyPatch,
    client: Any,
    fail: bool = False,
    **opts: Any,
) -> tuple[HarborBackend, dict[str, Any]]:
    backend = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1", **opts})
    seen: dict[str, Any] = {}

    async def fake_start(config: JobConfig) -> tuple[str, str]:
        seen["config"] = config
        seen["tags"] = config.environment.kwargs.get("tags")
        if fail:
            raise RuntimeError("trial crashed")
        return "dir", "result"

    monkeypatch.setattr(backend, "_start", fake_start)
    if client is not None:
        monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client)
    return backend, seen


def _config() -> JobConfig:
    return JobConfig(environment=EnvironmentConfig(type=EnvironmentType.EC2))


def test_ec2_run_tags_instances_and_terminates_leftovers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = FakeEC2(["i-left"])
    backend, seen = _ec2_backend(monkeypatch, client)
    assert asyncio.run(backend.run(_config())) == ("dir", "result")
    assert seen["tags"]["project"] == "touchstone"
    assert client.filters is not None
    assert {"Name": "tag:project", "Values": ["touchstone"]} in client.filters
    assert {"Name": "tag:touchstone:run", "Values": [seen["tags"]["touchstone:run"]]} in (
        client.filters
    )
    assert client.terminated == ["i-left"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Terminated 1 EC2 instance(s)" in captured.err


def test_ec2_run_terminates_leftovers_when_the_job_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeEC2(["i-left"])
    backend, _ = _ec2_backend(monkeypatch, client, fail=True)
    with pytest.raises(RuntimeError, match="trial crashed"):
        asyncio.run(backend.run(_config()))
    assert client.terminated == ["i-left"]


async def test_ec2_run_shields_cleanup_across_repeated_cancellations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    reap_entered = threading.Event()
    release_reap = threading.Event()

    def block_reap() -> None:
        reap_entered.set()
        release_reap.wait(timeout=5.0)

    client = FakeEC2(["i-cancel"], on_paginate=block_reap)
    backend = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1"})

    async def waiting_start(config: JobConfig) -> tuple[str, str]:
        started.set()
        await asyncio.Event().wait()
        return "dir", "result"

    monkeypatch.setattr(backend, "_start", waiting_start)
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client)

    task = asyncio.create_task(backend.run(_config()))
    await started.wait()

    # First cancellation unwinds _start and begins reaping.
    task.cancel()
    for _ in range(200):
        if reap_entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert reap_entered.is_set()

    # Repeated cancellations while _reap is in flight must not abort cleanup.
    task.cancel()
    await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.sleep(0.01)
    assert not task.done()

    release_reap.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.terminated == ["i-cancel"]
    assert client.calls == 1


def test_ec2_run_terminates_leftovers_on_keyboard_interrupt_and_generator_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. KeyboardInterrupt raised directly out of _start.
    client1 = FakeEC2(["i-ki"])
    backend1 = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1"})

    async def ki_start(config: JobConfig) -> tuple[str, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(backend1, "_start", ki_start)
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client1)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(backend1.run(_config()))
    assert client1.terminated == ["i-ki"]

    # 2. KeyboardInterrupt arriving while reap_async is awaiting asyncio.shield.
    client2 = FakeEC2(["i-ki-reap"])
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client2)

    async def interrupt_shield() -> None:
        ec2_guard.register_run("run-ki-reap", {"region": "us-west-2"})
        monkeypatch.setattr(
            asyncio, "shield", lambda _task: (_ for _ in ()).throw(KeyboardInterrupt)
        )
        await ec2_guard.reap_async("run-ki-reap")

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(interrupt_shield())
    assert client2.terminated == ["i-ki-reap"]

    # 3. GeneratorExit (coroutine closed directly on event-loop teardown).
    client3 = FakeEC2(["i-genexit"])
    backend3 = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1"})

    class _Suspend:
        def __await__(self) -> Any:
            yield

    async def suspended_start(config: JobConfig) -> tuple[str, str]:
        await _Suspend()
        return "dir", "result"

    monkeypatch.setattr(backend3, "_start", suspended_start)
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client3)
    coro = backend3.run(_config())
    coro.send(None)
    coro.close()
    assert client3.terminated == ["i-genexit"]


def test_atexit_backstop_reaps_unreaped_active_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeEC2(["i-orphan"])
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client)
    ec2_guard.register_run("run-atexit", {"region": "us-west-2"})
    assert ec2_guard.is_active("run-atexit")

    ec2_guard._reap_all_active()
    assert client.terminated == ["i-orphan"]
    assert client.calls == 1
    assert client.filters is not None
    assert {"Name": "tag:project", "Values": ["touchstone"]} in client.filters
    assert {"Name": "tag:touchstone:run", "Values": ["run-atexit"]} in client.filters
    assert not ec2_guard.is_active("run-atexit")

    # Idempotent: a second call makes no further AWS requests.
    ec2_guard._reap_all_active()
    assert client.calls == 1


def test_attach_mode_skips_tagging_and_reaping(monkeypatch: pytest.MonkeyPatch) -> None:
    # ec2_guard.ec2_client stays unstubbed; conftest fails the test if it is ever touched.
    backend = HarborBackend(
        EnvironmentType.EC2,
        {
            "region": "us-west-2",
            "launch_mode": "attach",
            "instance_id": "i-existing",
            "delete": False,
        },
    )
    seen: dict[str, Any] = {}

    async def fake_start(config: JobConfig) -> tuple[str, str]:
        seen["config"] = config
        return "dir", "result"

    monkeypatch.setattr(backend, "_start", fake_start)
    cfg = JobConfig(
        n_concurrent_trials=1,
        environment=EnvironmentConfig(type=EnvironmentType.EC2),
    )
    assert asyncio.run(backend.run(cfg)) == ("dir", "result")
    assert "tags" not in seen["config"].environment.kwargs
    assert seen["config"].environment.delete is False


def test_keep_instances_and_delete_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    # keep_instances=True defaults delete=False and skips reaping (ec2_client stays unstubbed).
    backend, seen = _ec2_backend(monkeypatch, None, keep_instances=True)
    asyncio.run(backend.run(_config()))
    assert seen["config"].environment.delete is False
    assert seen["tags"]["project"] == "touchstone"
    assert seen["tags"]["touchstone:run"]

    # Non-boolean keep_instances or delete is rejected instead of truthiness-coerced.
    with pytest.raises(ValueError, match="keep_instances"):
        HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-1", "keep_instances": "false"},
        )
    with pytest.raises(ValueError, match="delete"):
        HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-1", "delete": "false"},
        )

    # delete=False without keep_instances=True conflicts with the ephemeral EC2 guard.
    with pytest.raises(ValueError, match="keep_instances"):
        HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-1", "delete": False},
        )

    # keep_instances is EC2-only; non-EC2 backends must not silently consume it.
    modal = HarborBackend(EnvironmentType.MODAL, {"keep_instances": True})
    with pytest.raises(ValueError, match="keep_instances"):
        modal._validate_options(modal._env_kwargs)


def test_a_failed_check_for_leftovers_names_the_run_on_stderr_and_keeps_the_jobs_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    backend, _ = _ec2_backend(monkeypatch, None, fail=True)

    def no_creds(kwargs: Any) -> Any:
        raise RuntimeError("no credentials")

    monkeypatch.setattr(ec2_guard, "ec2_client", no_creds)
    with pytest.raises(RuntimeError, match="trial crashed"):
        asyncio.run(backend.run(_config()))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Terminate any instance tagged touchstone:run=" in captured.err
    assert "project=touchstone" in captured.err


def test_mounted_ec2_run_propagates_tags_into_inner_kwargs_and_reaps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src_dir = tmp_path / "material"
    src_dir.mkdir()
    client = FakeEC2(["i-mounted"])
    backend = HarborBackend(
        EnvironmentType.EC2,
        {
            "region": "us-west-2",
            "ami_id": "ami-1",
            "tags": {"owner": "me", "project": "other"},
        },
    )
    seen: dict[str, Any] = {}

    async def fake_start(config: JobConfig) -> tuple[str, str]:
        seen["config"] = config
        return "dir", "result"

    monkeypatch.setattr(backend, "_start", fake_start)
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client)
    cfg = JobConfig(
        environment=EnvironmentConfig(
            type=EnvironmentType.EC2,
            mounts=[
                {
                    "type": "bind",
                    "source": str(src_dir),
                    "target": "/privileged/material",
                    "read_only": True,
                }
            ],
        )
    )
    assert asyncio.run(backend.run(cfg)) == ("dir", "result")
    env_cfg = seen["config"].environment
    assert env_cfg.import_path == PRIVILEGED_IMPORT_PATH
    inner_tags = env_cfg.kwargs["inner_kwargs"]["tags"]
    assert inner_tags["project"] == "touchstone"
    assert inner_tags["owner"] == "me"
    assert inner_tags["touchstone:run"]
    assert client.filters is not None
    assert {"Name": "tag:project", "Values": ["touchstone"]} in client.filters
    assert {"Name": "tag:touchstone:run", "Values": [inner_tags["touchstone:run"]]} in (
        client.filters
    )
    assert client.terminated == ["i-mounted"]


def test_ec2_stretches_the_start_timeout_unless_the_job_sets_one() -> None:
    backend = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1"})
    assert backend._prepare_config(_config()).environment_build_timeout_multiplier == 8.0
    own = _config().model_copy(update={"environment_build_timeout_multiplier": 2.0})
    assert backend._prepare_config(own).environment_build_timeout_multiplier == 2.0


def test_start_timeout_multiplier_defaults_and_overrides() -> None:
    # Custom override on ephemeral EC2 (int coerced to float).
    custom = HarborBackend(
        EnvironmentType.EC2,
        {"region": "us-west-2", "ami_id": "ami-1", "start_timeout_multiplier": 4},
    )
    assert custom.start_timeout_multiplier == 4.0
    assert isinstance(custom.start_timeout_multiplier, float)
    assert custom._prepare_config(_config()).environment_build_timeout_multiplier == 4.0

    # Attached EC2 does not boot a VM, so it defaults to None.
    attach = HarborBackend(
        EnvironmentType.EC2,
        {"region": "us-west-2", "launch_mode": "attach", "instance_id": "i-existing"},
    )
    assert attach.start_timeout_multiplier is None
    attach_cfg = JobConfig(
        n_concurrent_trials=1,
        environment=EnvironmentConfig(type=EnvironmentType.EC2),
    )
    assert attach._prepare_config(attach_cfg).environment_build_timeout_multiplier is None

    # Non-EC2 backends default to None.
    modal = HarborBackend(EnvironmentType.MODAL, {"region": "us-east"})
    assert modal.start_timeout_multiplier is None
    modal_cfg = JobConfig(environment=EnvironmentConfig(type=EnvironmentType.MODAL))
    assert modal._prepare_config(modal_cfg).environment_build_timeout_multiplier is None


@pytest.mark.parametrize("bad", [0, 0.0, -1, -0.5, False, True, float("nan"), float("inf"), "fast"])
def test_start_timeout_multiplier_rejects_invalid_values(bad: Any) -> None:
    with pytest.raises(ValueError, match="start_timeout_multiplier must be a positive number"):
        HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-1", "start_timeout_multiplier": bad},
        )
