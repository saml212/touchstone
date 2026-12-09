"""The EC2 guard: every instance a run launches is tagged and terminated when it ends."""

import asyncio
from types import SimpleNamespace as NS

import pytest
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.trial.config import EnvironmentConfig

from touchstone.backends import ec2_guard
from touchstone.backends.harbor import HarborBackend


class FakeEC2:
    def __init__(self, live):
        self.live, self.filters, self.terminated = live, None, []

    def get_paginator(self, _name):
        def paginate(Filters):
            self.filters = Filters
            return [{"Reservations": [{"Instances": [{"InstanceId": i} for i in self.live]}]}]

        return NS(paginate=paginate)

    def terminate_instances(self, InstanceIds):
        self.terminated += InstanceIds


def test_tags_keep_the_users_tags_and_add_project_and_run():
    out = ec2_guard.tagged({"region": "r", "tags": {"owner": "me"}}, "run1")
    assert out["tags"] == {"project": "touchstone", "owner": "me", "touchstone:run": "run1"}
    assert out["region"] == "r"


def test_terminate_run_looks_only_at_this_runs_live_instances():
    client = FakeEC2(["i-1", "i-2"])
    assert ec2_guard.terminate_run(client, "run1") == ["i-1", "i-2"]
    assert client.terminated == ["i-1", "i-2"]
    assert {"Name": "tag:touchstone:run", "Values": ["run1"]} in client.filters


def test_terminate_run_does_nothing_when_nothing_is_left():
    client = FakeEC2([])
    assert ec2_guard.terminate_run(client, "run1") == []
    assert client.terminated == []


def _ec2_backend(monkeypatch, client, fail=False, **opts):
    backend = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1", **opts})
    seen = {}

    async def fake_start(config):
        seen["tags"] = config.environment.kwargs["tags"]
        if fail:
            raise RuntimeError("trial crashed")
        return "dir", "result"

    monkeypatch.setattr(backend, "_start", fake_start)
    monkeypatch.setattr(ec2_guard, "ec2_client", lambda kwargs: client)
    return backend, seen


def _config():
    return JobConfig(environment=EnvironmentConfig(type=EnvironmentType.EC2))


def test_ec2_run_tags_instances_and_terminates_leftovers(monkeypatch):
    client = FakeEC2(["i-left"])
    backend, seen = _ec2_backend(monkeypatch, client)
    assert asyncio.run(backend.run(_config())) == ("dir", "result")
    assert seen["tags"]["project"] == "touchstone"
    assert client.filters[0]["Values"] == [seen["tags"]["touchstone:run"]]
    assert client.terminated == ["i-left"]


def test_ec2_run_terminates_leftovers_when_the_job_fails(monkeypatch):
    client = FakeEC2(["i-left"])
    backend, _ = _ec2_backend(monkeypatch, client, fail=True)
    with pytest.raises(RuntimeError, match="trial crashed"):
        asyncio.run(backend.run(_config()))
    assert client.terminated == ["i-left"]


def test_keep_instances_leaves_them_running(monkeypatch):
    client = FakeEC2(["i-left"])
    backend, _ = _ec2_backend(monkeypatch, client, keep_instances=True)
    asyncio.run(backend.run(_config()))
    assert client.terminated == []


def test_a_failed_check_for_leftovers_names_the_run_and_keeps_the_jobs_error(monkeypatch, capsys):
    backend, _ = _ec2_backend(monkeypatch, None, fail=True)

    def no_creds(kwargs):
        raise RuntimeError("no credentials")

    monkeypatch.setattr(ec2_guard, "ec2_client", no_creds)
    with pytest.raises(RuntimeError, match="trial crashed"):
        asyncio.run(backend.run(_config()))
    assert "Terminate any instance tagged touchstone:run=" in capsys.readouterr().out


def test_ec2_stretches_the_start_timeout_unless_the_job_sets_one():
    backend = HarborBackend(EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-1"})
    assert backend._prepare_config(_config()).environment_build_timeout_multiplier == 8.0
    own = _config().model_copy(update={"environment_build_timeout_multiplier": 2.0})
    assert backend._prepare_config(own).environment_build_timeout_multiplier == 2.0
