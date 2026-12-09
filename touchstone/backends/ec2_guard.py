"""Make sure an EC2 run leaves no instance behind.

Harbor terminates each ephemeral instance when its trial stops. A run that is killed, or
a trial that fails before Harbor records the instance, can still leave one running. Every
instance a Touchstone run launches carries the tag ``project=touchstone`` and a tag with
the run's id; when the run ends, for any reason, every instance with that run id is
terminated.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

RUN_TAG = "touchstone:run"
PROJECT_TAGS = {"project": "touchstone"}
_LIVE_STATES = ["pending", "running", "stopping", "stopped"]


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def tagged(kwargs: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The EC2 options with the project tag, the user's tags, and this run's tag."""
    tags = {**PROJECT_TAGS, **(kwargs.get("tags") or {}), RUN_TAG: run_id}
    return {**kwargs, "tags": tags}


def ec2_client(kwargs: Mapping[str, Any]) -> Any:
    import boto3

    session = boto3.Session(profile_name=kwargs.get("aws_profile"), region_name=kwargs["region"])
    return session.client("ec2")


def live_instances(client: Any, run_id: str) -> list[str]:
    pages = client.get_paginator("describe_instances").paginate(
        Filters=[
            {"Name": f"tag:{RUN_TAG}", "Values": [run_id]},
            {"Name": "instance-state-name", "Values": _LIVE_STATES},
        ]
    )
    return [
        inst["InstanceId"]
        for page in pages
        for reservation in page.get("Reservations", [])
        for inst in reservation.get("Instances", [])
    ]


def terminate_run(client: Any, run_id: str) -> list[str]:
    """Terminate every instance launched by this run that is still alive."""
    ids = live_instances(client, run_id)
    if ids:
        client.terminate_instances(InstanceIds=ids)
    return ids
