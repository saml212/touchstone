"""Make sure an ephemeral EC2 run leaves no instance behind.

Harbor terminates each ephemeral instance when its trial stops. A run that is cancelled,
interrupted, or fails before Harbor records the instance can still leave one running.
Every instance an ephemeral Touchstone run launches carries ``project=touchstone`` and a
per-run ``touchstone:run`` tag that user tags cannot override; when the run ends, every
live instance matching both tags is terminated.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

RUN_TAG = "touchstone:run"
PROJECT_TAGS = {"project": "touchstone"}
_LIVE_STATES = ["pending", "running", "stopping", "stopped"]
_BOTO_RETRIES = {"max_attempts": 10, "mode": "standard"}
_CONNECT_TIMEOUT = 10
_READ_TIMEOUT = 30


def new_run_id() -> str:
    return uuid.uuid4().hex


def _require_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("EC2 run_id must be a non-empty string.")
    return run_id


def tagged(kwargs: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The EC2 options with user tags plus non-overridable project and run tags."""
    _require_run_id(run_id)
    raw_tags = kwargs.get("tags")
    if raw_tags is not None and not isinstance(raw_tags, Mapping):
        raise ValueError(f"EC2 'tags' must be a mapping, got {type(raw_tags).__name__}.")
    tags = {**(raw_tags or {}), **PROJECT_TAGS, RUN_TAG: run_id}
    return {**kwargs, "tags": tags}


def ec2_client(kwargs: Mapping[str, Any]) -> Any:
    import boto3
    from botocore.config import Config as BotoConfig

    session = boto3.Session(profile_name=kwargs.get("aws_profile"), region_name=kwargs["region"])
    config = BotoConfig(
        retries=_BOTO_RETRIES,
        connect_timeout=_CONNECT_TIMEOUT,
        read_timeout=_READ_TIMEOUT,
    )
    return session.client("ec2", config=config)


def live_instances(client: Any, run_id: str) -> list[str]:
    _require_run_id(run_id)
    filters = [
        *({"Name": f"tag:{key}", "Values": [value]} for key, value in PROJECT_TAGS.items()),
        {"Name": f"tag:{RUN_TAG}", "Values": [run_id]},
        {"Name": "instance-state-name", "Values": _LIVE_STATES},
    ]
    pages = client.get_paginator("describe_instances").paginate(Filters=filters)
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


def reap_run(kwargs: Mapping[str, Any], run_id: str) -> None:
    """Synchronously terminate any live instances for ``run_id`` without masking errors."""
    try:
        left = terminate_run(ec2_client(kwargs), run_id)
    except Exception as exc:  # never hide the job's own error; say what to clean up
        print(
            f"WARNING: could not check for EC2 instances left by run {run_id}: {exc}. "
            f"Terminate any instance tagged {RUN_TAG}={run_id} (project=touchstone).",
            file=sys.stderr,
        )
        return
    if left:
        print(
            f"Terminated {len(left)} EC2 instance(s) left by run {run_id}: {', '.join(left)}",
            file=sys.stderr,
        )


async def run_guarded[T](
    run_id: str,
    kwargs: Mapping[str, Any],
    start: Callable[[], Awaitable[T]],
) -> T:
    """Run ``start()`` under the EC2 guard and always reap ``run_id`` when it exits."""
    _require_run_id(run_id)
    try:
        return await start()
    finally:
        # Synchronous reap has no await points, so CancelledError, KeyboardInterrupt,
        # SystemExit, and GeneratorExit all complete cleanup cleanly.
        reap_run(kwargs, run_id)
