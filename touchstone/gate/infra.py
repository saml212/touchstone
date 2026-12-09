# SPDX-License-Identifier: Apache-2.0
"""Infrastructure/runtime failure detection for model-free gate phases.

Distinguishes host/daemon/network/cloud outages from genuine task failures so an
outage never deletes valid task directories or poisons the task ledger.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_INFRA_EXCEPTION_TYPES = frozenset(
    {
        "EnvironmentStartTimeoutError",
        "ConnectionError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "BrokenPipeError",
        "TimeoutError",
        "ClientError",
        "BotoCoreError",
        "EndpointConnectionError",
        "NoCredentialsError",
        "ParamikoException",
        "SSHException",
    }
)

_INFRA_MESSAGE_MARKERS = (
    "cannot connect to the docker daemon",
    "is the docker daemon running",
    "docker daemon is not usable",
    "error during connect",
    "toomanyrequests",
    "rate limit",
    "pull access denied",
    "temporary failure in name resolution",
    "connection refused",
    "connection reset",
    "connection timed out",
    "network is unreachable",
    "no space left on device",
    "vcpulimitexceeded",
    "insufficientinstancecapacity",
    "requestlimitexceeded",
    "instance_status_ok",
    "ssh preflight",
    "remote harbor run failed",
)


def is_infra_exception(exc_info: Any) -> bool:
    """Return True if a Harbor trial ``exception_info`` reflects an infra outage."""
    if exc_info is None:
        return False
    exc_type = getattr(exc_info, "exception_type", None)
    if exc_type in _INFRA_EXCEPTION_TYPES:
        return True
    msg = (getattr(exc_info, "exception_message", None) or "").lower()
    return any(marker in msg for marker in _INFRA_MESSAGE_MARKERS)


def require_no_infra_error(
    trials: list[Any],
    phase: str,
    job_dir: Path,
    *,
    allow_empty: bool = False,
) -> None:
    """Raise RuntimeError if a gate phase suffered an infrastructure outage."""
    if not allow_empty and not trials:
        raise RuntimeError(
            f"infrastructure failure during gate {phase}: no trials returned (job: {job_dir})"
        )
    for trial in trials:
        info = getattr(trial, "exception_info", None)
        if is_infra_exception(info):
            detail = getattr(info, "exception_message", None) or getattr(
                info, "exception_type", "error"
            )
            raise RuntimeError(
                f"infrastructure failure during gate {phase} (job: {job_dir}): {detail}"
            )
