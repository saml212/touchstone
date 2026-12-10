"""Opt-in live Docker smoke test (skipped unless TOUCHSTONE_DOCKER_TESTS=1)."""

from __future__ import annotations

import os

import pytest

from touchstone.backends import LocalBackend
from touchstone.backends.check import run_backend_check

pytestmark = pytest.mark.skipif(
    os.environ.get("TOUCHSTONE_DOCKER_TESTS") != "1",
    reason="Set TOUCHSTONE_DOCKER_TESTS=1 to run live local Docker backend tests.",
)


async def test_local_backend_oracle_trial_on_real_docker() -> None:
    backend = LocalBackend()
    arch, reward = await run_backend_check(backend)
    assert arch in {"linux/arm64", "linux/amd64"}
    assert reward == 1.0


async def test_local_backend_uses_configured_docker_host_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_host = os.environ.get("DOCKER_HOST")
    if not configured_host:
        pytest.skip("DOCKER_HOST is not set in this environment")
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    backend = LocalBackend({"docker_host": configured_host})
    backend.preflight()
    assert backend.arch() in {"linux/arm64", "linux/amd64"}
    assert "DOCKER_HOST" not in os.environ
