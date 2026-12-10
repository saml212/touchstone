"""Shared pytest fixtures keeping unit tests offline and Docker-free."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from harbor.models.trial.config import AgentConfig

# CLI help assertions need plain, unwrapped text. Typer and Rich read these at import,
# and CI (GITHUB_ACTIONS) otherwise forces color and an 80-column width.
for _var in ("GITHUB_ACTIONS", "FORCE_COLOR", "PY_COLORS"):
    os.environ.pop(_var, None)
os.environ.update(
    NO_COLOR="1", COLUMNS="200", TERMINAL_WIDTH="200", _TYPER_FORCE_DISABLE_TERMINAL="1"
)

from touchstone.agents.auth import check_agents_credentials as _real_check_creds  # noqa: E402
from touchstone.backends.base import CommandResult  # noqa: E402


def _fake_local_docker(
    cmd: list[str],
    *,
    stdin: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> CommandResult:
    return CommandResult(returncode=0, stdout="linux/amd64\n")


@pytest.fixture(autouse=True)
def _no_chatgpt_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail at once, on signed-in and signed-out machines alike, if a test reaches a login."""

    def _refuse(*_args: Any, **_kwargs: Any) -> str:
        pytest.fail("A test tried to read or request a real ChatGPT login", pytrace=True)

    monkeypatch.setattr(
        "litellm.llms.chatgpt.authenticator.Authenticator.get_access_token", _refuse
    )


@pytest.fixture(autouse=True)
def _offline_local_docker_preflight(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if (
        request.path.name == "test_backend_docker.py"
        or os.environ.get("TOUCHSTONE_DOCKER_TESTS") == "1"
    ):
        return
    monkeypatch.setattr("touchstone.backends.local.run_subprocess", _fake_local_docker)
    if request.path.name not in {"test_settings.py", "test_wiring_ledger.py"}:
        monkeypatch.setenv("TOUCHSTONE_LEDGER", "off")
    if request.path.name != "test_settings.py":
        # Never read a touchstone.toml from the directory the tests run in.
        empty = request.getfixturevalue("tmp_path_factory").mktemp("cfg") / "touchstone.toml"
        empty.write_text("")
        monkeypatch.setenv("TOUCHSTONE_CONFIG", str(empty))


@pytest.fixture(autouse=True)
def _offline_ec2_guard_isolation(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure offline unit tests never reach real boto3/IMDS or leak active runs."""
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    unexpected: list[dict[str, Any]] = []

    def _forbidden_ec2_client(kwargs: Mapping[str, Any]) -> Any:
        unexpected.append(dict(kwargs))
        raise AssertionError("Offline test attempted to create a real EC2 client")

    monkeypatch.setattr("touchstone.backends.ec2_guard.ec2_client", _forbidden_ec2_client)
    yield
    assert not unexpected, (
        f"Offline test reached ec2_guard.ec2_client without stubbing it: {unexpected}"
    )


@pytest.fixture(autouse=True)
def _offline_credential_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip ambient host credential checks in unrelated offline CLI tests.

    Tests exercising real CLI credential preflight use ``enable_credential_preflight``
    with an explicit fake ``environ`` and ``tmp_path`` home directory.
    """
    monkeypatch.setattr("touchstone.cli.common.check_agents_credentials", lambda agents: None)


@pytest.fixture
def enable_credential_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[..., None]:
    """Enable real CLI credential preflight bound to an isolated env and fake home."""

    def _enable(
        environ: Mapping[str, str] | None = None,
        *,
        home: Path | None = None,
    ) -> None:
        env = dict(environ or {})
        fake_home = tmp_path / "fake-home" if home is None else home

        def _check(agents: Sequence[tuple[str, AgentConfig]]) -> None:
            _real_check_creds(agents, environ=env, home=fake_home)

        monkeypatch.setattr("touchstone.cli.common.check_agents_credentials", _check)

    return _enable
