"""Tests for touchstone.settings precedence and validation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _task
from harbor.models.trial.config import AgentConfig
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.settings import DEFAULT_BACKEND, DEFAULT_LEDGER, load_settings


def test_defaults_when_no_file(tmp_path: Path) -> None:
    settings = load_settings(env={}, cwd=tmp_path)
    assert settings.backend == DEFAULT_BACKEND
    assert settings.ledger.url == DEFAULT_LEDGER
    assert settings.backend_options == {}
    assert settings.config_path is None


def test_reads_touchstone_toml_in_cwd(tmp_path: Path) -> None:
    cfg = tmp_path / "touchstone.toml"
    cfg.write_text(
        """\
[backend]
active = "ssh"

[backend.ssh]
host = "user@docker-host.example"
remote_root = "~/runs"

[ledger]
url = "s3://my-bucket/ledger"
aws_region = "us-west-2"
aws_profile = "touchstone"
"""
    )
    settings = load_settings(env={}, cwd=tmp_path)
    assert settings.backend == "ssh"
    assert settings.config_path == cfg
    assert settings.options_for("ssh") == {
        "host": "user@docker-host.example",
        "remote_root": "~/runs",
    }
    assert settings.ledger.url == "s3://my-bucket/ledger"
    assert settings.ledger.aws_region == "us-west-2"
    assert settings.ledger.aws_profile == "touchstone"


def test_options_for_returns_copy(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[backend.local]\ndocker_host = "unix:///a.sock"\n')
    settings = load_settings(env={}, cwd=tmp_path)
    opts = settings.options_for("local")
    opts["docker_host"] = "mutated"
    assert settings.options_for("local")["docker_host"] == "unix:///a.sock"


def test_precedence_flag_over_env_over_file_over_default(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text(
        '[backend]\nactive = "ssh"\n\n[ledger]\nurl = "sqlite:///file.db"\n'
    )
    # File beats default
    s_file = load_settings(env={}, cwd=tmp_path)
    assert s_file.backend == "ssh"
    assert s_file.ledger.url == "sqlite:///file.db"

    # Env beats file
    env = {"TOUCHSTONE_BACKEND": "ec2", "TOUCHSTONE_LEDGER": "s3://env-bucket/pfx"}
    s_env = load_settings(env=env, cwd=tmp_path)
    assert s_env.backend == "ec2"
    assert s_env.ledger.url == "s3://env-bucket/pfx"

    # Explicit CLI arg beats env and file
    s_flag = load_settings(backend="local", ledger="off", env=env, cwd=tmp_path)
    assert s_flag.backend == "local"
    assert s_flag.ledger.url == "off"


def test_touchstone_config_env_overrides_cwd_file(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[backend]\nactive = "local"\n')
    alt = tmp_path / "custom.toml"
    alt.write_text('[backend]\nactive = "ec2"\n[backend.ec2]\nregion = "us-east-1"\n')

    settings = load_settings(env={"TOUCHSTONE_CONFIG": str(alt)}, cwd=tmp_path)
    assert settings.config_path == alt
    assert settings.backend == "ec2"
    assert settings.options_for("ec2") == {"region": "us-east-1"}


def test_missing_touchstone_config_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.toml"
    with pytest.raises(FileNotFoundError, match="TOUCHSTONE_CONFIG"):
        load_settings(env={"TOUCHSTONE_CONFIG": str(missing)}, cwd=tmp_path)


@pytest.mark.parametrize("section", ["policy", "thresholds", "keep"])
def test_rejects_unsupported_sections(tmp_path: Path, section: str) -> None:
    (tmp_path / "touchstone.toml").write_text(f"[{section}]\nmin_mutants = 1\n")
    with pytest.raises(ValueError, match="Only \\[backend\\], \\[ledger\\], and \\[gate\\]"):
        load_settings(env={}, cwd=tmp_path)


@pytest.mark.parametrize(
    "bad_key, value",
    [
        ("attempts", "1"),
        ("stress", "0"),
        ("solver_k", "1"),
        ("min_mutants", "2"),
        ("max_words", "500"),
        ("min_agent_sec", "60"),
        ("same_script", "0.5"),
        ("max_pass_rate", "0.5"),
        ("fast_kill_sec", "600"),
        ("probe_first", "true"),
        ("keep_on_drop", "true"),
    ],
)
def test_gate_section_rejects_numeric_thresholds(
    tmp_path: Path, bad_key: str, value: str
) -> None:
    (tmp_path / "touchstone.toml").write_text(f"[gate]\n{bad_key} = {value}\n")
    with pytest.raises(ValueError, match="policy\\.py.*CLI flags"):
        load_settings(env={}, cwd=tmp_path)


def test_solver_precedence_and_mismatch_guard(tmp_path: Path) -> None:
    # No implicit default solver when nothing is configured.
    s_default = load_settings(env={}, cwd=tmp_path)
    assert s_default.gate.solver_agent is None
    assert s_default.gate.solver_model is None

    # [gate] in touchstone.toml sets solver_agent and solver_model.
    (tmp_path / "touchstone.toml").write_text(
        '[gate]\nsolver_agent = "codex"\nsolver_model = "openai/o4-mini"\n'
    )
    s_file = load_settings(env={}, cwd=tmp_path)
    assert (s_file.gate.solver_agent, s_file.gate.solver_model) == ("codex", "openai/o4-mini")

    # Guardrail: overriding only --solver-agent NEVER pairs with file model for another agent.
    s_cli_other = load_settings(solver_agent="claude-code", env={}, cwd=tmp_path)
    assert (s_cli_other.gate.solver_agent, s_cli_other.gate.solver_model) == ("claude-code", None)

    # Same-agent CLI flag keeps file model; explicit --solver-model overrides file model.
    s_cli_same = load_settings(solver_agent="codex", env={}, cwd=tmp_path)
    assert (s_cli_same.gate.solver_agent, s_cli_same.gate.solver_model) == (
        "codex",
        "openai/o4-mini",
    )
    s_cli_model = load_settings(solver_model="openai/gpt-5", env={}, cwd=tmp_path)
    assert (s_cli_model.gate.solver_agent, s_cli_model.gate.solver_model) == (
        "codex",
        "openai/gpt-5",
    )

    # CLI --solver-agent terminus-2 skips file's codex model and has no implicit model fallback.
    s_cli_other2 = load_settings(solver_agent="terminus-2", env={}, cwd=tmp_path)
    assert (s_cli_other2.gate.solver_agent, s_cli_other2.gate.solver_model) == (
        "terminus-2",
        None,
    )

    # Env overrides file; changing only TOUCHSTONE_SOLVER_AGENT never pairs with file model.
    s_env_agent = load_settings(env={"TOUCHSTONE_SOLVER_AGENT": "claude-code"}, cwd=tmp_path)
    assert (s_env_agent.gate.solver_agent, s_env_agent.gate.solver_model) == ("claude-code", None)

    s_env_model = load_settings(env={"TOUCHSTONE_SOLVER_MODEL": "openai/o3"}, cwd=tmp_path)
    assert (s_env_model.gate.solver_agent, s_env_model.gate.solver_model) == (
        "codex",
        "openai/o3",
    )

    # CLI --solver-agent never pairs with TOUCHSTONE_SOLVER_MODEL set for another env agent.
    env_both = {
        "TOUCHSTONE_SOLVER_AGENT": "codex",
        "TOUCHSTONE_SOLVER_MODEL": "openai/o3",
    }
    s_flag_beats_env = load_settings(solver_agent="claude-code", env=env_both, cwd=tmp_path)
    assert (s_flag_beats_env.gate.solver_agent, s_flag_beats_env.gate.solver_model) == (
        "claude-code",
        None,
    )
    s_flag_both = load_settings(
        solver_agent="claude-code",
        solver_model="anthropic/claude-sonnet-4-6",
        env=env_both,
        cwd=tmp_path,
    )
    assert (s_flag_both.gate.solver_agent, s_flag_both.gate.solver_model) == (
        "claude-code",
        "anthropic/claude-sonnet-4-6",
    )


def test_cli_gate_applies_gate_section_env_mismatch_guard_and_rejects_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOUCHSTONE_LEDGER", "off")
    monkeypatch.delenv("TOUCHSTONE_SOLVER_AGENT", raising=False)
    monkeypatch.delenv("TOUCHSTONE_SOLVER_MODEL", raising=False)
    task = _task(tmp_path, "t")
    (tmp_path / "touchstone.toml").write_text(
        '[gate]\nsolver_agent = "codex"\nsolver_model = "openai/o4-mini"\n'
    )
    fake_gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
    with patch("touchstone.gate.gate", fake_gate):
        # [gate] counts as explicit solver configuration.
        r1 = CliRunner().invoke(app, ["gate", str(task)])
        assert r1.exit_code == 0, r1.output
        assert fake_gate.call_args.kwargs["solver"] == AgentConfig(
            name="codex", model_name="openai/o4-mini"
        )

        # CLI --solver-agent must NOT inherit codex's model from touchstone.toml:
        # non-alias agents therefore fail requiring --solver-model, while aliases run with None.
        r2 = CliRunner().invoke(app, ["gate", str(task), "--solver-agent", "claude-code"])
        assert r2.exit_code == 1
        assert "--solver-model" in r2.output
        r2_alias = CliRunner().invoke(app, ["gate", str(task), "--solver-agent", "agy-host"])
        assert r2_alias.exit_code == 0, r2_alias.output
        assert fake_gate.call_args.kwargs["solver"] == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name=None,
        )

        # Env overrides file and counts as explicit solver configuration.
        monkeypatch.setenv("TOUCHSTONE_SOLVER_AGENT", "agy-host")
        monkeypatch.setenv("TOUCHSTONE_SOLVER_MODEL", "gemini-4-neon-low")
        r3 = CliRunner().invoke(app, ["gate", str(task)])
        assert r3.exit_code == 0, r3.output
        assert fake_gate.call_args.kwargs["solver"] == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name="gemini-4-neon-low",
        )

    # Numeric threshold in [gate] produces clean Error + exit 1 (no traceback).
    (tmp_path / "touchstone.toml").write_text("[gate]\nstress = 0\n")
    r_bad = CliRunner().invoke(app, ["gate", str(task)])
    assert r_bad.exit_code == 1
    assert "Error:" in r_bad.output
    assert "policy.py" in r_bad.output
    assert "Traceback" not in r_bad.output


def test_rejects_unknown_backend_scalar_key(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[backend]\nactive = "local"\nattempts = 1\n')
    with pytest.raises(ValueError, match="Unknown key \\[backend\\]\\.attempts"):
        load_settings(env={}, cwd=tmp_path)


def test_rejects_unknown_ledger_key(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[ledger]\nurl = "off"\nmax_retries = 5\n')
    with pytest.raises(ValueError, match="Unknown key\\(s\\) in \\[ledger\\]"):
        load_settings(env={}, cwd=tmp_path)
