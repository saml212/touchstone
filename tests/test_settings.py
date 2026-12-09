"""Tests for touchstone.settings precedence and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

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


@pytest.mark.parametrize("section", ["policy", "thresholds", "keep", "gate"])
def test_rejects_unsupported_sections(tmp_path: Path, section: str) -> None:
    (tmp_path / "touchstone.toml").write_text(f"[{section}]\nmin_mutants = 1\n")
    with pytest.raises(ValueError, match="Only \\[backend\\] and \\[ledger\\]"):
        load_settings(env={}, cwd=tmp_path)


def test_rejects_unknown_backend_scalar_key(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[backend]\nactive = "local"\nattempts = 1\n')
    with pytest.raises(ValueError, match="Unknown key \\[backend\\]\\.attempts"):
        load_settings(env={}, cwd=tmp_path)


def test_rejects_unknown_ledger_key(tmp_path: Path) -> None:
    (tmp_path / "touchstone.toml").write_text('[ledger]\nurl = "off"\nmax_retries = 5\n')
    with pytest.raises(ValueError, match="Unknown key\\(s\\) in \\[ledger\\]"):
        load_settings(env={}, cwd=tmp_path)
