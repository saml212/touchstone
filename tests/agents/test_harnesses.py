"""Offline unit tests for harness CLI/credential detection, backend size, and harness choice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from touchstone.agents.harnesses import (
    choose_harness_for_model,
    describe_account,
    detect_backend,
    detect_environment,
    detect_harnesses,
    infer_model_provider,
)
from touchstone.backends.base import CommandResult
from touchstone.settings import Settings


def _touch(path: Path, text: str = '{"secret": "never-read"}\n') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _which_from(present: set[str]):
    return lambda name: f"/usr/local/bin/{name}" if name in present else None


def _ok_docker_runner(stdout: str = "linux/amd64|8|17179869184\n"):
    return lambda cmd, **kw: CommandResult(returncode=0, stdout=stdout)


def _fail_docker_runner():
    return lambda cmd, **kw: CommandResult(returncode=1, stderr="Cannot connect to Docker daemon")


class TestHarnessDetection:
    def test_detect_no_harnesses_or_credentials(self, tmp_path: Path) -> None:
        harnesses = {
            h.name: h for h in detect_harnesses(environ={}, home=tmp_path, which=_which_from(set()))
        }
        assert set(harnesses) == {"claude-code", "codex", "gemini-cli", "agy-host", "terminus-2"}
        for name in ("claude-code", "codex", "gemini-cli", "agy-host"):
            assert harnesses[name].installed is False
            assert harnesses[name].credentials_present is False
            assert harnesses[name].providers == ()
            assert harnesses[name].accounts == ()
        assert harnesses["terminus-2"].installed is True
        assert harnesses["terminus-2"].cli is None
        assert harnesses["terminus-2"].credentials_present is False
        assert harnesses["terminus-2"].providers == ()

    def test_detect_one_harness_claude_and_secret_never_leaked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = "sk-ant-super-secret-value-12345"
        env = {"ANTHROPIC_API_KEY": secret}
        harnesses = {
            h.name: h
            for h in detect_harnesses(environ=env, home=tmp_path, which=_which_from({"claude"}))
        }
        assert harnesses["claude-code"].installed is True
        assert harnesses["claude-code"].credentials_present is True
        assert harnesses["claude-code"].providers == ("anthropic",)
        assert "ANTHROPIC_API_KEY" in harnesses["claude-code"].accounts[0]
        assert harnesses["terminus-2"].credentials_present is True
        assert "anthropic" in harnesses["terminus-2"].providers
        assert harnesses["codex"].installed is False
        assert harnesses["codex"].credentials_present is False

        dumped = str([h.to_dict() for h in harnesses.values()])
        assert secret not in dumped

    def test_codex_signed_in_without_force_env_explains_missing_and_setup_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _touch(tmp_path / ".codex" / "auth.json", "codex-chatgpt-secret-never-read")

        def _forbid_open(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Must not open or read ~/.codex/auth.json")

        monkeypatch.setattr(Path, "open", _forbid_open)
        monkeypatch.setattr(Path, "read_text", _forbid_open)
        monkeypatch.setattr(Path, "read_bytes", _forbid_open)

        harnesses = {
            h.name: h
            for h in detect_harnesses(environ={}, home=tmp_path, which=_which_from({"codex"}))
        }
        codex = harnesses["codex"]
        assert codex.installed is True
        assert codex.credentials_present is False
        assert "~/.codex/auth.json" in codex.missing
        assert "CODEX_FORCE_AUTH_JSON=1" in codex.missing
        assert "export CODEX_FORCE_AUTH_JSON=1" in codex.setup_step
        doc = codex.to_dict()
        assert doc["missing"] == codex.missing
        assert doc["setup_step"] == codex.setup_step
        assert "codex-chatgpt-secret-never-read" not in str(doc)

    def test_detect_several_harnesses_and_never_reads_auth_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _touch(tmp_path / ".config" / "litellm" / "chatgpt" / "auth.json", "chatgpt-secret-999")
        _touch(tmp_path / ".codex" / "auth.json", "codex-secret-888")
        _touch(tmp_path / ".local" / "bin" / "agy", "#!/bin/sh\n")

        def _forbid_open(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Harness detection must not open or read credential files")

        monkeypatch.setattr(Path, "open", _forbid_open)
        monkeypatch.setattr(Path, "read_text", _forbid_open)
        monkeypatch.setattr(Path, "read_bytes", _forbid_open)

        env = {
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "CODEX_FORCE_AUTH_JSON": "1",
            "GEMINI_API_KEY": "gm-secret",
            "XAI_API_KEY": "xai-secret",
        }
        harnesses = {
            h.name: h
            for h in detect_harnesses(
                environ=env, home=tmp_path, which=_which_from({"claude", "codex", "gemini"})
            )
        }
        assert harnesses["claude-code"].installed and harnesses["claude-code"].credentials_present
        assert harnesses["codex"].installed and harnesses["codex"].credentials_present
        assert harnesses["gemini-cli"].installed and harnesses["gemini-cli"].credentials_present
        assert harnesses["agy-host"].installed and harnesses["agy-host"].credentials_present
        assert harnesses["agy-host"].backends == "docker"
        assert {"anthropic", "chatgpt", "gemini", "xai"}.issubset(
            set(harnesses["terminus-2"].providers)
        )
        dumped = str([h.to_dict() for h in harnesses.values()])
        for secret in (
            "chatgpt-secret-999",
            "codex-secret-888",
            "sk-ant-secret",
            "gm-secret",
            "xai-secret",
        ):
            assert secret not in dumped


class TestBackendDetection:
    def test_detect_local_backend_with_size_and_unreachable_fallback(self, tmp_path: Path) -> None:
        ok = detect_backend(
            Settings(backend="local"),
            runner=_ok_docker_runner("linux/aarch64|12|34359738368\n"),
            cwd=tmp_path,
        )
        assert ok.name == "local"
        assert ok.usable is True
        assert ok.arch == "linux/arm64"
        assert ok.cpus == 12
        assert ok.memory_gb == 32.0
        assert ok.disk_free_gb is not None and ok.disk_free_gb >= 0
        assert "12 CPUs" in ok.size and "32 GB RAM" in ok.size

        down = detect_backend(
            Settings(backend="local"),
            runner=_fail_docker_runner(),
            cwd=tmp_path,
        )
        assert down.name == "local"
        assert down.usable is False
        assert "not reachable" in down.detail

    def test_detect_ssh_ec2_and_cloud_backends_without_running_docker(self, tmp_path: Path) -> None:
        def _forbid_runner(*args: Any, **kwargs: Any) -> CommandResult:
            raise AssertionError("Non-local backend detection must not run docker")

        ssh = detect_backend(
            Settings(backend="ssh", backend_options={"ssh": {"host": "ubuntu@worker.example"}}),
            runner=_forbid_runner,
            cwd=tmp_path,
        )
        assert ssh.name == "ssh"
        assert ssh.usable is None
        assert "ubuntu@worker.example" in ssh.size

        ec2 = detect_backend(
            Settings(backend="ec2", backend_options={"ec2": {"instance_type": "m7g.xlarge"}}),
            runner=_forbid_runner,
            cwd=tmp_path,
        )
        assert ec2.name == "ec2"
        assert ec2.arch == "linux/arm64"
        assert "m7g.xlarge" in ec2.size

        modal = detect_backend(Settings(backend="modal"), runner=_forbid_runner, cwd=tmp_path)
        assert modal.name == "modal"
        assert "modal" in modal.size


class TestHarnessSelection:
    def test_infer_model_provider(self) -> None:
        assert infer_model_provider("claude-opus-4-6") == (
            "anthropic",
            "anthropic/claude-opus-4-6",
            False,
        )
        assert infer_model_provider("gpt-5.2") == ("openai", "openai/gpt-5.2", False)
        assert infer_model_provider("chatgpt/gpt-5.2") == ("chatgpt", "chatgpt/gpt-5.2", True)
        assert infer_model_provider("google/gemini-2.5-pro") == (
            "gemini",
            "gemini/gemini-2.5-pro",
            True,
        )
        assert infer_model_provider("unknown-model-x") == (None, "unknown-model-x", False)

    def test_picks_installed_native_cli_over_terminus_and_explains_why(
        self, tmp_path: Path
    ) -> None:
        env = {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-oai-test"}
        det = detect_environment(
            settings=Settings(backend="local"),
            environ=env,
            home=tmp_path,
            which=_which_from({"claude", "codex"}),
            runner=_ok_docker_runner(),
            cwd=tmp_path,
        )
        claude = choose_harness_for_model("claude-opus-4-6", det, environ=env, home=tmp_path)
        assert claude.agent == "claude-code"
        assert claude.model == "anthropic/claude-opus-4-6"
        assert "claude CLI" in claude.reason
        assert "ANTHROPIC_API_KEY" in claude.account

        codex = choose_harness_for_model(
            "gpt-5.2",
            det,
            kwargs={"reasoning_effort": "high"},
            environ=env,
            home=tmp_path,
        )
        assert codex.agent == "codex"
        assert codex.model == "openai/gpt-5.2"
        assert codex.kwargs == {"reasoning_effort": "high"}

    def test_picks_terminus_when_cli_absent_and_allows_override(self, tmp_path: Path) -> None:
        env = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        det_no_cli = detect_environment(
            settings=Settings(backend="local"),
            environ=env,
            home=tmp_path,
            which=_which_from(set()),
            runner=_ok_docker_runner(),
            cwd=tmp_path,
        )
        auto = choose_harness_for_model("claude-opus-4-6", det_no_cli, environ=env, home=tmp_path)
        assert auto.agent == "terminus-2"
        assert auto.model == "anthropic/claude-opus-4-6"
        assert "terminus-2" in auto.reason

        # Override from native to terminus-2 even when claude CLI is installed.
        det_with_cli = detect_environment(
            settings=Settings(backend="local"),
            environ=env,
            home=tmp_path,
            which=_which_from({"claude"}),
            runner=_ok_docker_runner(),
            cwd=tmp_path,
        )
        overridden = choose_harness_for_model(
            "claude-opus-4-6",
            det_with_cli,
            override_harness="terminus-2",
            environ=env,
            home=tmp_path,
            which=_which_from({"claude"}),
        )
        assert overridden.agent == "terminus-2"
        assert "override" in overridden.reason.lower()

        inline = choose_harness_for_model(
            "terminus-2:anthropic/claude-opus-4-6",
            det_with_cli,
            environ=env,
            home=tmp_path,
            which=_which_from({"claude"}),
        )
        assert inline.agent == "terminus-2"
        assert inline.model == "anthropic/claude-opus-4-6"

    def test_picks_chatgpt_and_agy_host_fallbacks_and_rejects_agy_on_ec2(
        self, tmp_path: Path
    ) -> None:
        _touch(tmp_path / ".config" / "litellm" / "chatgpt" / "auth.json")
        det_local = detect_environment(
            settings=Settings(backend="local"),
            environ={},
            home=tmp_path,
            which=_which_from({"agy"}),
            runner=_ok_docker_runner(),
            cwd=tmp_path,
        )
        gpt = choose_harness_for_model(
            "gpt-5.2", det_local, environ={}, home=tmp_path, which=_which_from({"agy"})
        )
        assert gpt.agent == "terminus-2"
        assert gpt.model == "chatgpt/gpt-5.2"
        assert "ChatGPT subscription" in gpt.account

        # Explicit openai/ prefix is not silently rewritten to chatgpt/.
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            choose_harness_for_model("openai/gpt-5.2", det_local, environ={}, home=tmp_path)

        gem = choose_harness_for_model(
            "gemini-4-neon-xhigh", det_local, environ={}, home=tmp_path, which=_which_from({"agy"})
        )
        assert gem.agent == "agy-host"
        assert gem.model == "gemini-4-neon-xhigh"
        assert gem.account == "Host agy login"

        det_ec2 = detect_environment(
            settings=Settings(backend="ec2"),
            environ={},
            home=tmp_path,
            which=_which_from({"agy"}),
            cwd=tmp_path,
        )
        with pytest.raises(ValueError, match="local/ssh Docker"):
            choose_harness_for_model(
                "gemini-4-neon-xhigh",
                det_ec2,
                environ={},
                home=tmp_path,
                which=_which_from({"agy"}),
            )

    def test_plain_error_when_no_harness_can_run_model(self, tmp_path: Path) -> None:
        det = detect_environment(
            settings=Settings(backend="local"),
            environ={},
            home=tmp_path,
            which=_which_from(set()),
            runner=_ok_docker_runner(),
            cwd=tmp_path,
        )
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            choose_harness_for_model("claude-opus-4-6", det, environ={}, home=tmp_path)
        with pytest.raises(ValueError, match="Cannot infer provider"):
            choose_harness_for_model("mystery-v1", det, environ={}, home=tmp_path)

    def test_describe_account_handles_ready_and_missing_credentials(self, tmp_path: Path) -> None:
        acct_ok, ready = describe_account(
            "claude-code",
            "anthropic/claude-opus-4-6",
            environ={"ANTHROPIC_API_KEY": "sk-secret"},
            home=tmp_path,
            which=_which_from(set()),
        )
        assert ready is True
        assert "ANTHROPIC_API_KEY" in acct_ok
        assert "sk-secret" not in acct_ok

        acct_miss, ready_miss = describe_account(
            "claude-code",
            "anthropic/claude-opus-4-6",
            environ={},
            home=tmp_path,
            which=_which_from(set()),
        )
        assert ready_miss is False
        assert "Credentials missing" in acct_miss
