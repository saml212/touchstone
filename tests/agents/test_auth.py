"""Offline unit tests for fail-fast agent credential preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from harbor.models.trial.config import AgentConfig

from touchstone.agents import (
    agent_config,
    chatgpt_auth_file_path,
    check_agent_credentials,
    check_agents_credentials,
    codex_auth_file_path,
    is_chatgpt_model,
    is_codex_agent,
)


def _touch_auth(path: Path, content: str = "{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class _NoModelAgent:
    MODEL_CONNECTION = None

    @staticmethod
    def name() -> str:
        return "custom-no-model"


class TestSkippedAgents:
    @pytest.mark.parametrize(
        "cfg",
        [
            agent_config("oracle"),
            agent_config("nop"),
            agent_config("agy-host"),
            agent_config("agy-host", "gemini-4-neon-xhigh"),
            AgentConfig(import_path=f"{__name__}:_NoModelAgent"),
        ],
    )
    def test_skips_non_api_agents(self, cfg: AgentConfig, tmp_path: Path) -> None:
        check_agent_credentials(cfg, environ={}, home=tmp_path)

    def test_unknown_agent_name_fails_fast(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="invalid agent configuration"):
            check_agent_credentials(agent_config("not-a-real-agent"), environ={}, home=tmp_path)


class TestChatGPTSubscriptionPreflight:
    @pytest.mark.parametrize("agent_name", ["terminus-2", "terminus-2-realism"])
    def test_missing_or_empty_chatgpt_auth_fails_with_actionable_login_message(
        self, agent_name: str, tmp_path: Path
    ) -> None:
        cfg = agent_config(agent_name, "chatgpt/gpt-6.2")
        with pytest.raises(ValueError, match="ChatGPT subscription auth file") as exc_info:
            check_agent_credentials(cfg, role="target 'astra'", environ={}, home=tmp_path)
        msg = str(exc_info.value)
        assert "CHATGPT_TOKEN_DIR" in msg
        assert "Authenticator().get_access_token()" in msg
        assert "target 'astra'" in msg

        # Empty (0-byte) file is also rejected.
        token_dir = tmp_path / "tokens"
        _touch_auth(token_dir / "auth.json", content="")
        with pytest.raises(ValueError, match="missing or empty"):
            check_agent_credentials(
                cfg, environ={"CHATGPT_TOKEN_DIR": str(token_dir)}, home=tmp_path
            )

        # Directory at auth.json path is rejected.
        dir_token = tmp_path / "dir-tokens"
        (dir_token / "auth.json").mkdir(parents=True)
        with pytest.raises(ValueError, match="missing or empty"):
            check_agent_credentials(
                cfg, environ={"CHATGPT_TOKEN_DIR": str(dir_token)}, home=tmp_path
            )

    @pytest.mark.parametrize("agent_name", ["terminus-2", "terminus-2-realism"])
    def test_valid_chatgpt_auth_passes_without_opening_file_or_needing_api_key(
        self, agent_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = agent_config(agent_name, "chatgpt/gpt-6.2")
        default_auth = _touch_auth(tmp_path / ".config" / "litellm" / "chatgpt" / "auth.json")
        custom_dir = tmp_path / "custom-chatgpt"
        custom_auth = _touch_auth(custom_dir / "alt.json")

        def _forbid_open(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Preflight must not open or read credential files")

        monkeypatch.setattr(Path, "open", _forbid_open)
        monkeypatch.setattr(Path, "read_text", _forbid_open)
        monkeypatch.setattr(Path, "read_bytes", _forbid_open)

        assert chatgpt_auth_file_path(environ={}, home=tmp_path) == default_auth
        check_agent_credentials(cfg, environ={}, home=tmp_path)

        custom_env = {"CHATGPT_TOKEN_DIR": str(custom_dir), "CHATGPT_AUTH_FILE": "alt.json"}
        assert chatgpt_auth_file_path(environ=custom_env, home=tmp_path) == custom_auth
        check_agent_credentials(cfg, environ=custom_env, home=tmp_path)

    def test_rejects_traversal_in_chatgpt_auth_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="CHATGPT_AUTH_FILE"):
            chatgpt_auth_file_path(
                environ={"CHATGPT_TOKEN_DIR": str(tmp_path), "CHATGPT_AUTH_FILE": "../escape.json"},
                home=tmp_path,
            )

    def test_is_chatgpt_model_helper(self) -> None:
        assert is_chatgpt_model("chatgpt/gpt-6.2") is True
        assert is_chatgpt_model("CHATGPT/gpt-5.2") is True
        assert is_chatgpt_model("openai/gpt-6.2") is False
        assert is_chatgpt_model("chatgpt/gpt-6.2", skip_model_parsing=True) is False
        assert is_chatgpt_model(None) is False


class TestTerminusApiKeyPreflight:
    @pytest.mark.parametrize("agent_name", ["terminus-2", "terminus-2-realism"])
    @pytest.mark.parametrize(
        ("model", "env_var"),
        [
            ("anthropic/claude-opus-4-6", "ANTHROPIC_API_KEY"),
            ("openai/gpt-6.2", "OPENAI_API_KEY"),
            ("gemini/gemini-2.5-pro", "GEMINI_API_KEY"),
        ],
    )
    def test_requires_matching_provider_api_key(
        self, agent_name: str, model: str, env_var: str, tmp_path: Path
    ) -> None:
        cfg = agent_config(agent_name, model)
        with pytest.raises(ValueError, match=env_var):
            check_agent_credentials(cfg, environ={}, home=tmp_path)
        check_agent_credentials(cfg, environ={env_var: "sk-test-123"}, home=tmp_path)

    def test_rejects_unrelated_fallback_key_on_default_endpoint(self, tmp_path: Path) -> None:
        cfg = agent_config("terminus-2", "anthropic/claude-opus-4-6")
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY.*OPENAI_API_KEY"):
            check_agent_credentials(cfg, environ={"OPENAI_API_KEY": "sk-oai"}, home=tmp_path)

        # Custom proxy endpoint with OPENAI_API_KEY is allowed.
        proxy_cfg = agent_config(
            "terminus-2",
            "anthropic/claude-opus-4-6",
            kwargs={"api_base": "https://proxy.example/v1"},
        )
        check_agent_credentials(proxy_cfg, environ={"OPENAI_API_KEY": "sk-oai"}, home=tmp_path)

        # Tinker backend skips LiteLLM API key checks.
        tinker_cfg = agent_config(
            "terminus-2", "anthropic/claude-opus-4-6", kwargs={"llm_backend": "tinker"}
        )
        check_agent_credentials(tinker_cfg, environ={}, home=tmp_path)


class TestCodexPreflight:
    def test_requires_api_key_or_explicit_auth_file(self, tmp_path: Path) -> None:
        cfg = agent_config("codex", "openai/gpt-6.2")
        assert is_codex_agent(cfg) is True

        # Even if ~/.codex/auth.json exists, Harbor ignores it without CODEX_FORCE_AUTH_JSON=1.
        _touch_auth(tmp_path / ".codex" / "auth.json")
        with pytest.raises(ValueError, match="CODEX_FORCE_AUTH_JSON=1"):
            check_agent_credentials(cfg, environ={}, home=tmp_path)

        # API keys and custom base URLs pass.
        check_agent_credentials(cfg, environ={"OPENAI_API_KEY": "sk-test"}, home=tmp_path)
        check_agent_credentials(cfg, environ={"CODEX_API_KEY": "sk-codex"}, home=tmp_path)
        check_agent_credentials(
            cfg, environ={"OPENAI_BASE_URL": "http://localhost:8000/v1"}, home=tmp_path
        )

    def test_auth_json_path_and_force_auth_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = agent_config("codex", "openai/gpt-6.2")
        explicit_auth = _touch_auth(tmp_path / "sub" / "auth.json")
        default_auth = _touch_auth(tmp_path / ".codex" / "auth.json")

        def _forbid_open(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Preflight must not open or read Codex auth.json")

        monkeypatch.setattr(Path, "open", _forbid_open)
        monkeypatch.setattr(Path, "read_text", _forbid_open)
        monkeypatch.setattr(Path, "read_bytes", _forbid_open)

        assert codex_auth_file_path(environ={}, home=tmp_path) is None
        assert (
            codex_auth_file_path(
                environ={"CODEX_AUTH_JSON_PATH": str(explicit_auth)}, home=tmp_path
            )
            == explicit_auth
        )
        assert (
            codex_auth_file_path(environ={"CODEX_FORCE_AUTH_JSON": "1"}, home=tmp_path)
            == default_auth
        )

        check_agent_credentials(
            cfg, environ={"CODEX_AUTH_JSON_PATH": str(explicit_auth)}, home=tmp_path
        )
        check_agent_credentials(cfg, environ={"CODEX_FORCE_AUTH_JSON": "true"}, home=tmp_path)

    def test_missing_empty_or_conflicting_codex_auth_file_fails(self, tmp_path: Path) -> None:
        cfg = agent_config("codex", "openai/gpt-6.2")
        missing = tmp_path / "missing-auth.json"
        with pytest.raises(ValueError, match="CODEX_AUTH_JSON_PATH"):
            check_agent_credentials(
                cfg, environ={"CODEX_AUTH_JSON_PATH": str(missing)}, home=tmp_path
            )

        empty = _touch_auth(tmp_path / "empty-auth.json", content="")
        with pytest.raises(ValueError, match="missing or empty"):
            check_agent_credentials(
                cfg, environ={"CODEX_AUTH_JSON_PATH": str(empty)}, home=tmp_path
            )

        with pytest.raises(ValueError, match="CODEX_FORCE_AUTH_JSON"):
            check_agent_credentials(cfg, environ={"CODEX_FORCE_AUTH_JSON": "1"}, home=tmp_path)

        valid = _touch_auth(tmp_path / "valid-auth.json")
        external_cfg = agent_config("codex", "anthropic/claude-opus-4-6")
        with pytest.raises(ValueError, match="conflicts with Codex auth.json"):
            check_agent_credentials(
                external_cfg, environ={"CODEX_AUTH_JSON_PATH": str(valid)}, home=tmp_path
            )


class TestClaudeGeminiAndAntigravityPreflight:
    def test_claude_code_credentials(self, tmp_path: Path) -> None:
        cfg = agent_config("claude-code", "anthropic/claude-opus-4-6")
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            check_agent_credentials(cfg, environ={}, home=tmp_path)
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            check_agent_credentials(agent_config("claude-code"), environ={}, home=tmp_path)

        check_agent_credentials(cfg, environ={"ANTHROPIC_API_KEY": "sk-ant"}, home=tmp_path)
        check_agent_credentials(cfg, environ={"ANTHROPIC_AUTH_TOKEN": "tok-ant"}, home=tmp_path)
        check_agent_credentials(
            cfg, environ={"CLAUDE_CODE_OAUTH_TOKEN": "oauth-ant"}, home=tmp_path
        )
        check_agent_credentials(
            cfg, environ={"ANTHROPIC_BASE_URL": "http://localhost:8000"}, home=tmp_path
        )
        check_agent_credentials(
            cfg, environ={"CLAUDE_CODE_USE_BEDROCK": "1"}, home=tmp_path
        )
        check_agent_credentials(
            agent_config("claude-code", "bedrock/anthropic.claude-3"), environ={}, home=tmp_path
        )

        # CLAUDE_FORCE_OAUTH requires CLAUDE_CODE_OAUTH_TOKEN even if API key is present.
        with pytest.raises(ValueError, match="CLAUDE_CODE_OAUTH_TOKEN"):
            check_agent_credentials(
                cfg,
                environ={"ANTHROPIC_API_KEY": "sk-ant", "CLAUDE_FORCE_OAUTH": "1"},
                home=tmp_path,
            )

    def test_gemini_cli_credentials(self, tmp_path: Path) -> None:
        cfg = agent_config("gemini-cli", "gemini/gemini-2.5-pro")
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            check_agent_credentials(cfg, environ={}, home=tmp_path)

        check_agent_credentials(cfg, environ={"GEMINI_API_KEY": "sk-gem"}, home=tmp_path)
        check_agent_credentials(cfg, environ={"GOOGLE_API_KEY": "sk-goog"}, home=tmp_path)
        check_agent_credentials(cfg, environ={"GOOGLE_GENAI_USE_VERTEXAI": "1"}, home=tmp_path)

        oauth = _touch_auth(tmp_path / ".gemini" / "oauth_creds.json")
        check_agent_credentials(cfg, environ={"GEMINI_FORCE_OAUTH": "1"}, home=tmp_path)
        check_agent_credentials(
            cfg, environ={"GEMINI_OAUTH_CREDS_PATH": str(oauth)}, home=tmp_path
        )

        empty_oauth = _touch_auth(tmp_path / "empty-gemini.json", content="")
        with pytest.raises(ValueError, match="missing or empty"):
            check_agent_credentials(
                cfg, environ={"GEMINI_OAUTH_CREDS_PATH": str(empty_oauth)}, home=tmp_path
            )

    def test_antigravity_cli_delegates_to_harbor_check(self, tmp_path: Path) -> None:
        cfg = agent_config("antigravity-cli", "gemini/gemini-2.5-pro")
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            check_agent_credentials(cfg, environ={}, home=tmp_path)
        check_agent_credentials(cfg, environ={"GEMINI_API_KEY": "sk-gem"}, home=tmp_path)
        check_agent_credentials(cfg, environ={"AGY_ADC_AUTH": "true"}, home=tmp_path)


class TestAggregatePreflight:
    def test_reports_all_missing_credentials_without_leaking_secret_values(
        self, tmp_path: Path
    ) -> None:
        secret = "sk-ant-do-not-print-me"
        agents = [
            ("author", agent_config("claude-code", "anthropic/claude-opus-4-6")),
            ("target 'astra'", agent_config("terminus-2", "chatgpt/gpt-6.2")),
            ("target 'codex'", agent_config("codex", "openai/gpt-6.2")),
            ("target 'agy'", agent_config("agy-host")),
        ]
        with pytest.raises(ValueError, match="Credential preflight failed") as exc_info:
            check_agents_credentials(
                agents, environ={"ANTHROPIC_API_KEY": secret}, home=tmp_path
            )
        msg = str(exc_info.value)
        assert "target 'astra'" in msg
        assert "target 'codex'" in msg
        assert "author" not in msg
        assert "target 'agy'" not in msg
        assert secret not in msg

    def test_codex_preflight_explains_force_env_when_chatgpt_auth_file_exists(
        self, tmp_path: Path
    ) -> None:
        auth_file = tmp_path / ".codex" / "auth.json"
        auth_file.parent.mkdir(parents=True)
        auth_file.write_text('{"tokens": {}}', encoding="utf-8")
        cfg = agent_config("codex", "openai/gpt-6.2-astra")
        with pytest.raises(ValueError, match="export CODEX_FORCE_AUTH_JSON=1") as exc_info:
            check_agent_credentials(cfg, environ={}, home=tmp_path)
        assert "ChatGPT sign-in" in str(exc_info.value)
