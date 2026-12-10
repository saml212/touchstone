"""Fail-fast model credential and subscription-auth preflight for Harbor agents."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from harbor.agents.agent_auth_resolution import (
    PROVIDERS,
    MissingModelCredentialError,
    ResolvedModelConnection,
    provider_aliases,
)
from harbor.agents.factory import AgentFactory, agent_config_kwargs
from harbor.models.trial.config import AgentConfig
from harbor.utils.env import parse_bool_env_value, resolve_embedded_env_vars

AGY_HOST_IMPORT_PATH = "touchstone.agents.agy_host:AgyHost"

CHATGPT_TOKEN_DIR_ENV = "CHATGPT_TOKEN_DIR"
CHATGPT_AUTH_FILE_ENV = "CHATGPT_AUTH_FILE"
DEFAULT_CHATGPT_AUTH_FILE = "auth.json"
CODEX_AUTH_JSON_PATH_ENV = "CODEX_AUTH_JSON_PATH"
CODEX_FORCE_AUTH_JSON_ENV = "CODEX_FORCE_AUTH_JSON"
GEMINI_OAUTH_CREDS_PATH_ENV = "GEMINI_OAUTH_CREDS_PATH"
GEMINI_FORCE_OAUTH_ENV = "GEMINI_FORCE_OAUTH"
CLAUDE_CODE_OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
CLAUDE_FORCE_OAUTH_ENV = "CLAUDE_FORCE_OAUTH"

_SKIP_AGENT_NAMES = frozenset({"oracle", "nop"})
_SKIP_IMPORT_PATHS = frozenset({AGY_HOST_IMPORT_PATH})
_NON_LITELLM_AGENTS = frozenset({"codex", "claude-code", "gemini-cli"})
_CLAUDE_CLOUD_FLAGS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def _resolved_home(home: Path | None) -> Path:
    return home if home is not None else Path.home()


def _parse_bool_flag(env: Mapping[str, str], name: str) -> bool:
    return parse_bool_env_value(env.get(name), name=name, default=False)


def _validate_auth_filename(name: str) -> str:
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Invalid {CHATGPT_AUTH_FILE_ENV}: {name!r}")
    return name


def require_auth_file(path: Path, message: str) -> Path:
    """Verify ``path`` exists, is a regular file, and is non-empty without reading it."""
    try:
        info = path.stat()
    except OSError:
        raise ValueError(message) from None
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError(message)
    return path


def is_chatgpt_model(model_name: str | None, *, skip_model_parsing: bool = False) -> bool:
    """Return True when ``model_name`` targets LiteLLM's ``chatgpt/`` subscription provider."""
    if skip_model_parsing or not model_name:
        return False
    return model_name.strip().lower().startswith("chatgpt/")


def is_codex_agent(cfg: AgentConfig) -> bool:
    """Return True when ``cfg`` resolves to Harbor's Codex agent."""
    if cfg.name == "codex":
        return True
    try:
        return AgentFactory.get_agent_class_from_config(cfg).name() == "codex"
    except Exception:
        return False


def chatgpt_auth_file_path(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path:
    """Resolve LiteLLM's cached ChatGPT subscription auth file path without reading it."""
    env = os.environ if environ is None else environ
    raw_dir = (env.get(CHATGPT_TOKEN_DIR_ENV) or "").strip()
    token_dir = (
        Path(raw_dir) if raw_dir else _resolved_home(home) / ".config" / "litellm" / "chatgpt"
    )
    raw_file = (env.get(CHATGPT_AUTH_FILE_ENV) or "").strip() or DEFAULT_CHATGPT_AUTH_FILE
    return token_dir / _validate_auth_filename(raw_file)


def uses_codex_auth_file(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when Codex is configured to authenticate via an auth.json file."""
    env = os.environ if environ is None else environ
    return bool((env.get(CODEX_AUTH_JSON_PATH_ENV) or "").strip()) or _parse_bool_flag(
        env, CODEX_FORCE_AUTH_JSON_ENV
    )


def codex_auth_file_path(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path | None:
    """Resolve Codex's explicit/forced auth.json path, or None when using API-key auth."""
    env = os.environ if environ is None else environ
    explicit = (env.get(CODEX_AUTH_JSON_PATH_ENV) or "").strip()
    if explicit:
        return Path(explicit)
    if _parse_bool_flag(env, CODEX_FORCE_AUTH_JSON_ENV):
        return _resolved_home(home) / ".codex" / "auth.json"
    return None


def gemini_oauth_file_path(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path | None:
    """Resolve Gemini CLI's explicit/forced OAuth credentials path, or None."""
    env = os.environ if environ is None else environ
    explicit = (env.get(GEMINI_OAUTH_CREDS_PATH_ENV) or "").strip()
    if explicit:
        return Path(explicit)
    if _parse_bool_flag(env, GEMINI_FORCE_OAUTH_ENV):
        return _resolved_home(home) / ".gemini" / "oauth_creds.json"
    return None


def _agent_label(role: str, cfg: AgentConfig) -> str:
    ref = cfg.name or cfg.import_path or "agent"
    spec = f"{ref}:{cfg.model_name}" if cfg.model_name else ref
    return f"{role} ({spec})"


def _load_agent_cls(cfg: AgentConfig, label: str) -> type[Any]:
    try:
        return AgentFactory.get_agent_class_from_config(cfg)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise ValueError(f"{label}: invalid agent configuration: {exc}") from None


def _resolve_explicit_env(
    cfg_env: Mapping[str, str] | None, environ: Mapping[str, str]
) -> dict[str, str]:
    if not cfg_env:
        return {}
    return {
        key: resolve_embedded_env_vars(value, environ.get)
        for key, value in cfg_env.items()
    }


def _make_env_lookup(
    explicit_env: Mapping[str, str],
    effective_env: Mapping[str, str],
) -> Any:
    def _lookup(*names: str) -> tuple[str, str] | None:
        for source in (explicit_env, effective_env):
            for name in names:
                if name in source:
                    return name, source[name]
        return None

    return _lookup


def _resolve_connection(
    agent_cls: type[Any],
    cfg: AgentConfig,
    effective_env: Mapping[str, str],
    explicit_env: Mapping[str, str],
) -> ResolvedModelConnection:
    kw = agent_config_kwargs(cfg)
    model_api_format = kw.pop("model_api_format", None)
    return agent_cls.resolve_model_connection_for_execution(
        cfg.model_name,
        _make_env_lookup(explicit_env, effective_env),
        skip_model_parsing=cfg.skip_model_parsing,
        explicit_env=explicit_env,
        base_url=kw.pop("base_url", None),
        model_api_key_name=kw.pop("model_api_key_name", None),
        model_api_format=model_api_format,
        kwargs=kw,
    )


def _inject_home_auth_path(
    env: dict[str, str],
    path_env: str,
    resolved: Path | None,
) -> None:
    if resolved is not None and not (env.get(path_env) or "").strip():
        env[path_env] = str(resolved)


def _prepare_harbor_check_env(
    agent_name: str,
    effective_env: Mapping[str, str],
    home: Path | None,
) -> dict[str, str]:
    """Supply resolved auth file paths when ``home`` is overridden so Harbor stays hermetic."""
    env = dict(effective_env)
    if home is None:
        return env
    if agent_name == "codex":
        _inject_home_auth_path(env, CODEX_AUTH_JSON_PATH_ENV, codex_auth_file_path(env, home=home))
    elif agent_name == "gemini-cli":
        _inject_home_auth_path(
            env, GEMINI_OAUTH_CREDS_PATH_ENV, gemini_oauth_file_path(env, home=home)
        )
    return env


def _uses_litellm_chatgpt(agent_name: str, cfg: AgentConfig) -> bool:
    if agent_name in _NON_LITELLM_AGENTS:
        return False
    if (cfg.kwargs or {}).get("llm_backend", "litellm") != "litellm":
        return False
    return is_chatgpt_model(cfg.model_name, skip_model_parsing=cfg.skip_model_parsing)


def _check_chatgpt_auth(
    label: str, effective_env: Mapping[str, str], home: Path | None
) -> None:
    auth_path = chatgpt_auth_file_path(effective_env, home=home)
    require_auth_file(
        auth_path,
        f"{label}: ChatGPT subscription auth file is missing or empty at {auth_path}. "
        "Without a cached token, LiteLLM hangs waiting for interactive device-code login. "
        "Sign in once interactively (for example: "
        'uv run python -c "from litellm.llms.chatgpt.authenticator import Authenticator; '
        'Authenticator().get_access_token()") '
        f"or set {CHATGPT_TOKEN_DIR_ENV} to a directory containing auth.json.",
    )


def _codex_auth_missing_message(
    label: str, effective_env: Mapping[str, str], auth_path: Path
) -> str:
    if (effective_env.get(CODEX_AUTH_JSON_PATH_ENV) or "").strip():
        return (
            f"{label}: {CODEX_AUTH_JSON_PATH_ENV} points to a missing or empty file: {auth_path}."
        )
    return (
        f"{label}: {CODEX_FORCE_AUTH_JSON_ENV} is set, but Codex auth file is missing or empty "
        f"at {auth_path}. Run `codex login` or set {CODEX_AUTH_JSON_PATH_ENV}."
    )


def _has_nonempty_file(path: Path) -> bool:
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def _check_codex_auth(
    label: str,
    cfg: AgentConfig,
    conn: ResolvedModelConnection,
    effective_env: Mapping[str, str],
    home: Path | None,
) -> None:
    auth_path = codex_auth_file_path(effective_env, home=home)
    if auth_path is not None:
        require_auth_file(
            auth_path, _codex_auth_missing_message(label, effective_env, auth_path)
        )
        return
    if conn.api_key or conn.user_supplied_base_url or cfg.skip_model_parsing:
        return
    default_auth = _resolved_home(home) / ".codex" / "auth.json"
    if _has_nonempty_file(default_auth):
        raise ValueError(
            f"{label}: found ChatGPT sign-in at {default_auth}, but "
            f"{CODEX_FORCE_AUTH_JSON_ENV}=1 is not set (and OPENAI_API_KEY is unset). "
            f"Run: export {CODEX_FORCE_AUTH_JSON_ENV}=1 (or export OPENAI_API_KEY=<key>)."
        )
    raise ValueError(
        f"{label}: no Codex credentials found. Set OPENAI_API_KEY (or CODEX_API_KEY), "
        f"or sign in with 'codex login' and set {CODEX_FORCE_AUTH_JSON_ENV}=1 "
        f"(~/.codex/auth.json) or {CODEX_AUTH_JSON_PATH_ENV}=/path/to/auth.json."
    )


def _check_claude_code_auth(
    label: str,
    cfg: AgentConfig,
    conn: ResolvedModelConnection,
    effective_env: Mapping[str, str],
) -> None:
    if conn.api_key or (effective_env.get(CLAUDE_CODE_OAUTH_TOKEN_ENV) or "").strip():
        return
    if conn.provider is None or conn.user_supplied_base_url or cfg.skip_model_parsing:
        return
    if any(_parse_bool_flag(effective_env, flag) for flag in _CLAUDE_CLOUD_FLAGS):
        return
    raise ValueError(
        f"{label}: no Claude Code credentials found. "
        f"Set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, or {CLAUDE_CODE_OAUTH_TOKEN_ENV})."
    )


def _check_gemini_cli_auth(
    label: str,
    cfg: AgentConfig,
    conn: ResolvedModelConnection,
    effective_env: Mapping[str, str],
    home: Path | None,
) -> None:
    auth_path = gemini_oauth_file_path(effective_env, home=home)
    if auth_path is not None:
        require_auth_file(
            auth_path,
            f"{label}: Gemini OAuth credentials file is missing or empty at {auth_path}.",
        )
        return
    if conn.api_key or conn.user_supplied_base_url or cfg.skip_model_parsing:
        return
    if (
        (effective_env.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
        or _parse_bool_flag(effective_env, "GOOGLE_GENAI_USE_VERTEXAI")
    ):
        return
    raise ValueError(
        f"{label}: no Gemini CLI credentials found. Set GEMINI_API_KEY (or GOOGLE_API_KEY), "
        f"or configure Vertex AI / {GEMINI_OAUTH_CREDS_PATH_ENV}."
    )


def _check_default_endpoint_provider_key(
    label: str, cfg: AgentConfig, conn: ResolvedModelConnection
) -> None:
    """Reject unrelated fallback keys when targeting a known provider's default endpoint."""
    if not conn.base_url_is_default or cfg.model_api_key_name is not None:
        return
    if conn.api_key_source_name is None:
        return
    raw_provider = (conn.provider or "").strip().lower()
    provider = provider_aliases().get(raw_provider, raw_provider)
    spec = PROVIDERS.get(provider)
    if spec is None or not spec.api_key_candidate_names:
        return
    if conn.api_key_source_name not in spec.api_key_candidate_names:
        expected = " or ".join(spec.api_key_candidate_names)
        raise ValueError(
            f"{label}: missing {expected} for provider '{provider}' "
            f"(found unrelated fallback {conn.api_key_source_name})."
        )


def _run_harbor_credential_check(
    agent_cls: type[Any],
    cfg: AgentConfig,
    conn: ResolvedModelConnection,
    label: str,
    effective_env: Mapping[str, str],
    explicit_env: Mapping[str, str],
    home: Path | None,
) -> None:
    check_env = _prepare_harbor_check_env(agent_cls.name(), effective_env, home)
    try:
        agent_cls.check_model_credentials(
            conn,
            kwargs={
                **agent_config_kwargs(cfg),
                "model_name": cfg.model_name,
                "skip_model_parsing": cfg.skip_model_parsing,
            },
            env=check_env,
            explicit_env=explicit_env,
        )
    except MissingModelCredentialError as exc:
        raise ValueError(f"{label}: {exc}") from None


def _check_agent_specific_auth(
    agent_name: str,
    label: str,
    cfg: AgentConfig,
    conn: ResolvedModelConnection,
    effective_env: Mapping[str, str],
    home: Path | None,
) -> None:
    if agent_name == "codex":
        _check_codex_auth(label, cfg, conn, effective_env, home)
    elif agent_name == "claude-code":
        _check_claude_code_auth(label, cfg, conn, effective_env)
    elif agent_name == "gemini-cli":
        _check_gemini_cli_auth(label, cfg, conn, effective_env, home)
    else:
        _check_default_endpoint_provider_key(label, cfg, conn)


def check_agent_credentials(
    cfg: AgentConfig,
    *,
    role: str = "agent",
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> None:
    """Validate credentials for one ``AgentConfig`` before any Harbor job runs."""
    if cfg.name in _SKIP_AGENT_NAMES or cfg.import_path in _SKIP_IMPORT_PATHS:
        return
    label = _agent_label(role, cfg)
    agent_cls = _load_agent_cls(cfg, label)
    if getattr(agent_cls, "MODEL_CONNECTION", None) is None:
        return
    env = os.environ if environ is None else environ
    effective_env_explicit = _resolve_explicit_env(cfg.env, env)
    effective_env = {**env, **effective_env_explicit}
    agent_name = agent_cls.name()
    if is_chatgpt_model(cfg.model_name, skip_model_parsing=cfg.skip_model_parsing):
        # LiteLLM starts a device-code login and waits when it parses a chatgpt/ model
        # with no cached token, so check the file before anything resolves the model.
        _check_chatgpt_auth(label, effective_env, home)
        if _uses_litellm_chatgpt(agent_name, cfg):
            return
    try:
        conn = _resolve_connection(agent_cls, cfg, effective_env, effective_env_explicit)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None
    _check_agent_specific_auth(agent_name, label, cfg, conn, effective_env, home)
    _run_harbor_credential_check(
        agent_cls, cfg, conn, label, effective_env, effective_env_explicit, home
    )


def check_agents_credentials(
    agents: Sequence[tuple[str, AgentConfig]],
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> None:
    """Validate credentials for every ``(role, AgentConfig)`` pair and report all errors."""
    errors: list[str] = []
    for role, cfg in agents:
        try:
            check_agent_credentials(cfg, role=role, environ=environ, home=home)
        except ValueError as exc:
            errors.append(str(exc))
    if len(errors) == 1:
        raise ValueError(errors[0])
    if errors:
        joined = "\n- ".join(errors)
        raise ValueError(f"Credential preflight failed:\n- {joined}")
