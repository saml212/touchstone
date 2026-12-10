# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Harbor agents Touchstone hosts, and how an agent name becomes an AgentConfig."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from harbor.models.trial.config import AgentConfig

AGY_HOST_IMPORT_PATH = "touchstone.agents.agy_host:AgyHost"
REALISM_TERMINUS_IMPORT_PATH = "touchstone.agents.terminus_realism:RealismTerminus2"

# Named Touchstone-hosted Harbor agents mapped to AgentConfig(import_path=...).
AGENT_ALIASES: dict[str, str] = {
    "agy-host": AGY_HOST_IMPORT_PATH,
    "terminus-2-realism": REALISM_TERMINUS_IMPORT_PATH,
}


def validate_timeout_sec(
    timeout_sec: float | None, *, label: str = "override_timeout_sec"
) -> float | None:
    """Validate an optional positive finite timeout in seconds."""
    if timeout_sec is None:
        return None
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
        raise ValueError(f"{label} must be a positive finite number.")
    value = float(timeout_sec)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number.")
    return value


def agent_config(
    agent: str,
    model: str | None = None,
    *,
    kwargs: Mapping[str, Any] | None = None,
    override_timeout_sec: float | None = None,
) -> AgentConfig:
    """Build a Harbor AgentConfig from an alias, module:Class path, or Harbor name."""
    extra: dict[str, Any] = {}
    if kwargs:
        extra["kwargs"] = dict(kwargs)
    if (timeout := validate_timeout_sec(override_timeout_sec)) is not None:
        extra["override_timeout_sec"] = timeout
    if (import_path := AGENT_ALIASES.get(agent)) is not None:
        return AgentConfig(import_path=import_path, model_name=model, **extra)
    if ":" in agent:
        return AgentConfig(import_path=agent, model_name=model, **extra)
    return AgentConfig(name=agent, model_name=model, **extra)


def resolve_triage(agent: str | None, model: str | None) -> AgentConfig | None:
    """Resolve optional triage agent/model flags into an ``AgentConfig``."""
    cleaned_agent = agent.strip() if agent else ""
    cleaned_model = model.strip() if model and model.strip() else None
    if not cleaned_agent:
        if cleaned_model:
            raise ValueError("--triage-model requires --triage-agent")
        return None
    cfg = agent_config(cleaned_agent, cleaned_model)
    if not cfg.model_name and cfg.import_path is None:
        raise ValueError(f"--triage-agent {cleaned_agent} requires --triage-model")
    return cfg


def _load_agent_class(cfg: AgentConfig) -> type[Any]:
    from harbor.agents.factory import AgentFactory

    try:
        return AgentFactory.get_agent_class_from_config(cfg)
    except TypeError as exc:
        raise ValueError(str(exc)) from None


def validate_agent_options(cfg: AgentConfig) -> None:
    """Validate ``cfg.kwargs`` through Harbor's agent options schema."""
    if not cfg.kwargs:
        return
    from harbor.agents.factory import agent_config_kwargs

    agent_class = _load_agent_class(cfg)
    agent_kwargs = agent_config_kwargs(cfg)
    if getattr(agent_class, "options_model", None) is None and cfg.name is not None:
        names = ", ".join(sorted(cfg.kwargs))
        raise ValueError(f"Agent '{cfg.name}' does not accept options: {names}.")
    parse_options = getattr(agent_class, "parse_options", None)
    if not callable(parse_options):
        ref = cfg.import_path or cfg.name or "agent"
        raise ValueError(f"Agent '{ref}' does not expose Harbor options validation.")
    parse_options(agent_kwargs)


from .auth import (  # noqa: E402
    chatgpt_auth_file_path,
    check_agent_credentials,
    check_agents_credentials,
    codex_auth_file_path,
    is_chatgpt_model,
    is_codex_agent,
)

_AGY_EXPORTS = frozenset({"AgyHost", "AgyHostContaminationError", "AgyHostOptions"})


def __getattr__(name: str) -> Any:
    if name in _AGY_EXPORTS:
        from . import agy_host

        return getattr(agy_host, name)
    if name == "RealismTerminus2":
        from .terminus_realism import RealismTerminus2

        return RealismTerminus2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AGENT_ALIASES",
    "AGY_HOST_IMPORT_PATH",
    "REALISM_TERMINUS_IMPORT_PATH",
    "AgyHost",
    "AgyHostContaminationError",
    "AgyHostOptions",
    "RealismTerminus2",
    "agent_config",
    "chatgpt_auth_file_path",
    "check_agent_credentials",
    "check_agents_credentials",
    "codex_auth_file_path",
    "is_chatgpt_model",
    "is_codex_agent",
    "resolve_triage",
    "validate_agent_options",
    "validate_timeout_sec",
]
