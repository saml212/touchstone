# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Harbor agents Touchstone hosts, and how an agent name becomes an AgentConfig."""

from __future__ import annotations

from harbor.models.trial.config import AgentConfig

# Named Touchstone-hosted Harbor agents mapped to AgentConfig(import_path=...).
AGENT_ALIASES: dict[str, str] = {
    "agy-host": "touchstone.agents.agy_host:AgyHost",
}


def agent_config(agent: str, model: str | None = None) -> AgentConfig:
    """Build a Harbor AgentConfig from an alias, module:Class path, or Harbor name."""
    if (import_path := AGENT_ALIASES.get(agent)) is not None:
        return AgentConfig(import_path=import_path, model_name=model)
    if ":" in agent:
        return AgentConfig(import_path=agent, model_name=model)
    return AgentConfig(name=agent, model_name=model)


def _parse_import_agent_spec(head: str, rest: str, spec: str) -> AgentConfig:
    cls, sep, model = rest.partition(":")
    if not cls or (sep and not model):
        raise ValueError(f"invalid agent spec {spec!r}: expected module.path:Class[:MODEL]")
    return agent_config(f"{head}:{cls}", model or None)


def parse_agent_spec(spec: str) -> AgentConfig:
    """Parse ``AGENT[:MODEL]`` (or ``module.path:Class[:MODEL]``) into an AgentConfig."""
    raw = spec.strip()
    head, sep, rest = raw.partition(":")
    if not head:
        raise ValueError(f"invalid agent spec {spec!r}: expected AGENT[:MODEL]")
    if not sep:
        return agent_config(head)
    if "." in head:
        return _parse_import_agent_spec(head, rest, spec)
    if not rest:
        raise ValueError(f"invalid agent spec {spec!r}: model after ':' must not be empty")
    return agent_config(head, rest)


def agent_label(agent: AgentConfig) -> str | None:
    """Return the user-facing agent identifier (alias when registered, else name/import path)."""
    ident = agent.name or agent.import_path or ""
    if not ident:
        return None
    return next((alias for alias, path in AGENT_ALIASES.items() if path == ident), ident)


from .agy_host import AgyHost, AgyHostContaminationError  # noqa: E402

__all__ = [
    "AGENT_ALIASES",
    "AgyHost",
    "AgyHostContaminationError",
    "agent_config",
    "agent_label",
    "parse_agent_spec",
]
