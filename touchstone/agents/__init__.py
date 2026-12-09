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


from .agy_host import AgyHost, AgyHostContaminationError  # noqa: E402

__all__ = ["AGENT_ALIASES", "AgyHost", "AgyHostContaminationError", "agent_config"]
