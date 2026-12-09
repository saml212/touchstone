# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Every threshold the pipeline applies, with the reason for it."""

from __future__ import annotations

from harbor.models.trial.config import AgentConfig

# Gate runs each control this many times; one flaky pass or fail drops the task.
ATTEMPTS = 2
# The cheap solver: a task it passes on every one of SOLVER_K runs is too easy to sell.
SOLVER = AgentConfig(name="terminus-2", model_name="deepseek/deepseek-v4-pro")
SOLVER_K = 3
# The least time a student gets, whatever the teacher wrote in task.toml.
MIN_AGENT_SEC = 1800.0
MAX_WORDS = 120
# Stress: extra oracle runs a kept task must all pass, so a flaky verifier is not sold.
STRESS = 10
# A task that ships mutants needs this many that ran to the end and scored 0.
MIN_MUTANTS = 8
# An alternate solution this close to solve.sh (ratio of matching code lines) is the same
# script reformatted, not a different approach.
SAME_SCRIPT = 0.95


def overrides(*, min_mutants: int = MIN_MUTANTS, max_words: int = MAX_WORDS) -> dict[str, int]:
    """Return only the thresholds that differ from the defaults in this module."""
    changed: dict[str, int] = {}
    if min_mutants != MIN_MUTANTS:
        changed["min_mutants"] = min_mutants
    if max_words != MAX_WORDS:
        changed["max_words"] = max_words
    return changed
