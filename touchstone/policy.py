# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Every threshold the pipeline applies, with the reason for it."""

from __future__ import annotations

# Gate runs each control this many times; one flaky pass or fail drops the task.
ATTEMPTS = 2
# Default number of solver runs per task when a solver is configured.
SOLVER_K = 3
# Drop a task when solver passes exceed floor(solver_k * MAX_PASS_RATE).
MAX_PASS_RATE = 0.34
# Drop immediately on 2/2 clean passes each faster than this many seconds (0 disables).
FAST_KILL_SEC = 1500.0
# The least time a student gets, whatever the teacher wrote in task.toml.
MIN_AGENT_SEC = 1800.0
MAX_WORDS = 450
# Stress: extra oracle runs a kept task must all pass, so a flaky verifier is dropped.
STRESS = 10
# A task that ships mutants needs this many that ran to the end and scored 0.
MIN_MUTANTS = 8
# An alternate solution this close to solve.sh (ratio of matching code lines) is the same
# script reformatted, not a different approach.
SAME_SCRIPT = 0.95
# Stop an unbudgeted benchmark/factory run after this many consecutive partial/errored solver
# evaluations so persistent rate limits or outages do not burn compute indefinitely.
MAX_CONSECUTIVE_SOLVER_ERRORS = 3


def overrides(*, min_mutants: int = MIN_MUTANTS, max_words: int = MAX_WORDS) -> dict[str, int]:
    """Return only the thresholds that differ from the defaults in this module."""
    changed: dict[str, int] = {}
    if min_mutants != MIN_MUTANTS:
        changed["min_mutants"] = min_mutants
    if max_words != MAX_WORDS:
        changed["max_words"] = max_words
    return changed
