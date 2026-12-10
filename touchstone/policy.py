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
# Stop a benchmark/factory run after this many consecutive triage agent failures
# (missing/unparseable/invalid triage.json) so a broken triage agent cannot discard survivors.
MAX_CONSECUTIVE_TRIAGE_ERRORS = 3
# Default automated hardening/repair rounds per task (0 disables; CLI max is MAX_HARDEN_ROUNDS).
HARDEN_ROUNDS = 0
# Maximum automated hardening/repair rounds per task.
MAX_HARDEN_ROUNDS = 5
# Stop scout-driven hardening early after this many consecutive rounds without progress signal.
SCOUT_NO_SIGNAL_ROUNDS = 2
# Minimum solve-time ratio (1.5 = +50%) to count a harden round as having signal.
SCOUT_SOLVE_TIME_RATIO = 1.5
# Minimum build-and-test cycle ratio (2.0 = doubled) to count a harden round as having signal.
SCOUT_CYCLES_RATIO = 2.0
# Maximum reruns for a void scout attempt (refusal, quota, or infrastructure) per round.
SCOUT_MAX_VOID_RETRIES = 2
# Minimum local source footprint required under environment/ to allow difficulty-deepening
# when the Dockerfile uses only a generic base image with no upstream repo or archive fetch.
MIN_DEEPEN_SOURCE_FILES = 10
MIN_DEEPEN_SOURCE_LOC = 1000


def overrides(*, min_mutants: int = MIN_MUTANTS, max_words: int = MAX_WORDS) -> dict[str, int]:
    """Return only the thresholds that differ from the defaults in this module."""
    changed: dict[str, int] = {}
    if min_mutants != MIN_MUTANTS:
        changed["min_mutants"] = min_mutants
    if max_words != MAX_WORDS:
        changed["max_words"] = max_words
    return changed
