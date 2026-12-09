"""Compatibility: the names that touchstone.generate.generator used to define.

The pipeline now lives in touchstone.survey, author, fence and gate (see docs/design.md).
This module stays until callers that import it have moved; new code imports the stage
modules."""

from harbor.job import Job

from ..agents import AGENT_ALIASES, agent_config
from ..author import ALTERNATE, REQUIRED, TEMPLATE, author, collect, mutants
from ..fence import fence
from ..gate import gate
from ..gate.probes import CHEAT, same_script
from ..harness import SCIGRADE, material_hashes
from ..policy import (
    ATTEMPTS,
    FAST_KILL_SEC,
    MAX_PASS_RATE,
    MAX_WORDS,
    MIN_AGENT_SEC,
    MIN_MUTANTS,
    SAME_SCRIPT,
    SOLVER_K,
    STRESS,
)
from ..survey import SURVEY, check_survey, dedupe_jobs, load_survey, survey

__all__ = [
    "AGENT_ALIASES",
    "ALTERNATE",
    "ATTEMPTS",
    "CHEAT",
    "FAST_KILL_SEC",
    "Job",
    "MAX_PASS_RATE",
    "MAX_WORDS",
    "MIN_AGENT_SEC",
    "MIN_MUTANTS",
    "REQUIRED",
    "SAME_SCRIPT",
    "SCIGRADE",
    "SOLVER_K",
    "STRESS",
    "SURVEY",
    "TEMPLATE",
    "agent_config",
    "author",
    "check_survey",
    "collect",
    "dedupe_jobs",
    "fence",
    "gate",
    "load_survey",
    "material_hashes",
    "mutants",
    "same_script",
    "survey",
]
