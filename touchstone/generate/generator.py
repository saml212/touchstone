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
    MAX_WORDS,
    MIN_AGENT_SEC,
    MIN_MUTANTS,
    SAME_SCRIPT,
    SOLVER,
    SOLVER_K,
    STRESS,
)
from ..survey import SURVEY, check_survey, dedupe_jobs, load_survey, survey

__all__ = [
    "AGENT_ALIASES",
    "ALTERNATE",
    "ATTEMPTS",
    "CHEAT",
    "Job",
    "MAX_WORDS",
    "MIN_AGENT_SEC",
    "MIN_MUTANTS",
    "REQUIRED",
    "SAME_SCRIPT",
    "SCIGRADE",
    "SOLVER",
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
