# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 1: an agent explores the environment and writes survey.json."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .agents import agent_config
from .backends import Backend
from .harness import Harness, _failure_note, _reward_runs, _run_template
from .packs import combine_prompt, load_pack
from .profiles import DEFAULT_PROFILE, get_profile

SURVEY = Path(__file__).parent / "prompts" / "survey"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
HARBOR_DIRS = ("/logs", "/tests", "/solution", "/privileged")


def _valid_internal(path: Any) -> bool:
    if not isinstance(path, str) or not path.startswith("/") or not path.strip("/"):
        return False
    if ".." in path.split("/") or re.search(r"[\x00-\x1f\\]", path):
        return False
    return not any(path == d or path.startswith(d + "/") for d in HARBOR_DIRS)


def _valid_jobs(jobs: Any) -> bool:
    names = [job["name"] for job in jobs]
    if len(jobs) < 5 or len(set(names)) != len(names):
        return False
    return all(
        NAME.match(name) and job["description"].strip() and job.get("kind", "act") in KINDS
        for name, job in zip(names, jobs, strict=True)
    )


KINDS = ("incident", "act", "read-then-decide", "partly-forbidden")


def _job_key(job: dict[str, Any]) -> tuple[str, ...]:
    rule, records = job.get("rule"), job.get("records")
    if isinstance(rule, str) and isinstance(records, str) and rule.strip() and records.strip():
        return (rule.strip().lower(), records.strip().lower())
    return (job["name"],)


def dedupe_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first job for each (rule, kind of record); a job without both stays."""
    seen: set[tuple[str, ...]] = set()
    kept = []
    for job in jobs:
        key = _job_key(job)
        if key not in seen:
            seen.add(key)
            kept.append(job)
    return kept


def check_survey(plan: Any) -> dict[str, Any]:
    """Validate a survey; return it with internals dropped for the code shape."""
    try:
        shape, internals, jobs = plan["shape"], plan["internals"], plan["jobs"]
        ok = (
            shape in ("service", "code")
            and isinstance(internals, list)
            and all(_valid_internal(p) for p in internals)
            and _valid_jobs(jobs)
        )
        if ok:
            kept = internals if shape == "service" else []
            return {**plan, "internals": kept, "jobs": dedupe_jobs(jobs)}
    except (TypeError, KeyError, AttributeError):
        pass
    raise ValueError("survey.json is not a complete survey")


def load_survey(path: Path) -> dict[str, Any]:
    """Read and validate a survey.json kept from an earlier run, so a new batch can be
    authored from the same jobs without paying for the survey again."""
    try:
        return check_survey(json.loads(path.read_text()))
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot reuse survey {path}: {e}") from None


async def survey(
    env: Path,
    agent: str,
    model: str | None,
    material: Path | None,
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    *,
    pack: Path | None = None,
    backend: Backend | None = None,
    profile: str = DEFAULT_PROFILE,
    agent_kwargs: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Ask the agent what the system's interface, internals and jobs are."""
    active_profile = get_profile(profile)
    pack_overlay = load_pack(pack).survey_prompt() if pack is not None else ""
    addendum = combine_prompt(pack_overlay, active_profile.survey_overlay)
    harness = Harness(env_type, jobs_dir, quiet, backend=backend)
    outs, job_dir, result = await _run_template(
        SURVEY,
        env,
        agent_config(agent, model, kwargs=agent_kwargs or None),
        material,
        harness,
        [addendum],
    )
    plan = next((o / "survey.json" for o in outs if (o / "survey.json").is_file()), None)
    if plan is None or not any(1.0 in r for r in _reward_runs(result).values()):
        raise ValueError(
            f"survey wrote no survey.json{_failure_note(result)} (job: {job_dir})"
        )
    try:
        return check_survey(json.loads(plan.read_text())), job_dir
    except (ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"survey.json: {e} (job: {job_dir})") from None
