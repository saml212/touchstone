# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 2: one agent run per surveyed job writes a Harbor task; collect copies it out."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.models.trial.config import ServiceVolumeConfig

from .agents import agent_config, validate_timeout_sec
from .backends import Backend
from .harness import Harness, _files, _run_template, _unique_dest, material_hashes
from .packs import combine_prompt, load_pack
from .policy import MIN_MUTANTS
from .profiles import DEFAULT_PROFILE, get_profile
from .survey import NAME

TEMPLATE = Path(__file__).parent / "prompts" / "author"
ALTERNATE = "solution/alternate.sh"
REQUIRED = (
    "instruction.md",
    "task.toml",
    "environment/Dockerfile",
    "tests/test.sh",
    "solution/solve.sh",
    "solution/wrong.sh",
    ALTERNATE,
)
EMPTY = hashlib.sha256(b"").hexdigest()

RULE_LABEL = "Rule (for your test; see when it may appear in instruction.md)"
REQUEST_LABEL = "Assigned request (all that instruction.md says about the job)"
EVIDENCE_LABEL = "Evidence (where the student finds the rest; check it is there)"
JOB_LABELS = {"request": REQUEST_LABEL, "rule": RULE_LABEL, "evidence": EVIDENCE_LABEL}


@dataclass(frozen=True)
class AuthorUnit:
    """One surveyed job occurrence ready to be authored."""

    job: dict[str, Any]
    occurrence: int
    addendum: str

    @property
    def label(self) -> str:
        name = str(self.job["name"])
        return f"{name}#{self.occurrence}" if self.occurrence > 0 else name


def job_addendum(job: dict[str, Any], shape: str, internals: list[str]) -> str:
    """Build the per-job author instruction addendum from one surveyed job."""
    lines = [f"Assigned job: {job['name']}: {job['description']}"]
    for key, label in JOB_LABELS.items():
        value = job.get(key)
        if isinstance(value, str) and value.strip():
            lines.append(f"{label}: {value.strip()}")
    lines += [f"Shape: {shape}", f"Internals: {', '.join(internals) or 'none'}"]
    return "\n".join(lines)


def _apply_pack(
    addenda: list[str], pack: Path | None, profile_overlay: str = ""
) -> tuple[list[str], list[ServiceVolumeConfig]]:
    loaded = load_pack(pack) if pack is not None else None
    pack_overlay = loaded.author_prompt() if loaded is not None else ""
    overlay = combine_prompt(pack_overlay, profile_overlay)
    combined = [combine_prompt(overlay, a) for a in addenda] if overlay else addenda
    return combined, loaded.author_mounts() if loaded is not None else []


async def author(
    env: Path,
    agent: str,
    model: str | None,
    material: Path | None,
    addenda: list[str],
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None = None,
    *,
    pack: Path | None = None,
    min_mutants: int = MIN_MUTANTS,
    backend: Backend | None = None,
    profile: str = DEFAULT_PROFILE,
    timeout_sec: float | None = None,
    agent_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[Path], Path]:
    """Run the author template once per addendum; return the produced task dirs."""
    if min_mutants < 0:
        raise ValueError("min_mutants must be at least 0")
    effective_timeout = validate_timeout_sec(timeout_sec, label="timeout_sec")
    active_profile = get_profile(profile)
    effective_addenda, extra_mounts = _apply_pack(addenda, pack, active_profile.author_overlay)
    harness = Harness(env_type, jobs_dir, quiet, concurrent, backend=backend)
    outs, job_dir, _ = await _run_template(
        TEMPLATE,
        env,
        agent_config(
            agent,
            model,
            kwargs=agent_kwargs or None,
            override_timeout_sec=effective_timeout,
        ),
        material,
        harness,
        effective_addenda,
        extra_mounts=extra_mounts,
    )
    written = [p for out in outs if out.is_dir() for p in sorted(out.iterdir()) if p.is_dir()]
    produced = []
    for task in written:
        why = _incomplete(task, min_mutants)
        if why:
            print(f"Skipped {task.name}: {why}")
        else:
            produced.append(task)
    return produced, job_dir


def _incomplete(task: Path, min_mutants: int = MIN_MUTANTS) -> str:
    """Why an authored task cannot be gated, or "" when it has every required file."""
    missing = [f for f in REQUIRED if not (task / f).is_file()]
    if missing:
        return f"missing {', '.join(missing)}"
    if len(mutants(task)) < min_mutants:
        return f"{len(mutants(task))} mutants (need {min_mutants})"
    return ""


def _validate_copies(copies: dict[Path, Path], dest: Path, banned: set[str]) -> None:
    for file, target in copies.items():
        if dest not in target.parents:
            raise ValueError(f"unsafe task file path: {file}")
        if hashlib.sha256(file.read_bytes()).hexdigest() in banned:
            raise ValueError(f"task copies privileged material verbatim: {file.name}")


def _collect_one(src: Path, out: Path, banned: set[str]) -> Path:
    name = src.name
    if not NAME.match(name):
        raise ValueError(f"bad task name: {name}")
    dest = _unique_dest(out, name)
    copies = {file: (dest / file.relative_to(src)).resolve() for file in _files(src)}
    _validate_copies(copies, dest, banned)
    for file, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    return dest


def collect(produced: list[Path], out: Path, material: Path | None) -> list[Path]:
    """Copy produced tasks into out, confining paths and rejecting copied material."""
    banned = set(material_hashes(material).values()) - {EMPTY}
    resolved_out = out.resolve()
    return [_collect_one(src, resolved_out, banned) for src in produced]


def mutants(task: Path) -> list[Path]:
    """The task's mutation battery: solution/mutants/*.sh, in name order."""
    return sorted((task / "solution" / "mutants").glob("*.sh"))
