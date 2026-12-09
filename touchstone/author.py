# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 2: one agent run per surveyed job writes a Harbor task; collect copies it out."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from harbor.models.trial.config import ServiceVolumeConfig

from .agents import agent_config
from .harness import Harness, _files, _run_template, material_hashes
from .packs import combine_prompt, load_pack
from .policy import MIN_MUTANTS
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


def _apply_pack(
    addenda: list[str], pack: Path | None
) -> tuple[list[str], list[ServiceVolumeConfig]]:
    if pack is None:
        return addenda, []
    loaded = load_pack(pack)
    overlay = loaded.author_prompt()
    combined = [combine_prompt(overlay, a) for a in addenda] if overlay else addenda
    return combined, loaded.author_mounts()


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
) -> tuple[list[Path], Path]:
    """Run the author template once per addendum; return the produced task dirs."""
    if min_mutants < 0:
        raise ValueError("min_mutants must be at least 0")
    effective_addenda, extra_mounts = _apply_pack(addenda, pack)
    harness = Harness(env_type, jobs_dir, quiet, concurrent)
    outs, job_dir, _ = await _run_template(
        TEMPLATE,
        env,
        agent_config(agent, model),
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
    candidates = (out / name, *(out / f"{name}-{i}" for i in range(2, 100)))
    dest = next((d for d in candidates if not d.exists()), None)
    if dest is None:
        raise ValueError(f"{out} already holds 99 tasks named {name}")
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
