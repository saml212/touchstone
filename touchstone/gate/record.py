# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""What a gate run measured, and where it is written: generation.json and task.toml [metadata]."""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import toml

from ..agents import AGENT_ALIASES
from ..harness import unique_dest


@dataclass
class Scorecard:
    """What a gate run has measured so far: each task's scores, and why it fails."""

    scores: dict[Path, dict[str, Any]]
    reasons: dict[Path, list[str]]
    extras: dict[Path, dict[str, Any]] = field(default_factory=dict)

    def passing(self, tasks: list[Path]) -> list[Path]:
        return [t for t in tasks if not self.reasons[t]]


def solver_label(solver: dict[str, Any]) -> str:
    """The name the solver harness is known by: the alias when it has one."""
    agent = solver.get("agent") or ""
    return next((alias for alias, path in AGENT_ALIASES.items() if path == agent), agent)


_solver_label = solver_label


def _solve_rates(
    earlier: list[dict[str, Any]], record: dict[str, Any], rewards: dict[str, Any]
) -> list[dict[str, Any]]:
    """Measured solve rate per solver model: earlier measurements, with this run's added
    (or replacing an earlier one for the same harness and model)."""
    solver = record.get("solver")
    if not solver or "solver_passes" not in rewards:
        return earlier
    rate = {
        "agent": solver_label(solver),
        "model": solver.get("model") or "",
        "passes": rewards["solver_passes"],
        "runs": solver["k"],
    }
    same = (rate["agent"], rate["model"])
    return [r for r in earlier if (r.get("agent"), r.get("model")) != same] + [rate]


def publish_metadata(task: Path, attempts: int, rewards: dict[str, Any], rates: list) -> None:
    """Write what the gate measured into task.toml [metadata], where whoever runs the
    task reads it: the checks the task passed and its solve rate per solver model."""
    toml_path = task / "task.toml"
    cfg = tomllib.loads(toml_path.read_text())
    checks = {k: v for k, v in rewards.items() if v is not None and k != "solver_passes"}
    meta = cfg.setdefault("metadata", {})
    meta["verification"] = {"attempts": attempts, **checks}
    if rates:
        meta["solve_rates"] = rates
    text = toml.dumps(cfg)
    if tomllib.loads(text) != cfg:
        raise ValueError(f"cannot rewrite {toml_path}")
    toml_path.write_text(text)


_publish = publish_metadata


def read_manifest(task: Path) -> dict[str, Any]:
    """Read ``generation.json`` from ``task`` if present and valid, else return ``{}``."""
    try:
        earlier = json.loads((task / "generation.json").read_text())
    except (OSError, ValueError):
        return {}
    return earlier if isinstance(earlier, dict) else {}


_earlier_manifest = read_manifest


def move_failed(task: Path, failed_dir: Path) -> Path:
    """Move a failed task directory into failed_dir, suffixing on name collisions."""
    resolved = task.resolve()
    target_root = failed_dir.resolve()
    if resolved == target_root or resolved in target_root.parents:
        raise ValueError(f"failed_dir {failed_dir} cannot be inside task {task}")
    target_root.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(target_root, resolved.name)
    shutil.move(str(resolved), str(dest))
    return dest


def dispose_failed(
    task: Path,
    why: str,
    job: str | None,
    failed_dir: Path | None,
    keep_on_drop: bool = False,
) -> dict[str, Any]:
    """Delete or move a dropped task directory and return its failure verdict."""
    verdict: dict[str, Any] = {"kept": False, "reason": why, "job": job}
    if keep_on_drop:
        return verdict
    if failed_dir is None:
        shutil.rmtree(task)
    else:
        verdict["moved_to"] = str(move_failed(task, failed_dir))
    return verdict


_dispose_failed = dispose_failed


def _merge_policy(
    earlier: dict[str, Any], record: dict[str, Any], gate_policy: dict[str, int]
) -> dict[str, int]:
    merged: dict[str, int] = {}
    for source in (earlier.get("policy"), record.get("policy")):
        if isinstance(source, dict):
            merged.update(source)
    if "min_mutants" in gate_policy:
        merged["min_mutants"] = gate_policy["min_mutants"]
    else:
        merged.pop("min_mutants", None)
    return merged


def _public_extras(card: Scorecard, task: Path) -> dict[str, Any]:
    raw = card.extras.get(task) or {}
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _merge_manifest(
    task: Path,
    record: dict[str, Any],
    scores: dict[str, Any],
    gate_policy: dict[str, int],
    task_extras: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    earlier = read_manifest(task)
    rates = _solve_rates(earlier.get("solve_rates") or [], record, scores)
    manifest = {**earlier, **record, **(task_extras or {}), "rewards": scores}
    merged_policy = _merge_policy(earlier, record, gate_policy)
    if merged_policy:
        manifest["policy"] = merged_policy
    else:
        manifest.pop("policy", None)
    if rates:
        manifest["solve_rates"] = rates
    return manifest, rates


def _attach_extras(verdict: dict[str, Any], task_extras: dict[str, Any]) -> dict[str, Any]:
    for key in ("triage", "solver_trials"):
        if key in task_extras:
            verdict[key] = task_extras[key]
    return verdict


def _apply_gate_verdicts(
    tasks: list[Path],
    card: Scorecard,
    record: dict[str, Any],
    failed_dir: Path | None = None,
    gate_policy: dict[str, int] | None = None,
    keep_on_drop: bool = False,
) -> dict[Path, dict[str, Any]]:
    """Delete failed tasks (or move them into failed_dir, or leave them on disk when
    keep_on_drop is True). For a kept one, write generation.json (what an earlier gate
    run recorded stays unless this run measured it again) and publish the checks and
    solve rates in task.toml."""
    verdicts: dict[Path, dict[str, Any]] = {}
    for task in tasks:
        why, scores = "; ".join(card.reasons[task]), card.scores[task]
        task_extras = _public_extras(card, task)
        if why:
            verdict = dispose_failed(
                task, why, record["gate_job"], failed_dir, keep_on_drop=keep_on_drop
            )
            verdicts[task] = _attach_extras(verdict, task_extras)
            continue
        manifest, rates = _merge_manifest(task, record, scores, gate_policy or {}, task_extras)
        (task / "generation.json").write_text(json.dumps(manifest, indent=2))
        publish_metadata(task, record["attempts"], scores, rates)
        verdicts[task] = _attach_extras({"kept": True, "rewards": scores}, task_extras)
    return verdicts
