# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""What a gate run measured, and where it is written: generation.json and task.toml [metadata]."""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import toml

from ..agents import AGENT_ALIASES


@dataclass
class Scorecard:
    """What a gate run has measured so far: each task's scores, and why it fails."""

    scores: dict[Path, dict[str, Any]]
    reasons: dict[Path, list[str]]

    def passing(self, tasks: list[Path]) -> list[Path]:
        return [t for t in tasks if not self.reasons[t]]


def _solver_label(solver: dict[str, Any]) -> str:
    """The name the solver harness is known by: the alias when it has one."""
    agent = solver.get("agent") or ""
    return next((alias for alias, path in AGENT_ALIASES.items() if path == agent), agent)


def _solve_rates(
    earlier: list[dict[str, Any]], record: dict[str, Any], rewards: dict[str, Any]
) -> list[dict[str, Any]]:
    """Measured solve rate per solver model: earlier measurements, with this run's added
    (or replacing an earlier one for the same harness and model)."""
    solver = record.get("solver")
    if not solver or "solver_passes" not in rewards:
        return earlier
    rate = {
        "agent": _solver_label(solver),
        "model": solver.get("model") or "",
        "passes": rewards["solver_passes"],
        "runs": solver["k"],
    }
    same = (rate["agent"], rate["model"])
    return [r for r in earlier if (r.get("agent"), r.get("model")) != same] + [rate]


def _publish(task: Path, attempts: int, rewards: dict[str, Any], rates: list) -> None:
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


def _earlier_manifest(task: Path) -> dict[str, Any]:
    try:
        earlier = json.loads((task / "generation.json").read_text())
    except (OSError, ValueError):
        return {}
    return earlier if isinstance(earlier, dict) else {}


def _apply_gate_verdicts(
    tasks: list[Path], card: Scorecard, record: dict[str, Any]
) -> dict[Path, dict[str, Any]]:
    """Delete failed tasks. For a kept one, write generation.json (what an earlier gate
    run recorded stays unless this run measured it again) and publish the checks and
    solve rates in task.toml."""
    verdicts: dict[Path, dict[str, Any]] = {}
    for task in tasks:
        why, scores = "; ".join(card.reasons[task]), card.scores[task]
        if why:
            shutil.rmtree(task)
            verdicts[task] = {"kept": False, "reason": why, "job": record["gate_job"]}
            continue
        earlier = _earlier_manifest(task)
        rates = _solve_rates(earlier.get("solve_rates") or [], record, scores)
        manifest = {**earlier, **record, "rewards": scores}
        if rates:
            manifest["solve_rates"] = rates
        (task / "generation.json").write_text(json.dumps(manifest, indent=2))
        _publish(task, record["attempts"], scores, rates)
        verdicts[task] = {"kept": True, "rewards": scores}
    return verdicts
