"""Minimal stdlib-only grading helper shipped by examples/pack-minimal."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REWARD_PATH = Path("/logs/verifier/reward.txt")


def write_reward(passed: bool, reward_path: Path = REWARD_PATH) -> int:
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    score = 1 if passed else 0
    reward_path.write_text(f"{score}\n")
    return score


def grade_json(
    source: Path,
    expected: Mapping[str, Any],
    reward_path: Path = REWARD_PATH,
) -> int:
    """Write 0 first, then 1 only when `source` parses as a JSON object matching `expected`."""
    write_reward(False, reward_path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict):
        return 0
    ok = all(data.get(key) == value for key, value in expected.items())
    return write_reward(ok, reward_path)
