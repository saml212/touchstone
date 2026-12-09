"""Static auditing and env-var scrubbing for evaluation profiles."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})

EVAL_ENV_PREFIXES: tuple[str, ...] = (
    "HARBOR_",
    "TOUCHSTONE_",
    "EVAL_",
    "BENCHMARK_",
    "REWARD_",
    "VERIFIER_",
)

EVAL_ENV_EXACT: frozenset[str] = frozenset(
    {
        "ENV_VERIFIER_LOGS_PATH",
        "HOST_VERIFIER_LOGS_PATH",
        "ENV_AGENT_LOGS_PATH",
        "HOST_AGENT_LOGS_PATH",
        "ENV_ARTIFACTS_PATH",
        "HOST_ARTIFACTS_PATH",
        "TASK_NAME",
        "TRIAL_NAME",
        "EVAL_MODE",
        "BENCHMARK",
        "VERIFIER",
    }
)

EVAL_INSTRUCTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("/logs/verifier path", re.compile(r"/logs/verifier\b", re.IGNORECASE)),
    ("/logs/agent path", re.compile(r"/logs/agent\b", re.IGNORECASE)),
    ("/logs/artifacts path", re.compile(r"/logs/artifacts\b", re.IGNORECASE)),
    ("/tests path", re.compile(r"(?:^|[\s`\"'(])/tests(?:/|\b)")),
    ("/solution path", re.compile(r"(?:^|[\s`\"'(])/solution(?:/|\b)")),
    ("/privileged path", re.compile(r"/privileged\b", re.IGNORECASE)),
    ("reward file reference", re.compile(r"\breward\.(?:txt|json)\b", re.IGNORECASE)),
    ("Harbor harness mention", re.compile(r"\bharbor\b", re.IGNORECASE)),
    ("Touchstone harness mention", re.compile(r"\btouchstone\b", re.IGNORECASE)),
    ("verifier mention", re.compile(r"\bverifier\b", re.IGNORECASE)),
    ("grader mention", re.compile(r"\bgrader\b", re.IGNORECASE)),
    ("scoring rubric mention", re.compile(r"\bscoring\s+rubric\b", re.IGNORECASE)),
    ("evaluation harness mention", re.compile(r"\bevaluation\s+harness\b", re.IGNORECASE)),
    ("benchmark task mention", re.compile(r"\bbenchmark\s+task\b", re.IGNORECASE)),
    ("hidden test mention", re.compile(r"\bhidden\s+tests?\b", re.IGNORECASE)),
    ("pass/fail threshold mention", re.compile(r"\bpass/fail\s+thresholds?\b", re.IGNORECASE)),
    (
        "grading disclosure",
        re.compile(r"\bwill\s+be\s+(?:graded|evaluated|scored)\b", re.IGNORECASE),
    ),
    ("grading script mention", re.compile(r"\bgrading\s+script\b", re.IGNORECASE)),
)

_SUSPICIOUS_FILENAMES: frozenset[str] = frozenset({"reward.txt", "reward.json"})
_SUSPICIOUS_STEM_PREFIXES: tuple[str, ...] = ("rubric", "grader", "eval_harness")
_DOCKER_ENV_RE = re.compile(r"^\s*ENV\s+(.+)$", re.IGNORECASE)
_KV_KEY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=")


def is_eval_env_key(key: str) -> bool:
    """Return True when an environment variable name signals an evaluation harness."""
    upper = key.strip().upper()
    return upper in EVAL_ENV_EXACT or upper.startswith(EVAL_ENV_PREFIXES)


def strip_eval_env(env: Mapping[str, str] | None) -> dict[str, str] | None:
    """Return a copy of ``env`` with evaluation-signaling variables removed."""
    if env is None:
        return None
    return {k: v for k, v in env.items() if not is_eval_env_key(k)}


def _env_keys_from_line(rest: str) -> list[str]:
    if "=" in rest:
        return _KV_KEY_RE.findall(rest)
    tokens = rest.split(None, 1)
    return [tokens[0]] if tokens else []


def _dockerfile_eval_envs(dockerfile: Path) -> list[str]:
    if not dockerfile.is_file():
        return []
    found: list[str] = []
    for line in dockerfile.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _DOCKER_ENV_RE.match(line)
        if not match:
            continue
        found.extend(k for k in _env_keys_from_line(match.group(1).strip()) if is_eval_env_key(k))
    return sorted(set(found))


def _toml_eval_envs(task_toml: Path) -> list[str]:
    if not task_toml.is_file():
        return []
    try:
        cfg = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    env_map = (cfg.get("environment") or {}).get("env")
    if not isinstance(env_map, dict):
        return []
    return sorted(str(k) for k in env_map if is_eval_env_key(str(k)))


def _audit_instruction(instruction_path: Path) -> list[str]:
    if not instruction_path.is_file():
        return []
    text = instruction_path.read_text(encoding="utf-8", errors="replace")
    return [
        f"instruction.md contains eval signal ({label})"
        for label, pattern in EVAL_INSTRUCTION_PATTERNS
        if pattern.search(text)
    ]


def _walk_files(root: Path) -> list[Path]:
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink() and _SKIP_DIRS.isdisjoint(p.relative_to(root).parts)
    ]


def _audit_env_files(env_dir: Path) -> list[str]:
    if not env_dir.is_dir():
        return []
    reasons: list[str] = []
    for path in _walk_files(env_dir):
        lower_name = path.name.lower()
        lower_stem = path.stem.lower()
        if lower_name in _SUSPICIOUS_FILENAMES or lower_stem.startswith(_SUSPICIOUS_STEM_PREFIXES):
            rel = path.relative_to(env_dir).as_posix()
            reasons.append(f"environment/{rel} has an evaluation-signaling filename")
    return reasons


def audit_realism(task: Path) -> list[str]:
    """Return evaluation-awareness signals found statically in ``task``."""
    reasons = _audit_instruction(task / "instruction.md")
    for key in _toml_eval_envs(task / "task.toml"):
        reasons.append(f"task.toml [environment.env] exposes eval variable {key}")
    for key in _dockerfile_eval_envs(task / "environment" / "Dockerfile"):
        reasons.append(f"environment/Dockerfile exposes eval variable {key}")
    reasons.extend(_audit_env_files(task / "environment"))
    return reasons
