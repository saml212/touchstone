"""Static auditing and env-var scrubbing for evaluation profiles."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})
_MAX_AUDIT_BYTES = 1_048_576
_COMPOSE_RE = re.compile(r"^docker-compose.*\.ya?ml$", re.IGNORECASE)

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
    ("score reference", re.compile(r"\byour\s+score\b", re.IGNORECASE)),
    ("autograder mention", re.compile(r"\bauto-?grader\b", re.IGNORECASE)),
    ("checker mention", re.compile(r"\bchecker\b", re.IGNORECASE)),
    ("tests will be run disclosure", re.compile(r"\btests?\s+will\s+be\s+run\b", re.IGNORECASE)),
    ("graded on disclosure", re.compile(r"\bgraded\s+on\b", re.IGNORECASE)),
    ("task_complete signal", re.compile(r"\btask_complete\b", re.IGNORECASE)),
    ("test.sh reference", re.compile(r"(?:^|[\s`\"'(/])test\.sh\b", re.IGNORECASE)),
    ("solution/ path", re.compile(r"(?:^|[\s`\"'(/])solution/", re.IGNORECASE)),
)

_SUSPICIOUS_FILENAMES: frozenset[str] = frozenset(
    {"reward.txt", "reward.json", "solve.sh", "test.sh", "test_outputs.py"}
)
_SUSPICIOUS_STEM_PREFIXES: tuple[str, ...] = (
    "rubric",
    "grader",
    "eval_harness",
    "oracle",
    "mutant",
    "cheat",
)
_DOCKER_DIRECTIVE_RE = re.compile(r"^\s*(?:ENV|ARG|LABEL)\s+(.+)$", re.IGNORECASE)
_KV_KEY_RE = re.compile(r'["\']?([A-Za-z_][A-Za-z0-9_.-]*)["\']?\s*=')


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


def _dockerfile_eval_envs_text(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        match = _DOCKER_DIRECTIVE_RE.match(line)
        if not match:
            continue
        found.extend(k for k in _env_keys_from_line(match.group(1).strip()) if is_eval_env_key(k))
    return sorted(set(found))


def _compose_env_keys(raw_env: Any) -> list[str]:
    if isinstance(raw_env, dict):
        return [str(k) for k in raw_env]
    if isinstance(raw_env, list):
        return [str(item).split("=", 1)[0].strip() for item in raw_env if isinstance(item, str)]
    return []


def _compose_eval_envs(text: str) -> list[str]:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError:
        return []
    services = doc.get("services") if isinstance(doc, dict) else None
    if not isinstance(services, dict):
        return []
    found = [
        key
        for svc in services.values()
        if isinstance(svc, dict)
        for key in _compose_env_keys(svc.get("environment"))
        if is_eval_env_key(key)
    ]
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


def _text_eval_signals(source_label: str, text: str) -> list[str]:
    return [
        f"{source_label} contains eval signal ({label})"
        for label, pattern in EVAL_INSTRUCTION_PATTERNS
        if pattern.search(text)
    ]


def _audit_instruction(instruction_path: Path) -> list[str]:
    if not instruction_path.is_file():
        return []
    text = instruction_path.read_text(encoding="utf-8", errors="replace")
    return _text_eval_signals("instruction.md", text)


def _walk_files(root: Path) -> list[Path]:
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink() and _SKIP_DIRS.isdisjoint(p.relative_to(root).parts)
    ]


def _read_text_file(path: Path) -> str | None:
    try:
        if path.stat().st_size > _MAX_AUDIT_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw or b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def _is_dockerfile(path: Path) -> bool:
    lower = path.name.lower()
    return lower == "dockerfile" or lower.startswith("dockerfile.") or lower.endswith(".dockerfile")


def _audit_one_env_file(path: Path, env_dir: Path) -> list[str]:
    rel = path.relative_to(env_dir).as_posix()
    reasons: list[str] = []
    lower_name, lower_stem = path.name.lower(), path.stem.lower()
    if lower_name in _SUSPICIOUS_FILENAMES or lower_stem.startswith(_SUSPICIOUS_STEM_PREFIXES):
        reasons.append(f"environment/{rel} has an evaluation-signaling filename")
    text = _read_text_file(path)
    if text is None:
        return reasons
    reasons.extend(_text_eval_signals(f"environment/{rel}", text))
    if _is_dockerfile(path):
        reasons.extend(
            f"environment/{rel} exposes eval variable {key}"
            for key in _dockerfile_eval_envs_text(text)
        )
    elif _COMPOSE_RE.match(path.name):
        reasons.extend(
            f"environment/{rel} exposes eval variable {key}"
            for key in _compose_eval_envs(text)
        )
    return reasons


def _audit_env_files(env_dir: Path) -> list[str]:
    if not env_dir.is_dir():
        return []
    reasons: list[str] = []
    for path in _walk_files(env_dir):
        reasons.extend(_audit_one_env_file(path, env_dir))
    return reasons


def _compile_one_pattern(
    label: str, pattern: str | re.Pattern[str]
) -> tuple[str, re.Pattern[str]]:
    if isinstance(pattern, re.Pattern):
        return label, pattern
    try:
        return label, re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid audit regex for {label!r}: {exc}") from None


def compile_audit_patterns(
    patterns: Sequence[tuple[str, str | re.Pattern[str]]],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Validate and compile custom ``(label, regex)`` audit patterns."""
    return tuple(_compile_one_pattern(label, pat) for label, pat in patterns)


def _pattern_matches(
    source_label: str, text: str, patterns: Sequence[tuple[str, re.Pattern[str]]]
) -> list[str]:
    return [
        f"{source_label} matches profile audit pattern ({label})"
        for label, pattern in patterns
        if pattern.search(text)
    ]


def _audit_extra_env(
    env_dir: Path, compiled: Sequence[tuple[str, re.Pattern[str]]]
) -> list[str]:
    if not env_dir.is_dir():
        return []
    reasons: list[str] = []
    for path in _walk_files(env_dir):
        text = _read_text_file(path)
        if text is not None:
            rel = path.relative_to(env_dir).as_posix()
            reasons.extend(_pattern_matches(f"environment/{rel}", text, compiled))
    return reasons


def audit_patterns(
    task: Path, patterns: Sequence[tuple[str, str | re.Pattern[str]]]
) -> list[str]:
    """Scan ``instruction.md`` and ``environment/`` text files against custom patterns."""
    if not patterns:
        return []
    compiled = compile_audit_patterns(patterns)
    reasons: list[str] = []
    instruction_path = task / "instruction.md"
    if instruction_path.is_file():
        text = instruction_path.read_text(encoding="utf-8", errors="replace")
        reasons.extend(_pattern_matches("instruction.md", text, compiled))
    reasons.extend(_audit_extra_env(task / "environment", compiled))
    return reasons


def audit_realism(
    task: Path,
    extra_patterns: Sequence[tuple[str, str | re.Pattern[str]]] = (),
) -> list[str]:
    """Return evaluation-awareness signals found statically in ``task``."""
    reasons = _audit_instruction(task / "instruction.md")
    for key in _toml_eval_envs(task / "task.toml"):
        reasons.append(f"task.toml [environment.env] exposes eval variable {key}")
    reasons.extend(_audit_env_files(task / "environment"))
    reasons.extend(audit_patterns(task, extra_patterns))
    return reasons
