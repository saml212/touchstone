"""Deterministic content-hash keys for survey, author, gate, solver, and eval records."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from ..packs import BUILTIN_LINT_RULES
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE

SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})
SKIP_FILES = frozenset({".DS_Store"})
_GATE_METADATA_KEYS = ("verification", "solve_rates")


def _json_default(value: Any) -> str:
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _canonical_json(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default).encode()


def _hash_obj(obj: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json(obj)).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a single file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _should_include(path: Path, root: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    if not SKIP_DIRS.isdisjoint(path.relative_to(root).parts):
        return False
    return path.name not in SKIP_FILES and path.suffix != ".pyc"


def _iter_tree_files(root: Path) -> list[tuple[str, Path]]:
    return sorted(
        (p.relative_to(root).as_posix(), p) for p in root.rglob("*") if _should_include(p, root)
    )


def tree_hash(root: Path | None) -> str:
    """Compute a deterministic SHA-256 hash over a file or directory tree (``""`` if None)."""
    if root is None:
        return ""
    resolved = Path(root).resolve()
    if resolved.is_file():
        return "sha256:" + hashlib.sha256(
            f"{resolved.name}\0{file_sha256(resolved)}\n".encode()
        ).hexdigest()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Path not found for hashing: {resolved}")
    digest = hashlib.sha256()
    for rel_posix, path in _iter_tree_files(resolved):
        digest.update(f"{rel_posix}\0{file_sha256(path)}\n".encode())
    return "sha256:" + digest.hexdigest()


def _normalized_task_toml_sha256(path: Path) -> str:
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    metadata = parsed.get("metadata")
    if isinstance(metadata, dict):
        cleaned = {k: v for k, v in metadata.items() if k not in _GATE_METADATA_KEYS}
        if cleaned:
            parsed["metadata"] = cleaned
        else:
            parsed.pop("metadata", None)
    return hashlib.sha256(_canonical_json(parsed)).hexdigest()


def task_content_hash(task_dir: Path) -> str:
    """Hash a Harbor task directory while ignoring gate outputs."""
    resolved = Path(task_dir).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Task directory not found: {resolved}")
    digest = hashlib.sha256()
    for rel_posix, path in _iter_tree_files(resolved):
        if rel_posix == "generation.json":
            continue
        file_digest = (
            _normalized_task_toml_sha256(path) if rel_posix == "task.toml" else file_sha256(path)
        )
        digest.update(f"{rel_posix}\0{file_digest}\n".encode())
    return "sha256:" + digest.hexdigest()


def _opt_file(path: Path) -> str:
    return file_sha256(path) if path.is_file() else ""


def _opt_tree(path: Path) -> str:
    return tree_hash(path) if path.is_dir() else ""


def pack_hash(pack: Path | None) -> str:
    """Hash gate-relevant pack inputs (``tools/*.sha256`` pins and ``lint/`` rules), or ``""``."""
    if pack is None:
        return ""
    pack_dir = Path(pack)
    tools = pack_dir / "tools"
    pins = (
        [[f.name, f.read_text(encoding="utf-8").strip()] for f in sorted(tools.glob("*.sha256"))]
        if tools.is_dir()
        else []
    )
    lint_dir_hash = _opt_tree(pack_dir / "lint")
    if not pins and not lint_dir_hash:
        return ""
    return _hash_obj({"v": 1, "pins": pins, "lint_dir_hash": lint_dir_hash})


def canonical_job_key(job: Mapping[str, Any]) -> tuple[str, ...]:
    """Canonical job identity matching survey job deduplication."""
    rule, records = job.get("rule"), job.get("records")
    if isinstance(rule, str) and isinstance(records, str) and rule.strip() and records.strip():
        return (rule.strip().lower(), records.strip().lower())
    return (str(job["name"]),)


def _profile_extra(profile: str) -> dict[str, str]:
    normalized = (profile or "default").strip().lower()
    return {"profile": normalized} if normalized != "default" else {}


def survey_key(
    env_dir: Path,
    *,
    survey_template: Path,
    material: Path | None = None,
    pack: Path | None = None,
    profile: str = "default",
) -> str:
    """Content key for a stage-1 survey record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "survey",
            "env_hash": tree_hash(env_dir),
            "material_hash": tree_hash(material),
            "survey_template_hash": tree_hash(survey_template),
            "pack_survey_overlay_hash": _opt_file(Path(pack) / "survey.md") if pack else "",
            **_profile_extra(profile),
        }
    )


def author_key(
    survey_key_id: str,
    job: Mapping[str, Any],
    *,
    author_template: Path,
    scigrade: Path,
    addendum: str = "",
    env_dir: Path | None = None,
    material: Path | None = None,
    pack: Path | None = None,
    occurrence: int = 0,
    profile: str = "default",
) -> str:
    """Content key for a stage-2 author record."""
    if occurrence < 0:
        raise ValueError(f"author_key occurrence must be >= 0, got {occurrence}")
    pack_dir = Path(pack) if pack is not None else None
    return _hash_obj(
        {
            "v": 1,
            "kind": "author",
            "survey_key": survey_key_id,
            "env_hash": tree_hash(env_dir),
            "material_hash": tree_hash(material),
            "job_key": list(canonical_job_key(job)),
            "job_name": str(job["name"]),
            "occurrence": occurrence,
            "addendum_hash": hashlib.sha256(addendum.encode("utf-8")).hexdigest(),
            "author_template_hash": tree_hash(author_template),
            "scigrade_hash": file_sha256(scigrade),
            "pack_author_overlay_hash": _opt_file(pack_dir / "author.md") if pack_dir else "",
            "pack_tools_hash": _opt_tree(pack_dir / "tools") if pack_dir else "",
            **_profile_extra(profile),
        }
    )


def gate_key(
    task_dir: Path,
    *,
    arch: str,
    cheat: Path,
    pack: Path | None = None,
    thresholds: Mapping[str, Any] | None = None,
    profile: str = "default",
) -> str:
    """Content key for a model-free gate record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "gate",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "cheat_hash": file_sha256(cheat),
            "builtin_lint": sorted(BUILTIN_LINT_RULES),
            "pack_hash": pack_hash(pack),
            "thresholds": dict(thresholds) if thresholds else {},
            **_profile_extra(profile),
        }
    )


def solver_key(
    task_dir: Path,
    *,
    arch: str,
    agent: str,
    model: str | None = None,
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
    profile: str = "default",
) -> str:
    """Content key for a solver-filter record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "solver",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "agent": agent,
            "model": model or "",
            "max_pass_rate": float(max_pass_rate),
            "fast_kill_sec": float(fast_kill_sec) if fast_kill_sec else 0.0,
            **_profile_extra(profile),
        }
    )


def eval_key(
    task_dir: Path,
    *,
    arch: str,
    agent: str,
    model: str | None = None,
    profile: str = "default",
) -> str:
    """Content key for a benchmark/factory target model evaluation record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "eval",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "agent": agent,
            "model": model or "",
            **_profile_extra(profile),
        }
    )
