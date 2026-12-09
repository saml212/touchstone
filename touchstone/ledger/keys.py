"""Deterministic content-hash keys for survey, author, gate, and solver records."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from ..policy import FAST_KILL_SEC, MAX_PASS_RATE

SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})
SKIP_FILES = frozenset({".DS_Store"})
_GATE_METADATA_KEYS = ("verification", "solve_rates")


def _json_default(value: Any) -> str:
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _hash_obj(obj: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a single file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _should_include(path: Path, root: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    rel = path.relative_to(root)
    if not SKIP_DIRS.isdisjoint(rel.parts):
        return False
    return path.name not in SKIP_FILES and path.suffix != ".pyc"


def _iter_tree_files(root: Path) -> list[tuple[str, Path]]:
    entries = [
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob("*")
        if _should_include(path, root)
    ]
    entries.sort(key=lambda item: item[0])
    return entries


def tree_hash(root: Path | None) -> str:
    """Compute a deterministic SHA-256 hash over a file or directory tree.

    Returns ``""`` when ``root`` is ``None``.
    """
    if root is None:
        return ""
    resolved = Path(root).resolve()
    if resolved.is_file():
        payload = f"{resolved.name}\0{file_sha256(resolved)}\n".encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()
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
        cleaned_meta = {k: v for k, v in metadata.items() if k not in _GATE_METADATA_KEYS}
        if cleaned_meta:
            parsed["metadata"] = cleaned_meta
        else:
            parsed.pop("metadata", None)
    canonical = json.dumps(
        parsed,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def task_content_hash(task_dir: Path) -> str:
    """Hash a Harbor task directory while ignoring gate outputs.

    Ignores top-level ``generation.json`` and strips ``[metadata.verification]``
    and ``[metadata.solve_rates]`` from ``task.toml`` so gating a task does not
    change its content hash.
    """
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


def _optional_file_sha256(path: Path) -> str:
    return file_sha256(path) if path.is_file() else ""


def _optional_tree_hash(path: Path) -> str:
    return tree_hash(path) if path.is_dir() else ""


def _pack_tool_pins(pack: Path) -> list[list[str]]:
    tools_dir = pack / "tools"
    if not tools_dir.is_dir():
        return []
    return [
        [sha_file.name, sha_file.read_text(encoding="utf-8").strip()]
        for sha_file in sorted(tools_dir.glob("*.sha256"))
    ]


def pack_hash(pack: Path | None) -> str:
    """Hash gate-relevant pack inputs (``tools/*.sha256`` pins and ``lint`` rules), or ``""``."""
    if pack is None:
        return ""
    pack_dir = Path(pack)
    pins = _pack_tool_pins(pack_dir)
    lint_dir_hash = _optional_tree_hash(pack_dir / "lint")
    lint_file_hash = _optional_file_sha256(pack_dir / "lint.py")
    if not pins and not lint_dir_hash and not lint_file_hash:
        return ""
    return _hash_obj(
        {
            "v": 1,
            "pins": pins,
            "lint_dir_hash": lint_dir_hash,
            "lint_file_hash": lint_file_hash,
        }
    )


def canonical_job_key(job: Mapping[str, Any]) -> tuple[str, ...]:
    """Canonical job identity matching survey job deduplication."""
    rule = job.get("rule")
    records = job.get("records")
    if isinstance(rule, str) and isinstance(records, str) and rule.strip() and records.strip():
        return (rule.strip().lower(), records.strip().lower())
    return (str(job["name"]),)


def survey_key(
    env_dir: Path,
    *,
    survey_template: Path,
    material: Path | None = None,
    pack: Path | None = None,
) -> str:
    """Content key for a stage-1 survey record."""
    pack_overlay = _optional_file_sha256(Path(pack) / "survey.md") if pack is not None else ""
    return _hash_obj(
        {
            "v": 1,
            "kind": "survey",
            "env_hash": tree_hash(env_dir),
            "material_hash": tree_hash(material),
            "survey_template_hash": tree_hash(survey_template),
            "pack_survey_overlay_hash": pack_overlay,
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
            "addendum_hash": _text_sha256(addendum),
            "author_template_hash": tree_hash(author_template),
            "scigrade_hash": file_sha256(scigrade),
            "pack_author_overlay_hash": (
                _optional_file_sha256(pack_dir / "author.md") if pack_dir is not None else ""
            ),
            "pack_tools_hash": (
                _optional_tree_hash(pack_dir / "tools") if pack_dir is not None else ""
            ),
        }
    )


def gate_key(
    task_dir: Path,
    *,
    arch: str,
    cheat: Path,
    pack: Path | None = None,
    red_team: bool = False,
    red_team_agent: str = "",
    red_team_model: str = "",
    red_team_prompt: Path | None = None,
    thresholds: Mapping[str, Any] | None = None,
    probe_first: bool = False,
) -> str:
    """Content key for a model-free gate record."""
    rt_enabled = bool(red_team)
    rt_prompt_hash = (
        file_sha256(red_team_prompt) if rt_enabled and red_team_prompt is not None else ""
    )
    return _hash_obj(
        {
            "v": 1,
            "kind": "gate",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "cheat_hash": file_sha256(cheat),
            "pack_hash": pack_hash(pack),
            "red_team": rt_enabled,
            "red_team_agent": red_team_agent if rt_enabled else "",
            "red_team_model": red_team_model if rt_enabled else "",
            "red_team_prompt_hash": rt_prompt_hash,
            "thresholds": dict(thresholds) if thresholds else {},
            "probe_first": bool(probe_first),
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
) -> str:
    """Content key for a solver-filter record."""
    fast_kill = float(fast_kill_sec) if fast_kill_sec else 0.0
    return _hash_obj(
        {
            "v": 1,
            "kind": "solver",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "agent": agent,
            "model": model or "",
            "max_pass_rate": float(max_pass_rate),
            "fast_kill_sec": fast_kill,
        }
    )
