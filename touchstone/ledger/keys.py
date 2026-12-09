"""Deterministic content-hash keys for survey, author, gate, and solver records."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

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


def pack_hash(pack: Path | None) -> str:
    """Hash pinned tool digests under ``<pack>/tools/*.sha256``, or ``""``."""
    if pack is None:
        return ""
    tools_dir = Path(pack) / "tools"
    if not tools_dir.is_dir():
        return ""
    pins = [
        [sha_file.name, sha_file.read_text(encoding="utf-8").strip()]
        for sha_file in sorted(tools_dir.glob("*.sha256"))
    ]
    return _hash_obj({"v": 1, "pins": pins}) if pins else ""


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
) -> str:
    """Content key for a stage-1 survey record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "survey",
            "env_hash": tree_hash(env_dir),
            "material_hash": tree_hash(material),
            "survey_template_hash": tree_hash(survey_template),
        }
    )


def author_key(
    survey_key_id: str,
    job: Mapping[str, Any],
    *,
    author_template: Path,
    scigrade: Path,
    addendum: str = "",
) -> str:
    """Content key for a stage-2 author record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "author",
            "survey_key": survey_key_id,
            "job_key": list(canonical_job_key(job)),
            "job_name": str(job["name"]),
            "addendum_hash": _text_sha256(addendum),
            "author_template_hash": tree_hash(author_template),
            "scigrade_hash": file_sha256(scigrade),
        }
    )


def gate_key(
    task_dir: Path,
    *,
    arch: str,
    cheat: Path,
    pack: Path | None = None,
) -> str:
    """Content key for a model-free gate record."""
    return _hash_obj(
        {
            "v": 1,
            "kind": "gate",
            "task_hash": task_content_hash(task_dir),
            "arch": arch,
            "cheat_hash": file_sha256(cheat),
            "pack_hash": pack_hash(pack),
        }
    )


def solver_key(
    task_dir: Path,
    *,
    arch: str,
    agent: str,
    model: str | None = None,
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
        }
    )
