"""Solver trial directory discovery for the harden stage."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..harness import trial_dir_from_uri


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON object from ``path``, returning ``{}`` when missing or invalid."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _trial_dir_from_entry(entry: Mapping[str, Any]) -> Path | None:
    if raw_dir := entry.get("trial_dir"):
        path = Path(str(raw_dir))
        if path.is_dir():
            return path
    if uri_dir := trial_dir_from_uri(entry.get("trial_uri")):
        return uri_dir
    job, tid = entry.get("job"), entry.get("trial_id")
    if isinstance(job, str) and isinstance(tid, str) and job and tid:
        cand = Path(job) / tid
        if cand.is_dir():
            return cand
    return None


def _expand_explicit_trial_dirs(trial_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for raw in trial_dirs:
        path = Path(raw)
        if not path.is_dir():
            raise ValueError(f"trial directory not found: {path}")
        is_single = (
            (path / "result.json").is_file()
            or (path / "agent").is_dir()
            or (path / "verifier").is_dir()
        )
        found = [path] if is_single else [f.parent for f in sorted(path.glob("*/result.json"))]
        for tdir in found or [path]:
            refs.append(
                {"round": len(refs) + 1, "trial_id": tdir.name, "trial_dir": str(tdir.resolve())}
            )
    return refs


def _ref_from_trial_entry(
    entry: Any, idx: int, target: str | None
) -> dict[str, Any] | None:
    if not isinstance(entry, Mapping):
        return None
    tdir = _trial_dir_from_entry(entry)
    if tdir is None:
        return None
    ref: dict[str, Any] = {
        "round": int(entry.get("round") or idx),
        "trial_id": str(entry.get("trial_id") or tdir.name),
        "trial_dir": str(tdir.resolve()),
    }
    if target:
        ref["target"] = target
    return ref


def _refs_from_trial_entries(
    entries: Any, *, target: str | None = None
) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        return []
    return [
        ref
        for idx, entry in enumerate(entries, 1)
        if (ref := _ref_from_trial_entry(entry, idx, target)) is not None
    ]


def _triage_trial_ids(triage_report: Mapping[str, Any], target: str | None = None) -> set[str]:
    trials = triage_report.get("trials")
    if not isinstance(trials, list):
        return set()
    return {
        str(item["trial_id"])
        for item in trials
        if isinstance(item, Mapping)
        and isinstance(item.get("trial_id"), str)
        and (target is None or item.get("target") == target)
    }


def _result_matches_task(
    result_file: Path,
    task_paths: set[Path],
    trial_ids: set[str],
) -> tuple[bool, str]:
    data = read_json_object(result_file)
    trial_id = str(data.get("trial_name") or result_file.parent.name)
    if trial_id in trial_ids or result_file.parent.name in trial_ids:
        return True, trial_id
    raw_cfg = data.get("config")
    cfg_task = raw_cfg.get("task") if isinstance(raw_cfg, dict) else None
    raw_path = cfg_task.get("path") if isinstance(cfg_task, dict) else None
    if isinstance(raw_path, str) and raw_path and Path(raw_path).resolve() in task_paths:
        return True, trial_id
    return False, trial_id


def _refs_from_one_job_dir(
    job_dir: Path,
    round_num: int,
    task_paths: set[Path],
    trial_ids: set[str],
    target: str | None,
) -> list[dict[str, Any]]:
    if not job_dir.is_dir():
        return []
    refs: list[dict[str, Any]] = []
    for result_file in sorted(job_dir.glob("*/result.json")):
        matched, trial_id = _result_matches_task(result_file, task_paths, trial_ids)
        if not matched:
            continue
        ref: dict[str, Any] = {
            "round": round_num,
            "trial_id": trial_id,
            "trial_dir": str(result_file.parent.resolve()),
        }
        if target:
            ref["target"] = target
        refs.append(ref)
    return refs


def _refs_from_job_dirs(
    jobs: Sequence[str],
    task_paths: set[Path],
    trial_ids: set[str],
    *,
    target: str | None = None,
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for round_num, job in enumerate(jobs, 1):
        refs.extend(_refs_from_one_job_dir(Path(job), round_num, task_paths, trial_ids, target))
    return refs


def _dedupe_trial_refs(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for ref in refs:
        tdir = _trial_dir_from_entry(ref)
        fallback = f"id:{ref.get('target')}:{ref.get('trial_id')}"
        key = str(tdir.resolve()) if tdir is not None else fallback
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return out


def _manifest_model_refs(
    manifest: Mapping[str, Any],
    triage_report: Mapping[str, Any],
    task_paths: set[Path],
) -> list[dict[str, Any]]:
    model_results = manifest.get("model_results")
    if not isinstance(model_results, Mapping):
        return []
    refs: list[dict[str, Any]] = []
    for alias, info in sorted(model_results.items()):
        if not isinstance(info, Mapping):
            continue
        found = _refs_from_trial_entries(info.get("trials"), target=str(alias))
        if not found and isinstance(info.get("job"), str) and info["job"] != "ledger":
            found = _refs_from_job_dirs(
                [info["job"]],
                task_paths,
                _triage_trial_ids(triage_report, target=str(alias)),
                target=str(alias),
            )
        refs.extend(found)
    return refs


def discover_harden_trials(
    prior_task: Path,
    triage_report: Mapping[str, Any],
    *,
    trial_refs: Sequence[Mapping[str, Any]] | None = None,
    trial_dirs: Sequence[Path] | None = None,
) -> list[dict[str, Any]]:
    """Collect solver trial refs from explicit args or prior_task's generation.json."""
    if trial_refs:
        return _dedupe_trial_refs([dict(r) for r in trial_refs])
    if trial_dirs:
        return _dedupe_trial_refs(_expand_explicit_trial_dirs(trial_dirs))
    manifest = read_json_object(prior_task / "generation.json")
    task_paths = {prior_task.resolve()}
    if isinstance(raw_dir := triage_report.get("task_dir"), str) and raw_dir:
        task_paths.add(Path(raw_dir).resolve())
    refs = _manifest_model_refs(manifest, triage_report, task_paths)
    refs.extend(_refs_from_trial_entries(manifest.get("solver_trials")))
    if not refs and isinstance(jobs := manifest.get("solver_jobs"), list):
        job_strs = [str(j) for j in jobs if isinstance(j, str) and j]
        refs.extend(_refs_from_job_dirs(job_strs, task_paths, _triage_trial_ids(triage_report)))
    return _dedupe_trial_refs(refs)
