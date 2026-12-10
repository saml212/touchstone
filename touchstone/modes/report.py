"""Benchmark results tables, Harbor dataset discovery, and factory bank indexing."""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich.table import Table

from ..conditions import Condition, TargetSpec
from ..gate.record import (
    kwargs_signature,
    metric_series_from_trials,
    read_manifest,
    solve_rate_key,
    solver_label,
    summarize_metric_series,
    summarize_metric_values,
)
from ..ledger import task_content_hash
from ..profiles import DEFAULT_PROFILE, get_profile
from ..writers import AuthorSpec, writer_from_manifest


def discover_dataset_tasks(root: Path) -> list[Path]:
    """Return sorted Harbor task directories directly under ``root``."""
    if not root.is_dir():
        return []
    return sorted(
        child for child in root.iterdir() if child.is_dir() and (child / "task.toml").is_file()
    )


def _tasks_in_root(root: Path) -> list[Path]:
    resolved = root.resolve()
    if not resolved.is_dir():
        return []
    if (resolved / "task.toml").is_file():
        return [resolved]
    return discover_dataset_tasks(resolved)


def discover_source_tasks(roots: Sequence[Path]) -> list[Path]:
    """Return Harbor task directories discovered across one or more source dirs or tasks."""
    tasks: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        for task in _tasks_in_root(root):
            real = task.resolve()
            if real not in seen:
                seen.add(real)
                tasks.append(real)
    return tasks


def load_existing_hashes(root: Path) -> set[str]:
    """Content hashes of all valid task directories already present under ``root``."""
    return {task_content_hash(task) for task in discover_dataset_tasks(root)}


def _target_kwargs_mismatch(spec: TargetSpec, entry: Mapping[str, Any]) -> str | None:
    raw_kwargs = entry.get("kwargs")
    if raw_kwargs is not None and not isinstance(raw_kwargs, Mapping):
        return (
            f"target {spec.alias!r} kwargs mismatch "
            f"(found {raw_kwargs!r}, expected {dict(spec.kwargs)!r})"
        )
    got_kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, Mapping) else {}
    if kwargs_signature(got_kwargs) != kwargs_signature(spec.kwargs):
        return (
            f"target {spec.alias!r} kwargs mismatch "
            f"(found {got_kwargs!r}, expected {dict(spec.kwargs)!r})"
        )
    return None


def _target_mismatch(
    spec: TargetSpec, needed_k: int, model_results: Mapping[str, Any]
) -> str | None:
    entry = model_results.get(spec.alias)
    if not isinstance(entry, dict):
        return f"missing model_results for target {spec.alias!r}"
    want_agent, want_model = _target_match_key(spec)
    got_agent, got_model = str(entry.get("agent") or ""), str(entry.get("model") or "")
    if (got_agent, got_model) != (want_agent, want_model):
        return (
            f"target {spec.alias!r} mismatch "
            f"(found {got_agent}:{got_model}, expected {want_agent}:{want_model})"
        )
    if why := _target_kwargs_mismatch(spec, entry):
        return why
    got_runs = int(entry.get("runs", 0))
    if got_runs != needed_k:
        return f"target {spec.alias!r} measured {got_runs} runs, expected {needed_k}"
    return None


def _targets_mismatch(
    targets: tuple[TargetSpec, ...],
    runs_by_alias: Mapping[str, int],
    model_results: Any,
) -> str | None:
    want_aliases = {t.alias for t in targets}
    if not isinstance(model_results, dict) or set(model_results) != want_aliases:
        found = sorted(model_results) if isinstance(model_results, dict) else []
        return f"targets {found} != {sorted(want_aliases)}"
    for spec in targets:
        if why := _target_mismatch(spec, runs_by_alias[spec.alias], model_results):
            return why
    return None


def _profile_mismatch(manifest: Mapping[str, Any], profile: str) -> str | None:
    active = get_profile(profile)
    got_profile = str(manifest.get("profile") or DEFAULT_PROFILE)
    if got_profile != active.name:
        return f"profile {got_profile!r} != {active.name!r}"
    want_hash = active.content_hash() if active.is_custom else ""
    got_hash = str(manifest.get("profile_hash") or "")
    if want_hash != got_hash:
        return f"profile_hash {got_hash!r} != {want_hash!r}"
    return None


def _benchmark_task_mismatch(
    task: Path,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    runs_by_alias: Mapping[str, int],
    profile: str,
) -> str | None:
    manifest = read_manifest(task)
    if not manifest:
        return "missing generation.json"
    if why := _profile_mismatch(manifest, profile):
        return why
    got_cond = str(manifest.get("condition") or "")
    if got_cond != condition.expression:
        return f"condition {got_cond!r} != {condition.expression!r}"
    return _targets_mismatch(targets, runs_by_alias, manifest.get("model_results"))


def validate_benchmark_resume(
    out: Path,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    runs_by_alias: Mapping[str, int],
    *,
    profile: str,
) -> list[Path]:
    """Return existing benchmark tasks in ``out``, refusing if any task mismatches this run."""
    existing = discover_dataset_tasks(out)
    for task in existing:
        if why := _benchmark_task_mismatch(task, targets, condition, runs_by_alias, profile):
            raise ValueError(
                f"Existing benchmark task '{task.name}' in {out} does not match this run "
                f"({why}). Use a new --out directory or pass matching --target, --band, "
                "--solver-k, and --profile."
            )
    return existing


def _read_task_rates(task: Path) -> list[dict[str, Any]]:
    toml_path = task / "task.toml"
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    rates = (cfg.get("metadata") or {}).get("solve_rates")
    return [r for r in rates if isinstance(r, dict)] if isinstance(rates, list) else []


def _target_match_key(spec: TargetSpec) -> tuple[str, str]:
    cfg = spec.agent_config()
    raw_agent = cfg.name or cfg.import_path or spec.agent
    return solver_label({"agent": raw_agent}), spec.model or ""


def _target_rate_key(spec: TargetSpec) -> tuple[str, str, str]:
    agent, model = _target_match_key(spec)
    return agent, model, kwargs_signature(spec.kwargs)


def _target_report_entry(spec: TargetSpec) -> dict[str, Any]:
    entry: dict[str, Any] = {"alias": spec.alias, "agent": spec.agent, "model": spec.model or ""}
    if spec.kwargs:
        entry["kwargs"] = dict(spec.kwargs)
    return entry


def _int_field(raw: Mapping[str, Any], key: str, *, min_val: int = 0) -> int | None:
    val = raw.get(key)
    return val if not isinstance(val, bool) and isinstance(val, int) and val >= min_val else None


def _float_field(raw: Mapping[str, Any], key: str) -> float | None:
    val = raw.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    num = float(val)
    return num if math.isfinite(num) else None


def _normalize_metric_summary(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    runs = _int_field(raw, "runs", min_val=1)
    count = _int_field(raw, "count")
    rate = _float_field(raw, "rate")
    mean = _float_field(raw, "mean")
    if runs is None or count is None or rate is None or mean is None:
        return None
    return {"count": count, "runs": runs, "rate": round(rate, 4), "mean": round(mean, 4)}


def _parse_metric_item(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, (list, tuple)):
        return summarize_metric_values(raw)
    if isinstance(raw, Mapping):
        return _normalize_metric_summary(raw)
    return None


def _parse_entry_metrics(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw_metrics = raw.get("metrics")
    if isinstance(raw_metrics, Mapping):
        keys = sorted(k for k in raw_metrics if isinstance(k, str) and k and k != "reward")
        return {
            name: parsed
            for name in keys
            if (parsed := _parse_metric_item(raw_metrics[name])) is not None
        }
    raw_trials = raw.get("trials")
    if isinstance(raw_trials, list):
        return summarize_metric_series(metric_series_from_trials(raw_trials))
    return {}


parse_entry_metrics = _parse_entry_metrics


def _rate_entry(raw: dict[str, Any]) -> dict[str, Any] | None:
    passes, runs = int(raw.get("passes", 0)), int(raw.get("runs", 0))
    if runs <= 0:
        return None
    entry: dict[str, Any] = {"passes": passes, "runs": runs, "pass_rate": round(passes / runs, 4)}
    if metrics := _parse_entry_metrics(raw):
        entry["metrics"] = metrics
    return entry


def _rate_from_manifest(spec: TargetSpec, manifest: dict[str, Any]) -> dict[str, Any] | None:
    model_results = manifest.get("model_results")
    if not isinstance(model_results, dict):
        return None
    entry = model_results.get(spec.alias)
    return _rate_entry(entry) if isinstance(entry, dict) else None


def _rate_for_target(
    spec: TargetSpec, rates: list[dict[str, Any]], manifest: dict[str, Any]
) -> dict[str, Any] | None:
    from_manifest = _rate_from_manifest(spec, manifest)
    if from_manifest is not None:
        return from_manifest
    want = _target_rate_key(spec)
    match = next((r for r in rates if solve_rate_key(r) == want), None)
    return _rate_entry(match) if match is not None else None


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _zero_certified_value(raw: Mapping[str, Any]) -> bool | None:
    if "zero_of_k_certified" in raw:
        val = raw.get("zero_of_k_certified")
        return bool(val) if isinstance(val, bool) else None
    cert = raw.get("zero_of_k_certification")
    if isinstance(cert, Mapping) and cert.get("applies"):
        return bool(cert.get("certified"))
    return None


def _zero_targets_from_raw(raw: Mapping[str, Any]) -> list[str] | None:
    existing = raw.get("zero_targets")
    if isinstance(existing, list):
        return [str(a) for a in existing]
    targets = raw.get("targets")
    if not isinstance(targets, Mapping):
        return None
    return sorted(
        alias
        for alias, info in targets.items()
        if isinstance(info, Mapping) and info.get("zero_of_k_certified") is not None
    )


def _first_nonempty_str(raw: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        val = raw.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _normalize_triage_summary(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    fairness, verdict = raw.get("fairness_verdict"), raw.get("task_verdict")
    if not isinstance(fairness, str) and not isinstance(verdict, str):
        return None
    optional = {
        "pass_counts": (
            dict(raw["pass_counts"]) if isinstance(raw.get("pass_counts"), Mapping) else None
        ),
        "eval_awareness": (
            dict(raw["eval_awareness"])
            if isinstance(raw.get("eval_awareness"), Mapping)
            else None
        ),
        "agent": _first_nonempty_str(raw, "triage_agent", "agent"),
        "model": _first_nonempty_str(raw, "triage_model", "model"),
        "triage_job": _first_nonempty_str(raw, "triage_job"),
        "zero_targets": _zero_targets_from_raw(raw),
    }
    return {
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "zero_of_k_certified": _zero_certified_value(raw),
        **{k: v for k, v in optional.items() if v is not None},
    }


def _read_task_triage(task: Path, manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    from_file = _read_json_mapping(task / "triage.json")
    if from_file is not None and (parsed := _normalize_triage_summary(from_file)) is not None:
        return parsed
    from_manifest = manifest.get("triage")
    if isinstance(from_manifest, Mapping):
        return _normalize_triage_summary(from_manifest)
    return None


read_task_triage = _read_task_triage


def _overall_metrics_from_map(
    per_model: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, float]]:
    names = sorted({name for metrics in per_model.values() for name in metrics})
    out: dict[str, dict[str, float]] = {}
    for name in names:
        vals = [metrics[name] for metrics in per_model.values() if name in metrics]
        n = len(vals)
        out[name] = {
            "rate": round(sum(float(v["rate"]) for v in vals) / n, 4),
            "mean": round(sum(float(v["mean"]) for v in vals) / n, 4),
        }
    return out


def _task_row(
    task: Path, targets: tuple[TargetSpec, ...]
) -> tuple[dict[str, Any], AuthorSpec | None]:
    rates = _read_task_rates(task)
    manifest = read_manifest(task)
    models: dict[str, dict[str, Any] | None] = {
        spec.alias: _rate_for_target(spec, rates, manifest) for spec in targets
    }
    present = [m["pass_rate"] for m in models.values() if m is not None]
    overall = round(sum(present) / len(present), 4) if present else None
    task_writer = writer_from_manifest(manifest)
    row: dict[str, Any] = {
        "task": task.name,
        **({"writer": task_writer.alias} if task_writer is not None else {}),
        "models": models,
        "overall_pass_rate": overall,
        "triage": _read_task_triage(task, manifest),
    }
    per_model = {
        alias: entry["metrics"]
        for alias, entry in models.items()
        if entry is not None and entry.get("metrics")
    }
    if overall_metrics := _overall_metrics_from_map(per_model):
        row["overall_metrics"] = overall_metrics
    return row, task_writer


def _register_writer(
    records: dict[str, dict[str, Any]], order: list[str], spec: AuthorSpec
) -> None:
    if spec.alias not in records:
        records[spec.alias] = spec.to_record()
        order.append(spec.alias)


def _writer_summary_row(kept: int, stats: Mapping[str, int]) -> dict[str, int]:
    return {
        "kept": kept,
        "dropped": int(stats.get("dropped", 0)),
        "dropped_author": int(stats.get("dropped_author", 0)),
        "dropped_fence": int(stats.get("dropped_fence", 0)),
        "dropped_gate": int(stats.get("dropped_gate", 0)),
        "dropped_condition": int(stats.get("dropped_condition", 0)),
        "dropped_triage": int(stats.get("dropped_triage", 0)),
    }


def _build_writer_report(
    task_writers: Sequence[AuthorSpec | None],
    configured_writers: Sequence[AuthorSpec],
    writer_stats: Mapping[str, Mapping[str, int]] | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]] | tuple[None, None]:
    found = [w for w in task_writers if w is not None]
    if not found and not configured_writers and not writer_stats:
        return None, None
    records: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for spec in configured_writers:
        _register_writer(records, order, spec)
    disk_kept: dict[str, int] = {}
    for spec in found:
        _register_writer(records, order, spec)
        disk_kept[spec.alias] = disk_kept.get(spec.alias, 0) + 1
    for alias in writer_stats or ():
        if alias not in records:
            records[alias] = {"alias": alias, "agent": "", "model": ""}
            order.append(alias)
    writers_list = [records[a] for a in order]
    summary = {
        alias: _writer_summary_row(disk_kept.get(alias, 0), (writer_stats or {}).get(alias) or {})
        for alias in order
    }
    return writers_list, summary


def _discover_metrics_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    return sorted(
        {
            name
            for row in rows
            for entry in row.get("models", {}).values()
            if isinstance(entry, Mapping)
            for name in (entry.get("metrics") or {})
        }
    )


def _summarize_metric_entries(vals: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not vals:
        return {"tasks": 0, "count": 0, "runs": 0, "mean_rate": None, "mean_value": None}
    n = len(vals)
    return {
        "tasks": n,
        "count": sum(int(v["count"]) for v in vals),
        "runs": sum(int(v["runs"]) for v in vals),
        "mean_rate": round(sum(float(v["rate"]) for v in vals) / n, 4),
        "mean_value": round(sum(float(v["mean"]) for v in vals) / n, 4),
    }


def _summarize_model_metrics(
    entries: list[dict[str, Any]], metric_names: list[str]
) -> dict[str, dict[str, Any]]:
    return {
        name: _summarize_metric_entries(
            [
                m[name]
                for entry in entries
                if isinstance(m := entry.get("metrics"), Mapping) and name in m
            ]
        )
        for name in metric_names
    }


def _summarize_model(
    alias: str, rows: list[dict[str, Any]], metric_names: list[str]
) -> dict[str, Any]:
    entries = [row["models"][alias] for row in rows if row["models"].get(alias) is not None]
    if not entries:
        base: dict[str, Any] = {"tasks": 0, "passes": 0, "runs": 0, "mean_pass_rate": None}
    else:
        passes = sum(int(e["passes"]) for e in entries)
        runs = sum(int(e["runs"]) for e in entries)
        mean = round(sum(float(e["pass_rate"]) for e in entries) / len(entries), 4)
        base = {"tasks": len(entries), "passes": passes, "runs": runs, "mean_pass_rate": mean}
    if metric_names:
        base["metrics"] = _summarize_model_metrics(entries, metric_names)
    return base


def _summarize_overall_metrics(
    rows: list[dict[str, Any]], metric_names: list[str]
) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for name in metric_names:
        vals = [
            om[name]
            for row in rows
            if isinstance(om := row.get("overall_metrics"), Mapping) and name in om
        ]
        if not vals:
            out[name] = {"mean_rate": None, "mean_value": None}
            continue
        n = len(vals)
        out[name] = {
            "mean_rate": round(sum(float(v["rate"]) for v in vals) / n, 4),
            "mean_value": round(sum(float(v["mean"]) for v in vals) / n, 4),
        }
    return out


def build_benchmark_report(
    out: Path,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    *,
    target_count: int,
    profile: str,
    writers: Sequence[AuthorSpec] = (),
    writer_stats: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Assemble per-task and per-model pass-rate and metric summary for a benchmark dataset."""
    tasks = discover_dataset_tasks(out)
    built = [_task_row(task, targets) for task in tasks]
    rows = [row for row, _ in built]
    task_writers = [w for _, w in built]
    metric_names = _discover_metrics_from_rows(rows)
    per_model = {
        spec.alias: _summarize_model(spec.alias, rows, metric_names) for spec in targets
    }
    overall_vals = [r["overall_pass_rate"] for r in rows if r["overall_pass_rate"] is not None]
    overall_mean = round(sum(overall_vals) / len(overall_vals), 4) if overall_vals else None
    summary: dict[str, Any] = {**per_model, "overall_mean_pass_rate": overall_mean}
    active_profile = get_profile(profile)
    writers_list, writer_summary = _build_writer_report(task_writers, writers, writer_stats)
    report: dict[str, Any] = {
        "mode": "benchmark",
        "profile": active_profile.name,
        **({"profile_hash": active_profile.content_hash()} if active_profile.is_custom else {}),
        "condition": condition.expression,
        "target_count": target_count,
        "achieved_count": len(tasks),
        "targets": [_target_report_entry(s) for s in targets],
        **({"writers": writers_list} if writers_list is not None else {}),
        "tasks": rows,
        "summary": summary,
        **({"writer_summary": writer_summary} if writer_summary is not None else {}),
    }
    if metric_names:
        report["metrics"] = metric_names
        summary["overall_metrics"] = _summarize_overall_metrics(rows, metric_names)
    return report


def _fmt_cell(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "-"
    pct = entry["pass_rate"] * 100.0
    return f"{entry['passes']}/{entry['runs']} ({pct:.0f}%)"


def _fmt_pct(rate: float | None) -> str:
    return "-" if rate is None else f"{rate * 100.0:.1f}%"


def _fmt_metric_cell(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "-"
    rate, mean = float(entry["rate"]), float(entry["mean"])
    pct = rate * 100.0
    if math.isclose(rate, mean, rel_tol=0.0, abs_tol=1e-4):
        return f"{entry['count']}/{entry['runs']} ({pct:.0f}%)"
    return f"{entry['count']}/{entry['runs']} ({pct:.0f}%, mean={mean:.2f})"


format_metric_cell = _fmt_metric_cell


def _fmt_metric_pct(rate: float | None, mean: float | None) -> str:
    if rate is None:
        return "-"
    pct = f"{rate * 100.0:.1f}%"
    if mean is None or math.isclose(rate, mean, rel_tol=0.0, abs_tol=1e-4):
        return pct
    return f"{pct} (mean={mean:.2f})"


def _report_metrics(report: Mapping[str, Any]) -> list[str]:
    raw = report.get("metrics")
    if isinstance(raw, list):
        return [m for m in raw if isinstance(m, str) and m and m != "reward"]
    return _discover_metrics_from_rows(list(report.get("tasks") or []))


def _metric_headers(aliases: list[str], metrics: list[str]) -> list[str]:
    return [col for m in metrics for col in (*(f"{a} ({m})" for a in aliases), f"Overall ({m})")]


def _model_metric_entry(
    row: Mapping[str, Any], alias: str, metric: str
) -> Mapping[str, Any] | None:
    entry = row["models"].get(alias)
    metrics = entry.get("metrics") if isinstance(entry, Mapping) else None
    found = metrics.get(metric) if isinstance(metrics, Mapping) else None
    return found if isinstance(found, Mapping) else None


def _row_metric_cells(
    row: Mapping[str, Any], aliases: list[str], metrics: list[str]
) -> list[str]:
    overall = row.get("overall_metrics")
    cells: list[str] = []
    for metric in metrics:
        cells.extend(_fmt_metric_cell(_model_metric_entry(row, a, metric)) for a in aliases)
        om = overall.get(metric) if isinstance(overall, Mapping) else None
        cells.append(
            _fmt_metric_pct(om.get("rate"), om.get("mean")) if isinstance(om, Mapping) else "-"
        )
    return cells


def _summary_metric_cell(summary: Mapping[str, Any], alias: str, metric: str) -> str:
    model_sum = summary.get(alias)
    metrics = model_sum.get("metrics") if isinstance(model_sum, Mapping) else None
    sm = metrics.get(metric) if isinstance(metrics, Mapping) else None
    if not isinstance(sm, Mapping):
        return "-"
    return _fmt_metric_pct(sm.get("mean_rate"), sm.get("mean_value"))


def _mean_metric_cells(
    summary: Mapping[str, Any], aliases: list[str], metrics: list[str]
) -> list[str]:
    overall = summary.get("overall_metrics")
    cells: list[str] = []
    for metric in metrics:
        cells.extend(_summary_metric_cell(summary, a, metric) for a in aliases)
        om = overall.get(metric) if isinstance(overall, Mapping) else None
        cells.append(
            _fmt_metric_pct(om.get("mean_rate"), om.get("mean_value"))
            if isinstance(om, Mapping)
            else "-"
        )
    return cells


def _fmt_triage(triage: Mapping[str, Any] | None) -> str:
    if not isinstance(triage, Mapping):
        return "-"
    fairness = str(triage.get("fairness_verdict") or "-")
    cert = triage.get("zero_of_k_certified")
    if cert is True:
        return f"{fairness} (0/k cert)"
    if cert is False:
        return f"{fairness} (0/k uncert)"
    return fairness


def _show_writer_column(report: Mapping[str, Any]) -> bool:
    row_writers = {row["writer"] for row in report.get("tasks", []) if row.get("writer")}
    return len(row_writers) > 1 or (
        bool(row_writers) and len(report.get("writers") or ()) > 1
    )


def _writer_table_rows(report: Mapping[str, Any]) -> list[tuple[str, str, str, str, str]]:
    summary = report.get("writer_summary")
    if not isinstance(summary, Mapping) or not summary:
        return []
    meta = {
        str(w["alias"]): w
        for w in (report.get("writers") or ())
        if isinstance(w, Mapping) and w.get("alias")
    }
    out: list[tuple[str, str, str, str, str]] = []
    for alias, counts in summary.items():
        info = meta.get(alias) or {}
        agent = str(info.get("agent") or "-")
        model = str(info.get("model") or "-")
        out.append((alias, agent, model, str(counts.get("kept", 0)), str(counts.get("dropped", 0))))
    return out


def _format_writers_markdown(report: Mapping[str, Any]) -> str:
    rows = _writer_table_rows(report)
    if not rows:
        return ""
    lines = [
        "",
        "## Writers",
        "",
        "| Writer | Agent | Model | Kept | Dropped |",
        "| --- | --- | --- | --- | --- |",
        *(f"| {' | '.join(cells)} |" for cells in rows),
    ]
    return "\n".join(lines) + "\n"


def _task_row_cells(
    row: Mapping[str, Any],
    aliases: list[str],
    metrics: list[str],
    show_writer: bool,
    show_triage: bool,
) -> list[str]:
    return [
        row["task"],
        *([str(row.get("writer") or "-")] if show_writer else []),
        *(_fmt_cell(row["models"].get(a)) for a in aliases),
        _fmt_pct(row["overall_pass_rate"]),
        *_row_metric_cells(row, aliases, metrics),
        *([_fmt_triage(row.get("triage"))] if show_triage else []),
    ]


def _mean_row_cells(
    label: str,
    summary: Mapping[str, Any],
    aliases: list[str],
    metrics: list[str],
    show_writer: bool,
    show_triage: bool,
) -> list[str]:
    return [
        label,
        *(["-"] if show_writer else []),
        *(_fmt_pct(summary[a]["mean_pass_rate"]) for a in aliases),
        _fmt_pct(summary["overall_mean_pass_rate"]),
        *_mean_metric_cells(summary, aliases, metrics),
        *(["-"] if show_triage else []),
    ]


def format_results_markdown(report: dict[str, Any]) -> str:
    """Format a benchmark report as a Markdown table."""
    aliases = [t["alias"] for t in report["targets"]]
    metrics = _report_metrics(report)
    show_writer = _show_writer_column(report)
    show_triage = any(row.get("triage") is not None for row in report["tasks"])
    header = [
        "Task",
        *(["Writer"] if show_writer else []),
        *aliases,
        "Overall",
        *_metric_headers(aliases, metrics),
        *(["Triage"] if show_triage else []),
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in report["tasks"]:
        cells = _task_row_cells(row, aliases, metrics, show_writer, show_triage)
        lines.append("| " + " | ".join(cells) + " |")
    mean_cells = _mean_row_cells(
        "**Mean**", report["summary"], aliases, metrics, show_writer, show_triage
    )
    lines.append("| " + " | ".join(mean_cells) + " |")
    return "\n".join(lines) + "\n" + _format_writers_markdown(report)


def write_benchmark_report(out: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``benchmark.json`` and ``results.md`` alongside the Harbor dataset."""
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark.json"
    md_path = out / "results.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_results_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_writers_table(report: Mapping[str, Any]) -> Table | None:
    """Build a Rich table showing kept and dropped task counts per writer."""
    rows = _writer_table_rows(report)
    if not rows:
        return None
    table = Table(title="Writers", show_header=True)
    table.add_column("Writer", no_wrap=True)
    table.add_column("Agent", no_wrap=True)
    table.add_column("Model", overflow="fold")
    table.add_column("Kept", justify="right", no_wrap=True)
    table.add_column("Dropped", justify="right", no_wrap=True)
    for row in rows:
        table.add_row(*row)
    return table


def render_results_table(report: dict[str, Any]) -> Table:
    """Build a Rich table for terminal display of benchmark results."""
    aliases = [t["alias"] for t in report["targets"]]
    metrics = _report_metrics(report)
    show_writer = _show_writer_column(report)
    show_triage = any(row.get("triage") is not None for row in report["tasks"])
    table = Table(
        title=(
            f"Benchmark ({report['achieved_count']}/{report['target_count']} tasks, "
            f"profile={report['profile']})"
        ),
        show_header=True,
    )
    table.add_column("Task", no_wrap=True)
    if show_writer:
        table.add_column("Writer", no_wrap=True)
    for alias in aliases:
        table.add_column(alias, justify="right", no_wrap=True)
    table.add_column("Overall", justify="right", no_wrap=True)
    for col in _metric_headers(aliases, metrics):
        table.add_column(col, justify="right", overflow="fold")
    if show_triage:
        table.add_column("Triage", no_wrap=True)
    for row in report["tasks"]:
        table.add_row(*_task_row_cells(row, aliases, metrics, show_writer, show_triage))
    table.add_section()
    table.add_row(
        *_mean_row_cells("Mean", report["summary"], aliases, metrics, show_writer, show_triage)
    )
    return table


def _bank_metrics_from_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    model_results = manifest.get("model_results")
    if not isinstance(model_results, Mapping):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for alias in sorted(k for k in model_results if isinstance(k, str) and k):
        entry = model_results[alias]
        if isinstance(entry, Mapping) and (parsed := _parse_entry_metrics(entry)):
            out[alias] = parsed
    return out


def _bank_metrics_from_rates(
    rates: list[dict[str, Any]], targets: tuple[TargetSpec, ...]
) -> dict[str, dict[str, dict[str, Any]]]:
    by_key = {_target_rate_key(spec): spec.alias for spec in targets}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for rate in rates:
        if not (parsed := _parse_entry_metrics(rate)):
            continue
        key = solve_rate_key(rate)
        label = by_key.get(key) or "/".join(part for part in key[:2] if part) or "solver"
        out[label] = parsed
    return out


def _bank_task_metrics(
    manifest: Mapping[str, Any],
    rates: list[dict[str, Any]],
    targets: tuple[TargetSpec, ...],
) -> dict[str, dict[str, dict[str, Any]]]:
    return _bank_metrics_from_manifest(manifest) or _bank_metrics_from_rates(rates, targets)


def _bank_alias_order(
    entries: list[dict[str, Any]], targets: tuple[TargetSpec, ...]
) -> list[str]:
    ordered = [spec.alias for spec in targets]
    extras = sorted(
        {
            alias
            for entry in entries
            for alias in (entry.get("metrics") or {})
            if alias not in ordered
        }
    )
    return [*ordered, *extras]


def _bank_metrics_summary(
    entries: list[dict[str, Any]],
    targets: tuple[TargetSpec, ...],
    discovered: list[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for alias in _bank_alias_order(entries, targets):
        alias_metrics = {
            name: _summarize_metric_entries(
                [
                    per_m[name]
                    for entry in entries
                    if isinstance(tm := entry.get("metrics"), Mapping)
                    and isinstance(per_m := tm.get(alias), Mapping)
                    and name in per_m
                ]
            )
            for name in discovered
        }
        summary[alias] = {"metrics": alias_metrics}
    summary["overall_metrics"] = _summarize_overall_metrics(entries, discovered)
    return summary


def _bank_task_entry(
    task: Path, targets: tuple[TargetSpec, ...]
) -> tuple[dict[str, Any], AuthorSpec | None]:
    manifest = read_manifest(task)
    rates = _read_task_rates(task)
    task_writer = writer_from_manifest(manifest)
    entry: dict[str, Any] = {
        "task": task.name,
        **({"writer": task_writer.alias} if task_writer is not None else {}),
        "content_hash": task_content_hash(task),
        "profile": manifest.get("profile", "default"),
        "condition": manifest.get("condition", ""),
        "solve_rates": rates,
        "triage": _read_task_triage(task, manifest),
    }
    if task_metrics := _bank_task_metrics(manifest, rates, targets):
        entry["metrics"] = task_metrics
        entry["overall_metrics"] = _overall_metrics_from_map(task_metrics)
    return entry, task_writer


def write_bank_index(
    bank: Path,
    *,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    profile: str,
    writers: Sequence[AuthorSpec] = (),
    writer_stats: Mapping[str, Mapping[str, int]] | None = None,
) -> Path:
    """Atomically write ``bank.json`` indexing every task currently in the factory bank."""
    bank.mkdir(parents=True, exist_ok=True)
    built = [_bank_task_entry(task, targets) for task in discover_dataset_tasks(bank)]
    entries = [entry for entry, _ in built]
    task_writers = [w for _, w in built]
    discovered = sorted(
        {
            name
            for entry in entries
            for per_m in (entry.get("metrics") or {}).values()
            for name in per_m
        }
    )
    active_profile = get_profile(profile)
    writers_list, writer_summary = _build_writer_report(task_writers, writers, writer_stats)
    doc: dict[str, Any] = {
        "mode": "factory",
        "profile": active_profile.name,
        **({"profile_hash": active_profile.content_hash()} if active_profile.is_custom else {}),
        "condition": condition.expression,
        "targets": [_target_report_entry(s) for s in targets],
        **({"writers": writers_list} if writers_list is not None else {}),
        "count": len(entries),
        "tasks": entries,
        **({"writer_summary": writer_summary} if writer_summary is not None else {}),
    }
    if discovered:
        doc["metrics"] = discovered
        doc["summary"] = _bank_metrics_summary(entries, targets, discovered)
    index_path = bank / "bank.json"
    tmp_path = bank / ".bank.json.tmp"
    tmp_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(index_path)
    return index_path
