"""Benchmark results tables, Harbor dataset discovery, and factory bank indexing."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from rich.table import Table

from ..conditions import Condition, TargetSpec
from ..gate.record import _earlier_manifest, _solver_label
from ..ledger import task_content_hash


def discover_dataset_tasks(root: Path) -> list[Path]:
    """Return sorted Harbor task directories directly under ``root``."""
    if not root.is_dir():
        return []
    return sorted(
        child for child in root.iterdir() if child.is_dir() and (child / "task.toml").is_file()
    )


def load_existing_hashes(root: Path) -> set[str]:
    """Content hashes of all valid task directories already present under ``root``."""
    return {task_content_hash(task) for task in discover_dataset_tasks(root)}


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
    return _solver_label({"agent": raw_agent}), spec.model or ""


def _rate_entry(raw: dict[str, Any]) -> dict[str, Any] | None:
    passes, runs = int(raw.get("passes", 0)), int(raw.get("runs", 0))
    if runs <= 0:
        return None
    return {"passes": passes, "runs": runs, "pass_rate": round(passes / runs, 4)}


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
    want = _target_match_key(spec)
    match = next((r for r in rates if (r.get("agent") or "", r.get("model") or "") == want), None)
    return _rate_entry(match) if match is not None else None


def _task_row(task: Path, targets: tuple[TargetSpec, ...]) -> dict[str, Any]:
    rates = _read_task_rates(task)
    manifest = _earlier_manifest(task)
    models: dict[str, dict[str, Any] | None] = {
        spec.alias: _rate_for_target(spec, rates, manifest) for spec in targets
    }
    present = [m["pass_rate"] for m in models.values() if m is not None]
    overall = round(sum(present) / len(present), 4) if present else None
    return {"task": task.name, "models": models, "overall_pass_rate": overall}


def _summarize_model(alias: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    entries = [row["models"][alias] for row in rows if row["models"].get(alias) is not None]
    if not entries:
        return {"tasks": 0, "passes": 0, "runs": 0, "mean_pass_rate": None}
    passes = sum(int(e["passes"]) for e in entries)
    runs = sum(int(e["runs"]) for e in entries)
    mean = round(sum(float(e["pass_rate"]) for e in entries) / len(entries), 4)
    return {"tasks": len(entries), "passes": passes, "runs": runs, "mean_pass_rate": mean}


def build_benchmark_report(
    out: Path,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    *,
    target_count: int,
    profile: str,
) -> dict[str, Any]:
    """Assemble per-task and per-model pass-rate summary for a benchmark dataset."""
    tasks = discover_dataset_tasks(out)
    rows = [_task_row(task, targets) for task in tasks]
    per_model = {spec.alias: _summarize_model(spec.alias, rows) for spec in targets}
    overall_vals = [r["overall_pass_rate"] for r in rows if r["overall_pass_rate"] is not None]
    overall_mean = round(sum(overall_vals) / len(overall_vals), 4) if overall_vals else None
    return {
        "mode": "benchmark",
        "profile": profile,
        "condition": condition.expression,
        "target_count": target_count,
        "achieved_count": len(tasks),
        "targets": [
            {"alias": s.alias, "agent": s.agent, "model": s.model or ""} for s in targets
        ],
        "tasks": rows,
        "summary": {**per_model, "overall_mean_pass_rate": overall_mean},
    }


def _fmt_cell(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "-"
    pct = entry["pass_rate"] * 100.0
    return f"{entry['passes']}/{entry['runs']} ({pct:.0f}%)"


def _fmt_pct(rate: float | None) -> str:
    return "-" if rate is None else f"{rate * 100.0:.1f}%"


def format_results_markdown(report: dict[str, Any]) -> str:
    """Format a benchmark report as a Markdown table."""
    aliases = [t["alias"] for t in report["targets"]]
    header = ["Task", *aliases, "Overall"]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in report["tasks"]:
        cells = [
            row["task"],
            *(_fmt_cell(row["models"].get(a)) for a in aliases),
            _fmt_pct(row["overall_pass_rate"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    summary = report["summary"]
    mean_cells = [
        "**Mean**",
        *(_fmt_pct(summary[a]["mean_pass_rate"]) for a in aliases),
        _fmt_pct(summary["overall_mean_pass_rate"]),
    ]
    lines.append("| " + " | ".join(mean_cells) + " |")
    return "\n".join(lines) + "\n"


def write_benchmark_report(out: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``benchmark.json`` and ``results.md`` alongside the Harbor dataset."""
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark.json"
    md_path = out / "results.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_results_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_results_table(report: dict[str, Any]) -> Table:
    """Build a Rich table for terminal display of benchmark results."""
    aliases = [t["alias"] for t in report["targets"]]
    table = Table(
        title=(
            f"Benchmark ({report['achieved_count']}/{report['target_count']} tasks, "
            f"profile={report['profile']})"
        ),
        show_header=True,
    )
    table.add_column("Task", no_wrap=True)
    for alias in aliases:
        table.add_column(alias, justify="right", no_wrap=True)
    table.add_column("Overall", justify="right", no_wrap=True)
    for row in report["tasks"]:
        table.add_row(
            row["task"],
            *(_fmt_cell(row["models"].get(a)) for a in aliases),
            _fmt_pct(row["overall_pass_rate"]),
        )
    summary = report["summary"]
    table.add_section()
    table.add_row(
        "Mean",
        *(_fmt_pct(summary[a]["mean_pass_rate"]) for a in aliases),
        _fmt_pct(summary["overall_mean_pass_rate"]),
    )
    return table


def write_bank_index(
    bank: Path,
    *,
    targets: tuple[TargetSpec, ...],
    condition: Condition,
    profile: str,
) -> Path:
    """Atomically write ``bank.json`` indexing every task currently in the factory bank."""
    bank.mkdir(parents=True, exist_ok=True)
    entries = []
    for task in discover_dataset_tasks(bank):
        manifest = _earlier_manifest(task)
        entries.append(
            {
                "task": task.name,
                "content_hash": task_content_hash(task),
                "profile": manifest.get("profile", "default"),
                "condition": manifest.get("condition", ""),
                "solve_rates": _read_task_rates(task),
            }
        )
    doc = {
        "mode": "factory",
        "profile": profile,
        "condition": condition.expression,
        "targets": [{"alias": s.alias, "agent": s.agent, "model": s.model or ""} for s in targets],
        "count": len(entries),
        "tasks": entries,
    }
    index_path = bank / "bank.json"
    tmp_path = bank / ".bank.json.tmp"
    tmp_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(index_path)
    return index_path
