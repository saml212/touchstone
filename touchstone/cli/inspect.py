# SPDX-License-Identifier: Apache-2.0
"""CLI command: `touchstone inspect PATH...` (read-only, offline task summary)."""

from __future__ import annotations

import json
import math
import statistics
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.markup import escape as _escape_markup
from rich.table import Table
from typer import Argument, Option

from .. import human_time
from ..gate.record import metric_series_from_trials, summarize_metric_series
from ..modes.report import format_metric_cell, parse_entry_metrics, read_task_triage
from ..profiles import DEFAULT_PROFILE
from ..writers import writer_from_manifest
from . import app
from . import output as _out
from .common import console

_HARDENING_LIST_KEYS = ("reasons", "prior_triage_jobs", "harden_jobs", "prior_tasks")
_Column = tuple[str, dict[str, Any], Callable[[dict[str, Any]], str]]


def _expand_path(path: Path) -> list[Path]:
    if not path.exists():
        raise ValueError(f"path not found: {path}")
    if (path / "task.toml").is_file():
        return [path]
    if path.is_dir():
        return sorted(
            child for child in path.iterdir() if child.is_dir() and (child / "task.toml").is_file()
        )
    raise ValueError(f"not a task or dataset directory: {path}")


def _record_unique_tasks(expanded: list[Path], found: list[Path], seen: set[Path]) -> None:
    for task in expanded:
        resolved = task.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(task)


def discover_tasks(paths: list[Path]) -> list[Path]:
    """Resolve one or more task or dataset directories to an ordered list of tasks."""
    found: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        _record_unique_tasks(_expand_path(path), found, seen)
    if not found:
        raise ValueError("no tasks found (expected directories containing task.toml)")
    return found


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _str_field(raw: Mapping[str, Any] | None, key: str) -> str | None:
    if not isinstance(raw, Mapping):
        return None
    val = raw.get(key)
    return val.strip() if isinstance(val, str) and val.strip() else None


def _str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [s for item in raw if isinstance(item, str) and (s := item.strip())]


def _pos_int(value: Any, *, min_val: int = 0) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= min_val else None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _nonneg_float(value: Any) -> float | None:
    num = _finite_float(value)
    return num if num is not None and num >= 0 else None


def _extract_profile(
    manifest: Mapping[str, Any],
    triage_raw: Mapping[str, Any] | None,
    has_meta_file: bool,
) -> tuple[str | None, str | None]:
    name = _str_field(manifest, "profile") or _str_field(triage_raw, "profile")
    if name is None and has_meta_file:
        name = DEFAULT_PROFILE
    profile_hash = _str_field(manifest, "profile_hash") or _str_field(triage_raw, "profile_hash")
    return name, profile_hash


def _extract_hardening(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = manifest.get("hardening")
    if not isinstance(raw, Mapping):
        return None
    rounds = _pos_int(raw.get("rounds"), min_val=1)
    if rounds is None:
        return None
    out: dict[str, Any] = {"rounds": rounds, "modes": _str_list(raw.get("modes"))}
    for key in _HARDENING_LIST_KEYS:
        if vals := _str_list(raw.get(key)):
            out[key] = vals
    return out


def _mapping_list(raw: Any) -> list[Mapping[str, Any]]:
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []


def _trials_from_model_results(model_results: Any) -> list[Mapping[str, Any]]:
    if not isinstance(model_results, Mapping):
        return []
    trials: list[Mapping[str, Any]] = []
    for alias in sorted(k for k in model_results if isinstance(k, str)):
        entry = model_results[alias]
        if isinstance(entry, Mapping):
            trials.extend(_mapping_list(entry.get("trials")))
    return trials


def _has_timing(trials: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        _nonneg_float(t.get("agent_wall_sec")) is not None
        or _nonneg_float(t.get("shell_sec")) is not None
        for t in trials
    )


def _collect_solver_trials(
    manifest: Mapping[str, Any], triage_raw: Mapping[str, Any] | None
) -> list[Mapping[str, Any]]:
    candidates = (
        _trials_from_model_results(manifest.get("model_results")),
        _mapping_list(manifest.get("solver_trials")),
        _mapping_list(triage_raw.get("trials") if triage_raw is not None else None),
    )
    for trials in candidates:
        if _has_timing(trials):
            return trials
    return []


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 2) if vals else None


def _timing_medians(trials: Sequence[Mapping[str, Any]]) -> tuple[float | None, float | None]:
    wall = [v for t in trials if (v := _nonneg_float(t.get("agent_wall_sec"))) is not None]
    shell = [v for t in trials if (v := _nonneg_float(t.get("shell_sec"))) is not None]
    return _median_or_none(wall), _median_or_none(shell)


def _extract_solver_telemetry(
    manifest: Mapping[str, Any], triage_raw: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    trials = _collect_solver_trials(manifest, triage_raw)
    if not trials:
        return None
    graded = [t for t in trials if _finite_float(t.get("reward")) is not None]
    active = graded if graded else trials
    med_wall, med_shell = _timing_medians(active)
    if med_wall is None and med_shell is None:
        return None
    out: dict[str, Any] = {
        "trials": len(active),
        "median_wall_sec": med_wall,
        "median_shell_sec": med_shell,
    }
    passing = [
        t for t in active if (r := _finite_float(t.get("reward"))) is not None and r >= 1.0
    ]
    pass_wall, pass_shell = _timing_medians(passing)
    if pass_wall is not None or pass_shell is not None:
        out["passing_trials"] = len(passing)
        out["passing_median_wall_sec"] = pass_wall
        out["passing_median_shell_sec"] = pass_shell
    return out


def _aggregate_metric_maps(
    maps: Sequence[Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    names = sorted({name for m in maps for name in m})
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        items = [m[name] for m in maps if name in m]
        total_runs = sum(int(i["runs"]) for i in items)
        if total_runs <= 0:
            continue
        total_count = sum(int(i["count"]) for i in items)
        weighted_mean = sum(float(i["mean"]) * int(i["runs"]) for i in items) / total_runs
        out[name] = {
            "count": total_count,
            "runs": total_runs,
            "rate": round(total_count / total_runs, 4),
            "mean": round(weighted_mean, 4),
        }
    return out


def _metrics_from_entries(entries: Sequence[Any]) -> dict[str, dict[str, Any]]:
    maps = [
        parsed
        for item in entries
        if isinstance(item, Mapping) and (parsed := parse_entry_metrics(item))
    ]
    return _aggregate_metric_maps(maps) if maps else {}


def _model_result_entries(manifest: Mapping[str, Any]) -> list[Any]:
    mr = manifest.get("model_results")
    if not isinstance(mr, Mapping):
        return []
    return [mr[k] for k in sorted(mr) if isinstance(k, str)]


def _extract_task_metrics(
    meta: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    sources = (
        _model_result_entries(manifest),
        meta.get("solve_rates"),
        manifest.get("solve_rates"),
    )
    for entries in sources:
        if isinstance(entries, list) and (parsed := _metrics_from_entries(entries)):
            return parsed
    if isinstance(st := manifest.get("solver_trials"), list):
        return summarize_metric_series(metric_series_from_trials(st))
    return {}


def _extract_solve_rates(
    meta: Mapping[str, Any], manifest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    for source in (meta.get("solve_rates"), manifest.get("solve_rates")):
        if isinstance(source, list) and source:
            return [dict(r) for r in source if isinstance(r, Mapping)]
    return []


def inspect_task(task: Path) -> dict[str, Any]:
    """Read task.toml, generation.json, and triage.json offline and summarize the task."""
    toml_path = task / "task.toml"
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{toml_path} does not parse: {e}") from None
    raw_meta = cfg.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    _, low, high = human_time.estimate_hours(human_time.static_features(task))
    manifest_raw = _read_json_mapping(task / "generation.json")
    triage_raw = _read_json_mapping(task / "triage.json")
    manifest = manifest_raw or {}
    profile, profile_hash = _extract_profile(
        manifest, triage_raw, manifest_raw is not None or triage_raw is not None
    )
    task_writer = writer_from_manifest(manifest)
    return {
        "task": task.resolve().name,
        "path": str(task),
        **({"writer": task_writer.to_record()} if task_writer is not None else {}),
        "profile": profile,
        **({"profile_hash": profile_hash} if profile_hash else {}),
        "triage": read_task_triage(task, manifest),
        "hardening": _extract_hardening(manifest),
        "verification": meta.get("verification"),
        "solve_rates": _extract_solve_rates(meta, manifest),
        "solver_telemetry": _extract_solver_telemetry(manifest, triage_raw),
        "metrics": _extract_task_metrics(meta, manifest),
        "expert_time_estimate_hours": meta.get("expert_time_estimate_hours"),
        "human_time_hours_indicative": {
            "low": round(low, 2),
            "high": round(high, 2),
        },
    }


def _collection_kind(path: Path) -> tuple[str, Path] | None:
    if not path.is_dir() or (path / "task.toml").is_file():
        return None
    if (bench := path / "benchmark.json").is_file():
        return "benchmark", bench
    if (bank := path / "bank.json").is_file():
        return "factory", bank
    return None


def _eval_awareness_fails(triage: Mapping[str, Any]) -> int:
    aw = triage.get("eval_awareness")
    if not isinstance(aw, Mapping):
        return 0
    return _pos_int(aw.get("FAIL")) or 0


def _triage_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    triages = [t for r in rows if isinstance(t := r.get("triage"), Mapping)]
    return {
        "triaged": len(triages),
        "fair": sum(1 for t in triages if t.get("fairness_verdict") == "FAIR"),
        "unfair": sum(1 for t in triages if t.get("fairness_verdict") == "UNFAIR"),
        "inconclusive": sum(1 for t in triages if t.get("fairness_verdict") == "INCONCLUSIVE"),
        "zero_certified": sum(1 for t in triages if t.get("zero_of_k_certified") is True),
        "zero_uncertified": sum(1 for t in triages if t.get("zero_of_k_certified") is False),
        "eval_aware_fails": sum(_eval_awareness_fails(t) for t in triages),
    }


def _profile_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if isinstance(prof := row.get("profile"), str) and prof:
            counts[prof] = counts.get(prof, 0) + 1
    return dict(sorted(counts.items()))


def summarize_collection(
    path: Path, rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Summarize counts for a benchmark or factory bank directory offline."""
    found = _collection_kind(path)
    if found is None:
        return None
    kind, index_path = found
    index_doc = _read_json_mapping(index_path) or {}
    target_count = _pos_int(index_doc.get("target_count")) if kind == "benchmark" else None
    profiles = _profile_counts(rows)
    profile = _str_field(index_doc, "profile") or (
        next(iter(profiles)) if len(profiles) == 1 else None
    )
    hardened_rows = [
        h
        for r in rows
        if isinstance(h := r.get("hardening"), Mapping)
        and _pos_int(h.get("rounds"), min_val=1) is not None
    ]
    metric_maps = [
        m for r in rows if isinstance(m := r.get("metrics"), Mapping) and m
    ]
    return {
        "kind": kind,
        "name": path.resolve().name,
        "path": str(path),
        "tasks": len(rows),
        "target_count": target_count,
        "profile": profile,
        "profiles": profiles,
        "condition": _str_field(index_doc, "condition"),
        "triage": _triage_counts(rows),
        "hardened": len(hardened_rows),
        "harden_rounds": sum(int(h["rounds"]) for h in hardened_rows),
        "metrics": _aggregate_metric_maps(metric_maps),
    }


def _record_collection(
    path: Path,
    expanded: list[Path],
    collections: list[tuple[Path, list[Path]]],
    seen: set[Path],
) -> None:
    if _collection_kind(path) is None:
        return
    resolved_dir = path.resolve()
    if resolved_dir not in seen:
        seen.add(resolved_dir)
        collections.append((path, expanded))


def _inspect_paths(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks: list[Path] = []
    seen_tasks: set[Path] = set()
    collections: list[tuple[Path, list[Path]]] = []
    seen_collections: set[Path] = set()
    for path in paths:
        expanded = _expand_path(path)
        _record_unique_tasks(expanded, tasks, seen_tasks)
        _record_collection(path, expanded, collections, seen_collections)
    if not tasks and not collections:
        raise ValueError("no tasks found (expected directories containing task.toml)")
    rows = [inspect_task(task) for task in tasks]
    by_resolved = {task.resolve(): row for task, row in zip(tasks, rows, strict=True)}
    summaries = [
        summary
        for path, dir_tasks in collections
        if (summary := summarize_collection(path, [by_resolved[t.resolve()] for t in dir_tasks]))
        is not None
    ]
    return rows, summaries


def _format_num(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _format_check(key: str, value: Any) -> str:
    if key == "attempts":
        return f"{value}x"
    if key == "mutants" and isinstance(value, dict):
        total = sum(value.values())
        return f"mut={value.get('killed', 0)}/{total}"
    if key == "stress" and isinstance(value, dict):
        return f"stress={value.get('passed', 0)}/{value.get('runs', 0)}"
    return f"{key}={_format_num(value)}"


def _format_verification(verification: Any) -> str:
    if not isinstance(verification, dict) or not verification:
        return "-"
    return " ".join(_format_check(k, v) for k, v in verification.items())


def _format_rate(rate: dict[str, Any]) -> str:
    agent = rate.get("agent") or ""
    model = rate.get("model") or ""
    who = f"{agent}/{model}" if model else agent
    return f"{who} {rate.get('passes', 0)}/{rate.get('runs', 0)}".strip()


def _format_solve_rates(rates: Any) -> str:
    if not isinstance(rates, list) or not rates:
        return "-"
    return ", ".join(_format_rate(r) for r in rates if isinstance(r, dict))


def _format_expert_hours(hours: Any) -> str:
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        return "-"
    return f"{hours:g}h"


def _format_band(band: dict[str, float]) -> str:
    low, high = band["low"], band["high"]
    fmt = ".2f" if low < 0.1 else ".1f"
    return f"{low:{fmt}}-{high:{fmt}}h"


def _format_seconds(sec: Any) -> str:
    val = _nonneg_float(sec)
    if val is None:
        return "-"
    rounded_tenths = round(val, 1)
    if rounded_tenths < 10.0:
        return f"{_format_num(rounded_tenths)}s"
    total = round(val)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        mins, rem = divmod(total, 60)
        return f"{mins}m{rem:02d}s" if rem else f"{mins}m"
    hours, mins = divmod(round(total / 60), 60)
    return f"{hours}h{mins:02d}m" if mins else f"{hours}h"


def _format_wall_shell(wall: Any, shell: Any) -> str:
    w_str, s_str = _format_seconds(wall), _format_seconds(shell)
    return "-" if w_str == "-" and s_str == "-" else f"{w_str} / {s_str}"


def _format_telemetry(telemetry: Any) -> str:
    if not isinstance(telemetry, Mapping):
        return "-"
    base = _format_wall_shell(telemetry.get("median_wall_sec"), telemetry.get("median_shell_sec"))
    if base == "-":
        return "-"
    passed = _format_wall_shell(
        telemetry.get("passing_median_wall_sec"), telemetry.get("passing_median_shell_sec")
    )
    return f"{base} (pass {passed})" if passed != "-" and passed != base else base


def _format_eval_awareness_tag(triage: Mapping[str, Any]) -> str:
    aw = triage.get("eval_awareness")
    if not isinstance(aw, Mapping):
        return ""
    fails = _pos_int(aw.get("FAIL"), min_val=1)
    if fails is None:
        return ""
    total = sum(n for v in aw.values() if (n := _pos_int(v)) is not None)
    return f"aware={fails}/{total}" if total > 0 else f"aware={fails}"


def _format_triage(triage: Any) -> str:
    if not isinstance(triage, Mapping):
        return "-"
    fairness = str(triage.get("fairness_verdict") or triage.get("task_verdict") or "-")
    tags: list[str] = []
    cert = triage.get("zero_of_k_certified")
    if cert is True:
        tags.append("0/k cert")
    elif cert is False:
        tags.append("0/k uncert")
    if aware_tag := _format_eval_awareness_tag(triage):
        tags.append(aware_tag)
    return f"{fairness} ({', '.join(tags)})" if tags else fairness


def _format_hardening(hardening: Any) -> str:
    if not isinstance(hardening, Mapping):
        return "-"
    rounds = _pos_int(hardening.get("rounds"), min_val=1)
    if rounds is None:
        return "-"
    modes = _str_list(hardening.get("modes"))
    return f"{rounds} ({', '.join(modes)})" if modes else str(rounds)


def _format_metrics(metrics: Any, *, sep: str = ", ") -> str:
    if not isinstance(metrics, Mapping) or not metrics:
        return "-"
    parts = [
        f"{name}={format_metric_cell(entry)}"
        for name, entry in sorted(metrics.items())
        if isinstance(entry, Mapping)
    ]
    return sep.join(parts) if parts else "-"


def _format_triage_summary_part(triage: Mapping[str, int], tasks: int) -> str:
    triaged = triage["triaged"]
    details = [
        f"{label}={triage[key]}"
        for key, label in (
            ("fair", "FAIR"),
            ("unfair", "UNFAIR"),
            ("inconclusive", "INCONCLUSIVE"),
            ("zero_certified", "0/k cert"),
            ("zero_uncertified", "0/k uncert"),
            ("eval_aware_fails", "aware"),
        )
        if triage[key] > 0
    ]
    suffix = f" ({', '.join(details)})" if details else ""
    return f"triaged={triaged}/{tasks}{suffix}"


def _format_profile_summary_part(summary: Mapping[str, Any]) -> str:
    profile = summary.get("profile")
    profiles = summary.get("profiles") or {}
    if len(profiles) > 1:
        breakdown = ", ".join(f"{k}={v}" for k, v in profiles.items())
        return f"profile={profile} ({breakdown})" if profile else f"profiles: {breakdown}"
    return f"profile={profile}" if profile else ""


def _format_collection_summary(summary: Mapping[str, Any]) -> str:
    label = "Benchmark" if summary["kind"] == "benchmark" else "Factory bank"
    tasks = int(summary["tasks"])
    target = summary.get("target_count")
    count_str = (
        f"{tasks}/{target} tasks"
        if target is not None
        else f"{tasks} {'task' if tasks == 1 else 'tasks'}"
    )
    hardened, rounds = int(summary["hardened"]), int(summary["harden_rounds"])
    harden_suffix = f" ({rounds} {'round' if rounds == 1 else 'rounds'})" if hardened > 0 else ""
    parts = [
        f"{label} {summary['name']}: {count_str}",
        _format_profile_summary_part(summary),
        _format_triage_summary_part(summary["triage"], tasks),
        f"hardened={hardened}/{tasks}{harden_suffix}",
        f"metrics: {_format_metrics(summary['metrics'])}" if summary.get("metrics") else "",
    ]
    line = " | ".join(p for p in parts if p)
    escaped = _escape_markup(line)
    if condition := summary.get("condition"):
        return f"{escaped}\nCondition: {_escape_markup(str(condition))}"
    return escaped


def _format_writer(writer: Any) -> str:
    if not isinstance(writer, Mapping):
        return "-"
    return str(writer.get("alias") or writer.get("agent") or "-")


def _table_columns(rows: list[dict[str, Any]]) -> list[_Column]:
    lead_optional: tuple[tuple[bool, _Column], ...] = (
        (
            any(r.get("writer") is not None for r in rows),
            ("Writer", {"overflow": "fold"}, lambda r: _format_writer(r.get("writer"))),
        ),
        (
            any(r.get("profile") is not None for r in rows),
            ("Profile", {"overflow": "fold"}, lambda r: str(r.get("profile") or "-")),
        ),
        (
            any(r.get("triage") is not None for r in rows),
            ("Triage", {"overflow": "fold"}, lambda r: _format_triage(r.get("triage"))),
        ),
        (
            any(r.get("hardening") is not None for r in rows),
            (
                "Harden",
                {"justify": "right", "overflow": "fold"},
                lambda r: _format_hardening(r.get("hardening")),
            ),
        ),
    )
    tail_optional: tuple[tuple[bool, _Column], ...] = (
        (
            any(r.get("solver_telemetry") is not None for r in rows),
            (
                "Wall/shell",
                {"justify": "right", "overflow": "fold"},
                lambda r: _format_telemetry(r.get("solver_telemetry")),
            ),
        ),
        (
            any(bool(r.get("metrics")) for r in rows),
            (
                "Metrics",
                {"overflow": "fold"},
                lambda r: _format_metrics(r.get("metrics"), sep="\n"),
            ),
        ),
    )
    cols: list[_Column] = [("Task", {"no_wrap": True}, lambda r: str(r["task"]))]
    cols.extend(col for show, col in lead_optional if show)
    cols.append(
        (
            "Verification",
            {"overflow": "fold"},
            lambda r: _format_verification(r.get("verification")),
        )
    )
    cols.append(
        ("Solve rates", {"overflow": "fold"}, lambda r: _format_solve_rates(r.get("solve_rates")))
    )
    cols.extend(col for show, col in tail_optional if show)
    cols.append(
        (
            "Expert",
            {"justify": "right", "no_wrap": True},
            lambda r: _format_expert_hours(r.get("expert_time_estimate_hours")),
        )
    )
    human_kw: dict[str, Any] = (
        {"justify": "right", "no_wrap": True}
        if len(cols) <= 4
        else {"justify": "right", "overflow": "fold"}
    )
    cols.append(
        (
            "Human time (indicative)",
            human_kw,
            lambda r: _format_band(r["human_time_hours_indicative"]),
        )
    )
    return cols


def _render_table(rows: list[dict[str, Any]]) -> Table:
    cols = _table_columns(rows)
    table = Table(
        show_header=True,
        caption="Human time is an indicative 80% band (~2.4x), not a single estimate.",
    )
    for header, kw, _ in cols:
        table.add_column(header, **kw)
    for row in rows:
        table.add_row(*(fmt(row) for _, _, fmt in cols))
    return table


render_inspect_table = _render_table


@app.command(
    short_help="Summarize task metadata, triage, telemetry, and human-time bands offline."
)
def inspect(
    paths: Annotated[
        list[Path],
        Argument(help="Task directories, or benchmark/bank/dataset directories containing tasks."),
    ],
    as_json: Annotated[
        bool,
        Option("--json", help="Emit JSON instead of a table."),
    ] = False,
) -> None:
    """Inspect tasks or benchmark/bank directories offline without Docker or network.

    Reads task.toml, generation.json, and triage.json to report profile, triage
    fairness and 0/k certification, hardening rounds, verification checks, solve
    rates, median solver wall/shell time, custom metrics, and indicative
    human-time bands.
    """
    try:
        rows, summaries = _inspect_paths(paths)
    except (OSError, ValueError) as e:
        if as_json:
            _out.fail("inspect_error", str(e), "touchstone inspect --help", 1, as_json=True)
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    for summary in summaries:
        console.print(_format_collection_summary(summary), soft_wrap=True)
    if rows:
        console.print(_render_table(rows))
