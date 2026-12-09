# SPDX-License-Identifier: Apache-2.0
"""CLI command: `touchstone inspect PATH...` (read-only, offline task summary)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.markup import escape as _escape_markup
from rich.table import Table
from typer import Argument, Option

from .. import human_time
from . import app
from .common import console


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


def discover_tasks(paths: list[Path]) -> list[Path]:
    """Resolve one or more task or dataset directories to an ordered list of tasks."""
    found: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        for task in _expand_path(path):
            resolved = task.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(task)
    if not found:
        raise ValueError("no tasks found (expected directories containing task.toml)")
    return found


def inspect_task(task: Path) -> dict[str, Any]:
    """Read task.toml [metadata] and compute the indicative human-time band offline."""
    toml_path = task / "task.toml"
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{toml_path} does not parse: {e}") from None
    raw_meta = cfg.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    _, low, high = human_time.estimate_hours(human_time.static_features(task))
    return {
        "task": task.resolve().name,
        "path": str(task),
        "verification": meta.get("verification"),
        "solve_rates": meta.get("solve_rates") or [],
        "expert_time_estimate_hours": meta.get("expert_time_estimate_hours"),
        "human_time_hours_indicative": {
            "low": round(low, 2),
            "high": round(high, 2),
        },
    }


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
    if key == "red_team" and isinstance(value, dict):
        return f"rt={value.get('status', '?')}"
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


def _render_table(rows: list[dict[str, Any]]) -> Table:
    table = Table(
        show_header=True,
        caption="Human time is an indicative 80% band (~2.4x), not a single estimate.",
    )
    table.add_column("Task", no_wrap=True)
    table.add_column("Verification", overflow="fold")
    table.add_column("Solve rates", overflow="fold")
    table.add_column("Expert", justify="right", no_wrap=True)
    table.add_column("Human time (indicative)", justify="right", no_wrap=True)
    for row in rows:
        table.add_row(
            row["task"],
            _format_verification(row["verification"]),
            _format_solve_rates(row["solve_rates"]),
            _format_expert_hours(row["expert_time_estimate_hours"]),
            _format_band(row["human_time_hours_indicative"]),
        )
    return table


@app.command(short_help="Summarize task metadata and indicative human-time bands offline.")
def inspect(
    paths: Annotated[
        list[Path],
        Argument(help="Task directories, or dataset directories containing tasks."),
    ],
    as_json: Annotated[
        bool,
        Option("--json", help="Emit JSON instead of a table."),
    ] = False,
) -> None:
    """Inspect tasks offline from task.toml metadata and static features.

    Reads verification checks, solve rates, expert_time_estimate_hours, and the
    indicative human-time band (low-high) without touching Docker or the network.
    """
    try:
        rows = [inspect_task(task) for task in discover_tasks(paths)]
    except (OSError, ValueError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
    else:
        console.print(_render_table(rows))
