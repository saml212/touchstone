"""CLI commands: `touchstone status`, `touchstone wait`, and `touchstone stop`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, NoReturn

from rich.console import Console
from rich.markup import escape as _escape_markup
from typer import Argument, Option

from ..runs import (
    RunAmbiguousError,
    read_status,
    resolve_run_dir,
    wait_for_change,
)
from ..runs import (
    stop as stop_run,
)
from . import app
from . import output as _out
from .common import console

_err_console = Console(stderr=True)


def _classify_error(exc: Exception, run: Path | None) -> tuple[str, str]:
    hint = f" {run}" if run is not None else ""
    if isinstance(exc, RunAmbiguousError):
        return "ambiguous_run", "touchstone status <out> --json"
    if isinstance(exc, FileNotFoundError):
        return "run_not_found", "touchstone init --questions --json"
    if isinstance(exc, ValueError):
        return "invalid_run", f"touchstone status{hint} --json"
    return "run_error", f"touchstone status{hint} --json"


def _handle_error(exc: Exception, *, as_json: bool, run: Path | None) -> NoReturn:
    message = str(exc) or type(exc).__name__
    if as_json:
        code, next_command = _classify_error(exc, run)
        _out.fail(code, message, next_command, 1, as_json=True)
    _err_console.print(f"[red]Error: {_escape_markup(message)}[/red]")
    raise SystemExit(1) from None


def _fmt_counts_map(data: Any) -> str:
    if not isinstance(data, Mapping):
        return ""
    return ", ".join(f"{k}={v}" for k, v in data.items())


def _fmt_models(models: Any) -> str:
    if not isinstance(models, Mapping):
        return ""
    parts: list[str] = []
    for alias, entry in models.items():
        if isinstance(entry, Mapping):
            pct = float(entry.get("rate", 0.0)) * 100.0
            parts.append(f"{alias}={entry.get('passes', 0)}/{entry.get('runs', 0)} ({pct:.0f}%)")
    return ", ".join(parts)


def _fmt_stalled_item(item: Any) -> str:
    if not isinstance(item, Mapping):
        return ""
    rnd = int(item.get("round", 0) or 0)
    stage = str(item.get("stage") or "work")
    label = f"{stage}:r{rnd}" if rnd > 0 else stage
    return f"{label} ({item.get('idle_sec', 0)}s idle)"


def _fmt_stalled(stalled: Any) -> str:
    if not isinstance(stalled, Sequence) or isinstance(stalled, str):
        return ""
    return ", ".join(text for item in stalled if (text := _fmt_stalled_item(item)))


def _fmt_dropped(dropped: Any) -> str:
    if not isinstance(dropped, Mapping):
        return ""
    total = int(dropped.get("total", 0) or 0)
    if total <= 0:
        return ""
    reasons = dropped.get("reasons")
    if isinstance(reasons, Mapping) and reasons:
        detail = ", ".join(f"{k}: {v}" for k, v in reasons.items())
        return f"{total} ({detail})"
    return str(total)


def _fmt_list(values: Any) -> str:
    if not isinstance(values, Sequence) or isinstance(values, str):
        return ""
    return ", ".join(str(v) for v in values)


def _fmt_str(value: Any) -> str:
    return str(value) if value else ""


def _header_line(data: Mapping[str, Any]) -> str:
    run_id = _escape_markup(str(data.get("run_id") or "-"))
    mode = _escape_markup(str(data.get("mode") or "run"))
    state = _escape_markup(str(data.get("state") or "unknown"))
    kept = data.get("kept", 0)
    goal = data.get("goal")
    frac = f"{kept}/{goal}" if isinstance(goal, int) else str(kept)
    attempted = data.get("attempted", 0)
    return f"[blue]Run {run_id}[/blue] ({mode}): {state} | kept={frac} attempted={attempted}"


def _wait_detail_line(data: Mapping[str, Any]) -> str:
    if "timed_out" not in data:
        return ""
    if data.get("changed"):
        return "changed"
    return "timed out" if data.get("timed_out") else "already finished"


def _fmt_kept_tasks(data: Mapping[str, Any]) -> str:
    return "" if data.get("state") == "running" else _fmt_list(data.get("kept_tasks"))


def _detail_lines(data: Mapping[str, Any]) -> list[str]:
    fields = (
        ("In progress", _fmt_counts_map(data.get("in_progress"))),
        ("Waiting", _fmt_counts_map(data.get("waiting"))),
        ("Stalled", _fmt_stalled(data.get("stalled"))),
        ("Models", _fmt_models(data.get("models"))),
        ("Dropped", _fmt_dropped(data.get("dropped"))),
        ("Kept tasks", _fmt_kept_tasks(data)),
        ("Containers removed", _fmt_list(data.get("containers_removed"))),
        ("Wait", _wait_detail_line(data)),
        ("Error", _fmt_str(data.get("error"))),
        ("Next", _fmt_str(data.get("next"))),
    )
    return [f"{label}: {value}" for label, value in fields if value]


def _print_human(data: Mapping[str, Any]) -> None:
    console.print(_header_line(data), soft_wrap=True)
    for line in _detail_lines(data):
        console.print(_escape_markup(line), soft_wrap=True)


def _render(data: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        _out.emit(data, compact=True)
        return
    _print_human(data)


@app.command(short_help="Show compact read-only progress for a Touchstone run.")
def status(
    run: Annotated[
        Path | None,
        Argument(help="Run directory, output directory, or run file (default: auto-detect)."),
    ] = None,
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one versioned JSON object to stdout."),
    ] = False,
) -> None:
    """Inspect a run's progress, kept tasks, model passes, drops, waits, and next step."""
    try:
        run_dir = resolve_run_dir(run)
        data = read_status(run_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        _handle_error(exc, as_json=as_json, run=run)
    _render(data, as_json=as_json)


@app.command(short_help="Wait for the next meaningful change in a run, or until timeout.")
def wait(
    run: Annotated[
        Path | None,
        Argument(help="Run directory, output directory, or run file (default: auto-detect)."),
    ] = None,
    timeout: Annotated[
        float,
        Option("--timeout", min=0.0, help="Maximum seconds to wait before returning."),
    ] = 300.0,
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one versioned JSON object to stdout."),
    ] = False,
) -> None:
    """Wait until run status changes meaningfully, the run terminates, or timeout expires."""
    try:
        run_dir = resolve_run_dir(run)
        data = wait_for_change(run_dir, timeout)
    except (OSError, ValueError, RuntimeError) as exc:
        _handle_error(exc, as_json=as_json, run=run)
    _render(data, as_json=as_json)


@app.command(short_help="Stop a running Touchstone run and clean up its child processes.")
def stop(
    run: Annotated[
        Path,
        Argument(help="Run directory, output directory, or run file to stop."),
    ],
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one versioned JSON object to stdout."),
    ] = False,
) -> None:
    """Stop a detached Touchstone run cleanly and reap any child processes or containers."""
    try:
        run_dir = resolve_run_dir(run)
        data = stop_run(run_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        _handle_error(exc, as_json=as_json, run=run)
    _render(data, as_json=as_json)
