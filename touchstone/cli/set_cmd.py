"""CLI command: `touchstone set RUN KEY=VALUE...` for live run adjustments."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from typer import Argument, Option

from ..capacity import parse_set_assignments, write_control
from ..runs import read_status, resolve_run_dir
from . import app
from . import output as _out


def _require_live_run(run_dir: Path, run_arg: Path, *, as_json: bool) -> None:
    next_cmd = f"touchstone status {run_arg} --json"
    try:
        status = read_status(run_dir)
    except FileNotFoundError as exc:
        _out.fail("run_not_found", str(exc), next_cmd, 1, as_json=as_json)
    except (OSError, ValueError) as exc:
        _out.fail("run_invalid", str(exc), next_cmd, 1, as_json=as_json)
    state = status.get("state")
    if state != "running":
        _out.fail(
            "run_not_running",
            f"Run at {run_dir} is not running (state: {state}).",
            next_cmd,
            1,
            as_json=as_json,
        )


def _parse_inputs(
    run: Path, settings: list[str], *, as_json: bool
) -> tuple[Path, dict[str, int]]:
    try:
        parsed = parse_set_assignments(settings)
    except ValueError as exc:
        _out.fail(
            "invalid_setting",
            str(exc),
            f"touchstone set {run} n_concurrent=4",
            1,
            as_json=as_json,
        )
    try:
        run_dir = resolve_run_dir(run)
    except FileNotFoundError as exc:
        _out.fail("run_not_found", str(exc), f"touchstone status {run} --json", 1, as_json=as_json)
    except (OSError, ValueError) as exc:
        _out.fail("run_invalid", str(exc), f"touchstone status {run} --json", 1, as_json=as_json)
    return run_dir, parsed


@app.command(name="set", short_help="Update live settings (such as n_concurrent) on a running run.")
def set_command(
    run: Annotated[
        Path,
        Argument(metavar="RUN", help="Run output directory, .touchstone/ folder, or run file."),
    ],
    settings: Annotated[
        list[str],
        Argument(metavar="KEY=VALUE", help="Live setting to apply (e.g. n_concurrent=8)."),
    ],
    as_json: Annotated[
        bool,
        Option("--json", help="Emit a single JSON object to stdout."),
    ] = False,
) -> None:
    """Write live control updates to a running run's .touchstone/control.json."""
    run_dir, parsed = _parse_inputs(run, settings, as_json=as_json)
    _require_live_run(run_dir, run, as_json=as_json)
    try:
        control_path = write_control(run_dir, n_concurrent=parsed["n_concurrent"])
    except (OSError, ValueError) as exc:
        _out.fail(
            "control_write_failed",
            str(exc),
            f"touchstone status {run} --json",
            1,
            as_json=as_json,
        )
    payload = {
        "ok": True,
        "run_dir": str(run_dir),
        "control_file": str(control_path),
        "n_concurrent": parsed["n_concurrent"],
    }
    if as_json:
        _out.emit(payload)
        return
    typer.echo(f"Updated {run_dir}: n_concurrent={parsed['n_concurrent']}")
