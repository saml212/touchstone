"""CLI command: `touchstone run [FILE]` (dry-run preview, foreground run, and detach hook)."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from harbor.cli.utils import run_async
from pydantic import ValidationError
from rich.console import Console
from typer import Argument, Option

from ..modes import (
    EngineOptions,
    EngineSummary,
    build_benchmark_report,
    render_results_table,
    run_engine,
    validate_engine_options,
    write_bank_index,
    write_benchmark_report,
)
from ..runfile import RUNFILE_NAME, RunPlan, load_run_file
from ..runs import PROGRESS_FILE, claim_foreground_run, start_detached
from . import app
from . import common as _cli
from . import output as _out
from .modes import _mode_preflight_agents


def _load_validated_plan(run_file: Path, *, as_json: bool) -> tuple[RunPlan, EngineOptions]:
    try:
        plan = load_run_file(run_file)
        opts = plan.engine_options()
        validate_engine_options(opts)
    except (OSError, ValueError, ValidationError) as exc:
        _out.fail(
            "invalid_run_file",
            str(exc),
            "touchstone init --questions --json",
            1,
            as_json=as_json,
        )
    return plan, opts


def _format_agent_line(entry: Mapping[str, Any]) -> str:
    harness = entry["harness"]
    model = f":{entry['model']}" if entry.get("model") else ""
    status = "ok" if entry.get("credentials_present") else "missing credentials"
    return f"{harness}{model} [{entry['account']}; {status}]"


def _print_limits_plain(limits: Mapping[str, Any], agent_limits: Any = None) -> None:
    parts = [f"{k}={v}" for k, v in limits.items() if v is not None]
    sys.stdout.write(f"Limits: {', '.join(parts) if parts else 'none'}\n")
    if agent_limits:
        sys.stdout.write(f"Agent limits: {', '.join(str(x) for x in agent_limits)}\n")


def _print_plan_plain(summary: Mapping[str, Any], next_command: str) -> None:
    sys.stdout.write(
        f"Plan: {summary['mode']} -> {summary['out']} "
        f"(backend={summary['backend']}, concurrent={summary['concurrent']}, "
        f"profile={summary['profile']})\n"
    )
    sys.stdout.write(f"Keep rule: {summary['keep_rule']['plain']}\n")
    _print_limits_plain(summary["limits"], summary.get("agent_limits"))
    writers = summary["writers"]
    writer_text = (
        ", ".join(_format_agent_line(w) for w in writers) if writers else "none (curating)"
    )
    sys.stdout.write(f"Writers: {writer_text}\n")
    sys.stdout.write("Solvers:\n")
    for s in summary["solvers"]:
        sys.stdout.write(f"  - {s['alias']} ({s['runs_per_task']}x): {_format_agent_line(s)}\n")
    if scouts := summary.get("scouts"):
        sys.stdout.write("Scouts:\n")
        for s in scouts:
            sys.stdout.write(f"  - {s['alias']} (1x/round): {_format_agent_line(s)}\n")
    triage = summary["triage"]
    triage_text = _format_agent_line(triage) if triage else "disabled"
    sys.stdout.write(f"Triage: {triage_text}\n")
    sys.stdout.write(f"Next: {next_command}\n")
    sys.stdout.flush()


def _handle_dry_run(plan: RunPlan, run_file: Path, *, as_json: bool) -> None:
    try:
        summary = plan.plan_summary(run_file=run_file)
    except (OSError, ValueError) as exc:
        _out.fail("config_error", str(exc), "touchstone check --json", 1, as_json=as_json)
    next_cmd = (
        f"touchstone run {run_file} --detach --json" if as_json else f"touchstone run {run_file}"
    )
    if as_json:
        _out.emit({"ok": True, "dry_run": True, **summary, "next_command": next_cmd})
    else:
        _print_plan_plain(summary, next_cmd)


def _handle_detach(run_file: Path, base_opts: EngineOptions, *, as_json: bool) -> None:
    try:
        _cli.preflight_agent_credentials(_mode_preflight_agents(base_opts))
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        _out.fail("missing_credentials", str(exc), "touchstone check --json", 1, as_json=as_json)
    try:
        started = dict(start_detached(run_file))
    except (OSError, ValueError, RuntimeError) as exc:
        _out.fail("run_error", str(exc), f"touchstone run {run_file}", 1, as_json=as_json)
    if as_json:
        _out.emit({"ok": True, **started})
        return
    run_id = started.get("run_id", "")
    run_dir = started.get("run_dir", "")
    next_cmd = started.get("status_command") or started.get("next_command") or ""
    sys.stdout.write(f"Started detached run {run_id} ({run_dir})\n")
    if next_cmd:
        sys.stdout.write(f"Next: {next_cmd}\n")
    sys.stdout.flush()


def _summary_payload(plan: RunPlan, summary: EngineSummary) -> dict[str, Any]:
    return {
        "mode": summary.mode,
        "out": str(summary.out),
        "run_dir": str(plan.run_dir),
        "existing_kept": summary.existing_kept,
        "added_kept": summary.added_kept,
        "total_kept": summary.total_kept,
        "attempted": summary.attempted,
        "dropped": {
            "fence": summary.dropped_fence,
            "gate": summary.dropped_gate,
            "condition": summary.dropped_condition,
            "triage": summary.dropped_triage,
        },
        "skipped_duplicate": summary.skipped_duplicate,
        "ledger_hits": summary.ledger_hits,
        "busy_skips": summary.busy_skips,
        "solver_errors": summary.solver_errors,
        "harden_rounds_run": summary.harden_rounds_run,
        "kept_after_harden": summary.kept_after_harden,
        "stopped_reason": summary.stopped_reason,
        "kept_tasks": [str(p) for p in summary.kept_tasks],
    }


def _execute_foreground(plan: RunPlan, base_opts: EngineOptions, *, as_json: bool) -> EngineSummary:
    try:
        _cli.preflight_agent_credentials(_mode_preflight_agents(base_opts))
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        _out.fail(
            "missing_credentials",
            str(exc),
            "touchstone check --json",
            1,
            as_json=as_json,
        )
    try:
        settings = _cli.load_cli_settings(
            backend=plan.backend,
            env_type=base_opts.env_type,
            ledger=plan.ledger,
            no_ledger=False,
        )
        active_backend = _cli.prepare_backend(plan.backend, base_opts.env_type, settings=settings)
        active_ledger = _cli.open_settings_ledger(settings)
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        _out.fail("backend_error", str(exc), "touchstone check --json", 1, as_json=as_json)

    eff_env_type = _cli.effective_env_type(active_backend, base_opts.env_type)
    runtime_opts = replace(
        base_opts,
        env_type=eff_env_type,
        backend=active_backend,
        ledger=active_ledger,
        quiet=True if as_json else base_opts.quiet,
        on_event=_out.log,
        progress_file=plan.run_dir / PROGRESS_FILE,
    )
    try:
        with claim_foreground_run(plan.run_dir):
            return run_async(run_engine(runtime_opts))
    except RuntimeError as exc:
        if "already active" in str(exc):
            _out.fail(
                "run_already_running",
                str(exc),
                f"touchstone status {plan.out} --json",
                1,
                as_json=as_json,
            )
        _out.fail("run_error", str(exc), "touchstone check --json", 1, as_json=as_json)
    except (OSError, ValueError, ValidationError) as exc:
        _out.fail("run_error", str(exc), "touchstone check --json", 1, as_json=as_json)
    finally:
        if active_ledger is not None:
            active_ledger.close()


def _finish_benchmark(
    plan: RunPlan,
    opts: EngineOptions,
    summary: EngineSummary,
    run_file: Path,
    *,
    as_json: bool,
) -> None:
    assert plan.count is not None
    report = build_benchmark_report(
        plan.out, opts.targets, opts.condition, target_count=plan.count, profile=opts.profile
    )
    json_path, md_path = write_benchmark_report(plan.out, report)
    payload = {
        **_summary_payload(plan, summary),
        "target_count": plan.count,
        "achieved_count": report["achieved_count"],
        "report_json": str(json_path),
        "report_md": str(md_path),
        "models": report.get("models", {}),
    }
    if report["achieved_count"] < plan.count:
        msg = (
            f"Stopped ({summary.stopped_reason}) with "
            f"{report['achieved_count']}/{plan.count} tasks."
        )
        _out.fail(
            "goal_not_met",
            msg,
            f"touchstone run {run_file} --detach --json"
            if as_json
            else f"touchstone run {run_file}",
            1,
            as_json=as_json,
            details=payload,
        )
    if as_json:
        _out.emit({"ok": True, **payload, "next_command": f"touchstone inspect {plan.out} --json"})
        return
    Console().print(render_results_table(report))
    sys.stdout.write(f"Report written: {json_path} and {md_path}\n")
    sys.stdout.flush()


def _finish_factory(
    plan: RunPlan,
    opts: EngineOptions,
    summary: EngineSummary,
    *,
    as_json: bool,
) -> None:
    bank_path = write_bank_index(
        plan.out, targets=opts.targets, condition=opts.condition, profile=opts.profile
    )
    payload = {**_summary_payload(plan, summary), "bank_json": str(bank_path)}
    if summary.stopped_reason == "consecutive_solver_errors":
        _out.fail(
            "run_error",
            "Factory stopped after consecutive solver errors.",
            "touchstone check --json",
            1,
            as_json=as_json,
            details=payload,
        )
    if as_json:
        _out.emit({"ok": True, **payload, "next_command": f"touchstone inspect {plan.out} --json"})
        return
    dropped = sum(payload["dropped"].values())
    sys.stdout.write(
        f"Factory summary: bank={plan.out} total={summary.total_kept} "
        f"added={summary.added_kept} attempted={summary.attempted} "
        f"dropped={dropped} stopped={summary.stopped_reason}\n"
    )
    sys.stdout.flush()


@app.command(short_help="Preview or execute a touchstone-run.toml plan.")
def run(
    run_file: Annotated[
        Path,
        Argument(help="Path to touchstone-run.toml."),
    ] = Path(RUNFILE_NAME),
    dry_run: Annotated[
        bool,
        Option("--dry-run", help="Print the resolved plan without starting jobs."),
    ] = False,
    detach: Annotated[
        bool,
        Option("--detach", help="Start the run in the background and return at once."),
    ] = False,
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one JSON object to stdout; logs go to stderr."),
    ] = False,
) -> None:
    """Run a touchstone-run.toml plan in the foreground, or preview it with --dry-run."""
    if dry_run and detach:
        _out.fail(
            "validation_error",
            "Pass either --dry-run or --detach, not both.",
            f"touchstone run {run_file} --dry-run --json",
            1,
            as_json=as_json,
        )
    plan, opts = _load_validated_plan(run_file, as_json=as_json)
    if dry_run:
        _handle_dry_run(plan, run_file, as_json=as_json)
        return
    if detach:
        _handle_detach(run_file, opts, as_json=as_json)
        return
    summary = _execute_foreground(plan, opts, as_json=as_json)
    if plan.mode == "benchmark":
        _finish_benchmark(plan, opts, summary, run_file, as_json=as_json)
    else:
        _finish_factory(plan, opts, summary, as_json=as_json)
