"""Thin CLI commands: `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

from harbor.cli.utils import run_async
from pydantic import ValidationError
from rich.markup import escape as _escape_markup
from typer import Option

from .. import policy
from ..conditions import Condition, parse_band, parse_targets
from ..modes import (
    EngineOptions,
    EngineSummary,
    build_benchmark_report,
    render_results_table,
    run_engine,
    write_bank_index,
    write_benchmark_report,
)
from ..profiles import DEFAULT_PROFILE
from . import app
from . import common as _cli
from .common import console

_MODE_CONCURRENT = Annotated[
    int,
    Option(
        "--n-concurrent",
        min=1,
        help=(
            "Max concurrent Harbor trials across authoring, gating, and solvers "
            "(default: 4; separate verifier containers may briefly overlap during grading)."
        ),
    ),
]
_AUTHOR_CONCURRENT = Annotated[
    int | None,
    Option(
        "--author-concurrency",
        min=1,
        help="Max concurrent authoring runs (default: --n-concurrent).",
    ),
]
_MAX_TASKS = Annotated[
    int | None,
    Option("--max-tasks", min=1, help="Optional budget: max new candidate tasks to author."),
]
_MAX_MINUTES = Annotated[
    float | None,
    Option("--max-minutes", help="Optional time budget in minutes."),
]


def _log_event(message: str) -> None:
    escaped = _escape_markup(message)
    if message.startswith("Kept"):
        console.print(f"[blue]{escaped}[/blue]", soft_wrap=True)
    elif message.startswith(("Dropped", "No task written")):
        console.print(f"[red]{escaped}[/red]", soft_wrap=True)
    elif message.startswith("Ledger hit"):
        console.print(f"[cyan]{escaped}[/cyan]", soft_wrap=True)
    else:
        console.print(f"[yellow]{escaped}[/yellow]", soft_wrap=True)


def _run_with_runtime(
    base_opts: EngineOptions,
    *,
    backend: str | None,
    ledger: str | None,
    no_ledger: bool,
) -> EngineSummary:
    _cli.validate_drop_disposition(base_opts.failed_dir, base_opts.keep_on_drop)
    settings = _cli.load_cli_settings(
        backend=backend, env_type=base_opts.env_type, ledger=ledger, no_ledger=no_ledger
    )
    active_backend = _cli.prepare_backend(backend, base_opts.env_type, settings=settings)
    eff_env_type = _cli.effective_env_type(active_backend, base_opts.env_type)
    active_ledger = _cli.open_settings_ledger(settings)
    opts = replace(
        base_opts,
        env_type=eff_env_type,
        backend=active_backend,
        ledger=active_ledger,
        on_event=_log_event,
    )
    try:
        return run_async(run_engine(opts))
    finally:
        if active_ledger is not None:
            active_ledger.close()


def _print_factory_summary(summary: EngineSummary) -> None:
    console.print(
        f"[blue]Factory summary:[/blue] bank={_escape_markup(str(summary.out))} "
        f"total={summary.total_kept} added={summary.added_kept} attempted={summary.attempted} "
        f"dropped={summary.dropped_fence + summary.dropped_gate + summary.dropped_condition} "
        f"ledger_hits={summary.ledger_hits} stopped={summary.stopped_reason}",
        soft_wrap=True,
    )


@app.command(
    short_help="Build a calibrated Harbor benchmark across target models and a pass-rate band."
)
def benchmark(
    out: Annotated[Path, Option("-o", "--out", help="Output Harbor dataset directory.")],
    agent: _cli.AgentOption,
    target: _cli.TargetOption,
    band: Annotated[
        list[str],
        Option(
            "--band",
            metavar="SPEC",
            help="Pass-rate band (repeatable): MIN-MAX (overall) or ALIAS=MIN-MAX (per model).",
        ),
    ],
    count: Annotated[int, Option("--count", min=1, help="Target number of kept tasks to produce.")],
    env: _cli.EnvOption = None,
    model: _cli.ModelOption = None,
    src: _cli.FromOption = None,
    pack: _cli.PackOption = None,
    survey_file: _cli.SurveyFileOption = None,
    max_tasks: _MAX_TASKS = None,
    max_minutes: _MAX_MINUTES = None,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    concurrent: _MODE_CONCURRENT = 4,
    author_concurrency: _AUTHOR_CONCURRENT = None,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    stress: _cli.Stress = policy.STRESS,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: _cli.MaxWordsOption = policy.MAX_WORDS,
    profile: _cli.ProfileOption = DEFAULT_PROFILE,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
) -> None:
    """Concurrently author, fence, gate, and evaluate tasks until COUNT kept."""
    try:
        active_profile = _cli.resolve_profile(profile)
        targets = parse_targets(target)
        valid_aliases = {t.alias for t in targets}
        bands = [parse_band(raw, valid_aliases) for raw in band]
        condition = Condition.from_bands(bands, valid_aliases)
        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent=agent,
            model=model,
            targets=targets,
            condition=condition,
            evaluate_all_targets=True,
            target_kept=count,
            max_tasks=max_tasks,
            max_minutes=max_minutes,
            src=src,
            pack=pack,
            survey_file=survey_file,
            env_type=env_type,
            jobs_dir=jobs_dir,
            quiet=quiet,
            concurrent=concurrent,
            author_concurrency=author_concurrency,
            attempts=attempts,
            solver_k=solver_k,
            stress=stress,
            min_mutants=min_mutants,
            max_words=max_words,
            failed_dir=failed_dir,
            keep_on_drop=keep_on_drop,
            profile=active_profile,
        )
        summary = _run_with_runtime(opts, backend=backend, ledger=ledger, no_ledger=no_ledger)
        report = build_benchmark_report(
            out, targets, condition, target_count=count, profile=active_profile
        )
        json_path, md_path = write_benchmark_report(out, report)
        console.print(render_results_table(report))
        console.print(
            f"[blue]Report written:[/blue] {_escape_markup(str(json_path))} "
            f"and {_escape_markup(str(md_path))}",
            soft_wrap=True,
        )
        if report["achieved_count"] < count:
            console.print(
                f"[yellow]Stopped ({summary.stopped_reason}) with "
                f"{report['achieved_count']}/{count} tasks.[/yellow]"
            )
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None


@app.command(
    short_help="Continuously build tasks into a deduplicated bank matching a keep expression."
)
def factory(
    bank: Annotated[
        Path,
        Option("--bank", "-o", help="Bank directory for kept Harbor tasks and bank.json."),
    ],
    agent: _cli.AgentOption,
    target: _cli.TargetOption,
    when: Annotated[
        str,
        Option(
            "--when",
            "--condition",
            metavar="EXPR",
            help=(
                "Keep condition expression, e.g. 'fails(opus,3) and fails(neon,3)' "
                "(fails(m,n) = at least n failures out of k runs) or 'rate(opus) <= 0.34'."
            ),
        ),
    ],
    env: _cli.EnvOption = None,
    model: _cli.ModelOption = None,
    src: _cli.FromOption = None,
    pack: _cli.PackOption = None,
    survey_file: _cli.SurveyFileOption = None,
    max_tasks: _MAX_TASKS = None,
    max_kept: Annotated[
        int | None,
        Option("--max-kept", min=1, help="Optional budget: stop after adding N new tasks."),
    ] = None,
    max_minutes: _MAX_MINUTES = None,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    concurrent: _MODE_CONCURRENT = 4,
    author_concurrency: _AUTHOR_CONCURRENT = None,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    stress: _cli.Stress = policy.STRESS,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: _cli.MaxWordsOption = policy.MAX_WORDS,
    profile: _cli.ProfileOption = DEFAULT_PROFILE,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
) -> None:
    """Autonomously author, fence, gate, and evaluate tasks until stopped or a budget is met."""
    try:
        active_profile = _cli.resolve_profile(profile)
        targets = parse_targets(target)
        valid_aliases = {t.alias for t in targets}
        condition = Condition.parse(when, valid_aliases)
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent=agent,
            model=model,
            targets=targets,
            condition=condition,
            evaluate_all_targets=False,
            max_kept=max_kept,
            max_tasks=max_tasks,
            max_minutes=max_minutes,
            src=src,
            pack=pack,
            survey_file=survey_file,
            env_type=env_type,
            jobs_dir=jobs_dir,
            quiet=quiet,
            concurrent=concurrent,
            author_concurrency=author_concurrency,
            attempts=attempts,
            solver_k=solver_k,
            stress=stress,
            min_mutants=min_mutants,
            max_words=max_words,
            failed_dir=failed_dir,
            keep_on_drop=keep_on_drop,
            profile=active_profile,
        )
        summary = _run_with_runtime(opts, backend=backend, ledger=ledger, no_ledger=no_ledger)
        write_bank_index(bank, targets=targets, condition=condition, profile=active_profile)
        _print_factory_summary(summary)
        if summary.stopped_reason == "consecutive_solver_errors":
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
