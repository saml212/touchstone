"""Thin CLI commands: `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

from harbor.cli.utils import run_async
from harbor.models.trial.config import AgentConfig
from pydantic import ValidationError
from rich.markup import escape as _escape_markup
from typer import Option

from .. import policy
from ..capacity import parse_agent_limits, parse_concurrent
from ..conditions import Condition, parse_band, parse_scouts, parse_targets
from ..modes import (
    EngineOptions,
    EngineSummary,
    build_benchmark_report,
    render_results_table,
    render_writers_table,
    run_engine,
    validate_engine_options,
    write_bank_index,
    write_benchmark_report,
)
from ..profiles import DEFAULT_PROFILE
from ..writers import format_writer_summary_line, resolve_authors
from . import app
from . import common as _cli
from .common import console

_OPTIONAL_AGENT = Annotated[
    str | None,
    Option(
        "-a",
        "--agent",
        help=(
            "Authoring agent name, alias, or module.path:ClassName "
            "(optional with --from-tasks unless --harden-rounds > 0)."
        ),
    ),
]
_FROM_TASKS = Annotated[
    list[Path] | None,
    Option(
        "--from-tasks",
        metavar="DIR",
        help=(
            "Curate existing Harbor tasks from DIR (repeatable; skips survey, author, "
            "and fence; mutually exclusive with -e/--env)."
        ),
    ),
]
_MODE_CONCURRENT = Annotated[
    str | None,
    Option(
        "--n-concurrent",
        metavar="N|auto",
        help=(
            "Max concurrent Harbor trials across authoring, gating, and solvers "
            "(positive integer or 'auto'; default: 4, lowered if local Docker cannot hold 4)."
        ),
    ),
]
_LIMIT_OPTION = Annotated[
    list[str] | None,
    Option(
        "--limit",
        metavar="AGENT[:MODEL]=N",
        help=(
            "Cap concurrent trials for one agent or agent:model (repeatable, "
            "e.g. --limit claude-code=2 or --limit codex:openai/gpt-6.2-astra=1)."
        ),
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_AUTHOR_CONCURRENT = Annotated[
    int | None,
    Option(
        "--author-concurrency",
        min=1,
        help="Max concurrent authoring runs (default: --n-concurrent).",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_MAX_TASKS = Annotated[
    int | None,
    Option(
        "--max-tasks",
        min=1,
        help="Optional budget: max candidate tasks to author or curate.",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_MAX_MINUTES = Annotated[
    float | None,
    Option(
        "--max-minutes",
        help="Optional time budget in minutes.",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_SHORT_CIRCUIT = Annotated[
    bool,
    Option(
        "--short-circuit",
        help=(
            "Evaluate targets round-by-round and stop remaining rounds/targets as soon as "
            "the keep condition is decided (benchmark still finishes full runs on kept tasks)."
        ),
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_MODE_FAST_KILL_SEC = Annotated[
    float | None,
    Option(
        "--fast-kill-sec",
        min=0.0,
        help=(
            "Optional fast-kill: drop on 2/2 clean passes by any target each faster than "
            "this many seconds (0 or omitted disables)."
        ),
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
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


def _mode_preflight_agents(opts: EngineOptions) -> list[tuple[str, AgentConfig]]:
    agents: list[tuple[str, AgentConfig]] = []
    writers = resolve_authors(opts.authors, opts.agent, opts.model, required=False)
    for writer in writers:
        role = f"author '{writer.alias}'" if len(writers) > 1 else "author"
        agents.append((role, writer.agent_config()))
    for scout in opts.scouts:
        agents.append((f"scout '{scout.alias}'", scout.agent_config()))
    for target in opts.targets:
        agents.append((f"target '{target.alias}'", target.agent_config()))
    if opts.triage is not None:
        agents.append(("triage", opts.triage))
    return agents


def _run_with_runtime(
    base_opts: EngineOptions,
    *,
    backend: str | None,
    ledger: str | None,
    no_ledger: bool,
    skip_cred_check: bool = False,
) -> EngineSummary:
    validate_engine_options(base_opts)
    _cli.preflight_agent_credentials(_mode_preflight_agents(base_opts), skip=skip_cred_check)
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
    dropped = (
        summary.dropped_fence
        + summary.dropped_gate
        + summary.dropped_condition
        + summary.dropped_triage
    )
    console.print(
        f"[blue]Factory summary:[/blue] bank={_escape_markup(str(summary.out))} "
        f"total={summary.total_kept} added={summary.added_kept} attempted={summary.attempted} "
        f"dropped={dropped} "
        f"ledger_hits={summary.ledger_hits} stopped={summary.stopped_reason}",
        soft_wrap=True,
    )
    if line := format_writer_summary_line(summary.writer_stats):
        console.print(f"[blue]{_escape_markup(line)}[/blue]", soft_wrap=True)


@app.command(
    short_help="Build a calibrated Harbor benchmark across target models and a pass-rate band."
)
def benchmark(
    out: Annotated[Path, Option("-o", "--out", help="Output Harbor dataset directory.")],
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
    from_tasks: _FROM_TASKS = None,
    author: _cli.AuthorOption = None,
    agent: _OPTIONAL_AGENT = None,
    model: _cli.ModelOption = None,
    survey_file: _cli.SurveyFileOption = None,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    concurrent: _MODE_CONCURRENT = None,
    limit: _LIMIT_OPTION = None,
    profile: _cli.ProfileOption = DEFAULT_PROFILE,
    pack: _cli.PackOption = None,
    max_tasks: _MAX_TASKS = None,
    max_minutes: _MAX_MINUTES = None,
    author_concurrency: _AUTHOR_CONCURRENT = None,
    author_timeout: _cli.AuthorTimeoutOption = None,
    scout: _cli.ScoutOption = None,
    harden_rounds: _cli.HardenRoundsOption = policy.HARDEN_ROUNDS,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    probe_first: _cli.ProbeFirstOption = False,
    short_circuit: _SHORT_CIRCUIT = False,
    fast_kill_sec: _MODE_FAST_KILL_SEC = None,
    require_zero_audit: _cli.RequireZeroAuditOption = True,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    stress: _cli.Stress = policy.STRESS,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: _cli.MaxWordsOption = policy.MAX_WORDS,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    src: _cli.FromOption = None,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    skip_cred_check: _cli.SkipCredCheckOption = False,
) -> None:
    """Concurrently author (or curate via --from-tasks), gate, and evaluate until COUNT kept."""
    try:
        active_profile = _cli.resolve_profile(profile)
        triage = _cli.resolve_triage(triage_agent, triage_model)
        scouts = parse_scouts(scout)
        writers = resolve_authors(author, agent, model, required=False)
        targets = parse_targets(target)
        valid_aliases = {t.alias for t in targets}
        bands = [parse_band(raw, valid_aliases) for raw in band]
        condition = Condition.from_bands(bands, valid_aliases)
        concurrent_val, concurrent_explicit = parse_concurrent(concurrent)
        agent_limits = parse_agent_limits(limit or ())
        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent=None if author else agent,
            model=None if author else model,
            authors=writers if author else (),
            from_tasks=tuple(from_tasks or ()),
            targets=targets,
            condition=condition,
            scouts=scouts,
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
            concurrent=concurrent_val,
            concurrent_explicit=concurrent_explicit,
            agent_limits=agent_limits,
            author_concurrency=author_concurrency,
            author_timeout=author_timeout,
            attempts=attempts,
            solver_k=solver_k,
            stress=stress,
            min_mutants=min_mutants,
            max_words=max_words,
            failed_dir=failed_dir,
            keep_on_drop=keep_on_drop,
            probe_first=probe_first,
            short_circuit=short_circuit,
            fast_kill_sec=fast_kill_sec,
            profile=active_profile,
            triage=triage,
            require_zero_audit=require_zero_audit,
            harden_rounds=harden_rounds,
        )
        summary = _run_with_runtime(
            opts,
            backend=backend,
            ledger=ledger,
            no_ledger=no_ledger,
            skip_cred_check=skip_cred_check,
        )
        report = build_benchmark_report(
            out,
            targets,
            condition,
            target_count=count,
            profile=active_profile,
            writers=writers,
            writer_stats=summary.writer_stats,
        )
        json_path, md_path = write_benchmark_report(out, report)
        console.print(render_results_table(report))
        if (writers_table := render_writers_table(report)) is not None:
            console.print(writers_table)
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
    target: _cli.TargetOption,
    when: Annotated[
        str,
        Option(
            "--when",
            "--condition",
            metavar="EXPR",
            help=(
                "Keep condition expression, e.g. 'fails(a,3) and fails(b,3)' "
                "(fails(m,n) = at least n failures out of k runs) or 'rate(a) <= 0.34'."
            ),
        ),
    ],
    env: _cli.EnvOption = None,
    from_tasks: _FROM_TASKS = None,
    author: _cli.AuthorOption = None,
    agent: _OPTIONAL_AGENT = None,
    model: _cli.ModelOption = None,
    survey_file: _cli.SurveyFileOption = None,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    concurrent: _MODE_CONCURRENT = None,
    limit: _LIMIT_OPTION = None,
    profile: _cli.ProfileOption = DEFAULT_PROFILE,
    pack: _cli.PackOption = None,
    max_tasks: _MAX_TASKS = None,
    max_kept: Annotated[
        int | None,
        Option(
            "--max-kept",
            min=1,
            help="Optional budget: stop after adding N new tasks.",
            rich_help_panel=_cli.ADVANCED_PANEL,
        ),
    ] = None,
    max_minutes: _MAX_MINUTES = None,
    author_concurrency: _AUTHOR_CONCURRENT = None,
    author_timeout: _cli.AuthorTimeoutOption = None,
    scout: _cli.ScoutOption = None,
    harden_rounds: _cli.HardenRoundsOption = policy.HARDEN_ROUNDS,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    probe_first: _cli.ProbeFirstOption = False,
    short_circuit: _SHORT_CIRCUIT = False,
    fast_kill_sec: _MODE_FAST_KILL_SEC = None,
    require_zero_audit: _cli.RequireZeroAuditOption = True,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    stress: _cli.Stress = policy.STRESS,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: _cli.MaxWordsOption = policy.MAX_WORDS,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    src: _cli.FromOption = None,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    skip_cred_check: _cli.SkipCredCheckOption = False,
) -> None:
    """Autonomously author (or curate via --from-tasks), gate, and evaluate into a bank."""
    try:
        active_profile = _cli.resolve_profile(profile)
        triage = _cli.resolve_triage(triage_agent, triage_model)
        scouts = parse_scouts(scout)
        writers = resolve_authors(author, agent, model, required=False)
        targets = parse_targets(target)
        valid_aliases = {t.alias for t in targets}
        condition = Condition.parse(when, valid_aliases)
        concurrent_val, concurrent_explicit = parse_concurrent(concurrent)
        agent_limits = parse_agent_limits(limit or ())
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent=None if author else agent,
            model=None if author else model,
            authors=writers if author else (),
            from_tasks=tuple(from_tasks or ()),
            targets=targets,
            condition=condition,
            scouts=scouts,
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
            concurrent=concurrent_val,
            concurrent_explicit=concurrent_explicit,
            agent_limits=agent_limits,
            author_concurrency=author_concurrency,
            author_timeout=author_timeout,
            attempts=attempts,
            solver_k=solver_k,
            stress=stress,
            min_mutants=min_mutants,
            max_words=max_words,
            failed_dir=failed_dir,
            keep_on_drop=keep_on_drop,
            probe_first=probe_first,
            short_circuit=short_circuit,
            fast_kill_sec=fast_kill_sec,
            profile=active_profile,
            triage=triage,
            require_zero_audit=require_zero_audit,
            harden_rounds=harden_rounds,
        )
        summary = _run_with_runtime(
            opts,
            backend=backend,
            ledger=ledger,
            no_ledger=no_ledger,
            skip_cred_check=skip_cred_check,
        )
        write_bank_index(
            bank,
            targets=targets,
            condition=condition,
            profile=active_profile,
            writers=writers,
            writer_stats=summary.writer_stats,
        )
        _print_factory_summary(summary)
        if summary.stopped_reason in ("consecutive_solver_errors", "consecutive_triage_errors"):
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
