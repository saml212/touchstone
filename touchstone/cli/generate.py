# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generate and gate CLI commands for Touchstone.
"""CLI commands: `touchstone generate` and `touchstone gate`."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from harbor.cli.utils import run_async
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from pydantic import ValidationError
from rich.markup import escape as _escape_markup
from typer import Argument, Option

from .. import author as _author
from .. import fence as _fence
from .. import gate as _gate
from .. import policy
from .. import survey as _survey
from ..backends import Backend
from ..gate.record import move_failed
from ..harness import material_hashes
from ..packs import load_pack, resolve_env
from . import app
from .common import (
    AgentOption,
    AttemptsOption,
    BackendOption,
    ConcurrentOption,
    EnvOption,
    EnvTypeOption,
    FailedDirOption,
    FastKillSec,
    FromOption,
    GateConcurrentOption,
    JobsDirOption,
    KeepOnDropOption,
    LedgerOption,
    MaxPassRate,
    MinMutantsOption,
    ModelOption,
    NoLedgerOption,
    NoSolver,
    PackOption,
    ProbeFirstOption,
    QuietOption,
    RedTeamOption,
    SolverAgent,
    SolverK,
    SolverModel,
    Stress,
    console,
    effective_env_type,
    load_cli_settings,
    open_settings_ledger,
    prepare_backend,
    resolve_red_team,
    resolve_solver,
    validate_drop_disposition,
)
from .ledger_generate import run_generate_with_ledger

RULE_LABEL = "Rule (for your test; see when it may appear in instruction.md)"
REQUEST_LABEL = "Assigned request (all that instruction.md says about the job)"
EVIDENCE_LABEL = "Evidence (where the student finds the rest; check it is there)"
LABELS = {"request": REQUEST_LABEL, "rule": RULE_LABEL, "evidence": EVIDENCE_LABEL}

_GATE_HELP = """\
Verify tasks and keep only those that pass every gate rule (see docs/gate.md).

\b
Keep rules (every applicable check must pass):
  - Pre-checks (local, before any container): vendored --pack libraries match
    tools/<name>.sha256, any --pack lint rules (lint/ or lint.py) report no
    findings, solution/solve.sh exists and is non-empty, and
    solution/wrong.sh (if present) is non-empty.
  - Controls (--attempts runs): oracle exits 0 and scores 1, nop scores 0,
    nothing raises.
  - Wrong attempt (solution/wrong.sh, if present): exits 0 and scores 0.
  - Generic cheat (cheat.sh): scores 0.
  - Mutants (solution/mutants/*.sh, if present): none > 0, and at least
    --min-mutants (default 8) run to the end and score 0.
  - Alternate (solution/alternate.sh, if present): distinct, exits 0, scores 1.
  - Stress (--stress runs, CLI default 10): reference scores 1 every run.
  - Red-team (opt-in --red-team AGENT[:MODEL]): runs after model-free probes
    with an adversarial prompt; any task it passes (> 0) is dropped. Crashed
    or ungraded trials are recorded without dropping the task.
  - Solver (explicit --solver-agent / \\[gate] / TOUCHSTONE_SOLVER_AGENT, or
    --no-solver): runs sequentially up to --solver-k times, early-stopping on
    2/2 clean passes under --fast-kill-sec (default 1500s) or passes exceeding
    floor(solver_k * --max-pass-rate) (default 0.34); fails closed on errors.

With --probe-first, the solver runs before mutants, alternate.sh, stress, and
red-team. Failed task directories are deleted unless --keep-on-drop or
--failed-dir DIR is given (pass at most one).
"""


def _ledger_note(verdict: dict[str, Any]) -> str:
    if verdict.get("ledger_hit"):
        return " (ledger hit)"
    stages = verdict.get("ledger_hit_stages")
    if stages:
        return f" (ledger hit: {', '.join(stages)})"
    return ""


def _format_verdict(task: Path, verdict: dict[str, Any]) -> str:
    note = _ledger_note(verdict)
    if verdict["kept"]:
        return f"[blue]Kept{note}:[/blue] {_escape_markup(str(task))}"
    if verdict.get("busy"):
        return (
            f"[yellow]Skipped (busy):[/yellow] {_escape_markup(task.name)}: "
            f"{_escape_markup(str(verdict['reason']))}"
        )
    details = [
        *(f"job: {verdict['job']}" for _ in (1,) if verdict.get("job")),
        *(f"moved to {verdict['moved_to']}" for _ in (1,) if verdict.get("moved_to")),
    ]
    suffix = f" ({'; '.join(details)})" if details else ""
    name = _escape_markup(task.name)
    reason = _escape_markup(str(verdict["reason"]))
    return f"[red]Dropped{note}:[/red] {name}: {reason}{_escape_markup(suffix)}"


def _report(verdicts: dict[Path, dict[str, Any]]) -> None:
    for task, verdict in verdicts.items():
        console.print(_format_verdict(task, verdict), soft_wrap=True)
    all_busy = bool(verdicts) and all(v.get("busy") for v in verdicts.values())
    if not all_busy and not any(v["kept"] for v in verdicts.values()):
        raise SystemExit(1)


def _addendum(job: dict[str, Any], shape: str, internals: list[str]) -> str:
    lines = [f"Assigned job: {job['name']}: {job['description']}"]
    for key, label in LABELS.items():
        value = job.get(key)
        if isinstance(value, str) and value.strip():
            lines.append(f"{label}: {value.strip()}")
    lines += [f"Shape: {shape}", f"Internals: {', '.join(internals) or 'none'}"]
    return "\n".join(lines)


def _build_addenda(plan: dict[str, Any], n: int | None) -> list[str]:
    jobs, internals, shape = plan["jobs"], plan["internals"], plan["shape"]
    count = n or len(jobs)
    return [_addendum(job, shape, internals) for job in (jobs * count)[:count]]


@dataclass(frozen=True)
class GenerateOptions:
    """Settings for one `touchstone generate` run."""

    env: Path | None
    out: Path
    agent: str
    model: str | None = None
    src: Path | None = None
    n: int | None = None
    env_type: EnvironmentType | None = None
    jobs_dir: Path | None = None
    quiet: bool = False
    concurrent: int | None = None
    attempts: int = policy.ATTEMPTS
    solver: AgentConfig | None = None
    solver_k: int = policy.SOLVER_K
    max_pass_rate: float = policy.MAX_PASS_RATE
    fast_kill_sec: float | None = policy.FAST_KILL_SEC
    survey_file: Path | None = None
    stress: int = policy.STRESS
    pack: Path | None = None
    probe_first: bool = False
    keep_on_drop: bool = False
    red_team: AgentConfig | None = None
    no_gate: bool = False
    failed_dir: Path | None = None
    min_mutants: int = policy.MIN_MUTANTS
    max_words: int = policy.MAX_WORDS
    backend: str | None = None
    ledger: str | None = None
    no_ledger: bool = False


def _dispose_fenced_failure(
    task: Path, failed_dir: Path | None, keep_on_drop: bool = False
) -> str:
    if keep_on_drop:
        return ""
    if failed_dir is None:
        shutil.rmtree(task)
        return ""
    return f" (moved to {move_failed(task, failed_dir)})"


def _collect_and_fence_one(
    one: Path,
    opts: GenerateOptions,
    internals: list[str],
    is_service: bool,
) -> Path | None:
    task = None
    try:
        (task,) = _author.collect([one], opts.out, opts.src)
        _fence.fence(task, internals, is_service, max_words=opts.max_words)
        return task
    except ValueError as e:
        moved = (
            _dispose_fenced_failure(task, opts.failed_dir, opts.keep_on_drop)
            if task is not None
            else ""
        )
        console.print(
            f"[red]Dropped:[/red] {_escape_markup(one.name)}: "
            f"{_escape_markup(str(e))}{_escape_markup(moved)}"
        )
        return None


def _collect_and_fence(
    produced: list[Path],
    opts: GenerateOptions,
    internals: list[str],
    is_service: bool,
) -> list[Path]:
    tasks = [
        task
        for one in produced
        if (task := _collect_and_fence_one(one, opts, internals, is_service)) is not None
    ]
    if not tasks:
        raise SystemExit(1)
    return tasks


async def _load_or_run_survey(
    resolved_env: Path,
    opts: GenerateOptions,
    eff_env_type: EnvironmentType,
    active_backend: Backend,
) -> tuple[dict[str, Any], Path]:
    if opts.survey_file is not None:
        return _survey.load_survey(opts.survey_file), opts.survey_file
    return await _survey.survey(
        resolved_env,
        opts.agent,
        opts.model,
        opts.src,
        eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        pack=opts.pack,
        backend=active_backend,
    )


def _write_ungated(tasks: list[Path], record: dict[str, Any]) -> None:
    for task in tasks:
        (task / "generation.json").write_text(json.dumps(record, indent=2))
        console.print(f"[blue]Written (ungated):[/blue] {task}")


async def _run_generate_direct(
    opts: GenerateOptions,
    loaded_pack: Any,
    resolved_env: Path,
    eff_env_type: EnvironmentType,
    active_backend: Backend,
) -> None:
    plan, survey_job = await _load_or_run_survey(
        resolved_env, opts, eff_env_type, active_backend
    )
    addenda = _build_addenda(plan, opts.n)
    produced, author_job = await _author.author(
        resolved_env,
        opts.agent,
        opts.model,
        opts.src,
        addenda,
        eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        opts.concurrent,
        pack=opts.pack,
        min_mutants=opts.min_mutants,
        backend=active_backend,
    )
    if not produced:
        console.print(f"[red]No task written (job: {author_job})[/red]")
        raise SystemExit(1)
    tasks = _collect_and_fence(produced, opts, plan["internals"], plan["shape"] == "service")
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    record = {
        "environment": resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": opts.agent,
        "model": opts.model,
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
        **({"pack": loaded_pack.root.name} if loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
    }
    if opts.no_gate:
        _write_ungated(tasks, record)
        return
    verdicts = await _gate.gate(
        tasks,
        eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        record,
        opts.concurrent,
        opts.attempts,
        opts.solver,
        opts.solver_k,
        opts.stress,
        pack=opts.pack,
        failed_dir=opts.failed_dir,
        min_mutants=opts.min_mutants,
        max_pass_rate=opts.max_pass_rate,
        fast_kill_sec=opts.fast_kill_sec,
        probe_first=opts.probe_first,
        keep_on_drop=opts.keep_on_drop,
        red_team=opts.red_team,
        backend=active_backend,
    )
    _report(verdicts)


async def _run_generate(opts: GenerateOptions) -> None:
    validate_drop_disposition(opts.failed_dir, opts.keep_on_drop)
    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    resolved_env = resolve_env(opts.env, loaded_pack)
    settings = load_cli_settings(
        backend=opts.backend,
        env_type=opts.env_type,
        ledger=opts.ledger,
        no_ledger=opts.no_ledger,
    )
    active_backend = prepare_backend(opts.backend, opts.env_type, settings=settings)
    eff_env_type = effective_env_type(active_backend, opts.env_type)
    ledger = open_settings_ledger(settings)
    try:
        if ledger is not None:
            await run_generate_with_ledger(
                opts, loaded_pack, resolved_env, eff_env_type, active_backend, ledger
            )
            return
        await _run_generate_direct(opts, loaded_pack, resolved_env, eff_env_type, active_backend)
    finally:
        if ledger is not None:
            ledger.close()


@app.command(short_help="Survey an environment, author tasks, fence, and gate them.")
def generate(
    out: Annotated[Path, Option("-o", "--out", help="Directory to write kept tasks.")],
    agent: AgentOption,
    env: EnvOption = None,
    model: ModelOption = None,
    src: FromOption = None,
    n: Annotated[
        int | None,
        Option("-n", help="Tasks to author, one per surveyed job (default: every job)."),
    ] = None,
    backend: BackendOption = None,
    env_type: EnvTypeOption = None,
    jobs_dir: JobsDirOption = None,
    quiet: QuietOption = False,
    concurrent: ConcurrentOption = None,
    attempts: AttemptsOption = policy.ATTEMPTS,
    solver_agent: SolverAgent = None,
    solver_model: SolverModel = None,
    solver_k: SolverK = policy.SOLVER_K,
    max_pass_rate: MaxPassRate = policy.MAX_PASS_RATE,
    fast_kill_sec: FastKillSec = policy.FAST_KILL_SEC,
    no_solver: NoSolver = False,
    stress: Stress = policy.STRESS,
    survey_file: Annotated[
        Path | None,
        Option(
            "--survey",
            help="A survey.json from an earlier run to reuse instead of surveying again.",
        ),
    ] = None,
    pack: PackOption = None,
    probe_first: ProbeFirstOption = False,
    keep_on_drop: KeepOnDropOption = False,
    red_team: RedTeamOption = None,
    no_gate: Annotated[
        bool,
        Option("--no-gate", help="Stop after collect and fence without running the gate."),
    ] = False,
    failed_dir: FailedDirOption = None,
    min_mutants: MinMutantsOption = policy.MIN_MUTANTS,
    max_words: Annotated[
        int,
        Option(
            "--max-words",
            min=1,
            help="Maximum words in instruction.md (non-default recorded).",
        ),
    ] = policy.MAX_WORDS,
    ledger: LedgerOption = None,
    no_ledger: NoLedgerOption = False,
) -> None:
    """Survey ENV, author one task per job in a privileged copy of it, fence, then gate."""
    try:
        validate_drop_disposition(failed_dir, keep_on_drop)
        settings = load_cli_settings(
            backend=backend,
            env_type=env_type,
            ledger=ledger,
            no_ledger=no_ledger,
            solver_agent=solver_agent,
            solver_model=solver_model,
        )
        solver = (
            None
            if no_gate
            else resolve_solver(no_solver, solver_agent, solver_model, settings=settings)
        )
        red_team_cfg = resolve_red_team(red_team)
        opts = GenerateOptions(
            env=env,
            out=out,
            agent=agent,
            model=model,
            src=src,
            n=n,
            env_type=env_type,
            jobs_dir=jobs_dir,
            quiet=quiet,
            concurrent=concurrent,
            attempts=attempts,
            solver=solver,
            solver_k=solver_k,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
            survey_file=survey_file,
            stress=stress,
            pack=pack,
            probe_first=probe_first,
            keep_on_drop=keep_on_drop,
            red_team=red_team_cfg,
            no_gate=no_gate,
            failed_dir=failed_dir,
            min_mutants=min_mutants,
            max_words=max_words,
            backend=backend,
            ledger=ledger,
            no_ledger=no_ledger,
        )
        run_async(_run_generate(opts))
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None


@app.command(
    short_help="Verify tasks against controls, probes, and a solver.",
    help=_GATE_HELP,
)
def gate(
    tasks: Annotated[list[Path], Argument(help="Task directories to check.")],
    backend: BackendOption = None,
    env_type: EnvTypeOption = None,
    jobs_dir: JobsDirOption = None,
    quiet: QuietOption = False,
    concurrent: GateConcurrentOption = 1,
    attempts: AttemptsOption = policy.ATTEMPTS,
    solver_agent: SolverAgent = None,
    solver_model: SolverModel = None,
    solver_k: SolverK = policy.SOLVER_K,
    max_pass_rate: MaxPassRate = policy.MAX_PASS_RATE,
    fast_kill_sec: FastKillSec = policy.FAST_KILL_SEC,
    no_solver: NoSolver = False,
    stress: Stress = policy.STRESS,
    pack: PackOption = None,
    probe_first: ProbeFirstOption = False,
    keep_on_drop: KeepOnDropOption = False,
    red_team: RedTeamOption = None,
    failed_dir: FailedDirOption = None,
    min_mutants: MinMutantsOption = policy.MIN_MUTANTS,
    ledger: LedgerOption = None,
    no_ledger: NoLedgerOption = False,
) -> None:
    try:
        validate_drop_disposition(failed_dir, keep_on_drop)
        settings = load_cli_settings(
            backend=backend,
            env_type=env_type,
            ledger=ledger,
            no_ledger=no_ledger,
            solver_agent=solver_agent,
            solver_model=solver_model,
        )
        solver = resolve_solver(no_solver, solver_agent, solver_model, settings=settings)
        red_team_cfg = resolve_red_team(red_team)
        active_backend = prepare_backend(backend, env_type, settings=settings)
        eff_env_type = effective_env_type(active_backend, env_type)
        active_ledger = open_settings_ledger(settings)
        try:
            verdicts = run_async(
                _gate.gate(
                    tasks,
                    eff_env_type,
                    jobs_dir,
                    quiet,
                    concurrent=concurrent,
                    attempts=attempts,
                    solver=solver,
                    solver_k=solver_k,
                    stress=stress,
                    pack=pack,
                    failed_dir=failed_dir,
                    min_mutants=min_mutants,
                    max_pass_rate=max_pass_rate,
                    fast_kill_sec=fast_kill_sec,
                    probe_first=probe_first,
                    keep_on_drop=keep_on_drop,
                    red_team=red_team_cfg,
                    backend=active_backend,
                    ledger=active_ledger,
                )
            )
        finally:
            if active_ledger is not None:
                active_ledger.close()
        _report(verdicts)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
