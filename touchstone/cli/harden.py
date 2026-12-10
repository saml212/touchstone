"""CLI command: `touchstone harden TASK`."""

from __future__ import annotations

import json
from collections.abc import Mapping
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
from .. import harden as _harden
from .. import policy
from ..agents import agent_config
from ..backends import Backend
from ..gate.record import read_manifest
from ..harden import (
    HARDEN_TEMPLATE,
    ResolvedHardenMode,
    ScaffoldDeepenError,
    anti_scaffold_reason,
    build_hardening_lineage,
    harden_reason,
    infer_fence_params,
    load_triage_report,
    resolve_harden_mode,
)
from ..harness import SCIGRADE, material_hashes
from ..ledger import (
    LeaseHeartbeat,
    LedgerStore,
    claim_harden_unit,
    commit_heartbeat,
    make_owner,
    release_heartbeat,
    resolve_env_dir,
)
from ..packs import Pack, load_pack, resolve_env
from ..profiles import DEFAULT_PROFILE, profile_manifest_fields
from . import app
from . import common as _cli
from .common import console
from .generate import _dispose_fenced_failure, _format_verdict

_HARDEN_HELP = """\
Revise an existing task from its triage report and solver transcripts, then fence and gate it.

\b
Modes:
  auto   Use triage.json: FIX/UNFAIR -> fix; DROP or clean passes -> deepen.
  fix    Surgical fairness and verifier repair (allowed on any environment).
  deepen Difficulty redesign after easy collapse (refused on tiny synthetic wrappers).
"""


@dataclass(frozen=True)
class HardenOptions:
    """Settings for one `touchstone harden` run."""

    task: Path
    out: Path
    agent: str
    model: str | None = None
    env: Path | None = None
    mode: str = "auto"
    triage_file: Path | None = None
    trials: tuple[Path, ...] = ()
    src: Path | None = None
    env_type: EnvironmentType | None = None
    jobs_dir: Path | None = None
    quiet: bool = False
    concurrent: int | None = 1
    attempts: int = policy.ATTEMPTS
    solver: AgentConfig | None = None
    solver_k: int = policy.SOLVER_K
    max_pass_rate: float = policy.MAX_PASS_RATE
    fast_kill_sec: float | None = policy.FAST_KILL_SEC
    triage: AgentConfig | None = None
    require_zero_audit: bool = True
    stress: int = policy.STRESS
    pack: Path | None = None
    probe_first: bool = False
    keep_on_drop: bool = False
    no_gate: bool = False
    failed_dir: Path | None = None
    min_mutants: int = policy.MIN_MUTANTS
    max_words: int = policy.MAX_WORDS
    backend: str | None = None
    ledger: str | None = None
    no_ledger: bool = False
    profile: str = DEFAULT_PROFILE
    author_timeout: float | None = None


@dataclass(frozen=True)
class _PreparedHarden:
    opts: HardenOptions
    loaded_pack: Pack | None
    resolved_env: Path
    env_for_scaffold: Path | None
    triage_data: dict[str, Any]
    triage_path: Path | None
    resolved_mode: ResolvedHardenMode
    prior_manifest: dict[str, Any]
    round_num: int
    internals: list[str]
    is_service: bool


@dataclass(frozen=True)
class _HardenRuntime:
    prep: _PreparedHarden
    backend: Backend
    eff_env_type: EnvironmentType
    ledger: LedgerStore | None
    owner: str


def _resolve_harden_env(
    task: Path, env: Path | None, loaded_pack: Pack | None
) -> tuple[Path, Path | None]:
    if env is not None or (loaded_pack is not None and loaded_pack.environment is not None):
        resolved = resolve_env(env, loaded_pack)
        return resolved, resolved
    env_dir = task / "environment"
    if not (env_dir / "Dockerfile").is_file():
        raise ValueError(f"no Dockerfile under {task} (pass -e/--env or --pack)")
    return task, None


def _prior_round_count(manifest: Mapping[str, Any]) -> int:
    raw = manifest.get("hardening")
    return int(raw.get("rounds") or 0) if isinstance(raw, Mapping) else 0


def _validate_paths(opts: HardenOptions) -> None:
    if not opts.task.is_dir():
        raise ValueError(f"task directory not found: {opts.task}")
    if not (opts.task / "task.toml").is_file():
        raise ValueError(f"not a Harbor task directory (missing task.toml): {opts.task}")
    resolved_task = opts.task.resolve()
    resolved_out = opts.out.resolve()
    if resolved_out == resolved_task or resolved_task in resolved_out.parents:
        raise ValueError(f"output directory {opts.out} cannot be inside prior task {opts.task}")
    for trial_dir in opts.trials:
        if not trial_dir.is_dir():
            raise ValueError(f"trial directory not found: {trial_dir}")


def _prepare_harden(opts: HardenOptions) -> _PreparedHarden:
    _validate_paths(opts)
    _cli.validate_drop_disposition(opts.failed_dir, opts.keep_on_drop)
    _cli.validate_author_timeout(opts.author_timeout)
    if opts.mode not in ("auto", "fix", "deepen"):
        raise ValueError(
            f"invalid harden mode {opts.mode!r}; expected 'auto', 'fix', or 'deepen'"
        )
    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    resolved_env, env_for_scaffold = _resolve_harden_env(opts.task, opts.env, loaded_pack)
    triage_data, triage_path = load_triage_report(opts.task, opts.triage_file)
    resolved_mode = resolve_harden_mode(triage_data, opts.mode)  # type: ignore[arg-type]
    if resolved_mode == "deepen" and (why := anti_scaffold_reason(opts.task, env_for_scaffold)):
        raise ScaffoldDeepenError(why)
    prior_manifest = read_manifest(opts.task)
    internals, is_service = infer_fence_params(opts.task)
    return _PreparedHarden(
        opts=opts,
        loaded_pack=loaded_pack,
        resolved_env=resolved_env,
        env_for_scaffold=env_for_scaffold,
        triage_data=triage_data,
        triage_path=triage_path,
        resolved_mode=resolved_mode,
        prior_manifest=prior_manifest,
        round_num=_prior_round_count(prior_manifest) + 1,
        internals=internals,
        is_service=is_service,
    )


def _harden_preflight_agents(opts: HardenOptions) -> list[tuple[str, AgentConfig]]:
    agents: list[tuple[str, AgentConfig]] = [("harden", agent_config(opts.agent, opts.model))]
    if opts.solver is not None:
        agents.append(("solver", opts.solver))
    if opts.triage is not None:
        agents.append(("triage", opts.triage))
    return agents


def _collect_and_fence_one(one: Path, prep: _PreparedHarden) -> Path | None:
    opts = prep.opts
    task = None
    try:
        (task,) = _author.collect([one], opts.out, opts.src)
        _fence.fence(
            task,
            prep.internals,
            prep.is_service,
            max_words=opts.max_words,
            profile=opts.profile,
        )
        return task
    except ValueError as exc:
        moved = (
            _dispose_fenced_failure(task, opts.failed_dir, opts.keep_on_drop)
            if task is not None
            else ""
        )
        console.print(
            f"[red]Dropped:[/red] {_escape_markup(one.name)}: "
            f"{_escape_markup(str(exc))}{_escape_markup(moved)}"
        )
        return None


def _build_harden_record(prep: _PreparedHarden, harden_job: Path) -> dict[str, Any]:
    opts = prep.opts
    prior = prep.prior_manifest
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    lineage = build_hardening_lineage(
        prior,
        prior_task=opts.task,
        mode=prep.resolved_mode,
        reason=harden_reason(prep.resolved_mode, prep.triage_data),
        triage_report=prep.triage_data,
        harden_job=harden_job,
    )
    record: dict[str, Any] = {
        "environment": str(prior.get("environment") or prep.resolved_env.resolve().name),
        "material": material_hashes(opts.src),
        "agent": opts.agent,
        "model": opts.model,
        "harden_job": str(harden_job),
        "hardening": lineage,
        **({"pack": prep.loaded_pack.root.name} if prep.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
        **profile_manifest_fields(opts.profile),
    }
    for key in ("survey", "survey_job", "author_job"):
        if key in prior:
            record[key] = prior[key]
    return record


async def _claim_harden(rt: _HardenRuntime) -> tuple[str | None, LeaseHeartbeat | None]:
    if rt.ledger is None:
        return None, None
    prep, opts = rt.prep, rt.prep.opts
    claim = await claim_harden_unit(
        rt.ledger,
        opts.task,
        prep.triage_data,
        harden_template=HARDEN_TEMPLATE,
        round_num=prep.round_num,
        mode=prep.resolved_mode,
        scigrade=SCIGRADE,
        env_dir=resolve_env_dir(prep.resolved_env),
        material=opts.src,
        pack=opts.pack,
        profile=opts.profile,
        owner=rt.owner,
        arch=rt.backend.arch(),
        backend_name=rt.backend.name,
    )
    if claim.outcome == "already_done" and claim.record is not None:
        console.print(
            f"[cyan]Ledger hit (harden):[/cyan] {opts.task.name} ({claim.record.status})"
        )
        return ("done" if claim.record.status == "done" else "failed_hit"), None
    if claim.outcome == "busy" and claim.record is not None:
        console.print(
            f"[yellow]Ledger busy (harden):[/yellow] {opts.task.name} "
            f"(claimed by {claim.record.owner})"
        )
        return "busy", None
    return None, claim.heartbeat


async def _finish_hardened_gate(
    hb: LeaseHeartbeat | None, verdicts: dict[Path, dict[str, Any]], harden_job: Path
) -> str:
    kept = [t.name for t, v in verdicts.items() if v["kept"]]
    if kept:
        await commit_heartbeat(
            hb, "done", {"kept": True, "tasks": kept, "harden_job": str(harden_job)}
        )
        return "kept"
    if verdicts and any(v.get("busy") for v in verdicts.values()):
        await release_heartbeat(hb)
        return "busy"
    await commit_heartbeat(
        hb,
        "failed",
        {
            "kept": False,
            "reasons": [v.get("reason", "") for v in verdicts.values()],
            "harden_job": str(harden_job),
        },
    )
    return "failed"


async def _gate_hardened(
    fenced: list[Path],
    rt: _HardenRuntime,
    record: dict[str, Any],
    harden_job: Path,
    hb: LeaseHeartbeat | None,
) -> str:
    opts = rt.prep.opts
    if opts.no_gate:
        for task in fenced:
            (task / "generation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            console.print(f"[blue]Written (ungated):[/blue] {task}")
        await commit_heartbeat(
            hb,
            "done",
            {"tasks": [t.name for t in fenced], "ungated": True, "harden_job": str(harden_job)},
        )
        return "kept"
    verdicts = await _gate.gate(
        fenced,
        rt.eff_env_type,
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
        triage=opts.triage,
        require_zero_audit=opts.require_zero_audit,
        backend=rt.backend,
        ledger=rt.ledger,
        owner=rt.owner,
        profile=opts.profile,
    )
    for task, verdict in verdicts.items():
        console.print(_format_verdict(task, verdict), soft_wrap=True)
    return await _finish_hardened_gate(hb, verdicts, harden_job)


async def _execute_harden(rt: _HardenRuntime, hb: LeaseHeartbeat | None) -> str:
    prep, opts = rt.prep, rt.prep.opts
    produced, harden_job = await _harden.harden(
        opts.task,
        prep.env_for_scaffold,
        opts.agent,
        opts.model,
        opts.src,
        rt.eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        opts.concurrent,
        mode=prep.resolved_mode,
        triage_report=prep.triage_path or prep.triage_data,
        trial_dirs=opts.trials or None,
        out=None,
        internals=prep.internals,
        service=prep.is_service,
        round_num=prep.round_num,
        pack=opts.pack,
        min_mutants=opts.min_mutants,
        max_words=opts.max_words,
        backend=rt.backend,
        profile=opts.profile,
        timeout_sec=opts.author_timeout,
    )
    if not produced:
        console.print(f"[red]No revised task written (job: {harden_job})[/red]")
        await commit_heartbeat(
            hb, "failed", {"reason": "no revised task written", "harden_job": str(harden_job)}
        )
        return "failed"
    fenced = [task for one in produced if (task := _collect_and_fence_one(one, prep)) is not None]
    if not fenced:
        await commit_heartbeat(
            hb, "failed", {"reason": "fence rejected", "harden_job": str(harden_job)}
        )
        return "failed"
    return await _gate_hardened(fenced, rt, _build_harden_record(prep, harden_job), harden_job, hb)


async def _run_harden(opts: HardenOptions) -> None:
    prep = _prepare_harden(opts)
    _cli.preflight_agent_credentials(_harden_preflight_agents(opts))
    settings = _cli.load_cli_settings(
        backend=opts.backend, env_type=opts.env_type, ledger=opts.ledger, no_ledger=opts.no_ledger
    )
    active_backend = _cli.prepare_backend(opts.backend, opts.env_type, settings=settings)
    ledger = _cli.open_settings_ledger(settings)
    rt = _HardenRuntime(
        prep=prep,
        backend=active_backend,
        eff_env_type=_cli.effective_env_type(active_backend, opts.env_type),
        ledger=ledger,
        owner=make_owner(),
    )
    try:
        skip, hb = await _claim_harden(rt)
        if skip is not None:
            outcome = skip
        else:
            try:
                outcome = await _execute_harden(rt, hb)
            finally:
                await release_heartbeat(hb)
    finally:
        if ledger is not None:
            ledger.close()
    if outcome not in ("kept", "done", "busy"):
        raise SystemExit(1)


@app.command(
    short_help="Repair or deepen a triaged task from solver transcripts, then fence and gate it.",
    help=_HARDEN_HELP,
)
def harden(
    task: Annotated[Path, Argument(help="Prior task directory to repair or deepen.")],
    out: Annotated[Path, Option("-o", "--out", help="Directory to write the revised task.")],
    agent: _cli.AgentOption,
    env: _cli.EnvOption = None,
    model: _cli.ModelOption = None,
    mode: Annotated[
        str,
        Option(
            "--mode",
            help="Hardening mode: auto (from triage.json), fix, or deepen.",
        ),
    ] = "auto",
    triage_file: Annotated[
        Path | None,
        Option("--triage", help="Path to triage.json (default: TASK/triage.json)."),
    ] = None,
    trials: Annotated[
        list[Path] | None,
        Option(
            "--trials",
            help=(
                "Solver trial or job directory to mount under /privileged/trials/ "
                "(repeatable; auto-discovered by default)."
            ),
        ),
    ] = None,
    solver_agent: _cli.SolverAgent = None,
    solver_model: _cli.SolverModel = None,
    no_solver: _cli.NoSolver = False,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    profile: _cli.ProfileOption = DEFAULT_PROFILE,
    pack: _cli.PackOption = None,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    max_pass_rate: _cli.MaxPassRate = policy.MAX_PASS_RATE,
    fast_kill_sec: _cli.FastKillSec = policy.FAST_KILL_SEC,
    require_zero_audit: _cli.RequireZeroAuditOption = True,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    stress: _cli.Stress = policy.STRESS,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: _cli.MaxWordsOption = policy.MAX_WORDS,
    probe_first: _cli.ProbeFirstOption = False,
    no_gate: Annotated[
        bool,
        Option(
            "--no-gate",
            help="Stop after collect and fence without running the gate.",
            rich_help_panel=_cli.ADVANCED_PANEL,
        ),
    ] = False,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    concurrent: _cli.GateConcurrentOption = 1,
    author_timeout: _cli.AuthorTimeoutOption = None,
    src: _cli.FromOption = None,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
) -> None:
    try:
        _cli.validate_drop_disposition(failed_dir, keep_on_drop)
        validated_timeout = _cli.validate_author_timeout(author_timeout)
        active_profile = _cli.resolve_profile(profile)
        solver = None if no_gate else _cli.resolve_solver(no_solver, solver_agent, solver_model)
        triage = None if no_gate else _cli.resolve_triage(triage_agent, triage_model)
        opts = HardenOptions(
            task=task,
            out=out,
            agent=agent,
            model=model,
            env=env,
            mode=mode,
            triage_file=triage_file,
            trials=tuple(trials or ()),
            src=src,
            env_type=env_type,
            jobs_dir=jobs_dir,
            quiet=quiet,
            concurrent=concurrent,
            attempts=attempts,
            solver=solver,
            solver_k=solver_k,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
            triage=triage,
            require_zero_audit=require_zero_audit,
            stress=stress,
            pack=pack,
            probe_first=probe_first,
            keep_on_drop=keep_on_drop,
            no_gate=no_gate,
            failed_dir=failed_dir,
            min_mutants=min_mutants,
            max_words=max_words,
            backend=backend,
            ledger=ledger,
            no_ledger=no_ledger,
            profile=active_profile,
            author_timeout=validated_timeout,
        )
        run_async(_run_harden(opts))
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        console.print(f"[red]Error: {_escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from None
