# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generate and gate CLI commands for Touchstone.
"""CLI commands: `touchstone generate` and `touchstone gate`."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Awaitable, Callable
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
from ..author import TEMPLATE
from ..backends import Backend
from ..gate.record import move_failed
from ..harness import SCIGRADE, material_hashes
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    LeaseHeartbeat,
    LedgerRecord,
    LedgerStore,
    RecordStatus,
    author_key,
    canonical_job_key,
    make_owner,
    survey_key,
)
from ..packs import Pack, load_pack, resolve_env
from ..survey import SURVEY
from . import app
from . import common as _cli
from .common import console

RULE_LABEL = "Rule (for your test; see when it may appear in instruction.md)"
REQUEST_LABEL = "Assigned request (all that instruction.md says about the job)"
EVIDENCE_LABEL = "Evidence (where the student finds the rest; check it is there)"
LABELS = {"request": REQUEST_LABEL, "rule": RULE_LABEL, "evidence": EVIDENCE_LABEL}

_GATE_HELP = """\
Verify tasks and keep only those that pass every gate rule (see docs/gate.md).

\b
Keep rules (every applicable check must pass):
  - Pre-checks (local, before any container): vendored --pack libraries match
    tools/<name>.sha256, any --pack lint rules (lint/) report no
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
  - Solver (explicit --solver-agent, or --no-solver): runs sequentially up to
    --solver-k times, early-stopping on 2/2 clean passes under --fast-kill-sec
    (default 1500s) or passes exceeding floor(solver_k * --max-pass-rate)
    (default 0.34); fails closed on errors.
  - Trajectory triage (--triage-agent / --triage-model; --require-zero-audit
    default True): runs after the solver stage on surviving tasks and writes
    triage.json per task. Tasks with 0/k solver passes fail closed unless triage
    certifies them; any BAD_SUCCESS drops the task.

With --probe-first, the solver runs before mutants, alternate.sh, and stress.
Failed task directories are deleted unless --keep-on-drop or --failed-dir DIR
is given (pass at most one).
"""


def _ledger_note(verdict: dict[str, Any]) -> str:
    if verdict.get("ledger_hit"):
        return " (ledger hit)"
    stages = verdict.get("ledger_hit_stages")
    return f" (ledger hit: {', '.join(stages)})" if stages else ""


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


@dataclass(frozen=True)
class _AuthorUnit:
    job: dict[str, Any]
    occurrence: int
    addendum: str

    @property
    def label(self) -> str:
        name = str(self.job["name"])
        return f"{name}#{self.occurrence}" if self.occurrence > 0 else name


def _build_units(plan: dict[str, Any], n: int | None) -> list[_AuthorUnit]:
    jobs, internals, shape = plan["jobs"], plan["internals"], plan["shape"]
    count = n or len(jobs)
    counts: dict[tuple[str, ...], int] = {}
    units: list[_AuthorUnit] = []
    for job in (jobs * count)[:count]:
        cjk = canonical_job_key(job)
        occ = counts.get(cjk, 0)
        counts[cjk] = occ + 1
        units.append(_AuthorUnit(job, occ, _addendum(job, shape, internals)))
    return units


def _build_addenda(plan: dict[str, Any], n: int | None) -> list[str]:
    return [u.addendum for u in _build_units(plan, n)]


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
    triage: AgentConfig | None = None
    require_zero_audit: bool = True
    survey_file: Path | None = None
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


@dataclass(frozen=True)
class _GenerateRuntime:
    opts: GenerateOptions
    loaded_pack: Pack | None
    resolved_env: Path
    eff_env_type: EnvironmentType
    backend: Backend


def _plan_digest(plan: dict[str, Any]) -> str:
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _reuse_survey_record(record: LedgerRecord) -> tuple[dict[str, Any], Path]:
    if record.status == "done" and "plan" in record.payload:
        plan = _survey.check_survey(record.payload["plan"])
        console.print(
            f"[cyan]Ledger hit (survey):[/cyan] reusing cached survey "
            f"({len(plan['jobs'])} jobs, shape: {plan['shape']})"
        )
        return plan, Path(str(record.payload.get("survey_job") or "ledger"))
    reason = record.payload.get("reason") or "earlier survey failed"
    raise ValueError(f"survey failed in ledger: {reason}")


class _GenerateHook:
    """No-op generate hook when the ledger is off (runs all units in one batch)."""

    ledger: LedgerStore | None = None
    owner: str | None = None

    async def run_survey(
        self,
        survey_file: Path | None,
        run_fn: Callable[[], Awaitable[tuple[dict[str, Any], Path]]],
    ) -> tuple[dict[str, Any], Path, str]:
        if survey_file is not None:
            return _survey.load_survey(survey_file), survey_file, ""
        plan, job_dir = await run_fn()
        return plan, job_dir, ""

    def batches(self, units: list[_AuthorUnit]) -> list[list[_AuthorUnit]]:
        return [units] if units else []

    def claim_author(
        self, batch: list[_AuthorUnit], survey_id: str
    ) -> tuple[str | None, LeaseHeartbeat | None]:
        return None, None


class _LedgerGenerateHook(_GenerateHook):
    """Ledger hook: caches survey and claims/commits each author unit one at a time."""

    def __init__(self, rt: _GenerateRuntime, ledger: LedgerStore) -> None:
        self._rt = rt
        self._env_dir = (
            rt.resolved_env / "environment"
            if (rt.resolved_env / "environment").is_dir()
            else rt.resolved_env
        )
        self._arch = rt.backend.arch()
        self.ledger = ledger
        self.owner = make_owner()

    async def run_survey(
        self,
        survey_file: Path | None,
        run_fn: Callable[[], Awaitable[tuple[dict[str, Any], Path]]],
    ) -> tuple[dict[str, Any], Path, str]:
        if survey_file is not None:
            plan = _survey.load_survey(survey_file)
            return plan, survey_file, _plan_digest(plan)
        assert self.ledger is not None and self.owner is not None
        s_key = survey_key(
            self._env_dir,
            survey_template=SURVEY,
            material=self._rt.opts.src,
            pack=self._rt.opts.pack,
        )
        claim = self.ledger.try_claim(
            "survey", s_key, self.owner, DEFAULT_LEASE_TTL_SEC,
            arch=self._arch, backend=self._rt.backend.name,
        )
        if claim.outcome == "already_done":
            plan, job_dir = _reuse_survey_record(claim.record)
            return plan, job_dir, s_key
        if claim.outcome == "busy":
            raise RuntimeError(f"survey is currently claimed by {claim.record.owner}")
        hb = LeaseHeartbeat(self.ledger, claim).start()
        try:
            plan, survey_job = await run_fn()
            hb.commit("done", {"plan": plan, "survey_job": str(survey_job)})
            return plan, survey_job, s_key
        except ValueError as exc:
            hb.commit("failed", {"reason": str(exc)})
            raise
        finally:
            hb.release()

    def batches(self, units: list[_AuthorUnit]) -> list[list[_AuthorUnit]]:
        return [[u] for u in units]

    def claim_author(
        self, batch: list[_AuthorUnit], survey_id: str
    ) -> tuple[str | None, LeaseHeartbeat | None]:
        assert self.ledger is not None and self.owner is not None
        unit = batch[0]
        a_key = author_key(
            survey_id, unit.job, author_template=TEMPLATE, scigrade=SCIGRADE,
            addendum=unit.addendum, env_dir=self._env_dir,
            material=self._rt.opts.src, pack=self._rt.opts.pack, occurrence=unit.occurrence,
        )
        claim = self.ledger.try_claim(
            "author", a_key, self.owner, DEFAULT_LEASE_TTL_SEC,
            arch=self._arch, backend=self._rt.backend.name,
        )
        if claim.outcome == "already_done":
            console.print(f"[cyan]Ledger hit (author):[/cyan] {unit.label} ({claim.record.status})")
            return ("done" if claim.record.status == "done" else "failed_hit"), None
        if claim.outcome == "busy":
            console.print(
                f"[yellow]Ledger busy (author):[/yellow] {unit.label} "
                f"(claimed by {claim.record.owner})"
            )
            return "busy", None
        return None, LeaseHeartbeat(self.ledger, claim).start()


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
    one: Path, opts: GenerateOptions, internals: list[str], is_service: bool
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


def _build_record(
    rt: _GenerateRuntime, plan: dict[str, Any], survey_job: Path, author_job: Path
) -> dict[str, Any]:
    opts = rt.opts
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    return {
        "environment": rt.resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": opts.agent,
        "model": opts.model,
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
        **({"pack": rt.loaded_pack.root.name} if rt.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
    }


def _write_ungated(tasks: list[Path], record: dict[str, Any]) -> None:
    for task in tasks:
        (task / "generation.json").write_text(json.dumps(record, indent=2))
        console.print(f"[blue]Written (ungated):[/blue] {task}")


def _commit_hb(hb: LeaseHeartbeat | None, status: RecordStatus, payload: dict[str, Any]) -> None:
    if hb is not None:
        hb.commit(status, payload)


def _finish_gated(
    hb: LeaseHeartbeat | None, verdicts: dict[Path, dict[str, Any]], author_job: Path
) -> str:
    kept = [t.name for t, v in verdicts.items() if v["kept"]]
    if kept:
        _commit_hb(hb, "done", {"kept": True, "tasks": kept, "author_job": str(author_job)})
        return "kept"
    if verdicts and all(v.get("busy") for v in verdicts.values()):
        if hb is not None:
            hb.release()
        return "busy"
    _commit_hb(
        hb,
        "failed",
        {
            "kept": False,
            "reasons": [v.get("reason", "") for v in verdicts.values()],
            "author_job": str(author_job),
        },
    )
    return "failed"


async def _author_fence_gate(
    batch: list[_AuthorUnit],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    hook: _GenerateHook,
    hb: LeaseHeartbeat | None,
) -> str:
    opts = rt.opts
    produced, author_job = await _author.author(
        rt.resolved_env, opts.agent, opts.model, opts.src,
        [u.addendum for u in batch], rt.eff_env_type, opts.jobs_dir,
        opts.quiet, opts.concurrent,
        pack=opts.pack, min_mutants=opts.min_mutants, backend=rt.backend,
    )
    if not produced:
        suffix = f" for {batch[0].label}" if hook.ledger is not None else ""
        console.print(f"[red]No task written{suffix} (job: {author_job})[/red]")
        _commit_hb(hb, "failed", {"reason": "no task written", "author_job": str(author_job)})
        return "failed"

    is_service = plan["shape"] == "service"
    fenced = [
        task
        for one in produced
        if (task := _collect_and_fence_one(one, opts, plan["internals"], is_service)) is not None
    ]
    if not fenced:
        _commit_hb(hb, "failed", {"reason": "fence rejected", "author_job": str(author_job)})
        return "failed"

    record = _build_record(rt, plan, survey_job, author_job)
    if opts.no_gate:
        _write_ungated(fenced, record)
        _commit_hb(
            hb,
            "done",
            {"tasks": [t.name for t in fenced], "ungated": True, "author_job": str(author_job)},
        )
        return "kept"

    verdicts = await _gate.gate(
        fenced, rt.eff_env_type, opts.jobs_dir, opts.quiet, record,
        opts.concurrent, opts.attempts, opts.solver, opts.solver_k, opts.stress,
        pack=opts.pack, failed_dir=opts.failed_dir, min_mutants=opts.min_mutants,
        max_pass_rate=opts.max_pass_rate, fast_kill_sec=opts.fast_kill_sec,
        probe_first=opts.probe_first, keep_on_drop=opts.keep_on_drop,
        triage=opts.triage, require_zero_audit=opts.require_zero_audit,
        backend=rt.backend,
        ledger=hook.ledger, owner=hook.owner,
    )
    for task, verdict in verdicts.items():
        console.print(_format_verdict(task, verdict), soft_wrap=True)
    return _finish_gated(hb, verdicts, author_job)


async def _run_author_batch(
    batch: list[_AuthorUnit],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    survey_id: str,
    hook: _GenerateHook,
) -> str:
    skip, hb = hook.claim_author(batch, survey_id)
    if skip is not None:
        return skip
    try:
        return await _author_fence_gate(batch, rt, plan, survey_job, hook, hb)
    finally:
        if hb is not None:
            hb.release()


def _finish_batch(outcomes: list[str]) -> None:
    if "kept" in outcomes:
        return
    local_failures = sum(1 for o in outcomes if o == "failed")
    hits = sum(1 for o in outcomes if o == "done")
    busy = sum(1 for o in outcomes if o == "busy")
    if local_failures == 0 and (hits + busy) > 0:
        console.print(
            f"[blue]Ledger summary:[/blue] all jobs already handled (hits: {hits}, busy: {busy})."
        )
        return
    raise SystemExit(1)


async def _run_generate(opts: GenerateOptions) -> None:
    _cli.validate_drop_disposition(opts.failed_dir, opts.keep_on_drop)
    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    resolved_env = resolve_env(opts.env, loaded_pack)
    settings = _cli.load_cli_settings(
        backend=opts.backend, env_type=opts.env_type, ledger=opts.ledger, no_ledger=opts.no_ledger
    )
    active_backend = _cli.prepare_backend(opts.backend, opts.env_type, settings=settings)
    rt = _GenerateRuntime(
        opts=opts,
        loaded_pack=loaded_pack,
        resolved_env=resolved_env,
        eff_env_type=_cli.effective_env_type(active_backend, opts.env_type),
        backend=active_backend,
    )
    ledger = _cli.open_settings_ledger(settings)
    try:
        hook: _GenerateHook = (
            _LedgerGenerateHook(rt, ledger) if ledger is not None else _GenerateHook()
        )
        plan, survey_job, survey_id = await hook.run_survey(
            opts.survey_file,
            lambda: _survey.survey(
                rt.resolved_env, opts.agent, opts.model, opts.src,
                rt.eff_env_type, opts.jobs_dir, opts.quiet,
                pack=opts.pack, backend=rt.backend,
            ),
        )
        units = _build_units(plan, opts.n)
        outcomes = [
            await _run_author_batch(batch, rt, plan, survey_job, survey_id, hook)
            for batch in hook.batches(units)
        ]
        _finish_batch(outcomes)
    finally:
        if ledger is not None:
            ledger.close()


@app.command(short_help="Survey an environment, author tasks, fence, and gate them.")
def generate(
    out: Annotated[Path, Option("-o", "--out", help="Directory to write kept tasks.")],
    agent: _cli.AgentOption,
    env: _cli.EnvOption = None,
    model: _cli.ModelOption = None,
    src: _cli.FromOption = None,
    n: Annotated[
        int | None,
        Option("-n", help="Tasks to author, one per surveyed job (default: every job)."),
    ] = None,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    concurrent: _cli.ConcurrentOption = None,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    solver_agent: _cli.SolverAgent = None,
    solver_model: _cli.SolverModel = None,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    max_pass_rate: _cli.MaxPassRate = policy.MAX_PASS_RATE,
    fast_kill_sec: _cli.FastKillSec = policy.FAST_KILL_SEC,
    no_solver: _cli.NoSolver = False,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    require_zero_audit: _cli.RequireZeroAuditOption = True,
    stress: _cli.Stress = policy.STRESS,
    survey_file: Annotated[
        Path | None,
        Option(
            "--survey",
            help="A survey.json from an earlier run to reuse instead of surveying again.",
        ),
    ] = None,
    pack: _cli.PackOption = None,
    probe_first: _cli.ProbeFirstOption = False,
    keep_on_drop: _cli.KeepOnDropOption = False,
    no_gate: Annotated[
        bool,
        Option("--no-gate", help="Stop after collect and fence without running the gate."),
    ] = False,
    failed_dir: _cli.FailedDirOption = None,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    max_words: Annotated[
        int,
        Option(
            "--max-words",
            min=1,
            help="Maximum words in instruction.md (non-default recorded).",
        ),
    ] = policy.MAX_WORDS,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
) -> None:
    """Survey ENV, author one task per job in a privileged copy of it, fence, then gate."""
    try:
        _cli.validate_drop_disposition(failed_dir, keep_on_drop)
        solver = None if no_gate else _cli.resolve_solver(no_solver, solver_agent, solver_model)
        triage = None if no_gate else _cli.resolve_triage(triage_agent, triage_model)
        opts = GenerateOptions(
            env=env, out=out, agent=agent, model=model, src=src, n=n,
            env_type=env_type, jobs_dir=jobs_dir, quiet=quiet, concurrent=concurrent,
            attempts=attempts, solver=solver, solver_k=solver_k,
            max_pass_rate=max_pass_rate, fast_kill_sec=fast_kill_sec,
            triage=triage, require_zero_audit=require_zero_audit,
            survey_file=survey_file, stress=stress, pack=pack,
            probe_first=probe_first, keep_on_drop=keep_on_drop,
            no_gate=no_gate, failed_dir=failed_dir,
            min_mutants=min_mutants, max_words=max_words,
            backend=backend, ledger=ledger, no_ledger=no_ledger,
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
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    concurrent: _cli.GateConcurrentOption = 1,
    attempts: _cli.AttemptsOption = policy.ATTEMPTS,
    solver_agent: _cli.SolverAgent = None,
    solver_model: _cli.SolverModel = None,
    solver_k: _cli.SolverK = policy.SOLVER_K,
    max_pass_rate: _cli.MaxPassRate = policy.MAX_PASS_RATE,
    fast_kill_sec: _cli.FastKillSec = policy.FAST_KILL_SEC,
    no_solver: _cli.NoSolver = False,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    require_zero_audit: _cli.RequireZeroAuditOption = True,
    stress: _cli.Stress = policy.STRESS,
    pack: _cli.PackOption = None,
    probe_first: _cli.ProbeFirstOption = False,
    keep_on_drop: _cli.KeepOnDropOption = False,
    failed_dir: _cli.FailedDirOption = None,
    min_mutants: _cli.MinMutantsOption = policy.MIN_MUTANTS,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
) -> None:
    try:
        _cli.validate_drop_disposition(failed_dir, keep_on_drop)
        solver = _cli.resolve_solver(no_solver, solver_agent, solver_model)
        triage = _cli.resolve_triage(triage_agent, triage_model)
        settings = _cli.load_cli_settings(
            backend=backend, env_type=env_type, ledger=ledger, no_ledger=no_ledger
        )
        active_backend = _cli.prepare_backend(backend, env_type, settings=settings)
        eff_env_type = _cli.effective_env_type(active_backend, env_type)
        active_ledger = _cli.open_settings_ledger(settings)
        try:
            verdicts = run_async(
                _gate.gate(
                    tasks, eff_env_type, jobs_dir, quiet,
                    concurrent=concurrent, attempts=attempts, solver=solver,
                    solver_k=solver_k, stress=stress, pack=pack, failed_dir=failed_dir,
                    min_mutants=min_mutants, max_pass_rate=max_pass_rate,
                    fast_kill_sec=fast_kill_sec, probe_first=probe_first,
                    keep_on_drop=keep_on_drop, triage=triage,
                    require_zero_audit=require_zero_audit,
                    backend=active_backend, ledger=active_ledger,
                )
            )
        finally:
            if active_ledger is not None:
                active_ledger.close()
        _report(verdicts)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
