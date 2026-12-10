# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generate and gate CLI commands for Touchstone.
"""CLI commands: `touchstone generate` and `touchstone gate`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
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
from ..author import JOB_LABELS, TEMPLATE, AuthorUnit, job_addendum
from ..backends import Backend
from ..conditions import TargetSpec, parse_scouts
from ..gate.hook import GatePhase
from ..gate.record import dispose_failed, move_failed
from ..gate.solver import _max_solver_passes
from ..gate.triage import triage_drop_reason, triage_single_solver_task
from ..harden import (
    CandidateLoopResult,
    HardenDecision,
    HardenLoopConfig,
    RoundGateResult,
    anti_scaffold_reason,
    decide_harden_mode,
    load_triage_report,
    run_candidate_rounds,
)
from ..harness import SCIGRADE, Harness, ensure_jobs_dir, material_hashes, unique_dest
from ..ledger import (
    LeaseHeartbeat,
    LedgerStore,
    canonical_job_key,
    claim_author_unit,
    commit_heartbeat,
    make_owner,
    release_heartbeat,
    resolve_env_dir,
    run_survey_with_ledger,
)
from ..modes.pool import SlotPool
from ..packs import Pack, load_pack, resolve_env
from ..profiles import DEFAULT_PROFILE, profile_manifest_fields
from ..scout import ScoutLoopResult, run_scout_harden_loop, write_scout_manifest
from ..survey import SURVEY
from ..writers import (
    AuthorSpec,
    WriterPool,
    WriterTracker,
    assign_writer_units,
    format_writer_summary_line,
    resolve_authors,
)
from . import app
from . import common as _cli
from .common import console

LABELS = JOB_LABELS
_addendum = job_addendum
_AuthorUnit = AuthorUnit

_GATE_HELP = """\
Verify tasks and keep only those that pass every gate check (see docs/gate.md).

\b
Checks: pre-checks (static lint, pack pins/lint, solve.sh/wrong.sh), controls
(oracle exits 0 and scores 1, nop scores 0), wrong.sh, cheat.sh, mutants,
alternate.sh, stress runs, solver filter (--solver-agent or --no-solver), and
trajectory triage (--triage-agent; 0/k passes fail closed unless certified).

Failed task directories are deleted unless --keep-on-drop or --failed-dir is set.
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
    agent: str | None = None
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
    profile: str = DEFAULT_PROFILE
    author_timeout: float | None = None
    harden_rounds: int = policy.HARDEN_ROUNDS
    scouts: tuple[TargetSpec, ...] = ()
    authors: tuple[AuthorSpec, ...] = ()
    skip_cred_check: bool = False


@dataclass(frozen=True)
class _GenerateRuntime:
    opts: GenerateOptions
    loaded_pack: Pack | None
    resolved_env: Path
    eff_env_type: EnvironmentType
    backend: Backend
    writers: tuple[AuthorSpec, ...]
    writer_pool: WriterPool
    slot_pool: SlotPool | None
    writer_tracker: WriterTracker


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

    def batches(
        self, assigned: list[tuple[_AuthorUnit, AuthorSpec]]
    ) -> list[tuple[list[_AuthorUnit], AuthorSpec]]:
        if not assigned:
            return []
        return [([u for u, _ in assigned], assigned[0][1])]

    async def claim_author(
        self, batch: list[_AuthorUnit], writer: AuthorSpec, survey_id: str
    ) -> tuple[str | None, LeaseHeartbeat | None]:
        return None, None


class _LedgerGenerateHook(_GenerateHook):
    """Ledger hook: caches survey and claims/commits each author unit one at a time."""

    def __init__(self, rt: _GenerateRuntime, ledger: LedgerStore) -> None:
        self._rt = rt
        self._env_dir = resolve_env_dir(rt.resolved_env)
        self._arch = rt.backend.arch()
        self.ledger = ledger
        self.owner = make_owner()

    async def run_survey(
        self,
        survey_file: Path | None,
        run_fn: Callable[[], Awaitable[tuple[dict[str, Any], Path]]],
    ) -> tuple[dict[str, Any], Path, str]:
        assert self.ledger is not None and self.owner is not None
        return await run_survey_with_ledger(
            survey_file,
            run_fn,
            load_survey=_survey.load_survey,
            check_survey=_survey.check_survey,
            ledger=self.ledger,
            env_dir=self._env_dir,
            survey_template=SURVEY,
            material=self._rt.opts.src,
            pack=self._rt.opts.pack,
            profile=self._rt.opts.profile,
            owner=self.owner,
            arch=self._arch,
            backend_name=self._rt.backend.name,
            on_hit=lambda plan: console.print(
                f"[cyan]Ledger hit (survey):[/cyan] reusing cached survey "
                f"({len(plan['jobs'])} jobs, shape: {plan['shape']})"
            ),
        )

    def batches(
        self, assigned: list[tuple[_AuthorUnit, AuthorSpec]]
    ) -> list[tuple[list[_AuthorUnit], AuthorSpec]]:
        return [([u], w) for u, w in assigned]

    async def claim_author(
        self, batch: list[_AuthorUnit], writer: AuthorSpec, survey_id: str
    ) -> tuple[str | None, LeaseHeartbeat | None]:
        assert self.ledger is not None and self.owner is not None
        unit = batch[0]
        claim = await claim_author_unit(
            self.ledger,
            survey_id,
            unit.job,
            occurrence=unit.occurrence,
            addendum=unit.addendum,
            author_template=TEMPLATE,
            scigrade=SCIGRADE,
            env_dir=self._env_dir,
            material=self._rt.opts.src,
            pack=self._rt.opts.pack,
            profile=self._rt.opts.profile,
            owner=self.owner,
            arch=self._arch,
            backend_name=self._rt.backend.name,
            agent=writer.canonical_agent,
            model=writer.model,
            kwargs=writer.kwargs or None,
        )
        label = f"{writer.alias}:{unit.label}" if len(self._rt.writers) > 1 else unit.label
        if claim.outcome == "already_done" and claim.record is not None:
            console.print(f"[cyan]Ledger hit (author):[/cyan] {label} ({claim.record.status})")
            return ("done" if claim.record.status == "done" else "failed_hit"), None
        if claim.outcome == "busy" and claim.record is not None:
            console.print(
                f"[yellow]Ledger busy (author):[/yellow] {label} "
                f"(claimed by {claim.record.owner})"
            )
            return "busy", None
        return None, claim.heartbeat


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
        _fence.fence(task, internals, is_service, max_words=opts.max_words, profile=opts.profile)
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
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    author_job: Path,
    writer: AuthorSpec,
) -> dict[str, Any]:
    opts = rt.opts
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    return {
        "environment": rt.resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": writer.agent,
        "model": writer.model,
        "writer": writer.to_record(),
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
        **({"pack": rt.loaded_pack.root.name} if rt.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
        **profile_manifest_fields(opts.profile),
    }


def _write_ungated(tasks: list[Path], record: dict[str, Any]) -> None:
    for task in tasks:
        (task / "generation.json").write_text(json.dumps(record, indent=2))
        console.print(f"[blue]Written (ungated):[/blue] {task}")


async def _finish_gated(
    hb: LeaseHeartbeat | None, verdicts: dict[Path, dict[str, Any]], author_job: Path
) -> str:
    kept = [t.name for t, v in verdicts.items() if v["kept"]]
    if kept:
        await commit_heartbeat(
            hb, "done", {"kept": True, "tasks": kept, "author_job": str(author_job)}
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
            "author_job": str(author_job),
        },
    )
    return "failed"


async def _triage_generate_easy(
    task: Path,
    trial_refs: list[dict[str, Any]],
    rt: _GenerateRuntime,
) -> dict[str, Any] | None:
    opts = rt.opts
    assert opts.triage is not None
    triage_harness = Harness(
        rt.eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        concurrent=1,
        backend=rt.backend,
        profile=DEFAULT_PROFILE,
    )
    try:
        return await triage_single_solver_task(
            task,
            opts.triage,
            triage_harness,
            trial_refs=trial_refs,
            solver=opts.solver,
            solver_k=opts.solver_k,
            max_pass_rate=opts.max_pass_rate,
            heavy_probes_run=not opts.probe_first,
            profile=opts.profile,
        )
    except ValueError:
        return None


def _classify_triage_drop(
    task: Path,
    trial_refs: list[dict[str, Any]],
    rt: _GenerateRuntime,
    reason: str,
) -> HardenDecision:
    opts = rt.opts
    try:
        report, _ = load_triage_report(task)
    except ValueError:
        return HardenDecision(action="drop", reason=reason, drop_kind="triage")
    max_passes = _max_solver_passes(opts.solver_k, opts.max_pass_rate)
    t_drop = triage_drop_reason(
        report,
        solver_passes=int(report.get("solver_passes", 0)),
        solver_k=opts.solver_k,
        max_passes=max_passes,
        require_zero_audit=opts.require_zero_audit,
    )
    if not t_drop:
        return HardenDecision(action="drop", reason=reason, drop_kind="gate")
    mode = decide_harden_mode(report, prior_task=task, env=rt.resolved_env, allow_deepen=False)
    if mode is None:
        return HardenDecision(action="drop", reason=reason, drop_kind="triage")
    return HardenDecision(
        action="harden",
        mode=mode,
        reason=reason,
        triage_report=report,
        trial_refs=tuple(trial_refs),
        drop_kind="triage",
    )


async def _classify_easy_drop(
    task: Path,
    trial_refs: list[dict[str, Any]],
    rt: _GenerateRuntime,
    reason: str,
) -> HardenDecision:
    if why := anti_scaffold_reason(task, rt.resolved_env):
        console.print(
            f"[yellow]Skipping harden (deepen): {_escape_markup(task.name)}: "
            f"{_escape_markup(why)}[/yellow]",
            soft_wrap=True,
        )
        return HardenDecision(action="drop", reason=reason, drop_kind="condition")
    report = await _triage_generate_easy(task, trial_refs, rt)
    mode = decide_harden_mode(report, prior_task=task, env=rt.resolved_env, allow_deepen=True)
    if mode is None or report is None:
        return HardenDecision(action="drop", reason=reason, drop_kind="condition")
    return HardenDecision(
        action="harden",
        mode=mode,
        reason=reason,
        triage_report=report,
        trial_refs=tuple(trial_refs),
        drop_kind="condition",
    )


async def _classify_generate_drop(
    task: Path,
    verdict: dict[str, Any],
    trial_refs: list[dict[str, Any]],
    rt: _GenerateRuntime,
) -> HardenDecision:
    reason = str(verdict.get("reason") or "")
    if reason.startswith(("solver raised:", "solver graded only")):
        return HardenDecision(action="drop", reason=reason, drop_kind="gate")
    if "triage" in verdict and (task / "triage.json").is_file():
        return _classify_triage_drop(task, trial_refs, rt, reason)
    if reason.startswith("too easy:"):
        return await _classify_easy_drop(task, trial_refs, rt, reason)
    return HardenDecision(action="drop", reason=reason, drop_kind="gate")


def _generate_harden_config(
    rt: _GenerateRuntime, plan: dict[str, Any], hook: _GenerateHook, writer: AuthorSpec
) -> HardenLoopConfig:
    opts = rt.opts
    return HardenLoopConfig(
        max_rounds=opts.harden_rounds,
        env=rt.resolved_env,
        env_dir=resolve_env_dir(rt.resolved_env),
        agent=writer.agent,
        model=writer.model,
        material=opts.src,
        env_type=rt.eff_env_type,
        jobs_dir=opts.jobs_dir,
        quiet=opts.quiet,
        pack=opts.pack,
        min_mutants=opts.min_mutants,
        max_words=opts.max_words,
        profile=opts.profile,
        author_timeout=opts.author_timeout,
        backend=rt.backend,
        arch=rt.backend.arch(),
        ledger=hook.ledger,
        owner=hook.owner or make_owner(),
        internals=list(plan["internals"]),
        service=plan["shape"] == "service",
        slot_pool=rt.slot_pool
        or (SlotPool(opts.concurrent) if opts.concurrent is not None else None),
        on_event=lambda msg: console.print(
            f"[yellow]{_escape_markup(msg)}[/yellow]", soft_wrap=True
        ),
        agent_kwargs=writer.kwargs or None,
        writer=writer,
        writer_pool=rt.writer_pool,
    )


def _dispose_generate_drop(
    task: Path, verdict: dict[str, Any], opts: GenerateOptions
) -> dict[str, Any]:
    if not task.exists() or opts.keep_on_drop:
        return verdict
    disposed = dispose_failed(
        task,
        str(verdict.get("reason") or ""),
        verdict.get("job"),
        opts.failed_dir,
        keep_on_drop=False,
    )
    return {**verdict, "moved_to": disposed["moved_to"]} if "moved_to" in disposed else verdict


def _finalize_generate_loop(
    last_task: Path,
    last_verdict: dict[str, Any],
    loop_res: CandidateLoopResult,
    opts: GenerateOptions,
) -> tuple[Path, dict[str, Any]]:
    if last_verdict.get("kept"):
        return last_task, last_verdict
    if (hres := loop_res.harden_result) is not None and hres.status == "busy":
        shutil.rmtree(last_task, ignore_errors=True)
        return last_task, {"kept": False, "busy": True, "reason": hres.reason, "job": ""}
    if last_verdict.get("busy"):
        return last_task, last_verdict
    return last_task, _dispose_generate_drop(last_task, last_verdict, opts)


@contextlib.asynccontextmanager
async def _maybe_slot(pool: SlotPool | None, slots: int = 1) -> AsyncIterator[None]:
    if pool is None:
        yield
        return
    async with pool.acquire(slots):
        yield


def _gate_concurrent(rt: _GenerateRuntime) -> int | None:
    return 1 if rt.slot_pool is not None else rt.opts.concurrent


def _author_concurrent(rt: _GenerateRuntime, writer: AuthorSpec) -> int | None:
    if rt.slot_pool is not None:
        return 1
    if writer.concurrency is None:
        return rt.opts.concurrent
    if rt.opts.concurrent is None:
        return writer.concurrency
    return min(rt.opts.concurrent, writer.concurrency)


async def _harden_generate_task(
    initial_task: Path,
    base_record: dict[str, Any],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    hook: _GenerateHook,
    writer: AuthorSpec,
) -> tuple[Path, dict[str, Any]]:
    opts = rt.opts
    cfg = _generate_harden_config(rt, plan, hook, writer)
    last: dict[str, Any] = {"task": initial_task, "verdict": {}}

    async def _eval_round(
        cur_task: Path,
        round_num: int,
        _heavy: bool,
        cur_lineage: dict[str, Any] | None,
    ) -> HardenDecision:
        rec = {**base_record, "hardening": cur_lineage} if cur_lineage else base_record
        is_last = round_num >= opts.harden_rounds
        refs_out: dict[Path, list[dict[str, Any]]] = {}
        async with _maybe_slot(rt.slot_pool, 1):
            verdicts = await _gate.gate(
                [cur_task], rt.eff_env_type, opts.jobs_dir, opts.quiet, rec,
                _gate_concurrent(rt), opts.attempts, opts.solver, opts.solver_k, opts.stress,
                pack=opts.pack, failed_dir=opts.failed_dir if is_last else None,
                min_mutants=opts.min_mutants, max_pass_rate=opts.max_pass_rate,
                fast_kill_sec=opts.fast_kill_sec, probe_first=opts.probe_first,
                keep_on_drop=opts.keep_on_drop if is_last else True,
                triage=opts.triage, require_zero_audit=opts.require_zero_audit,
                backend=rt.backend, ledger=hook.ledger, owner=hook.owner,
                profile=opts.profile, trial_refs_out=refs_out,
            )
        verdict = verdicts[cur_task]
        last["task"], last["verdict"] = cur_task, verdict
        if verdict.get("kept"):
            return HardenDecision(action="keep")
        if verdict.get("busy"):
            return HardenDecision(action="transient", reason=str(verdict.get("reason") or ""))
        if is_last:
            return HardenDecision(action="drop", reason=str(verdict.get("reason") or ""))
        return await _classify_generate_drop(cur_task, verdict, refs_out.get(cur_task) or [], rt)

    async def _promote_revised(
        staged: Path,
        _round: int,
        _lineage: dict[str, Any] | None,
        prior_task: Path,
    ) -> RoundGateResult:
        shutil.rmtree(prior_task, ignore_errors=True)
        opts.out.mkdir(parents=True, exist_ok=True)
        dest = unique_dest(opts.out, staged.name)
        shutil.move(str(staged), str(dest))
        return RoundGateResult(passed=True, task=dest)

    with tempfile.TemporaryDirectory(
        prefix="harden-stage-", dir=ensure_jobs_dir(opts.jobs_dir)
    ) as stage_tmp:
        stage_root = Path(stage_tmp)
        loop_res = await run_candidate_rounds(
            initial_task,
            initial_heavy_pending=False,
            initial_lineage=None,
            cfg=cfg,
            stage_dir_for=lambda r: stage_root / f"r-{r}",
            evaluate_round=_eval_round,
            gate_revised=_promote_revised,
        )
    return _finalize_generate_loop(last["task"], last["verdict"], loop_res, opts)


async def _gate_generate_model_free(
    task: Path,
    record: dict[str, Any],
    rt: _GenerateRuntime,
    hook: _GenerateHook,
) -> dict[str, Any]:
    opts = rt.opts
    gate_phase: GatePhase = "fast" if opts.probe_first else "all"
    async with _maybe_slot(rt.slot_pool, 1):
        verdicts = await _gate.gate(
            [task],
            rt.eff_env_type,
            opts.jobs_dir,
            opts.quiet,
            record,
            _gate_concurrent(rt),
            opts.attempts,
            None,
            opts.solver_k,
            opts.stress,
            pack=opts.pack,
            failed_dir=None,
            min_mutants=opts.min_mutants,
            phase=gate_phase,
            include_alternate=opts.probe_first,
            keep_on_drop=True,
            backend=rt.backend,
            ledger=hook.ledger,
            owner=hook.owner,
            profile=opts.profile,
        )
    return verdicts[task]


async def _promote_and_gate_scout_revised(
    staged: Path,
    lineage: dict[str, Any] | None,
    prior_task: Path,
    base_record: dict[str, Any],
    rt: _GenerateRuntime,
    hook: _GenerateHook,
) -> RoundGateResult:
    shutil.rmtree(prior_task, ignore_errors=True)
    rt.opts.out.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(rt.opts.out, staged.name)
    shutil.move(str(staged), str(dest))
    rec = {**base_record, "hardening": lineage} if lineage else base_record
    verdict = await _gate_generate_model_free(dest, rec, rt, hook)
    if not verdict.get("kept"):
        return RoundGateResult(
            passed=False,
            busy=bool(verdict.get("busy")),
            reason=str(verdict.get("reason") or ""),
            task=dest,
        )
    heavy_pending = rt.opts.probe_first and not bool(verdict.get("ledger_hit"))
    return RoundGateResult(passed=True, heavy_pending=heavy_pending, task=dest)


async def _finish_scout_generate_result(
    loop_res: ScoutLoopResult,
    base_record: dict[str, Any],
    rt: _GenerateRuntime,
    hook: _GenerateHook,
) -> tuple[Path, dict[str, Any]]:
    opts = rt.opts
    if loop_res.status == "busy":
        shutil.rmtree(loop_res.task, ignore_errors=True)
        return loop_res.task, {"kept": False, "busy": True, "reason": loop_res.reason, "job": ""}
    if loop_res.status == "error":
        raise RuntimeError(loop_res.reason or "scout failed")
    if loop_res.status != "ready_to_measure":
        write_scout_manifest(loop_res.task, loop_res.scout_rounds, loop_res.lineage)
        job_ref = loop_res.last_triage_job or str(base_record.get("author_job") or "")
        verdict = {"kept": False, "reason": loop_res.reason, "job": job_ref}
        return loop_res.task, _dispose_generate_drop(loop_res.task, verdict, opts)
    (loop_res.task / "triage.json").unlink(missing_ok=True)
    final_rec: dict[str, Any] = {
        **base_record,
        "scout_rounds": [dict(r) for r in loop_res.scout_rounds],
        **({"hardening": dict(loop_res.lineage)} if loop_res.lineage else {}),
    }
    async with _maybe_slot(rt.slot_pool, 1):
        verdict = await _gate.measure_pre_gated_task(
            loop_res.task,
            rt.eff_env_type,
            opts.jobs_dir,
            opts.quiet,
            final_rec,
            _gate_concurrent(rt),
            opts.attempts,
            opts.solver,
            opts.solver_k,
            opts.stress,
            opts.pack,
            heavy_pending=loop_res.heavy_pending,
            failed_dir=opts.failed_dir,
            min_mutants=opts.min_mutants,
            max_pass_rate=opts.max_pass_rate,
            fast_kill_sec=opts.fast_kill_sec,
            keep_on_drop=opts.keep_on_drop,
            triage=opts.triage,
            require_zero_audit=opts.require_zero_audit,
            backend=rt.backend,
            ledger=hook.ledger,
            owner=hook.owner,
            profile=opts.profile,
        )
    return loop_res.task, verdict


async def _scout_generate_task(
    initial_task: Path,
    base_record: dict[str, Any],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    hook: _GenerateHook,
    writer: AuthorSpec,
) -> tuple[Path, dict[str, Any]]:
    opts = rt.opts
    assert opts.triage is not None
    init_verdict = await _gate_generate_model_free(initial_task, base_record, rt, hook)
    if init_verdict.get("busy"):
        return initial_task, init_verdict
    if not init_verdict.get("kept"):
        return initial_task, _dispose_generate_drop(initial_task, init_verdict, opts)
    initial_heavy = opts.probe_first and not bool(init_verdict.get("ledger_hit"))
    cfg = _generate_harden_config(rt, plan, hook, writer)
    solver_harness = Harness(
        rt.eff_env_type, opts.jobs_dir, opts.quiet, _gate_concurrent(rt),
        backend=rt.backend, profile=opts.profile,
    )
    triage_harness = Harness(
        rt.eff_env_type, opts.jobs_dir, opts.quiet, concurrent=1,
        backend=rt.backend, profile=DEFAULT_PROFILE,
    )
    with tempfile.TemporaryDirectory(
        prefix="harden-stage-", dir=ensure_jobs_dir(opts.jobs_dir)
    ) as stage_tmp:
        stage_root = Path(stage_tmp)
        loop_res = await run_scout_harden_loop(
            initial_task,
            opts.scouts,
            initial_heavy_pending=initial_heavy,
            initial_lineage=None,
            solver_harness=solver_harness,
            triage_agent=opts.triage,
            triage_harness=triage_harness,
            harden_cfg=cfg,
            mode="generate",
            stage_dir_for=lambda r: stage_root / f"r-{r}",
            gate_revised=lambda staged, _r, lin, prior: _promote_and_gate_scout_revised(
                staged, lin, prior, base_record, rt, hook
            ),
        )
    return await _finish_scout_generate_result(loop_res, base_record, rt, hook)


async def _gate_fenced(
    fenced: list[Path],
    record: dict[str, Any],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    hook: _GenerateHook,
    writer: AuthorSpec,
) -> dict[Path, dict[str, Any]]:
    opts = rt.opts
    if opts.scouts:
        verdicts: dict[Path, dict[str, Any]] = {}
        for task in fenced:
            final_task, final_verdict = await _scout_generate_task(
                task, record, rt, plan, hook, writer
            )
            verdicts[final_task] = final_verdict
        return verdicts
    if opts.harden_rounds <= 0:
        async with _maybe_slot(rt.slot_pool, 1):
            return await _gate.gate(
                fenced, rt.eff_env_type, opts.jobs_dir, opts.quiet, record,
                _gate_concurrent(rt), opts.attempts, opts.solver, opts.solver_k, opts.stress,
                pack=opts.pack, failed_dir=opts.failed_dir, min_mutants=opts.min_mutants,
                max_pass_rate=opts.max_pass_rate, fast_kill_sec=opts.fast_kill_sec,
                probe_first=opts.probe_first, keep_on_drop=opts.keep_on_drop,
                triage=opts.triage, require_zero_audit=opts.require_zero_audit,
                backend=rt.backend,
                ledger=hook.ledger, owner=hook.owner,
                profile=opts.profile,
            )
    verdicts: dict[Path, dict[str, Any]] = {}
    for task in fenced:
        final_task, final_verdict = await _harden_generate_task(
            task, record, rt, plan, hook, writer
        )
        verdicts[final_task] = final_verdict
    return verdicts


def _record_generate_verdicts(
    verdicts: dict[Path, dict[str, Any]], rt: _GenerateRuntime, writer: AuthorSpec
) -> None:
    for task, verdict in verdicts.items():
        console.print(_format_verdict(task, verdict), soft_wrap=True)
        if verdict.get("kept"):
            rt.writer_tracker.record_kept(writer)
        elif not verdict.get("busy"):
            rt.writer_tracker.record_drop(writer, "gate")


async def _invoke_generate_author(
    batch: list[_AuthorUnit], writer: AuthorSpec, rt: _GenerateRuntime
) -> tuple[list[Path], Path]:
    opts = rt.opts
    extra_kw = {"agent_kwargs": writer.kwargs} if writer.kwargs else {}
    async with rt.writer_pool.acquire(writer):
        async with _maybe_slot(rt.slot_pool, 1):
            return await _author.author(
                rt.resolved_env, writer.agent, writer.model, opts.src,
                [u.addendum for u in batch], rt.eff_env_type, opts.jobs_dir,
                opts.quiet, _author_concurrent(rt, writer),
                pack=opts.pack, min_mutants=opts.min_mutants, backend=rt.backend,
                profile=opts.profile, timeout_sec=opts.author_timeout, **extra_kw,
            )


def _fence_produced_tasks(
    produced: list[Path],
    plan: dict[str, Any],
    rt: _GenerateRuntime,
    writer: AuthorSpec,
) -> list[Path]:
    is_service = plan["shape"] == "service"
    fenced: list[Path] = []
    for one in produced:
        task = _collect_and_fence_one(one, rt.opts, plan["internals"], is_service)
        if task is not None:
            fenced.append(task)
        else:
            rt.writer_tracker.record_drop(writer, "fence")
    return fenced


async def _author_fence_gate(
    batch: list[_AuthorUnit],
    writer: AuthorSpec,
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    hook: _GenerateHook,
    hb: LeaseHeartbeat | None,
) -> str:
    opts = rt.opts
    rt.writer_tracker.record_attempt(writer)
    produced, author_job = await _invoke_generate_author(batch, writer, rt)
    if not produced:
        rt.writer_tracker.record_drop(writer, "author")
        suffix = f" for {batch[0].label}" if hook.ledger is not None else ""
        console.print(f"[red]No task written{suffix} (job: {author_job})[/red]")
        await commit_heartbeat(
            hb, "failed", {"reason": "no task written", "author_job": str(author_job)}
        )
        return "failed"

    fenced = _fence_produced_tasks(produced, plan, rt, writer)
    if not fenced:
        await commit_heartbeat(
            hb, "failed", {"reason": "fence rejected", "author_job": str(author_job)}
        )
        return "failed"

    record = _build_record(rt, plan, survey_job, author_job, writer)
    if opts.no_gate:
        _write_ungated(fenced, record)
        for _ in fenced:
            rt.writer_tracker.record_kept(writer)
        await commit_heartbeat(
            hb,
            "done",
            {"tasks": [t.name for t in fenced], "ungated": True, "author_job": str(author_job)},
        )
        return "kept"

    verdicts = await _gate_fenced(fenced, record, rt, plan, hook, writer)
    _record_generate_verdicts(verdicts, rt, writer)
    return await _finish_gated(hb, verdicts, author_job)


async def _run_author_batch(
    batch: list[_AuthorUnit],
    writer: AuthorSpec,
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    survey_id: str,
    hook: _GenerateHook,
) -> str:
    skip, hb = await hook.claim_author(batch, writer, survey_id)
    if skip is not None:
        return skip
    try:
        return await _author_fence_gate(batch, writer, rt, plan, survey_job, hook, hb)
    finally:
        await release_heartbeat(hb)


async def _run_concurrent_batches(
    batches: list[tuple[list[_AuthorUnit], AuthorSpec]],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    survey_id: str,
    hook: _GenerateHook,
) -> list[str]:
    tasks = [
        asyncio.create_task(_run_author_batch(batch, writer, rt, plan, survey_job, survey_id, hook))
        for batch, writer in batches
    ]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _finish_batch(
    outcomes: list[str], rt: _GenerateRuntime | None = None
) -> None:
    if rt is not None and len(rt.writers) > 1:
        if line := format_writer_summary_line(rt.writer_tracker.snapshot()):
            console.print(f"[blue]{_escape_markup(line)}[/blue]", soft_wrap=True)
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


def _generate_preflight_agents(
    opts: GenerateOptions, writers: tuple[AuthorSpec, ...]
) -> list[tuple[str, AgentConfig]]:
    agents: list[tuple[str, AgentConfig]] = [
        (f"author '{w.alias}'" if len(writers) > 1 else "author", w.agent_config())
        for w in writers
    ]
    for scout in opts.scouts:
        agents.append((f"scout '{scout.alias}'", scout.agent_config()))
    if opts.solver is not None:
        agents.append(("solver", opts.solver))
    if opts.triage is not None:
        agents.append(("triage", opts.triage))
    return agents


def _gate_preflight_agents(
    solver: AgentConfig | None, triage: AgentConfig | None
) -> list[tuple[str, AgentConfig]]:
    agents: list[tuple[str, AgentConfig]] = []
    if solver is not None:
        agents.append(("solver", solver))
    if triage is not None:
        agents.append(("triage", triage))
    return agents


async def _execute_assigned_batches(
    assigned: list[tuple[_AuthorUnit, AuthorSpec]],
    rt: _GenerateRuntime,
    plan: dict[str, Any],
    survey_job: Path,
    survey_id: str,
    hook: _GenerateHook,
) -> list[str]:
    if len(rt.writers) > 1:
        batches = [([u], w) for u, w in assigned]
        return await _run_concurrent_batches(batches, rt, plan, survey_job, survey_id, hook)
    return [
        await _run_author_batch(batch, writer, rt, plan, survey_job, survey_id, hook)
        for batch, writer in hook.batches(assigned)
    ]


async def _run_generate(opts: GenerateOptions) -> None:
    _cli.validate_drop_disposition(opts.failed_dir, opts.keep_on_drop)
    _cli.validate_author_timeout(opts.author_timeout)
    writers = resolve_authors(opts.authors, opts.agent, opts.model, required=True)
    _cli.validate_harden_rounds(
        opts.harden_rounds,
        triage=opts.triage,
        no_gate=opts.no_gate,
        solver=opts.solver,
        require_solver=True,
    )
    _cli.validate_scout_options(
        opts.scouts,
        triage=opts.triage,
        no_gate=opts.no_gate,
        solver=opts.solver,
        require_solver=True,
    )
    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    resolved_env = resolve_env(opts.env, loaded_pack)
    _cli.preflight_agent_credentials(
        _generate_preflight_agents(opts, writers), skip=opts.skip_cred_check
    )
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
        writers=writers,
        writer_pool=WriterPool(writers),
        slot_pool=SlotPool(opts.concurrent or 4) if len(writers) > 1 else None,
        writer_tracker=WriterTracker(writers),
    )
    ledger = _cli.open_settings_ledger(settings)
    survey_writer = writers[0]
    survey_kw = {"agent_kwargs": survey_writer.kwargs} if survey_writer.kwargs else {}
    try:
        hook: _GenerateHook = (
            _LedgerGenerateHook(rt, ledger) if ledger is not None else _GenerateHook()
        )
        plan, survey_job, survey_id = await hook.run_survey(
            opts.survey_file,
            lambda: _survey.survey(
                rt.resolved_env, survey_writer.agent, survey_writer.model, opts.src,
                rt.eff_env_type, opts.jobs_dir, opts.quiet,
                pack=opts.pack, backend=rt.backend, profile=opts.profile, **survey_kw,
            ),
        )
        assigned = assign_writer_units(plan, writers, opts.n)
        outcomes = await _execute_assigned_batches(assigned, rt, plan, survey_job, survey_id, hook)
        _finish_batch(outcomes, rt)
    finally:
        if ledger is not None:
            ledger.close()


@app.command(short_help="Survey an environment, author tasks, fence, and gate them.")
def generate(
    out: Annotated[Path, Option("-o", "--out", help="Directory to write kept tasks.")],
    env: _cli.EnvOption = None,
    author: _cli.AuthorOption = None,
    agent: _cli.OptionalAgentOption = None,
    model: _cli.ModelOption = None,
    n: Annotated[
        int | None,
        Option("-n", help="Tasks to author, one per surveyed job (default: every job)."),
    ] = None,
    survey_file: _cli.SurveyFileOption = None,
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
    concurrent: _cli.ConcurrentOption = None,
    author_timeout: _cli.AuthorTimeoutOption = None,
    scout: _cli.ScoutOption = None,
    harden_rounds: _cli.HardenRoundsOption = policy.HARDEN_ROUNDS,
    src: _cli.FromOption = None,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    skip_cred_check: _cli.SkipCredCheckOption = False,
) -> None:
    """Survey ENV, author one task per job in a privileged copy of it, fence, then gate."""
    try:
        _cli.validate_drop_disposition(failed_dir, keep_on_drop)
        validated_timeout = _cli.validate_author_timeout(author_timeout)
        writers = resolve_authors(author, agent, model, required=True)
        active_profile = _cli.resolve_profile(profile)
        solver = None if no_gate else _cli.resolve_solver(no_solver, solver_agent, solver_model)
        triage = None if no_gate else _cli.resolve_triage(triage_agent, triage_model)
        scouts = parse_scouts(scout)
        validated_harden = _cli.validate_harden_rounds(
            harden_rounds,
            triage=triage,
            no_gate=no_gate,
            solver=solver,
            require_solver=True,
        )
        validated_scouts = _cli.validate_scout_options(
            scouts,
            triage=triage,
            no_gate=no_gate,
            solver=solver,
            require_solver=True,
        )
        opts = GenerateOptions(
            env=env, out=out, agent=None, model=None, authors=writers, src=src, n=n,
            env_type=env_type, jobs_dir=jobs_dir, quiet=quiet, concurrent=concurrent,
            attempts=attempts, solver=solver, solver_k=solver_k,
            max_pass_rate=max_pass_rate, fast_kill_sec=fast_kill_sec,
            triage=triage, require_zero_audit=require_zero_audit,
            survey_file=survey_file, stress=stress, pack=pack,
            probe_first=probe_first, keep_on_drop=keep_on_drop,
            no_gate=no_gate, failed_dir=failed_dir,
            min_mutants=min_mutants, max_words=max_words,
            backend=backend, ledger=ledger, no_ledger=no_ledger,
            profile=active_profile, author_timeout=validated_timeout,
            harden_rounds=validated_harden, scouts=validated_scouts,
            skip_cred_check=skip_cred_check,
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
    probe_first: _cli.ProbeFirstOption = False,
    failed_dir: _cli.FailedDirOption = None,
    keep_on_drop: _cli.KeepOnDropOption = False,
    concurrent: _cli.GateConcurrentOption = 1,
    backend: _cli.BackendOption = None,
    env_type: _cli.EnvTypeOption = None,
    ledger: _cli.LedgerOption = None,
    no_ledger: _cli.NoLedgerOption = False,
    jobs_dir: _cli.JobsDirOption = None,
    quiet: _cli.QuietOption = False,
    skip_cred_check: _cli.SkipCredCheckOption = False,
) -> None:
    try:
        _cli.validate_drop_disposition(failed_dir, keep_on_drop)
        active_profile = _cli.resolve_profile(profile)
        solver = _cli.resolve_solver(no_solver, solver_agent, solver_model)
        triage = _cli.resolve_triage(triage_agent, triage_model)
        _cli.preflight_agent_credentials(
            _gate_preflight_agents(solver, triage), skip=skip_cred_check
        )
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
                    profile=active_profile,
                )
            )
        finally:
            if active_ledger is not None:
                active_ledger.close()
        _report(verdicts)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
