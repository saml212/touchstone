"""Hardening and multi-model scouting loop orchestration for the modes engine."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..conditions import ModelStats
from ..gate.hook import GatePhase
from ..gate.record import dispose_failed, read_manifest
from ..gate.triage import _collect_multi_target_refs
from ..harden import (
    CandidateLoopResult,
    HardenDecision,
    HardenLoopConfig,
    HardenRoundResult,
    RoundGateResult,
    anti_scaffold_reason,
    decide_harden_mode,
    run_candidate_rounds,
)
from ..harness import Harness, unique_dest
from ..ledger import LeaseHeartbeat
from ..profiles import DEFAULT_PROFILE
from ..scout import ScoutLoopResult, run_scout_harden_loop, write_scout_manifest
from ..writers import AuthorSpec
from .publish import (
    _drop_or_skip_before_triage,
    _emit,
    _EvalDecision,
    _finalize_heavy_survivor,
    _publish_evaluated,
    _publish_kept_or_duplicate,
    _record_eval_ledger_hits,
    _record_gate_drops,
    _record_solver_skip,
    _record_triage_skip,
    _resolve_eval_decision,
    _run_gate_phase,
    _run_survivor_triage,
    _skip_after_triage,
)
from .solver import evaluate_targets

if TYPE_CHECKING:
    from .engine import _EngineRuntime, _EngineState


def _engine_harden_config(
    rt: _EngineRuntime, writer: AuthorSpec | None
) -> HardenLoopConfig:
    opts = rt.opts
    internals = list(rt.plan["internals"]) if rt.plan is not None else None
    service = (rt.plan["shape"] == "service") if rt.plan is not None else None
    agent = writer.agent if writer is not None else (opts.agent or "")
    model = writer.model if writer is not None else opts.model
    agent_kwargs = (writer.kwargs or None) if writer is not None else None
    return HardenLoopConfig(
        max_rounds=opts.harden_rounds,
        env=rt.resolved_env,
        env_dir=rt.env_dir,
        agent=agent,
        model=model,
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
        arch=rt.arch,
        ledger=rt.ledger,
        owner=rt.owner,
        internals=internals,
        service=service,
        slot_pool=rt.slot_pool,
        on_event=opts.on_event,
        agent_kwargs=agent_kwargs,
        writer=writer,
        writer_pool=rt.writer_pool,
    )


def _skip_on_lease_or_cap(
    task: Path,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    outcomes: list[dict[str, Any]],
) -> bool:
    if hb is not None and hb.lost:
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (lease lost): {task.name}")
        outcomes.append({"task": task.name, "status": "lease_lost"})
        return True
    if state.cap_reached():
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (cap reached): {task.name}")
        outcomes.append({"task": task.name, "status": "cap_dropped", "reason": "cap_reached"})
        return True
    return False


async def _publish_harden_kept(
    task: Path,
    stats_map: dict[str, ModelStats],
    triage_report: dict[str, Any] | None,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
    hardening: Mapping[str, Any] | None,
    writer: AuthorSpec | None = None,
) -> HardenDecision:
    async with state.publish_lock:
        if _skip_after_triage(
            task, triage_report, "", rt, state, hb, author_job, outcomes, writer
        ):
            return HardenDecision(action="transient")
        if not heavy_pending:
            _publish_kept_or_duplicate(
                task, stats_map, rt, state, outcomes, triage_report, hardening, writer=writer
            )
            return HardenDecision(action="keep")
    extra = {"hardening": dict(hardening)} if hardening else None
    heavy_verdicts = await _run_gate_phase(
        [task], "heavy", author_job, rt, extra_record=extra, writer=writer
    )
    async with state.publish_lock:
        _finalize_heavy_survivor(
            task, heavy_verdicts, stats_map, triage_report, rt, state, hb, outcomes,
            hardening, writer=writer,
        )
    return HardenDecision(action="keep")


async def _handle_harden_kept_branch(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
    hardening: Mapping[str, Any] | None,
    writer: AuthorSpec | None = None,
) -> HardenDecision:
    async with state.publish_lock:
        if _drop_or_skip_before_triage(
            task, True, "", rt, state, hb, author_job, outcomes, writer
        ):
            return HardenDecision(action="transient")
    triage_report, triage_reason, triage_err = await _run_survivor_triage(
        task, stats_map, rt, heavy_probes_run=not heavy_pending
    )
    if triage_err:
        async with state.publish_lock:
            _record_triage_skip(task, triage_err, rt, state, outcomes)
        return HardenDecision(action="transient", reason=triage_err)
    if triage_report is not None:
        state.consecutive_triage_errors = 0
    if not triage_reason:
        return await _publish_harden_kept(
            task, stats_map, triage_report, rt, state, hb, author_job, outcomes,
            heavy_pending=heavy_pending, hardening=hardening, writer=writer,
        )
    mode = decide_harden_mode(
        triage_report, prior_task=task, env=rt.resolved_env, allow_deepen=False
    )
    if mode is not None and triage_report is not None:
        refs = _collect_multi_target_refs(task, stats_map)
        return HardenDecision(
            action="harden", mode=mode, reason=triage_reason,
            triage_report=triage_report, trial_refs=tuple(refs), drop_kind="triage",
        )
    async with state.publish_lock:
        _skip_after_triage(
            task, triage_report, triage_reason, rt, state, hb, author_job, outcomes, writer
        )
    return HardenDecision(action="drop", reason=triage_reason, drop_kind="triage")


async def _try_triage_condition_drop(
    task: Path,
    stats_map: dict[str, ModelStats],
    decision: _EvalDecision,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
    allow_deepen: bool,
) -> HardenDecision | None:
    triage_report, _, triage_err = await _run_survivor_triage(
        task, stats_map, rt, heavy_probes_run=not heavy_pending
    )
    if triage_err:
        async with state.publish_lock:
            _record_triage_skip(task, triage_err, rt, state, outcomes)
        return HardenDecision(action="transient", reason=triage_err)
    if triage_report is not None:
        state.consecutive_triage_errors = 0
    mode = decide_harden_mode(
        triage_report, prior_task=task, env=rt.resolved_env, allow_deepen=allow_deepen
    )
    if mode is None or triage_report is None:
        return None
    refs = _collect_multi_target_refs(task, stats_map)
    return HardenDecision(
        action="harden",
        mode=mode,
        reason=decision.drop_reason,
        triage_report=triage_report,
        trial_refs=tuple(refs),
        drop_kind="condition",
    )


async def _classify_condition_drop_for_harden(
    task: Path,
    stats_map: dict[str, ModelStats],
    decision: _EvalDecision,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
) -> HardenDecision | None:
    easy = decision.fast_kill or rt.opts.condition.can_deepen_help(
        stats_map, planned_runs=rt.runs_by_alias
    )
    if easy:
        if why := anti_scaffold_reason(task, rt.resolved_env):
            _emit(rt.opts, f"Skipping harden (deepen): {task.name}: {why}")
            return None
        return await _try_triage_condition_drop(
            task, stats_map, decision, rt, state, outcomes,
            heavy_pending=heavy_pending, allow_deepen=True,
        )
    if rt.opts.condition.missing_metric_error(stats_map, require_present=False) is not None:
        return None
    if not any(st.failures > 0 for st in stats_map.values()):
        return None
    return await _try_triage_condition_drop(
        task, stats_map, decision, rt, state, outcomes,
        heavy_pending=heavy_pending, allow_deepen=False,
    )


async def _handle_harden_drop_branch(
    task: Path,
    stats_map: dict[str, ModelStats],
    decision: _EvalDecision,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
    writer: AuthorSpec | None = None,
) -> HardenDecision:
    async with state.publish_lock:
        if _skip_on_lease_or_cap(task, rt, state, hb, outcomes):
            return HardenDecision(action="transient")
    chosen = await _classify_condition_drop_for_harden(
        task, stats_map, decision, rt, state, outcomes, heavy_pending=heavy_pending
    )
    if chosen is not None:
        return chosen
    async with state.publish_lock:
        _drop_or_skip_before_triage(
            task, False, decision.drop_reason, rt, state, hb, author_job, outcomes, writer
        )
    return HardenDecision(action="drop", reason=decision.drop_reason, drop_kind="condition")


def _record_failed_harden_drop(
    task: Path,
    hres: HardenRoundResult,
    decision: HardenDecision,
    rt: _EngineRuntime,
    state: _EngineState,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    if hres.status == "busy":
        shutil.rmtree(task, ignore_errors=True)
        state.busy_skips += 1
        outcomes.append({"task": task.name, "status": "harden_busy", "reason": hres.reason})
        return
    reason = hres.reason or decision.reason
    job_ref = str(hres.harden_job) if hres.harden_job is not None else str(author_job)
    dispose_failed(task, reason, job_ref, rt.opts.failed_dir, rt.opts.keep_on_drop)
    if hres.status == "fence_dropped":
        state.dropped_fence += 1
        state.writer_tracker.record_drop(writer, "fence")
        outcomes.append({"task": task.name, "status": "fence_dropped", "reason": reason})
    elif decision.drop_kind == "triage":
        state.dropped_triage += 1
        state.writer_tracker.record_drop(writer, "triage")
        outcomes.append({"task": task.name, "status": "triage_dropped", "reason": reason})
    else:
        state.dropped_condition += 1
        state.writer_tracker.record_drop(writer, "condition")
        outcomes.append({"task": task.name, "status": "condition_dropped", "reason": reason})


async def _finalize_harden_loop_result(
    loop_res: CandidateLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    if loop_res.stopped_early:
        async with state.publish_lock:
            if not _skip_on_lease_or_cap(loop_res.task, rt, state, hb, outcomes):
                shutil.rmtree(loop_res.task, ignore_errors=True)
                outcomes.append({"task": loop_res.task.name, "status": "cap_skipped"})
        return
    hres = loop_res.harden_result
    if hres is not None and hres.status != "produced":
        async with state.publish_lock:
            _record_failed_harden_drop(
                loop_res.task, hres, loop_res.decision, rt, state, author_job, outcomes, writer
            )


def _record_harden_progress(state: _EngineState, hres: HardenRoundResult) -> None:
    if hres.ledger_hit:
        state.ledger_hits += 1
    elif hres.status in ("produced", "failed", "fence_dropped"):
        state.harden_rounds_run += 1


async def _eval_one_harden_round(
    cur_task: Path,
    round_num: int,
    cur_heavy: bool,
    cur_lineage: dict[str, Any] | None,
    *,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec,
    evaluate_fn: Callable[..., Any] = evaluate_targets,
) -> HardenDecision:
    target_outcomes = await evaluate_fn(
        cur_task, rt.active_targets, rt.runs_by_alias, solver_harness,
        ledger=rt.ledger, owner=rt.owner, arch=rt.arch, pool=rt.slot_pool,
        condition=rt.opts.condition, short_circuit=rt.opts.short_circuit,
        stop_on_true=not rt.opts.evaluate_all_targets, fast_kill_sec=rt.opts.fast_kill_sec,
    )
    _record_eval_ledger_hits(cur_task, target_outcomes, rt, state)
    decision = _resolve_eval_decision(target_outcomes, rt)
    if decision.busy or decision.error:
        shutil.rmtree(cur_task, ignore_errors=True)
        _record_solver_skip(cur_task, decision.error, decision.busy, rt, state, outcomes)
        return HardenDecision(action="transient", reason=decision.error)
    state.consecutive_solver_errors = 0
    stats_map = decision.stats_map or {}
    if round_num >= rt.opts.harden_rounds:
        await _publish_evaluated(
            cur_task, stats_map, rt, state, hb, author_job, outcomes,
            decision=decision, heavy_pending=cur_heavy, hardening=cur_lineage, writer=writer,
        )
        return HardenDecision(action="keep" if decision.kept else "drop")
    if decision.kept:
        return await _handle_harden_kept_branch(
            cur_task, stats_map, rt, state, hb, author_job, outcomes,
            heavy_pending=cur_heavy, hardening=cur_lineage, writer=writer,
        )
    return await _handle_harden_drop_branch(
        cur_task, stats_map, decision, rt, state, hb, author_job, outcomes,
        heavy_pending=cur_heavy, writer=writer,
    )


def _revised_extra_record(
    writer: AuthorSpec | None, lineage: dict[str, Any] | None
) -> dict[str, Any] | None:
    extra: dict[str, Any] = {}
    if writer is not None:
        extra["agent"] = writer.agent
        extra["model"] = writer.model
        extra["writer"] = writer.to_record()
    if lineage:
        extra["hardening"] = lineage
    return extra or None


async def _gate_revised_task(
    revised: Path,
    lineage: dict[str, Any] | None,
    prior_task: Path,
    *,
    author_job: Path,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> RoundGateResult:
    shutil.rmtree(prior_task, ignore_errors=True)
    gate_phase: GatePhase = "fast" if rt.opts.probe_first else "all"
    verdicts = await _run_gate_phase(
        [revised],
        gate_phase,
        author_job,
        rt,
        extra_record=_revised_extra_record(writer, lineage),
        include_alternate=bool(rt.opts.probe_first and rt.opts.scouts),
        writer=writer,
    )
    verdict = verdicts[revised]
    if verdict.get("ledger_hit"):
        state.ledger_hits += 1
    if not verdict.get("kept"):
        if verdict.get("busy"):
            shutil.rmtree(revised, ignore_errors=True)
        _record_gate_drops(verdicts, rt.opts, state, outcomes, writer=writer)
        return RoundGateResult(
            passed=False,
            busy=bool(verdict.get("busy")),
            reason=str(verdict.get("reason") or ""),
        )
    return RoundGateResult(
        passed=True,
        heavy_pending=rt.opts.probe_first and not bool(verdict.get("ledger_hit")),
    )


def _deadline_reached(rt: _EngineRuntime, state: _EngineState) -> bool:
    if rt.deadline is not None and time.monotonic() >= rt.deadline:
        state.request_stop("time_budget_reached")
        return True
    return False


def _can_continue_hardening(
    rt: _EngineRuntime, state: _EngineState, hb: LeaseHeartbeat | None
) -> bool:
    return (
        not state.stop_event.is_set()
        and not state.cap_reached()
        and not _deadline_reached(rt, state)
        and not (hb is not None and hb.lost)
    )


async def _eval_survivor_with_hardening(
    initial_task: Path,
    initial_heavy: bool,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec,
    *,
    evaluate_fn: Callable[..., Any] = evaluate_targets,
) -> None:
    cfg = _engine_harden_config(rt, writer)
    raw_lin = read_manifest(initial_task).get("hardening")
    initial_lineage = dict(raw_lin) if isinstance(raw_lin, Mapping) else None
    loop_res = await run_candidate_rounds(
        initial_task,
        initial_heavy_pending=initial_heavy,
        initial_lineage=initial_lineage,
        cfg=cfg,
        stage_dir_for=lambda r: unique_dest(rt.stage_root, f"{initial_task.name}-h{r}"),
        evaluate_round=lambda task, r, heavy, lin: _eval_one_harden_round(
            task, r, heavy, lin,
            solver_harness=solver_harness, rt=rt, state=state,
            hb=hb, author_job=author_job, outcomes=outcomes, writer=writer,
            evaluate_fn=evaluate_fn,
        ),
        gate_revised=lambda revised, _r, lin, prior: _gate_revised_task(
            revised, lin, prior,
            author_job=author_job, rt=rt, state=state, outcomes=outcomes, writer=writer,
        ),
        can_continue=lambda _r, _d: _can_continue_hardening(rt, state, hb),
        on_harden_result=lambda _r, hres: _record_harden_progress(state, hres),
    )
    await _finalize_harden_loop_result(loop_res, rt, state, hb, author_job, outcomes, writer)


def _record_scout_ledger_hit(
    task: Path, alias: str, rt: _EngineRuntime, state: _EngineState
) -> None:
    state.ledger_hits += 1
    _emit(rt.opts, f"Ledger hit (scout): {task.name} ({alias})")


def _record_scout_busy(
    loop_res: ScoutLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    if loop_res.busy_stage == "gate":
        return
    shutil.rmtree(loop_res.task, ignore_errors=True)
    state.busy_skips += 1
    status = f"{loop_res.busy_stage or 'scout'}_busy"
    _emit(rt.opts, f"Skipped (busy): {loop_res.task.name}: {loop_res.reason}")
    outcomes.append({"task": loop_res.task.name, "status": status, "reason": loop_res.reason})


def _record_scout_terminal_drop(
    loop_res: ScoutLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    if loop_res.status == "gate_failed":
        return
    write_scout_manifest(loop_res.task, loop_res.scout_rounds, loop_res.lineage)
    hres = loop_res.harden_result
    if loop_res.status in ("harden_failed", "fence_dropped") and hres is not None:
        _record_failed_harden_drop(
            loop_res.task,
            hres,
            HardenDecision(action="drop", reason=loop_res.reason, drop_kind="condition"),
            rt,
            state,
            author_job,
            outcomes,
            writer,
        )
        return
    job_ref = loop_res.last_triage_job or str(author_job)
    dispose_failed(
        loop_res.task, loop_res.reason, job_ref, rt.opts.failed_dir, rt.opts.keep_on_drop
    )
    last_out = loop_res.scout_rounds[-1]["outcome"] if loop_res.scout_rounds else ""
    is_triage_drop = loop_res.status == "stopped_inconclusive" or last_out == "unfair_failure"
    if is_triage_drop:
        state.dropped_triage += 1
        state.writer_tracker.record_drop(writer, "triage")
        status_label = "triage_dropped"
    else:
        state.dropped_condition += 1
        state.writer_tracker.record_drop(writer, "condition")
        status_label = "condition_dropped"
    _emit(rt.opts, f"Dropped (scout): {loop_res.task.name}: {loop_res.reason}")
    outcomes.append({"task": loop_res.task.name, "status": status_label, "reason": loop_res.reason})


def _record_scout_stopped_early(
    loop_res: ScoutLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    outcomes: list[dict[str, Any]],
) -> None:
    if not _skip_on_lease_or_cap(loop_res.task, rt, state, hb, outcomes):
        shutil.rmtree(loop_res.task, ignore_errors=True)
        outcomes.append({"task": loop_res.task.name, "status": "cap_skipped"})


def _record_scout_error(
    loop_res: ScoutLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    if loop_res.error_stage == "triage":
        _record_triage_skip(loop_res.task, loop_res.reason, rt, state, outcomes)
        return
    shutil.rmtree(loop_res.task, ignore_errors=True)
    _record_solver_skip(loop_res.task, loop_res.reason, False, rt, state, outcomes)


async def _finalize_scout_non_measure(
    loop_res: ScoutLoopResult,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    async with state.publish_lock:
        if loop_res.status == "stopped_early":
            _record_scout_stopped_early(loop_res, rt, state, hb, outcomes)
        elif loop_res.status == "busy":
            _record_scout_busy(loop_res, rt, state, outcomes)
        elif loop_res.status == "error":
            _record_scout_error(loop_res, rt, state, outcomes)
        else:
            if loop_res.scout_rounds:
                state.consecutive_solver_errors = 0
                state.consecutive_triage_errors = 0
            _record_scout_terminal_drop(loop_res, rt, state, author_job, outcomes, writer)


async def _measure_scouted_final_task(
    loop_res: ScoutLoopResult,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
    *,
    evaluate_fn: Callable[..., Any] = evaluate_targets,
) -> None:
    final_task = loop_res.task
    (final_task / "triage.json").unlink(missing_ok=True)
    if not _can_continue_hardening(rt, state, hb):
        async with state.publish_lock:
            if not _skip_on_lease_or_cap(final_task, rt, state, hb, outcomes):
                shutil.rmtree(final_task, ignore_errors=True)
                outcomes.append({"task": final_task.name, "status": "cap_skipped"})
        return
    write_scout_manifest(final_task, loop_res.scout_rounds, loop_res.lineage)
    target_outcomes = await evaluate_fn(
        final_task,
        rt.active_targets,
        rt.runs_by_alias,
        solver_harness,
        ledger=rt.ledger,
        owner=rt.owner,
        arch=rt.arch,
        pool=rt.slot_pool,
        condition=rt.opts.condition,
        short_circuit=rt.opts.short_circuit,
        stop_on_true=not rt.opts.evaluate_all_targets,
        fast_kill_sec=rt.opts.fast_kill_sec,
    )
    _record_eval_ledger_hits(final_task, target_outcomes, rt, state)
    decision = _resolve_eval_decision(target_outcomes, rt)
    if decision.busy or decision.error:
        shutil.rmtree(final_task, ignore_errors=True)
        _record_solver_skip(final_task, decision.error, decision.busy, rt, state, outcomes)
        return
    state.consecutive_solver_errors = 0
    await _publish_evaluated(
        final_task,
        decision.stats_map or {},
        rt,
        state,
        hb,
        author_job,
        outcomes,
        decision=decision,
        heavy_pending=loop_res.heavy_pending,
        hardening=loop_res.lineage,
        scout_rounds=loop_res.scout_rounds,
        writer=writer,
    )


async def _eval_survivor_with_scouts(
    initial_task: Path,
    initial_heavy: bool,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
    *,
    evaluate_fn: Callable[..., Any] = evaluate_targets,
) -> None:
    assert rt.opts.triage is not None
    cfg = _engine_harden_config(rt, writer)
    raw_lin = read_manifest(initial_task).get("hardening")
    initial_lineage = dict(raw_lin) if isinstance(raw_lin, Mapping) else None
    triage_harness = Harness(
        rt.eff_env_type,
        rt.opts.jobs_dir,
        rt.opts.quiet,
        concurrent=1,
        backend=rt.backend,
        profile=DEFAULT_PROFILE,
    )
    loop_res = await run_scout_harden_loop(
        initial_task,
        rt.opts.scouts,
        initial_heavy_pending=initial_heavy,
        initial_lineage=initial_lineage,
        solver_harness=solver_harness,
        triage_agent=rt.opts.triage,
        triage_harness=triage_harness,
        harden_cfg=cfg,
        mode=rt.opts.mode,
        stage_dir_for=lambda r: unique_dest(rt.stage_root, f"{initial_task.name}-h{r}"),
        gate_revised=lambda revised, _r, lin, prior: _gate_revised_task(
            revised,
            lin,
            prior,
            author_job=author_job,
            rt=rt,
            state=state,
            outcomes=outcomes,
            writer=writer,
        ),
        can_continue=lambda _r: _can_continue_hardening(rt, state, hb),
        on_harden_result=lambda _r, hres: _record_harden_progress(state, hres),
        on_scout_ledger_hit=lambda t, alias: _record_scout_ledger_hit(t, alias, rt, state),
    )
    if loop_res.status != "ready_to_measure":
        await _finalize_scout_non_measure(loop_res, rt, state, hb, author_job, outcomes, writer)
        return
    if loop_res.scout_rounds:
        state.consecutive_solver_errors = 0
        state.consecutive_triage_errors = 0
    await _measure_scouted_final_task(
        loop_res,
        solver_harness,
        rt,
        state,
        hb,
        author_job,
        outcomes,
        writer,
        evaluate_fn=evaluate_fn,
    )
