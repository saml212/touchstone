"""Evaluation decisions, triage, gating phases, and task publishing for the modes engine."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import gate, policy
from ..conditions import Condition, ModelStats
from ..gate.hook import GatePhase
from ..gate.record import dispose_failed, move_failed
from ..gate.triage import multi_target_triage_drop_reason, triage_multi_target_task, triage_summary
from ..harness import Harness, material_hashes, unique_dest
from ..ledger import LeaseHeartbeat, task_content_hash
from ..profiles import DEFAULT_PROFILE, profile_manifest_fields
from ..writers import AuthorSpec
from .report import write_bank_index
from .solver import TargetEvalOutcome, record_model_rates

if TYPE_CHECKING:
    from .engine import EngineOptions, _EngineRuntime, _EngineState


def _emit(opts: EngineOptions, message: str) -> None:
    if opts.on_event is not None:
        opts.on_event(message)


def _dispose_path(task: Path, opts: EngineOptions) -> str:
    if opts.keep_on_drop or not task.exists():
        return ""
    if opts.failed_dir is None:
        shutil.rmtree(task, ignore_errors=True)
        return ""
    return f" (moved to {move_failed(task, opts.failed_dir)})"


def _stop_reason_for_cap(opts: EngineOptions) -> str:
    return "target_reached" if opts.target_kept is not None else "max_kept_reached"


def _worker_count(rt: _EngineRuntime) -> int:
    opts = rt.opts
    count = (
        min(opts.concurrent, len(rt.source_tasks))
        if rt.curating
        else (opts.author_concurrency or opts.concurrent)
    )
    if opts.max_tasks is not None:
        count = min(count, opts.max_tasks)
    return max(1, count)


def _gate_concurrency(rt: _EngineRuntime) -> int:
    return max(1, rt.slot_pool.capacity // _worker_count(rt))


def _build_curation_record(rt: _EngineRuntime, src_task: Path) -> dict[str, Any]:
    opts = rt.opts
    changed = policy.overrides(min_mutants=opts.min_mutants)
    return {
        "mode": opts.mode,
        "condition": opts.condition.expression,
        "curated_from": str(src_task),
        **({"pack": rt.loaded_pack.root.name} if rt.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
        **profile_manifest_fields(opts.profile),
    }


def _build_record(
    rt: _EngineRuntime, job_ref: Path, writer: AuthorSpec | None = None
) -> dict[str, Any]:
    if rt.curating:
        return _build_curation_record(rt, job_ref)
    assert rt.resolved_env is not None and rt.plan is not None and rt.survey_job is not None
    assert writer is not None
    opts = rt.opts
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    return {
        "environment": rt.resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": writer.agent,
        "model": writer.model,
        "writer": writer.to_record(),
        "survey": rt.plan,
        "survey_job": str(rt.survey_job),
        "author_job": str(job_ref),
        "mode": opts.mode,
        "condition": opts.condition.expression,
        **({"pack": rt.loaded_pack.root.name} if rt.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
        **profile_manifest_fields(opts.profile),
    }


async def _run_gate_phase(
    tasks: list[Path],
    phase: GatePhase,
    author_job: Path,
    rt: _EngineRuntime,
    *,
    extra_record: Mapping[str, Any] | None = None,
    include_alternate: bool = False,
    writer: AuthorSpec | None = None,
) -> dict[Path, dict[str, Any]]:
    opts = rt.opts
    base_record = _build_record(rt, author_job, writer)
    record = {**base_record, **dict(extra_record)} if extra_record else base_record
    async with rt.slot_pool.acquire(_gate_concurrency(rt)) as granted_gate:
        return await gate.gate(
            tasks,
            rt.eff_env_type,
            opts.jobs_dir,
            opts.quiet,
            record,
            granted_gate,
            opts.attempts,
            None,
            opts.solver_k,
            opts.stress,
            pack=opts.pack,
            failed_dir=opts.failed_dir,
            min_mutants=opts.min_mutants,
            phase=phase,
            include_alternate=include_alternate,
            keep_on_drop=opts.keep_on_drop,
            backend=rt.backend,
            ledger=rt.ledger,
            owner=rt.owner,
            profile=opts.profile,
        )


def _record_gate_drops(
    verdicts: dict[Path, dict[str, Any]],
    opts: EngineOptions,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    *,
    writer: AuthorSpec | None = None,
) -> None:
    for task, verdict in verdicts.items():
        if verdict.get("kept"):
            continue
        reason = str(verdict.get("reason", ""))
        if verdict.get("busy"):
            state.busy_skips += 1
            outcomes.append({"task": task.name, "status": "gate_busy", "reason": reason})
            continue
        state.dropped_gate += 1
        state.writer_tracker.record_drop(writer, "gate")
        _emit(opts, f"Dropped (gate): {task.name}: {reason}")
        outcomes.append({"task": task.name, "status": "gate_dropped", "reason": reason})


@dataclass(frozen=True)
class _EvalDecision:
    stats_map: dict[str, ModelStats] | None = None
    kept: bool = False
    drop_reason: str = ""
    error: str = ""
    busy: bool = False
    fast_kill: bool = False


def _extract_model_stats(
    outcomes: dict[str, TargetEvalOutcome],
) -> tuple[dict[str, ModelStats] | None, str, bool]:
    stats_map: dict[str, ModelStats] = {}
    for alias, out in outcomes.items():
        if out.busy:
            return None, out.error, True
        if out.error or out.stats is None or not out.stats.is_complete:
            return None, out.error or f"incomplete solver result for {alias}", False
        stats_map[alias] = out.stats
    return stats_map, "", False


def _outcome_issue(outcomes: dict[str, TargetEvalOutcome]) -> _EvalDecision | None:
    if busy := next((o for o in outcomes.values() if o.busy), None):
        return _EvalDecision(error=busy.error, busy=True)
    if err := next((o for o in outcomes.values() if o.error), None):
        return _EvalDecision(error=err.error)
    if fk := next((o for o in outcomes.values() if o.fast_kill_reason), None):
        stats_map, _ = _collect_partial_stats(outcomes)
        return _EvalDecision(
            stats_map=stats_map, kept=False, drop_reason=fk.fast_kill_reason, fast_kill=True
        )
    return None


def _collect_partial_stats(
    outcomes: dict[str, TargetEvalOutcome],
) -> tuple[dict[str, ModelStats] | None, str]:
    stats_map: dict[str, ModelStats] = {}
    for alias, out in outcomes.items():
        if out.stats is None:
            continue
        if not out.stats.is_complete:
            return None, f"incomplete solver result for {alias}"
        stats_map[alias] = out.stats
    return stats_map, ""


def _all_targets_full(
    stats_map: Mapping[str, ModelStats], runs_by_alias: Mapping[str, int]
) -> bool:
    return all(
        (st := stats_map.get(alias)) is not None and st.is_complete and st.runs >= need
        for alias, need in runs_by_alias.items()
    )


def _format_short_circuit_reason(
    condition: Condition, stats_map: Mapping[str, ModelStats]
) -> str:
    if (missing := condition.missing_metric_error(stats_map, require_present=False)) is not None:
        return f"{missing} (short-circuited)"
    summary = condition.format_stats(stats_map)
    return f"condition not met ({condition.expression}): {summary} (short-circuited)"


def _resolve_short_circuit(
    outcomes: dict[str, TargetEvalOutcome], rt: _EngineRuntime
) -> _EvalDecision:
    stats_map, err = _collect_partial_stats(outcomes)
    if stats_map is None:
        return _EvalDecision(error=err)
    verdict = rt.opts.condition.evaluate_partial(stats_map, planned_runs=rt.runs_by_alias)
    if verdict == "false":
        return _EvalDecision(
            stats_map=stats_map,
            kept=False,
            drop_reason=_format_short_circuit_reason(rt.opts.condition, stats_map),
        )
    if verdict == "true":
        if rt.opts.evaluate_all_targets and not _all_targets_full(stats_map, rt.runs_by_alias):
            return _EvalDecision(error="incomplete solver results for benchmark target")
        return _EvalDecision(stats_map=stats_map, kept=True)
    return _EvalDecision(error="incomplete solver results before condition was decided")


def _resolve_eval_decision(
    outcomes: dict[str, TargetEvalOutcome], rt: _EngineRuntime
) -> _EvalDecision:
    if (issue := _outcome_issue(outcomes)) is not None:
        return issue
    if rt.opts.short_circuit and any(out.short_circuited for out in outcomes.values()):
        return _resolve_short_circuit(outcomes, rt)
    stats_map, err, is_busy = _extract_model_stats(outcomes)
    if stats_map is None:
        return _EvalDecision(error=err, busy=is_busy)
    kept, drop_reason = rt.opts.condition.evaluate(stats_map)
    return _EvalDecision(stats_map=stats_map, kept=kept, drop_reason=drop_reason)


def _publish_kept_or_duplicate(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    triage_report: dict[str, Any] | None = None,
    hardening: Mapping[str, Any] | None = None,
    scout_rounds: Sequence[Mapping[str, Any]] | None = None,
    writer: AuthorSpec | None = None,
) -> None:
    content_hash = task_content_hash(task)
    if content_hash in state.seen_hashes:
        shutil.rmtree(task, ignore_errors=True)
        state.skipped_duplicate += 1
        _emit(rt.opts, f"Skipped duplicate: {task.name}")
        outcomes.append({"task": task.name, "status": "duplicate"})
        return
    _commit_kept_task(
        task,
        content_hash,
        stats_map,
        rt,
        state,
        outcomes,
        triage_report,
        hardening,
        scout_rounds=scout_rounds,
        writer=writer,
    )


def _drop_or_skip_before_triage(
    task: Path,
    kept: bool,
    drop_reason: str,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> bool:
    if hb is not None and hb.lost:
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (lease lost): {task.name}")
        outcomes.append({"task": task.name, "status": "lease_lost"})
        return True
    if not kept:
        dispose_failed(
            task, drop_reason, str(author_job), rt.opts.failed_dir, rt.opts.keep_on_drop
        )
        state.dropped_condition += 1
        state.writer_tracker.record_drop(writer, "condition")
        _emit(rt.opts, f"Dropped: {task.name}: {drop_reason}")
        outcomes.append(
            {"task": task.name, "status": "condition_dropped", "reason": drop_reason}
        )
        return True
    if state.cap_reached():
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (cap reached): {task.name}")
        outcomes.append({"task": task.name, "status": "cap_dropped", "reason": "cap_reached"})
        return True
    if task_content_hash(task) in state.seen_hashes:
        shutil.rmtree(task, ignore_errors=True)
        state.skipped_duplicate += 1
        _emit(rt.opts, f"Skipped duplicate: {task.name}")
        outcomes.append({"task": task.name, "status": "duplicate"})
        return True
    return False


async def _run_survivor_triage(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    *,
    heavy_probes_run: bool = True,
) -> tuple[dict[str, Any] | None, str, str]:
    required = rt.opts.condition.required_models
    if rt.opts.triage is None:
        why = multi_target_triage_drop_reason(
            None,
            stats_map=stats_map,
            required_targets=required,
            require_zero_audit=rt.opts.require_zero_audit,
        )
        return None, why, ""
    triage_harness = Harness(
        rt.eff_env_type,
        rt.opts.jobs_dir,
        rt.opts.quiet,
        concurrent=1,
        backend=rt.backend,
        profile=DEFAULT_PROFILE,
    )
    triage_agent = rt.opts.triage.name or rt.opts.triage.import_path
    try:
        async with rt.slot_pool.acquire(1, agent=triage_agent, model=rt.opts.triage.model_name):
            report = await triage_multi_target_task(
                task,
                rt.opts.triage,
                triage_harness,
                stats_map,
                mode=rt.opts.mode,
                condition_expr=rt.opts.condition.expression,
                required_targets=required,
                heavy_probes_run=heavy_probes_run,
                profile=rt.opts.profile,
            )
    except ValueError as exc:
        return None, "", str(exc)
    why = multi_target_triage_drop_reason(
        report,
        stats_map=stats_map,
        required_targets=required,
        require_zero_audit=rt.opts.require_zero_audit,
    )
    return report, why, ""


def _skip_after_triage(
    task: Path,
    triage_report: dict[str, Any] | None,
    triage_reason: str,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> bool:
    if hb is not None and hb.lost:
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (lease lost): {task.name}")
        outcomes.append({"task": task.name, "status": "lease_lost"})
        return True
    if triage_reason:
        job_ref = str(triage_report["triage_job"]) if triage_report else str(author_job)
        dispose_failed(task, triage_reason, job_ref, rt.opts.failed_dir, rt.opts.keep_on_drop)
        state.dropped_triage += 1
        state.writer_tracker.record_drop(writer, "triage")
        _emit(rt.opts, f"Dropped (triage): {task.name}: {triage_reason}")
        outcomes.append({"task": task.name, "status": "triage_dropped", "reason": triage_reason})
        return True
    if state.cap_reached():
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (cap reached): {task.name}")
        outcomes.append({"task": task.name, "status": "cap_dropped", "reason": "cap_reached"})
        return True
    if task_content_hash(task) in state.seen_hashes:
        shutil.rmtree(task, ignore_errors=True)
        state.skipped_duplicate += 1
        _emit(rt.opts, f"Skipped duplicate: {task.name}")
        outcomes.append({"task": task.name, "status": "duplicate"})
        return True
    return False


def _finalize_heavy_survivor(
    task: Path,
    heavy_verdicts: dict[Path, dict[str, Any]],
    stats_map: dict[str, ModelStats],
    triage_report: dict[str, Any] | None,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    outcomes: list[dict[str, Any]],
    hardening: Mapping[str, Any] | None = None,
    scout_rounds: Sequence[Mapping[str, Any]] | None = None,
    writer: AuthorSpec | None = None,
) -> None:
    verdict = heavy_verdicts[task]
    if not verdict.get("kept"):
        if verdict.get("busy"):
            shutil.rmtree(task, ignore_errors=True)
        _record_gate_drops(heavy_verdicts, rt.opts, state, outcomes, writer=writer)
        return
    if hb is not None and hb.lost:
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (lease lost): {task.name}")
        outcomes.append({"task": task.name, "status": "lease_lost"})
        return
    if state.cap_reached():
        shutil.rmtree(task, ignore_errors=True)
        _emit(rt.opts, f"Skipped (cap reached): {task.name}")
        outcomes.append({"task": task.name, "status": "cap_dropped", "reason": "cap_reached"})
        return
    _publish_kept_or_duplicate(
        task,
        stats_map,
        rt,
        state,
        outcomes,
        triage_report,
        hardening,
        scout_rounds=scout_rounds,
        writer=writer,
    )


def _heavy_extra_record(
    hardening: Mapping[str, Any] | None,
    scout_rounds: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    extra: dict[str, Any] = {}
    if hardening:
        extra["hardening"] = dict(hardening)
    if scout_rounds:
        extra["scout_rounds"] = [dict(r) for r in scout_rounds]
    return extra or None


def _finish_post_triage(
    task: Path,
    stats_map: dict[str, ModelStats],
    triage_report: dict[str, Any] | None,
    triage_reason: str,
    triage_err: str,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    *,
    heavy_pending: bool,
    hardening: Mapping[str, Any] | None,
    scout_rounds: Sequence[Mapping[str, Any]] | None,
    writer: AuthorSpec | None = None,
) -> bool:
    if _handle_triage_error(task, triage_report, triage_err, rt, state, outcomes):
        return True
    if _skip_after_triage(
        task, triage_report, triage_reason, rt, state, hb, author_job, outcomes, writer
    ):
        return True
    if not heavy_pending:
        _publish_kept_or_duplicate(
            task,
            stats_map,
            rt,
            state,
            outcomes,
            triage_report,
            hardening,
            scout_rounds=scout_rounds,
            writer=writer,
        )
        return True
    return False


async def _publish_evaluated(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    *,
    decision: _EvalDecision | None = None,
    heavy_pending: bool = False,
    hardening: Mapping[str, Any] | None = None,
    scout_rounds: Sequence[Mapping[str, Any]] | None = None,
    writer: AuthorSpec | None = None,
) -> None:
    kept, drop_reason = (
        (decision.kept, decision.drop_reason)
        if decision is not None
        else rt.opts.condition.evaluate(stats_map)
    )
    async with state.publish_lock:
        if _drop_or_skip_before_triage(
            task, kept, drop_reason, rt, state, hb, author_job, outcomes, writer
        ):
            return
    triage_report, triage_reason, triage_err = await _run_survivor_triage(
        task, stats_map, rt, heavy_probes_run=not heavy_pending
    )
    async with state.publish_lock:
        if _finish_post_triage(
            task,
            stats_map,
            triage_report,
            triage_reason,
            triage_err,
            rt,
            state,
            hb,
            author_job,
            outcomes,
            heavy_pending=heavy_pending,
            hardening=hardening,
            scout_rounds=scout_rounds,
            writer=writer,
        ):
            return
    extra = _heavy_extra_record(hardening, scout_rounds)
    heavy_verdicts = await _run_gate_phase(
        [task], "heavy", author_job, rt, extra_record=extra, writer=writer
    )
    async with state.publish_lock:
        _finalize_heavy_survivor(
            task,
            heavy_verdicts,
            stats_map,
            triage_report,
            rt,
            state,
            hb,
            outcomes,
            hardening,
            scout_rounds=scout_rounds,
            writer=writer,
        )


def _sync_kept_triage_path(dest: Path, triage_report: dict[str, Any] | None) -> None:
    triage_path = dest / "triage.json"
    if triage_report is None or not triage_path.is_file():
        return
    saved = {**triage_report, "task_dir": str(dest)}
    triage_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def _commit_kept_task(
    task: Path,
    content_hash: str,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    triage_report: dict[str, Any] | None = None,
    hardening: Mapping[str, Any] | None = None,
    scout_rounds: Sequence[Mapping[str, Any]] | None = None,
    writer: AuthorSpec | None = None,
) -> None:
    extra: dict[str, Any] = {
        "mode": rt.opts.mode,
        "condition": rt.opts.condition.expression,
        **profile_manifest_fields(rt.opts.profile),
    }
    if triage_report is not None:
        extra["triage"] = triage_summary(triage_report)
        extra["triage_job"] = triage_report["triage_job"]
    if hardening:
        extra["hardening"] = dict(hardening)
    if scout_rounds:
        extra["scout_rounds"] = [dict(r) for r in scout_rounds]
    record_model_rates(task, stats_map, extra)
    rt.opts.out.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(rt.opts.out, task.name)
    shutil.move(str(task), str(dest))
    _sync_kept_triage_path(dest, triage_report)
    state.seen_hashes.add(content_hash)
    state.kept_tasks.append(dest)
    state.added_kept += 1
    state.writer_tracker.record_kept(writer)
    if hardening:
        state.kept_after_harden += 1
    if rt.opts.mode == "factory":
        write_bank_index(
            rt.opts.out,
            targets=rt.opts.targets,
            condition=rt.opts.condition,
            profile=rt.opts.profile,
            writers=rt.writers,
            writer_stats=state.writer_tracker.snapshot(),
        )
    outcomes.append({"task": task.name, "status": "kept", "dest": dest.name})
    rates_note = ", ".join(f"{a}={s.passes}/{s.runs}" for a, s in sorted(stats_map.items()))
    _emit(rt.opts, f"Kept ({state.total_kept}): {dest} [{rates_note}]")


def _record_solver_skip(
    task: Path,
    err: str,
    is_busy: bool,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    if is_busy:
        state.busy_skips += 1
        _emit(rt.opts, f"Skipped (busy): {task.name}: {err}")
        outcomes.append({"task": task.name, "status": "solver_busy", "reason": err})
        return
    state.solver_errors += 1
    state.consecutive_solver_errors += 1
    _emit(rt.opts, f"Skipped (solver error): {task.name}: {err}")
    outcomes.append({"task": task.name, "status": "solver_error", "reason": err})
    if state.consecutive_solver_errors >= rt.opts.max_consecutive_solver_errors:
        _emit(
            rt.opts,
            f"Stopping after {state.consecutive_solver_errors} consecutive solver errors "
            f"(last: {err})",
        )
        state.request_stop("consecutive_solver_errors")


def _record_triage_skip(
    task: Path,
    err: str,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    shutil.rmtree(task, ignore_errors=True)
    state.triage_errors += 1
    state.consecutive_triage_errors += 1
    _emit(rt.opts, f"Skipped (triage error): {task.name}: {err}")
    outcomes.append({"task": task.name, "status": "triage_error", "reason": err})
    if state.consecutive_triage_errors >= rt.opts.max_consecutive_triage_errors:
        _emit(
            rt.opts,
            f"Stopping after {state.consecutive_triage_errors} consecutive triage errors "
            f"(last: {err})",
        )
        state.request_stop("consecutive_triage_errors")


def _handle_triage_error(
    task: Path,
    triage_report: dict[str, Any] | None,
    triage_err: str,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> bool:
    if triage_err:
        _record_triage_skip(task, triage_err, rt, state, outcomes)
        return True
    if triage_report is not None:
        state.consecutive_triage_errors = 0
    return False


def _record_eval_ledger_hits(
    task: Path,
    target_outcomes: Mapping[str, TargetEvalOutcome],
    rt: _EngineRuntime,
    state: _EngineState,
) -> None:
    if not rt.curating:
        return
    for alias, out in target_outcomes.items():
        if out.stats is not None and out.stats.ledger_hit:
            state.ledger_hits += 1
            _emit(rt.opts, f"Ledger hit (eval): {task.name} ({alias})")
