"""Shared concurrent production engine for `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

import asyncio
import shutil
import signal
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from harbor.models.environment_type import EnvironmentType

from .. import author, fence, gate, policy, survey
from ..author import TEMPLATE, AuthorUnit, job_addendum
from ..backends import Backend, HarborBackend
from ..conditions import Condition, ModelStats, TargetSpec
from ..gate.record import dispose_failed, move_failed
from ..harness import (
    SCIGRADE,
    STAGE_PREFIX,
    Harness,
    ensure_jobs_dir,
    material_hashes,
    unique_dest,
)
from ..ledger import (
    LeaseHeartbeat,
    LedgerStore,
    RecordStatus,
    canonical_job_key,
    claim_author_unit,
    commit_heartbeat,
    make_owner,
    release_heartbeat,
    resolve_env_dir,
    run_survey_with_ledger,
    task_content_hash,
)
from ..packs import Pack, load_pack, resolve_env
from ..profiles import DEFAULT_PROFILE, get_profile
from ..survey import SURVEY
from .pool import SlotPool
from .report import (
    discover_dataset_tasks,
    load_existing_hashes,
    validate_benchmark_resume,
    write_bank_index,
)
from .solver import TargetEvalOutcome, evaluate_targets, record_model_rates


@dataclass(frozen=True)
class EngineOptions:
    """Configuration for one benchmark or factory engine run."""

    mode: Literal["benchmark", "factory"]
    env: Path | None
    out: Path
    agent: str
    targets: tuple[TargetSpec, ...]
    condition: Condition
    model: str | None = None
    evaluate_all_targets: bool = False
    target_kept: int | None = None
    max_kept: int | None = None
    max_tasks: int | None = None
    max_minutes: float | None = None
    src: Path | None = None
    pack: Path | None = None
    survey_file: Path | None = None
    env_type: EnvironmentType | None = None
    jobs_dir: Path | None = None
    quiet: bool = False
    concurrent: int = 4
    author_concurrency: int | None = None
    attempts: int = policy.ATTEMPTS
    solver_k: int = policy.SOLVER_K
    stress: int = policy.STRESS
    min_mutants: int = policy.MIN_MUTANTS
    max_words: int = policy.MAX_WORDS
    failed_dir: Path | None = None
    keep_on_drop: bool = False
    backend: Backend | None = None
    ledger: LedgerStore | None = None
    profile: str = DEFAULT_PROFILE
    max_consecutive_solver_errors: int = policy.MAX_CONSECUTIVE_SOLVER_ERRORS
    on_event: Callable[[str], None] | None = None


@dataclass(frozen=True)
class EngineSummary:
    """Counters and kept paths produced by one engine run."""

    mode: str
    out: Path
    existing_kept: int
    added_kept: int
    total_kept: int
    attempted: int
    dropped_fence: int
    dropped_gate: int
    dropped_condition: int
    skipped_duplicate: int
    ledger_hits: int
    busy_skips: int
    solver_errors: int
    stopped_reason: str
    kept_tasks: tuple[Path, ...]


@dataclass
class _EngineState:
    opts: EngineOptions
    seen_hashes: set[str]
    existing_kept: int
    added_kept: int = 0
    attempted: int = 0
    dropped_fence: int = 0
    dropped_gate: int = 0
    dropped_condition: int = 0
    skipped_duplicate: int = 0
    ledger_hits: int = 0
    busy_skips: int = 0
    consecutive_busy: int = 0
    solver_errors: int = 0
    consecutive_solver_errors: int = 0
    stopped_reason: str = ""
    kept_tasks: list[Path] = field(default_factory=list)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    fatal_error: BaseException | None = None

    @property
    def total_kept(self) -> int:
        return self.existing_kept + self.added_kept

    def cap_reached(self) -> bool:
        if self.opts.target_kept is not None and self.total_kept >= self.opts.target_kept:
            return True
        if self.opts.max_kept is not None and self.added_kept >= self.opts.max_kept:
            return True
        return False

    def budget_exhausted(self, deadline: float | None) -> str:
        if self.opts.max_tasks is not None and self.attempted >= self.opts.max_tasks:
            return "max_tasks_reached"
        if deadline is not None and time.monotonic() >= deadline:
            return "time_budget_reached"
        return ""

    def record_stop_reason(self, reason: str) -> None:
        if not self.stopped_reason:
            self.stopped_reason = reason

    def request_stop(self, reason: str) -> None:
        self.record_stop_reason(reason)
        self.stop_event.set()


class _JobStream:
    """Round-robin stream of surveyed jobs with monotonically increasing occurrences."""

    def __init__(self, plan: dict[str, Any]) -> None:
        self._jobs: list[dict[str, Any]] = list(plan["jobs"])
        self._shape: str = str(plan["shape"])
        self._internals: list[str] = list(plan["internals"])
        self._counts: dict[tuple[str, ...], int] = {}
        self._seq: int = 0

    @property
    def job_count(self) -> int:
        return len(self._jobs)

    def next_unit(self) -> tuple[int, AuthorUnit]:
        job = self._jobs[self._seq % len(self._jobs)]
        cjk = canonical_job_key(job)
        occ = self._counts.get(cjk, 0)
        self._counts[cjk] = occ + 1
        seq = self._seq
        self._seq += 1
        return seq, AuthorUnit(job, occ, job_addendum(job, self._shape, self._internals))


@dataclass(frozen=True)
class _EngineRuntime:
    opts: EngineOptions
    loaded_pack: Pack | None
    resolved_env: Path
    env_dir: Path
    eff_env_type: EnvironmentType
    backend: Backend
    arch: str
    ledger: LedgerStore | None
    owner: str
    stage_root: Path
    deadline: float | None
    slot_pool: SlotPool
    plan: dict[str, Any]
    survey_job: Path
    survey_id: str
    active_targets: tuple[TargetSpec, ...]
    runs_by_alias: dict[str, int]


def _emit(opts: EngineOptions, message: str) -> None:
    if opts.on_event is not None:
        opts.on_event(message)


def _validate_options(opts: EngineOptions) -> None:
    if opts.keep_on_drop and opts.failed_dir is not None:
        raise ValueError("Pass either --keep-on-drop or --failed-dir, not both.")
    min_ones = (
        ("--n-concurrent", opts.concurrent),
        ("--author-concurrency", opts.author_concurrency),
        ("--count", opts.target_kept),
        ("--max-kept", opts.max_kept),
        ("--max-tasks", opts.max_tasks),
        ("max_consecutive_solver_errors", opts.max_consecutive_solver_errors),
    )
    for flag, val in min_ones:
        if val is not None and val < 1:
            raise ValueError(f"{flag} must be at least 1.")
    if opts.max_minutes is not None and opts.max_minutes <= 0:
        raise ValueError("--max-minutes must be positive.")
    get_profile(opts.profile)


def _effective_env_type(backend: Backend, env_type: EnvironmentType | None) -> EnvironmentType:
    if env_type is not None:
        return env_type
    if isinstance(backend, HarborBackend):
        return backend.env_type
    return EnvironmentType.DOCKER


async def _run_survey(
    opts: EngineOptions,
    resolved_env: Path,
    env_dir: Path,
    eff_env_type: EnvironmentType,
    backend: Backend,
    owner: str,
) -> tuple[dict[str, Any], Path, str]:
    return await run_survey_with_ledger(
        opts.survey_file,
        lambda: survey.survey(
            resolved_env, opts.agent, opts.model, opts.src,
            eff_env_type, opts.jobs_dir, opts.quiet,
            pack=opts.pack, backend=backend, profile=opts.profile,
        ),
        load_survey=survey.load_survey,
        check_survey=survey.check_survey,
        ledger=opts.ledger,
        env_dir=env_dir,
        survey_template=SURVEY,
        material=opts.src,
        pack=opts.pack,
        profile=opts.profile,
        owner=owner,
        arch=backend.arch(),
        backend_name=backend.name,
        on_hit=lambda plan: _emit(
            opts, f"Ledger hit (survey): {len(plan['jobs'])} jobs, shape: {plan['shape']}"
        ),
    )


def _resolve_active_targets(opts: EngineOptions) -> tuple[tuple[TargetSpec, ...], dict[str, int]]:
    min_runs = opts.condition.min_runs(opts.solver_k)
    if opts.evaluate_all_targets:
        runs = {t.alias: max(opts.solver_k, min_runs.get(t.alias, 0)) for t in opts.targets}
        return opts.targets, runs
    selected = tuple(t for t in opts.targets if t.alias in min_runs)
    return selected, min_runs


async def _try_claim_unit(
    rt: _EngineRuntime, unit: AuthorUnit, state: _EngineState, job_count: int
) -> tuple[str, LeaseHeartbeat | None]:
    claim = await claim_author_unit(
        rt.ledger,
        rt.survey_id,
        unit.job,
        occurrence=unit.occurrence,
        addendum=unit.addendum,
        author_template=TEMPLATE,
        scigrade=SCIGRADE,
        env_dir=rt.env_dir,
        material=rt.opts.src,
        pack=rt.opts.pack,
        profile=rt.opts.profile,
        owner=rt.owner,
        arch=rt.arch,
        backend_name=rt.backend.name,
    )
    if claim.outcome == "already_done":
        state.ledger_hits += 1
        state.consecutive_busy = 0
        status = claim.record.status if claim.record is not None else "done"
        _emit(rt.opts, f"Ledger hit (author): {unit.label} ({status})")
        return "skip", None
    if claim.outcome == "busy":
        state.busy_skips += 1
        state.consecutive_busy += 1
        who = claim.record.owner if claim.record is not None else "unknown"
        _emit(rt.opts, f"Ledger busy (author): {unit.label} ({who})")
        return ("all_busy" if state.consecutive_busy >= job_count else "skip"), None
    state.consecutive_busy = 0
    return "claimed", claim.heartbeat


async def _overshot_budget(
    rt: _EngineRuntime, state: _EngineState, hb: LeaseHeartbeat | None
) -> bool:
    reason = state.budget_exhausted(rt.deadline)
    if not state.stop_event.is_set() and not state.cap_reached() and not reason:
        return False
    if reason:
        state.record_stop_reason(reason)
    await release_heartbeat(hb)
    return True


async def _claim_next_step(
    rt: _EngineRuntime, stream: _JobStream, state: _EngineState
) -> tuple[str, tuple[int, AuthorUnit, LeaseHeartbeat | None] | None]:
    if state.cap_reached():
        state.record_stop_reason(_stop_reason_for_cap(rt.opts))
        return "stop", None
    if reason := state.budget_exhausted(rt.deadline):
        state.record_stop_reason(reason)
        return "stop", None
    seq, unit = stream.next_unit()
    outcome, hb = await _try_claim_unit(rt, unit, state, stream.job_count)
    if outcome == "all_busy":
        state.record_stop_reason("all_busy")
        return "stop", None
    if outcome != "claimed":
        return "skip", None
    if await _overshot_budget(rt, state, hb):
        return "stop", None
    state.attempted += 1
    return "claimed", (seq, unit, hb)


async def _claim_author_unit(
    rt: _EngineRuntime, stream: _JobStream, state: _EngineState
) -> tuple[int, AuthorUnit, LeaseHeartbeat | None] | None:
    while not state.stop_event.is_set():
        status, claimed = await _claim_next_step(rt, stream, state)
        if status == "stop":
            return None
        if status == "claimed":
            return claimed
    return None


def _dispose_path(task: Path, opts: EngineOptions) -> str:
    if opts.keep_on_drop or not task.exists():
        return ""
    if opts.failed_dir is None:
        shutil.rmtree(task, ignore_errors=True)
        return ""
    return f" (moved to {move_failed(task, opts.failed_dir)})"


def _stage_and_fence(
    produced: list[Path],
    seq: int,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> list[Path]:
    stage_dir = rt.stage_root / f"u-{seq}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    is_service = rt.plan["shape"] == "service"
    fenced: list[Path] = []
    for one in produced:
        task = None
        try:
            (task,) = author.collect([one], stage_dir, rt.opts.src)
            fence.fence(
                task, rt.plan["internals"], is_service,
                max_words=rt.opts.max_words, profile=rt.opts.profile,
            )
            fenced.append(task)
        except ValueError as exc:
            moved = _dispose_path(task, rt.opts) if task is not None else ""
            state.dropped_fence += 1
            _emit(rt.opts, f"Dropped (fence): {one.name}: {exc}{moved}")
            outcomes.append({"task": one.name, "status": "fence_dropped", "reason": str(exc)})
    return fenced


def _build_record(rt: _EngineRuntime, author_job: Path) -> dict[str, Any]:
    opts = rt.opts
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    return {
        "environment": rt.resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": opts.agent,
        "model": opts.model,
        "survey": rt.plan,
        "survey_job": str(rt.survey_job),
        "author_job": str(author_job),
        "mode": opts.mode,
        "condition": opts.condition.expression,
        **({"pack": rt.loaded_pack.root.name} if rt.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
        **({"profile": opts.profile} if opts.profile != DEFAULT_PROFILE else {}),
    }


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


def _stop_reason_for_cap(opts: EngineOptions) -> str:
    return "target_reached" if opts.target_kept is not None else "max_kept_reached"


def _publish_kept_or_duplicate(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    content_hash = task_content_hash(task)
    if content_hash in state.seen_hashes:
        shutil.rmtree(task, ignore_errors=True)
        state.skipped_duplicate += 1
        _emit(rt.opts, f"Skipped duplicate: {task.name}")
        outcomes.append({"task": task.name, "status": "duplicate"})
        return
    _commit_kept_task(task, content_hash, stats_map, rt, state, outcomes)


async def _publish_evaluated(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
) -> None:
    kept, drop_reason = rt.opts.condition.evaluate(stats_map)
    async with state.publish_lock:
        if hb is not None and hb.lost:
            shutil.rmtree(task, ignore_errors=True)
            _emit(rt.opts, f"Skipped (lease lost): {task.name}")
            outcomes.append({"task": task.name, "status": "lease_lost"})
            return
        if not kept:
            dispose_failed(
                task, drop_reason, str(author_job), rt.opts.failed_dir, rt.opts.keep_on_drop
            )
            state.dropped_condition += 1
            _emit(rt.opts, f"Dropped: {task.name}: {drop_reason}")
            outcomes.append(
                {"task": task.name, "status": "condition_dropped", "reason": drop_reason}
            )
            return
        if state.cap_reached():
            shutil.rmtree(task, ignore_errors=True)
            _emit(rt.opts, f"Skipped (cap reached): {task.name}")
            outcomes.append(
                {"task": task.name, "status": "cap_dropped", "reason": "cap_reached"}
            )
            return
        _publish_kept_or_duplicate(task, stats_map, rt, state, outcomes)


def _commit_kept_task(
    task: Path,
    content_hash: str,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
) -> None:
    extra = {
        "mode": rt.opts.mode,
        "condition": rt.opts.condition.expression,
        **({"profile": rt.opts.profile} if rt.opts.profile != DEFAULT_PROFILE else {}),
    }
    record_model_rates(task, stats_map, extra)
    rt.opts.out.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(rt.opts.out, task.name)
    shutil.move(str(task), str(dest))
    state.seen_hashes.add(content_hash)
    state.kept_tasks.append(dest)
    state.added_kept += 1
    if rt.opts.mode == "factory":
        write_bank_index(
            rt.opts.out,
            targets=rt.opts.targets,
            condition=rt.opts.condition,
            profile=rt.opts.profile,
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


async def _eval_one_survivor(
    task: Path,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
) -> None:
    target_outcomes = await evaluate_targets(
        task, rt.active_targets, rt.runs_by_alias, solver_harness,
        ledger=rt.ledger, owner=rt.owner, arch=rt.arch, pool=rt.slot_pool,
    )
    stats_map, err, is_busy = _extract_model_stats(target_outcomes)
    if stats_map is not None:
        state.consecutive_solver_errors = 0
        await _publish_evaluated(task, stats_map, rt, state, hb, author_job, outcomes)
        return
    shutil.rmtree(task, ignore_errors=True)
    _record_solver_skip(task, err, is_busy, rt, state, outcomes)


async def _evaluate_survivors(
    survivors: list[Path],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
) -> None:
    per_model_conc = max(1, rt.opts.concurrent // max(1, len(rt.active_targets)))
    solver_harness = Harness(
        rt.eff_env_type, rt.opts.jobs_dir, rt.opts.quiet,
        concurrent=per_model_conc, backend=rt.backend, profile=rt.opts.profile,
    )
    for task in survivors:
        if state.stop_event.is_set() or state.cap_reached():
            shutil.rmtree(task, ignore_errors=True)
            outcomes.append({"task": task.name, "status": "cap_skipped"})
            continue
        await _eval_one_survivor(task, solver_harness, rt, state, hb, author_job, outcomes)


def _record_gate_drops(
    verdicts: dict[Path, dict[str, Any]],
    opts: EngineOptions,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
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
        _emit(opts, f"Dropped (gate): {task.name}: {reason}")
        outcomes.append({"task": task.name, "status": "gate_dropped", "reason": reason})


_TRANSIENT_STATUSES = frozenset(
    {"solver_error", "solver_busy", "gate_busy", "lease_lost", "cap_skipped"}
)
_FINALIZED_STATUSES = frozenset({"kept", "duplicate", "cap_dropped"})


def _unit_terminal_record(
    outcomes: list[dict[str, Any]], author_job: Path
) -> tuple[RecordStatus, dict[str, Any]] | None:
    statuses = {o["status"] for o in outcomes}
    kept_names = [str(o["dest"]) for o in outcomes if o["status"] == "kept"]
    if kept_names or "duplicate" in statuses:
        return (
            "done",
            {
                "kept": bool(kept_names),
                "tasks": kept_names,
                "duplicate": not kept_names,
                "outcomes": outcomes,
                "author_job": str(author_job),
            },
        )
    if statuses & _TRANSIENT_STATUSES:
        return None
    if "cap_dropped" in statuses:
        return (
            "done",
            {
                "kept": False,
                "cap_reached": True,
                "outcomes": outcomes,
                "author_job": str(author_job),
            },
        )
    reasons = [str(o.get("reason", "")) for o in outcomes if o.get("reason")]
    return (
        "failed",
        {
            "kept": False,
            "reasons": reasons,
            "outcomes": outcomes,
            "author_job": str(author_job),
        },
    )


async def _commit_unit_outcomes(
    hb: LeaseHeartbeat | None,
    outcomes: list[dict[str, Any]],
    author_job: Path,
) -> None:
    """Commit one author unit once after all tasks are evaluated (outside publish_lock)."""
    if hb is None or hb.lost or not outcomes:
        return
    if (terminal := _unit_terminal_record(outcomes, author_job)) is not None:
        await commit_heartbeat(hb, terminal[0], terminal[1])


async def _finish_unit_survivors(
    survivors: list[Path],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
) -> None:
    try:
        if survivors:
            await _evaluate_survivors(survivors, rt, state, hb, author_job, outcomes)
    except asyncio.CancelledError:
        if any(o["status"] in _FINALIZED_STATUSES for o in outcomes):
            await _commit_unit_outcomes(hb, outcomes, author_job)
        raise
    await _commit_unit_outcomes(hb, outcomes, author_job)
    if state.cap_reached():
        state.request_stop(_stop_reason_for_cap(rt.opts))


async def _process_unit(
    seq: int,
    unit: AuthorUnit,
    hb: LeaseHeartbeat | None,
    rt: _EngineRuntime,
    state: _EngineState,
) -> None:
    opts = rt.opts
    outcomes: list[dict[str, Any]] = []
    async with rt.slot_pool.acquire(1):
        produced, author_job = await author.author(
            rt.resolved_env, opts.agent, opts.model, opts.src,
            [unit.addendum], rt.eff_env_type, opts.jobs_dir, opts.quiet, 1,
            pack=opts.pack, min_mutants=opts.min_mutants, backend=rt.backend, profile=opts.profile,
        )
    if not produced:
        _emit(opts, f"No task written for {unit.label} (job: {author_job})")
        await commit_heartbeat(
            hb,
            "failed",
            {"reason": "no task written", "outcomes": [], "author_job": str(author_job)},
        )
        return
    fenced = _stage_and_fence(produced, seq, rt, state, outcomes)
    if not fenced:
        await commit_heartbeat(
            hb,
            "failed",
            {"reason": "fence rejected", "outcomes": outcomes, "author_job": str(author_job)},
        )
        return
    worker_count = opts.author_concurrency or opts.concurrent
    gate_conc = max(1, opts.concurrent // max(1, worker_count))
    record = _build_record(rt, author_job)
    async with rt.slot_pool.acquire(gate_conc) as granted_gate:
        verdicts = await gate.gate(
            fenced, rt.eff_env_type, opts.jobs_dir, opts.quiet, record,
            granted_gate, opts.attempts, None, opts.solver_k, opts.stress,
            pack=opts.pack, failed_dir=opts.failed_dir, min_mutants=opts.min_mutants,
            keep_on_drop=opts.keep_on_drop, backend=rt.backend,
            ledger=rt.ledger, owner=rt.owner, profile=opts.profile,
        )
    _record_gate_drops(verdicts, opts, state, outcomes)
    survivors = [t for t, v in verdicts.items() if v["kept"]]
    await _finish_unit_survivors(survivors, rt, state, hb, author_job, outcomes)


async def _worker(
    rt: _EngineRuntime, stream: _JobStream, state: _EngineState
) -> None:
    while not state.stop_event.is_set():
        claimed = await _claim_author_unit(rt, stream, state)
        if claimed is None:
            return
        seq, unit, hb = claimed
        try:
            await _process_unit(seq, unit, hb, rt, state)
        finally:
            await release_heartbeat(hb)


def _install_signal_handlers(
    state: _EngineState, workers: list[asyncio.Task[None]]
) -> list[tuple[signal.Signals, Any]]:
    installed: list[tuple[signal.Signals, Any]] = []
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return installed

    def _on_stop() -> None:
        state.request_stop("interrupted")
        for task in workers:
            if not task.done():
                task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_stop)
            installed.append((sig, loop))
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    return installed


def _remove_signal_handlers(installed: list[tuple[signal.Signals, Any]]) -> None:
    for sig, loop in installed:
        try:
            loop.remove_signal_handler(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass


async def _run_workers(rt: _EngineRuntime, state: _EngineState) -> None:
    stream = _JobStream(rt.plan)
    worker_count = rt.opts.author_concurrency or rt.opts.concurrent
    if rt.opts.max_tasks is not None:
        worker_count = min(worker_count, rt.opts.max_tasks)
    workers = [asyncio.create_task(_worker(rt, stream, state)) for _ in range(max(1, worker_count))]
    installed = _install_signal_handlers(state, workers)
    try:
        await _monitor_workers(workers, state)
    finally:
        _remove_signal_handlers(installed)
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


def _first_worker_error(done: set[asyncio.Task[Any]]) -> BaseException | None:
    for task in done:
        if not task.cancelled() and (exc := task.exception()) is not None:
            return exc
    return None


def _cancel_if_pending(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()


async def _monitor_workers(workers: list[asyncio.Task[None]], state: _EngineState) -> None:
    pending: set[asyncio.Task[Any]] = set(workers)
    stop_waiter: asyncio.Task[Any] = asyncio.create_task(state.stop_event.wait())
    try:
        while pending:
            done, rest = await asyncio.wait(
                pending | {stop_waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            if stop_waiter in done:
                return
            pending = rest - {stop_waiter}
            exc = _first_worker_error(done)
            if exc is not None:
                state.fatal_error = exc
                state.request_stop("error")
                return
    finally:
        _cancel_if_pending(stop_waiter)


def _cleanup_stage_root(stage_root: Path, keep_on_drop: bool) -> None:
    if keep_on_drop:
        if stage_root.exists() and not any(stage_root.rglob("*")):
            shutil.rmtree(stage_root, ignore_errors=True)
        return
    shutil.rmtree(stage_root, ignore_errors=True)


def _summary_from(state: _EngineState) -> EngineSummary:
    return EngineSummary(
        mode=state.opts.mode,
        out=state.opts.out,
        existing_kept=state.existing_kept,
        added_kept=state.added_kept,
        total_kept=state.total_kept,
        attempted=state.attempted,
        dropped_fence=state.dropped_fence,
        dropped_gate=state.dropped_gate,
        dropped_condition=state.dropped_condition,
        skipped_duplicate=state.skipped_duplicate,
        ledger_hits=state.ledger_hits,
        busy_skips=state.busy_skips,
        solver_errors=state.solver_errors,
        stopped_reason=state.stopped_reason or "completed",
        kept_tasks=tuple(state.kept_tasks),
    )


async def run_engine(opts: EngineOptions) -> EngineSummary:
    """Run the shared concurrent survey -> author -> fence -> gate -> multi-solver loop."""
    _validate_options(opts)
    active_targets, runs_by_alias = _resolve_active_targets(opts)
    existing = (
        validate_benchmark_resume(
            opts.out, opts.targets, opts.condition, runs_by_alias, profile=opts.profile
        )
        if opts.mode == "benchmark"
        else discover_dataset_tasks(opts.out)
    )
    state = _EngineState(
        opts=opts,
        seen_hashes=load_existing_hashes(opts.out),
        existing_kept=len(existing),
    )
    if state.cap_reached():
        state.request_stop(_stop_reason_for_cap(opts))
        return _summary_from(state)

    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    resolved_env = resolve_env(opts.env, loaded_pack)
    env_dir = resolve_env_dir(resolved_env)
    backend = opts.backend or Harness(opts.env_type, opts.jobs_dir, opts.quiet).active_backend()
    eff_env_type = _effective_env_type(backend, opts.env_type)
    owner = make_owner()
    plan, survey_job, survey_id = await _run_survey(
        opts, resolved_env, env_dir, eff_env_type, backend, owner
    )
    stage_root = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=ensure_jobs_dir(opts.jobs_dir)))
    deadline = (
        time.monotonic() + opts.max_minutes * 60.0 if opts.max_minutes is not None else None
    )
    rt = _EngineRuntime(
        opts=opts,
        loaded_pack=loaded_pack,
        resolved_env=resolved_env,
        env_dir=env_dir,
        eff_env_type=eff_env_type,
        backend=backend,
        arch=backend.arch(),
        ledger=opts.ledger,
        owner=owner,
        stage_root=stage_root,
        deadline=deadline,
        slot_pool=SlotPool(opts.concurrent),
        plan=plan,
        survey_job=survey_job,
        survey_id=survey_id,
        active_targets=active_targets,
        runs_by_alias=runs_by_alias,
    )
    try:
        await _run_workers(rt, state)
    finally:
        _cleanup_stage_root(stage_root, opts.keep_on_drop)
    if state.fatal_error is not None:
        raise state.fatal_error
    return _summary_from(state)
