"""Shared concurrent production engine for `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import signal
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from harbor.models.environment_type import EnvironmentType

from .. import author as _author
from .. import fence as _fence
from .. import gate as _gate
from .. import policy
from .. import survey as _survey
from ..author import TEMPLATE, AuthorUnit, job_addendum
from ..backends import Backend, HarborBackend
from ..conditions import Condition, ModelStats, TargetSpec
from ..gate.record import _dispose_failed, move_failed
from ..harness import SCIGRADE, STAGE_PREFIX, Harness, _mkdir, _unique_dest, material_hashes
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    LeaseHeartbeat,
    LedgerStore,
    RecordStatus,
    author_key,
    canonical_job_key,
    make_owner,
    survey_key,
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


def _plan_digest(plan: dict[str, Any]) -> str:
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _commit_hb(hb: LeaseHeartbeat | None, status: RecordStatus, payload: dict[str, Any]) -> None:
    if hb is not None:
        hb.commit(status, payload)


def _validate_options(opts: EngineOptions) -> None:
    if opts.keep_on_drop and opts.failed_dir is not None:
        raise ValueError("Pass either --keep-on-drop or --failed-dir, not both.")
    min_ones = (
        ("--n-concurrent", opts.concurrent),
        ("--author-concurrency", opts.author_concurrency),
        ("--count", opts.target_kept),
        ("--max-kept", opts.max_kept),
        ("--max-tasks", opts.max_tasks),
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
    if opts.survey_file is not None:
        plan = _survey.load_survey(opts.survey_file)
        return plan, opts.survey_file, _plan_digest(plan)
    if opts.ledger is None:
        plan, job_dir = await _survey.survey(
            resolved_env, opts.agent, opts.model, opts.src,
            eff_env_type, opts.jobs_dir, opts.quiet,
            pack=opts.pack, backend=backend, profile=opts.profile,
        )
        return plan, job_dir, ""
    return await _run_ledger_survey(opts, resolved_env, env_dir, eff_env_type, backend, owner)


async def _run_ledger_survey(
    opts: EngineOptions,
    resolved_env: Path,
    env_dir: Path,
    eff_env_type: EnvironmentType,
    backend: Backend,
    owner: str,
) -> tuple[dict[str, Any], Path, str]:
    assert opts.ledger is not None
    s_key = survey_key(
        env_dir, survey_template=SURVEY, material=opts.src, pack=opts.pack, profile=opts.profile
    )
    claim = opts.ledger.try_claim(
        "survey", s_key, owner, DEFAULT_LEASE_TTL_SEC, arch=backend.arch(), backend=backend.name
    )
    if claim.outcome == "already_done":
        if claim.record.status == "done" and "plan" in claim.record.payload:
            plan = _survey.check_survey(claim.record.payload["plan"])
            _emit(opts, f"Ledger hit (survey): {len(plan['jobs'])} jobs, shape: {plan['shape']}")
            return plan, Path(str(claim.record.payload.get("survey_job") or "ledger")), s_key
        reason = claim.record.payload.get("reason") or "earlier survey failed"
        raise ValueError(f"survey failed in ledger: {reason}")
    if claim.outcome == "busy":
        raise RuntimeError(f"survey is currently claimed by {claim.record.owner}")
    hb = LeaseHeartbeat(opts.ledger, claim).start()
    try:
        plan, survey_job = await _survey.survey(
            resolved_env, opts.agent, opts.model, opts.src,
            eff_env_type, opts.jobs_dir, opts.quiet,
            pack=opts.pack, backend=backend, profile=opts.profile,
        )
        hb.commit("done", {"plan": plan, "survey_job": str(survey_job)})
        return plan, survey_job, s_key
    except ValueError as exc:
        hb.commit("failed", {"reason": str(exc)})
        raise
    finally:
        hb.release()


def _resolve_active_targets(opts: EngineOptions) -> tuple[tuple[TargetSpec, ...], dict[str, int]]:
    min_runs = opts.condition.min_runs(opts.solver_k)
    if opts.evaluate_all_targets:
        runs = {t.alias: max(opts.solver_k, min_runs.get(t.alias, 0)) for t in opts.targets}
        return opts.targets, runs
    selected = tuple(t for t in opts.targets if t.alias in min_runs)
    return selected, min_runs


def _try_claim_unit(
    rt: _EngineRuntime, unit: AuthorUnit, state: _EngineState, job_count: int
) -> tuple[str, LeaseHeartbeat | None]:
    if rt.ledger is None:
        return "claimed", None
    a_key = author_key(
        rt.survey_id, unit.job, author_template=TEMPLATE, scigrade=SCIGRADE,
        addendum=unit.addendum, env_dir=rt.env_dir, material=rt.opts.src,
        pack=rt.opts.pack, occurrence=unit.occurrence, profile=rt.opts.profile,
    )
    claim = rt.ledger.try_claim(
        "author", a_key, rt.owner, DEFAULT_LEASE_TTL_SEC, arch=rt.arch, backend=rt.backend.name
    )
    if claim.outcome == "already_done":
        state.ledger_hits += 1
        state.consecutive_busy = 0
        _emit(rt.opts, f"Ledger hit (author): {unit.label} ({claim.record.status})")
        return "skip", None
    if claim.outcome == "busy":
        state.busy_skips += 1
        state.consecutive_busy += 1
        _emit(rt.opts, f"Ledger busy (author): {unit.label} ({claim.record.owner})")
        return ("all_busy" if state.consecutive_busy >= job_count else "skip"), None
    state.consecutive_busy = 0
    return "claimed", LeaseHeartbeat(rt.ledger, claim).start()


def _claim_author_unit(
    rt: _EngineRuntime, stream: _JobStream, state: _EngineState
) -> tuple[int, AuthorUnit, LeaseHeartbeat | None] | None:
    while not state.stop_event.is_set():
        if reason := state.budget_exhausted(rt.deadline):
            state.record_stop_reason(reason)
            return None
        seq, unit = stream.next_unit()
        outcome, hb = _try_claim_unit(rt, unit, state, stream.job_count)
        if outcome == "all_busy":
            state.record_stop_reason("all_busy")
            return None
        if outcome == "claimed":
            state.attempted += 1
            return seq, unit, hb
    return None


def _dispose_path(task: Path, opts: EngineOptions) -> str:
    if opts.keep_on_drop or not task.exists():
        return ""
    if opts.failed_dir is None:
        shutil.rmtree(task, ignore_errors=True)
        return ""
    return f" (moved to {move_failed(task, opts.failed_dir)})"


def _stage_and_fence(
    produced: list[Path], seq: int, rt: _EngineRuntime, state: _EngineState
) -> list[Path]:
    stage_dir = rt.stage_root / f"u-{seq}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    is_service = rt.plan["shape"] == "service"
    fenced: list[Path] = []
    for one in produced:
        task = None
        try:
            (task,) = _author.collect([one], stage_dir, rt.opts.src)
            _fence.fence(
                task, rt.plan["internals"], is_service,
                max_words=rt.opts.max_words, profile=rt.opts.profile,
            )
            fenced.append(task)
        except ValueError as exc:
            moved = _dispose_path(task, rt.opts) if task is not None else ""
            state.dropped_fence += 1
            _emit(rt.opts, f"Dropped (fence): {one.name}: {exc}{moved}")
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


async def _publish_evaluated(
    task: Path,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
) -> bool:
    kept, drop_reason = rt.opts.condition.evaluate(stats_map)
    async with state.publish_lock:
        if state.cap_reached():
            shutil.rmtree(task, ignore_errors=True)
            return False
        if not kept:
            _dispose_failed(
                task, drop_reason, str(author_job), rt.opts.failed_dir, rt.opts.keep_on_drop
            )
            state.dropped_condition += 1
            _emit(rt.opts, f"Dropped: {task.name}: {drop_reason}")
            _commit_hb(
                hb, "failed",
                {"kept": False, "reason": drop_reason, "author_job": str(author_job)},
            )
            return False
        content_hash = task_content_hash(task)
        if content_hash in state.seen_hashes:
            shutil.rmtree(task, ignore_errors=True)
            state.skipped_duplicate += 1
            _emit(rt.opts, f"Skipped duplicate: {task.name}")
            _commit_hb(hb, "done", {"duplicate": True, "author_job": str(author_job)})
            return False
        return _commit_kept_task(task, content_hash, stats_map, rt, state, hb, author_job)


def _commit_kept_task(
    task: Path,
    content_hash: str,
    stats_map: dict[str, ModelStats],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
) -> bool:
    extra = {
        "mode": rt.opts.mode,
        "condition": rt.opts.condition.expression,
        **({"profile": rt.opts.profile} if rt.opts.profile != DEFAULT_PROFILE else {}),
    }
    record_model_rates(task, stats_map, extra)
    rt.opts.out.mkdir(parents=True, exist_ok=True)
    dest = _unique_dest(rt.opts.out, task.name)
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
    _commit_hb(hb, "done", {"kept": True, "tasks": [dest.name], "author_job": str(author_job)})
    rates_note = ", ".join(f"{a}={s.passes}/{s.runs}" for a, s in sorted(stats_map.items()))
    _emit(rt.opts, f"Kept ({state.total_kept}): {dest} [{rates_note}]")
    if state.cap_reached():
        state.request_stop(_stop_reason_for_cap(rt.opts))
    return True


async def _eval_one_survivor(
    task: Path,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
) -> None:
    outcomes = await evaluate_targets(
        task, rt.active_targets, rt.runs_by_alias, solver_harness,
        ledger=rt.ledger, owner=rt.owner, arch=rt.arch, pool=rt.slot_pool,
    )
    stats_map, err, is_busy = _extract_model_stats(outcomes)
    if stats_map is not None:
        await _publish_evaluated(task, stats_map, rt, state, hb, author_job)
        return
    if is_busy:
        state.busy_skips += 1
    else:
        state.solver_errors += 1
    _emit(rt.opts, f"Skipped ({'busy' if is_busy else 'solver error'}): {task.name}: {err}")
    shutil.rmtree(task, ignore_errors=True)


async def _evaluate_survivors(
    survivors: list[Path],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
) -> None:
    per_model_conc = max(1, rt.opts.concurrent // max(1, len(rt.active_targets)))
    solver_harness = Harness(
        rt.eff_env_type, rt.opts.jobs_dir, rt.opts.quiet,
        concurrent=per_model_conc, backend=rt.backend, profile=rt.opts.profile,
    )
    for task in survivors:
        if state.cap_reached():
            shutil.rmtree(task, ignore_errors=True)
            return
        await _eval_one_survivor(task, solver_harness, rt, state, hb, author_job)


def _record_gate_drops(
    verdicts: dict[Path, dict[str, Any]],
    opts: EngineOptions,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
) -> None:
    if verdicts and all(v.get("busy") for v in verdicts.values()):
        state.busy_skips += 1
        return
    state.dropped_gate += len(verdicts)
    reasons = [str(v.get("reason", "")) for v in verdicts.values()]
    for task, verdict in verdicts.items():
        _emit(opts, f"Dropped (gate): {task.name}: {verdict.get('reason', '')}")
    _commit_hb(hb, "failed", {"kept": False, "reasons": reasons, "author_job": str(author_job)})


async def _process_unit(
    seq: int,
    unit: AuthorUnit,
    hb: LeaseHeartbeat | None,
    rt: _EngineRuntime,
    state: _EngineState,
) -> None:
    opts = rt.opts
    async with rt.slot_pool.acquire(1):
        produced, author_job = await _author.author(
            rt.resolved_env, opts.agent, opts.model, opts.src,
            [unit.addendum], rt.eff_env_type, opts.jobs_dir, opts.quiet, 1,
            pack=opts.pack, min_mutants=opts.min_mutants, backend=rt.backend, profile=opts.profile,
        )
    if not produced:
        _emit(opts, f"No task written for {unit.label} (job: {author_job})")
        _commit_hb(hb, "failed", {"reason": "no task written", "author_job": str(author_job)})
        return
    fenced = _stage_and_fence(produced, seq, rt, state)
    if not fenced:
        _commit_hb(hb, "failed", {"reason": "fence rejected", "author_job": str(author_job)})
        return
    worker_count = opts.author_concurrency or opts.concurrent
    gate_conc = max(1, opts.concurrent // max(1, worker_count))
    record = _build_record(rt, author_job)
    async with rt.slot_pool.acquire(gate_conc) as granted_gate:
        verdicts = await _gate.gate(
            fenced, rt.eff_env_type, opts.jobs_dir, opts.quiet, record,
            granted_gate, opts.attempts, None, opts.solver_k, opts.stress,
            pack=opts.pack, failed_dir=opts.failed_dir, min_mutants=opts.min_mutants,
            keep_on_drop=opts.keep_on_drop, backend=rt.backend,
            ledger=rt.ledger, owner=rt.owner, profile=opts.profile,
        )
    survivors = [t for t, v in verdicts.items() if v["kept"]]
    if not survivors:
        _record_gate_drops(verdicts, opts, state, hb, author_job)
        return
    await _evaluate_survivors(survivors, rt, state, hb, author_job)


async def _worker(
    rt: _EngineRuntime, stream: _JobStream, state: _EngineState
) -> None:
    while not state.stop_event.is_set():
        claimed = _claim_author_unit(rt, stream, state)
        if claimed is None:
            return
        seq, unit, hb = claimed
        try:
            await _process_unit(seq, unit, hb, rt, state)
        finally:
            if hb is not None:
                hb.release()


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
    env_dir = (
        resolved_env / "environment" if (resolved_env / "environment").is_dir() else resolved_env
    )
    backend = opts.backend or Harness(opts.env_type, opts.jobs_dir, opts.quiet).active_backend()
    eff_env_type = _effective_env_type(backend, opts.env_type)
    owner = make_owner()
    plan, survey_job, survey_id = await _run_survey(
        opts, resolved_env, env_dir, eff_env_type, backend, owner
    )
    stage_root = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=_mkdir(opts.jobs_dir)))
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
