"""Shared concurrent production engine for `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

import asyncio
import json
import shutil
import signal
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig

from .. import author, fence, policy, survey
from ..agents import validate_timeout_sec
from ..author import TEMPLATE, AuthorUnit
from ..backends import Backend, HarborBackend
from ..capacity import (
    DEFAULT_CONCURRENT,
    AgentLimit,
    ConcurrentSpec,
    prepare_pool_for_run,
    validate_agent_limits,
    validate_concurrent_option,
    watch_run_control,
)
from ..conditions import Condition, TargetSpec
from ..gate.hook import GatePhase
from ..gate.record import read_manifest
from ..harden import validate_harden_rounds
from ..harness import (
    SCIGRADE,
    STAGE_PREFIX,
    Harness,
    ensure_jobs_dir,
)
from ..ledger import (
    LeaseHeartbeat,
    LedgerStore,
    RecordStatus,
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
from ..scout import validate_scout_options
from ..survey import SURVEY
from ..writers import (
    AuthorSpec,
    WriterJobStream,
    WriterPool,
    WriterTracker,
    resolve_authors,
    resolve_task_writer,
    writer_from_manifest,
)
from .harden_loop import (
    _can_continue_hardening as _can_continue_hardening,
)
from .harden_loop import (
    _deadline_reached,
    _eval_survivor_with_hardening,
    _eval_survivor_with_scouts,
)
from .pool import SlotPool
from .publish import (
    _dispose_path,
    _emit,
    _record_eval_ledger_hits,
    _record_gate_drops,
    _record_solver_skip,
    _resolve_eval_decision,
    _run_gate_phase,
    _stop_reason_for_cap,
    _worker_count,
)
from .publish import (
    _publish_evaluated as _publish_evaluated,
)
from .report import (
    discover_dataset_tasks,
    discover_source_tasks,
    load_existing_hashes,
    validate_benchmark_resume,
)
from .solver import evaluate_targets


@dataclass(frozen=True)
class EngineOptions:
    """Configuration for one benchmark or factory engine run."""

    mode: Literal["benchmark", "factory"]
    env: Path | None
    out: Path
    agent: str | None
    targets: tuple[TargetSpec, ...]
    condition: Condition
    model: str | None = None
    scouts: tuple[TargetSpec, ...] = ()
    from_tasks: tuple[Path, ...] = ()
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
    concurrent: ConcurrentSpec = DEFAULT_CONCURRENT
    concurrent_explicit: bool = False
    agent_limits: tuple[AgentLimit, ...] = ()
    author_concurrency: int | None = None
    author_timeout: float | None = None
    attempts: int = policy.ATTEMPTS
    solver_k: int = policy.SOLVER_K
    stress: int = policy.STRESS
    min_mutants: int = policy.MIN_MUTANTS
    max_words: int = policy.MAX_WORDS
    failed_dir: Path | None = None
    keep_on_drop: bool = False
    probe_first: bool = False
    short_circuit: bool = False
    fast_kill_sec: float | None = None
    backend: Backend | None = None
    ledger: LedgerStore | None = None
    profile: str = DEFAULT_PROFILE
    triage: AgentConfig | None = None
    require_zero_audit: bool = True
    harden_rounds: int = policy.HARDEN_ROUNDS
    max_consecutive_solver_errors: int = policy.MAX_CONSECUTIVE_SOLVER_ERRORS
    max_consecutive_triage_errors: int = policy.MAX_CONSECUTIVE_TRIAGE_ERRORS
    on_event: Callable[[str], None] | None = None
    progress_file: Path | None = None
    authors: tuple[AuthorSpec, ...] = ()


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
    dropped_triage: int = 0
    triage_errors: int = 0
    harden_rounds_run: int = 0
    kept_after_harden: int = 0
    writer_stats: Mapping[str, Mapping[str, int]] = field(default_factory=dict)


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
    dropped_triage: int = 0
    triage_errors: int = 0
    harden_rounds_run: int = 0
    kept_after_harden: int = 0
    skipped_duplicate: int = 0
    ledger_hits: int = 0
    busy_skips: int = 0
    consecutive_busy: int = 0
    solver_errors: int = 0
    consecutive_solver_errors: int = 0
    consecutive_triage_errors: int = 0
    stopped_reason: str = ""
    kept_tasks: list[Path] = field(default_factory=list)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    fatal_error: BaseException | None = None
    writer_tracker: WriterTracker = field(default_factory=WriterTracker)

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


class _TaskStream:
    """Ordered stream of pre-existing Harbor task directories for curation."""

    def __init__(self, tasks: tuple[Path, ...], seen_hashes: set[str]) -> None:
        self._tasks = tasks
        self._seq = 0
        self.claimed_hashes: set[str] = set(seen_hashes)
        self.lock = asyncio.Lock()

    def next_task(self) -> tuple[int, Path] | None:
        if self._seq >= len(self._tasks):
            return None
        seq = self._seq
        self._seq += 1
        return seq, self._tasks[seq]


@dataclass(frozen=True)
class _EngineRuntime:
    opts: EngineOptions
    loaded_pack: Pack | None
    resolved_env: Path | None
    env_dir: Path | None
    eff_env_type: EnvironmentType
    backend: Backend
    arch: str
    ledger: LedgerStore | None
    owner: str
    stage_root: Path
    deadline: float | None
    slot_pool: SlotPool
    plan: dict[str, Any] | None
    survey_job: Path | None
    survey_id: str
    active_targets: tuple[TargetSpec, ...]
    runs_by_alias: dict[str, int]
    source_tasks: tuple[Path, ...] = ()
    writers: tuple[AuthorSpec, ...] = ()
    writer_pool: WriterPool = field(default_factory=lambda: WriterPool(()))

    @property
    def curating(self) -> bool:
        return bool(self.opts.from_tasks)


def _validate_zero_audit_config(opts: EngineOptions) -> None:
    if not opts.require_zero_audit or opts.triage is not None:
        return
    zero_targets = opts.condition.zero_pass_targets(opts.solver_k)
    if not zero_targets:
        return
    models = ", ".join(zero_targets)
    raise ValueError(
        f"Keep condition {opts.condition.expression!r} can accept 0/k solver passes "
        f"(for {models}), which fail closed without certified trajectory triage. "
        "Pass --triage-agent (and --triage-model for named Harbor agents) to certify 0/k "
        "tasks, or pass --no-require-zero-audit to allow uncertified 0/k tasks."
    )


def _validate_numeric_options(opts: EngineOptions) -> None:
    validate_concurrent_option(opts.concurrent)
    validate_agent_limits(opts.agent_limits)
    min_ones = (
        ("--author-concurrency", opts.author_concurrency),
        ("--count", opts.target_kept),
        ("--max-kept", opts.max_kept),
        ("--max-tasks", opts.max_tasks),
        ("max_consecutive_solver_errors", opts.max_consecutive_solver_errors),
        ("max_consecutive_triage_errors", opts.max_consecutive_triage_errors),
    )
    for flag, val in min_ones:
        if val is not None and val < 1:
            raise ValueError(f"{flag} must be at least 1.")
    if opts.max_minutes is not None and opts.max_minutes <= 0:
        raise ValueError("--max-minutes must be positive.")
    validate_timeout_sec(opts.author_timeout, label="--author-timeout")


def _check_out_overlap(src: Path, out: Path, discovered: list[Path]) -> None:
    resolved_src, resolved_out = src.resolve(), out.resolve()
    if resolved_src == resolved_out or resolved_out in resolved_src.parents:
        raise ValueError(f"--from-tasks path {src} cannot overlap output directory {out}.")
    for task in discovered:
        if task == resolved_out or task in resolved_out.parents:
            raise ValueError(f"Output directory {out} cannot be inside source task {task}.")


def _check_failed_overlap(src: Path, failed_dir: Path | None) -> None:
    if failed_dir is None:
        return
    resolved_src, resolved_failed = src.resolve(), failed_dir.resolve()
    if resolved_failed == resolved_src or resolved_src in resolved_failed.parents:
        raise ValueError(
            f"--failed-dir {failed_dir} cannot be inside --from-tasks directory {src}."
        )


def _validate_curation_flags(opts: EngineOptions) -> tuple[AuthorSpec, ...]:
    if opts.env is not None:
        raise ValueError("Pass either --from-tasks or -e/--env, not both.")
    if opts.survey_file is not None:
        raise ValueError("Cannot combine --from-tasks with --survey.")
    if opts.src is not None:
        raise ValueError("Cannot combine --from-tasks with --from.")
    return resolve_authors(opts.authors, opts.agent, opts.model, required=False)


def _validate_curation_paths(opts: EngineOptions) -> None:
    for src in opts.from_tasks:
        if not src.is_dir():
            raise ValueError(f"--from-tasks directory not found: {src}")
    discovered = discover_source_tasks(opts.from_tasks)
    if not discovered:
        raise ValueError("No Harbor tasks (containing task.toml) found under --from-tasks.")
    for src in opts.from_tasks:
        _check_out_overlap(src, opts.out, discovered)
        _check_failed_overlap(src, opts.failed_dir)


def _validate_source_mode(opts: EngineOptions) -> tuple[AuthorSpec, ...]:
    if opts.from_tasks:
        writers = _validate_curation_flags(opts)
        _validate_curation_paths(opts)
        return writers
    return resolve_authors(
        opts.authors,
        opts.agent,
        opts.model,
        required=True,
        missing_message=(
            "Pass -a/--agent or --author when authoring new tasks "
            "(or pass --from-tasks to curate existing tasks)."
        ),
    )


def validate_engine_options(opts: EngineOptions) -> None:
    """Validate engine configuration before initializing backends, ledgers, or authoring."""
    if opts.keep_on_drop and opts.failed_dir is not None:
        raise ValueError("Pass either --keep-on-drop or --failed-dir, not both.")
    if opts.fast_kill_sec is not None and opts.fast_kill_sec < 0:
        raise ValueError("--fast-kill-sec must be non-negative.")
    _validate_numeric_options(opts)
    writers = _validate_source_mode(opts)
    validate_harden_rounds(
        opts.harden_rounds,
        triage=opts.triage,
        agent=opts.agent,
        authors=writers,
        require_agent=True,
    )
    validate_scout_options(opts.scouts, triage=opts.triage)
    get_profile(opts.profile)
    _validate_zero_audit_config(opts)


_validate_options = validate_engine_options


def _effective_env_type(backend: Backend, env_type: EnvironmentType | None) -> EnvironmentType:
    if env_type is not None:
        return env_type
    if isinstance(backend, HarborBackend):
        return backend.env_type
    return EnvironmentType.DOCKER


async def _run_survey(
    opts: EngineOptions,
    writer: AuthorSpec,
    resolved_env: Path,
    env_dir: Path,
    eff_env_type: EnvironmentType,
    backend: Backend,
    owner: str,
) -> tuple[dict[str, Any], Path, str]:
    extra_kw = {"agent_kwargs": writer.kwargs} if writer.kwargs else {}
    return await run_survey_with_ledger(
        opts.survey_file,
        lambda: survey.survey(
            resolved_env, writer.agent, writer.model, opts.src,
            eff_env_type, opts.jobs_dir, opts.quiet,
            pack=opts.pack, backend=backend, profile=opts.profile, **extra_kw,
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


def _unit_log_label(rt: _EngineRuntime, unit: AuthorUnit, writer: AuthorSpec) -> str:
    return f"{writer.alias}:{unit.label}" if len(rt.writers) > 1 else unit.label


async def _try_claim_unit(
    rt: _EngineRuntime,
    unit: AuthorUnit,
    writer: AuthorSpec,
    state: _EngineState,
    cycle_len: int,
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
        agent=writer.canonical_agent,
        model=writer.model,
        kwargs=writer.kwargs or None,
    )
    label = _unit_log_label(rt, unit, writer)
    if claim.outcome == "already_done":
        state.ledger_hits += 1
        state.consecutive_busy = 0
        status = claim.record.status if claim.record is not None else "done"
        _emit(rt.opts, f"Ledger hit (author): {label} ({status})")
        return "skip", None
    if claim.outcome == "busy":
        state.busy_skips += 1
        state.consecutive_busy += 1
        who = claim.record.owner if claim.record is not None else "unknown"
        _emit(rt.opts, f"Ledger busy (author): {label} ({who})")
        return ("all_busy" if state.consecutive_busy >= cycle_len else "skip"), None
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


def _stop_if_over_budget(rt: _EngineRuntime, state: _EngineState) -> bool:
    if state.cap_reached():
        state.record_stop_reason(_stop_reason_for_cap(rt.opts))
        return True
    if reason := state.budget_exhausted(rt.deadline):
        state.record_stop_reason(reason)
        return True
    return False


async def _claim_source_step(
    rt: _EngineRuntime, stream: _TaskStream, state: _EngineState
) -> tuple[str, tuple[int, Path] | None]:
    if _stop_if_over_budget(rt, state):
        return "stop", None
    if (nxt := stream.next_task()) is None:
        return "stop", None
    seq, src_task = nxt
    content_hash = await asyncio.to_thread(task_content_hash, src_task)
    if state.stop_event.is_set() or _stop_if_over_budget(rt, state):
        return "stop", None
    if content_hash in state.seen_hashes or content_hash in stream.claimed_hashes:
        state.skipped_duplicate += 1
        _emit(rt.opts, f"Skipped duplicate: {src_task.name}")
        return "skip", None
    stream.claimed_hashes.add(content_hash)
    state.attempted += 1
    return "claimed", (seq, src_task)


async def _claim_source_task(
    rt: _EngineRuntime, stream: _TaskStream, state: _EngineState
) -> tuple[int, Path] | None:
    async with stream.lock:
        while not state.stop_event.is_set():
            status, claimed = await _claim_source_step(rt, stream, state)
            if status == "stop":
                return None
            if status == "claimed":
                return claimed
    return None


def _claim_max_skip(rt: _EngineRuntime, state: _EngineState) -> int:
    base = rt.writer_pool.max_skip()
    if rt.opts.max_tasks is None:
        return base
    return min(base, max(0, rt.opts.max_tasks - state.attempted - 1))


async def _claim_next_step(
    rt: _EngineRuntime, stream: WriterJobStream, state: _EngineState
) -> tuple[str, tuple[int, AuthorUnit, AuthorSpec, LeaseHeartbeat | None] | None]:
    if _stop_if_over_budget(rt, state):
        return "stop", None
    seq, unit, writer = stream.next_unit(
        rt.writer_pool.has_capacity, max_skip=_claim_max_skip(rt, state)
    )
    outcome, hb = await _try_claim_unit(rt, unit, writer, state, stream.unit_cycle_len)
    if outcome == "all_busy":
        state.record_stop_reason("all_busy")
        return "stop", None
    if outcome != "claimed":
        return "skip", None
    if await _overshot_budget(rt, state, hb):
        return "stop", None
    state.attempted += 1
    state.writer_tracker.record_attempt(writer)
    return "claimed", (seq, unit, writer, hb)


async def _claim_author_unit(
    rt: _EngineRuntime, stream: WriterJobStream, state: _EngineState
) -> tuple[int, AuthorUnit, AuthorSpec, LeaseHeartbeat | None] | None:
    while not state.stop_event.is_set():
        status, claimed = await _claim_next_step(rt, stream, state)
        if status == "stop":
            return None
        if status == "claimed":
            return claimed
    return None


_STALE_CURATION_MANIFEST_KEYS = (
    "mode",
    "condition",
    "profile",
    "profile_hash",
    "rewards",
    "gate_job",
    "attempts",
    "model_results",
    "solver",
    "solver_job",
    "solver_jobs",
    "solver_trials",
    "scout_rounds",
    "triage",
    "triage_job",
)


def _clean_staged_manifest(staged: Path) -> None:
    (staged / "triage.json").unlink(missing_ok=True)
    manifest_path = staged / "generation.json"
    if not manifest_path.exists():
        return
    earlier = read_manifest(staged)
    cleaned = {k: v for k, v in earlier.items() if k not in _STALE_CURATION_MANIFEST_KEYS}
    if cleaned:
        manifest_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    else:
        manifest_path.unlink(missing_ok=True)


def _stage_existing_task(src_task: Path, seq: int, rt: _EngineRuntime) -> Path:
    stage_dir = rt.stage_root / f"c-{seq}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged = stage_dir / src_task.name
    shutil.copytree(src_task, staged)
    _clean_staged_manifest(staged)
    return staged


def _stage_and_fence(
    produced: list[Path],
    seq: int,
    rt: _EngineRuntime,
    state: _EngineState,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> list[Path]:
    assert rt.plan is not None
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
            state.writer_tracker.record_drop(writer, "fence")
            _emit(rt.opts, f"Dropped (fence): {one.name}: {exc}{moved}")
            outcomes.append({"task": one.name, "status": "fence_dropped", "reason": str(exc)})
    return fenced


async def _eval_one_survivor(
    task: Path,
    heavy_pending: bool,
    solver_harness: Harness,
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    if rt.opts.scouts:
        await _eval_survivor_with_scouts(
            task,
            heavy_pending,
            solver_harness,
            rt,
            state,
            hb,
            author_job,
            outcomes,
            writer,
            evaluate_fn=evaluate_targets,
        )
        return
    if rt.opts.harden_rounds > 0:
        assert writer is not None
        await _eval_survivor_with_hardening(
            task,
            heavy_pending,
            solver_harness,
            rt,
            state,
            hb,
            author_job,
            outcomes,
            writer,
            evaluate_fn=evaluate_targets,
        )
        return
    target_outcomes = await evaluate_targets(
        task,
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
    _record_eval_ledger_hits(task, target_outcomes, rt, state)
    decision = _resolve_eval_decision(target_outcomes, rt)
    if not decision.busy and not decision.error:
        state.consecutive_solver_errors = 0
        await _publish_evaluated(
            task,
            decision.stats_map or {},
            rt,
            state,
            hb,
            author_job,
            outcomes,
            decision=decision,
            heavy_pending=heavy_pending,
            writer=writer,
        )
        return
    shutil.rmtree(task, ignore_errors=True)
    _record_solver_skip(task, decision.error, decision.busy, rt, state, outcomes)


async def _evaluate_survivors(
    survivors: list[tuple[Path, bool]],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    per_model_conc = max(1, rt.slot_pool.capacity // max(1, len(rt.active_targets)))
    solver_harness = Harness(
        rt.eff_env_type, rt.opts.jobs_dir, rt.opts.quiet,
        concurrent=per_model_conc, backend=rt.backend, profile=rt.opts.profile,
    )
    for task, heavy_pending in survivors:
        if state.stop_event.is_set() or state.cap_reached() or _deadline_reached(rt, state):
            shutil.rmtree(task, ignore_errors=True)
            outcomes.append({"task": task.name, "status": "cap_skipped"})
            continue
        await _eval_one_survivor(
            task, heavy_pending, solver_harness, rt, state, hb, author_job, outcomes, writer
        )


_TRANSIENT_STATUSES = frozenset(
    {
        "solver_error",
        "triage_error",
        "solver_busy",
        "scout_busy",
        "gate_busy",
        "harden_busy",
        "lease_lost",
        "cap_skipped",
    }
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
    survivors: list[tuple[Path, bool]],
    rt: _EngineRuntime,
    state: _EngineState,
    hb: LeaseHeartbeat | None,
    author_job: Path,
    outcomes: list[dict[str, Any]],
    writer: AuthorSpec | None = None,
) -> None:
    try:
        if survivors:
            await _evaluate_survivors(survivors, rt, state, hb, author_job, outcomes, writer)
    except BaseException:
        if any(o["status"] in _FINALIZED_STATUSES for o in outcomes):
            await _commit_unit_outcomes(hb, outcomes, author_job)
        raise
    await _commit_unit_outcomes(hb, outcomes, author_job)
    if state.cap_reached():
        state.request_stop(_stop_reason_for_cap(rt.opts))


async def _process_unit(
    seq: int,
    unit: AuthorUnit,
    writer: AuthorSpec,
    hb: LeaseHeartbeat | None,
    rt: _EngineRuntime,
    state: _EngineState,
) -> None:
    assert rt.resolved_env is not None
    opts = rt.opts
    outcomes: list[dict[str, Any]] = []
    extra_kw = {"agent_kwargs": writer.kwargs} if writer.kwargs else {}
    async with rt.writer_pool.acquire(writer):
        async with rt.slot_pool.acquire(1, agent=writer.agent, model=writer.model):
            produced, author_job = await author.author(
                rt.resolved_env, writer.agent, writer.model, opts.src,
                [unit.addendum], rt.eff_env_type, opts.jobs_dir, opts.quiet, 1,
                pack=opts.pack, min_mutants=opts.min_mutants, backend=rt.backend,
                profile=opts.profile, timeout_sec=opts.author_timeout, **extra_kw,
            )
    if not produced:
        state.writer_tracker.record_drop(writer, "author")
        _emit(opts, f"No task written for {_unit_log_label(rt, unit, writer)} (job: {author_job})")
        await commit_heartbeat(
            hb,
            "failed",
            {"reason": "no task written", "outcomes": [], "author_job": str(author_job)},
        )
        return
    fenced = _stage_and_fence(produced, seq, rt, state, outcomes, writer)
    if not fenced:
        await commit_heartbeat(
            hb,
            "failed",
            {"reason": "fence rejected", "outcomes": outcomes, "author_job": str(author_job)},
        )
        return
    gate_phase: GatePhase = "fast" if opts.probe_first else "all"
    verdicts = await _run_gate_phase(
        fenced,
        gate_phase,
        author_job,
        rt,
        include_alternate=bool(opts.probe_first and opts.scouts),
        writer=writer,
    )
    _record_gate_drops(verdicts, opts, state, outcomes, writer=writer)
    survivors = [
        (t, opts.probe_first and not bool(v.get("ledger_hit")))
        for t, v in verdicts.items()
        if v["kept"]
    ]
    await _finish_unit_survivors(survivors, rt, state, hb, author_job, outcomes, writer)


async def _process_source_task(
    seq: int, src_task: Path, rt: _EngineRuntime, state: _EngineState
) -> None:
    opts = rt.opts
    outcomes: list[dict[str, Any]] = []
    staged = await asyncio.to_thread(_stage_existing_task, src_task, seq, rt)
    manifest = read_manifest(staged)
    task_writer = writer_from_manifest(manifest)
    active_writer = (
        resolve_task_writer(manifest, rt.writers) if opts.harden_rounds > 0 else task_writer
    )
    state.writer_tracker.record_attempt(active_writer)
    gate_phase: GatePhase = "fast" if opts.probe_first else "all"
    verdicts = await _run_gate_phase(
        [staged],
        gate_phase,
        src_task,
        rt,
        include_alternate=bool(opts.probe_first and opts.scouts),
        writer=active_writer,
    )
    verdict = verdicts[staged]
    if verdict.get("ledger_hit"):
        state.ledger_hits += 1
        _emit(opts, f"Ledger hit (gate): {staged.name}")
    if verdict.get("busy"):
        shutil.rmtree(staged, ignore_errors=True)
    _record_gate_drops(verdicts, opts, state, outcomes, writer=active_writer)
    survivors = [
        (t, opts.probe_first and not bool(v.get("ledger_hit")))
        for t, v in verdicts.items()
        if v["kept"]
    ]
    await _finish_unit_survivors(survivors, rt, state, None, src_task, outcomes, active_writer)


async def _curation_worker(
    rt: _EngineRuntime, stream: _TaskStream, state: _EngineState
) -> None:
    while not state.stop_event.is_set():
        claimed = await _claim_source_task(rt, stream, state)
        if claimed is None:
            return
        seq, src_task = claimed
        await _process_source_task(seq, src_task, rt, state)


async def _worker(
    rt: _EngineRuntime, stream: WriterJobStream, state: _EngineState
) -> None:
    while not state.stop_event.is_set():
        claimed = await _claim_author_unit(rt, stream, state)
        if claimed is None:
            return
        seq, unit, writer, hb = claimed
        try:
            await _process_unit(seq, unit, writer, hb, rt, state)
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


def _spawn_workers(rt: _EngineRuntime, state: _EngineState) -> list[asyncio.Task[None]]:
    worker_count = _worker_count(rt)
    if rt.curating:
        task_stream = _TaskStream(rt.source_tasks, state.seen_hashes)
        return [
            asyncio.create_task(_curation_worker(rt, task_stream, state))
            for _ in range(worker_count)
        ]
    assert rt.plan is not None
    job_stream = WriterJobStream(rt.plan, rt.writers)
    return [asyncio.create_task(_worker(rt, job_stream, state)) for _ in range(worker_count)]


async def _run_workers(rt: _EngineRuntime, state: _EngineState) -> None:
    workers = _spawn_workers(rt, state)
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
        dropped_triage=state.dropped_triage,
        triage_errors=state.triage_errors,
        harden_rounds_run=state.harden_rounds_run,
        kept_after_harden=state.kept_after_harden,
        skipped_duplicate=state.skipped_duplicate,
        ledger_hits=state.ledger_hits,
        busy_skips=state.busy_skips,
        solver_errors=state.solver_errors,
        stopped_reason=state.stopped_reason or "completed",
        kept_tasks=tuple(state.kept_tasks),
        writer_stats=state.writer_tracker.snapshot(),
    )


async def _build_runtime(
    opts: EngineOptions,
    writers: tuple[AuthorSpec, ...],
    active_targets: tuple[TargetSpec, ...],
    runs_by_alias: dict[str, int],
) -> _EngineRuntime:
    loaded_pack = load_pack(opts.pack) if opts.pack is not None else None
    backend = opts.backend or Harness(opts.env_type, opts.jobs_dir, opts.quiet).active_backend()
    eff_env_type = _effective_env_type(backend, opts.env_type)
    owner = make_owner()
    resolved_env: Path | None = None
    env_dir: Path | None = None
    plan: dict[str, Any] | None = None
    survey_job: Path | None = None
    survey_id = ""
    source_tasks: tuple[Path, ...] = ()
    if opts.from_tasks:
        source_tasks = tuple(discover_source_tasks(opts.from_tasks))
    else:
        resolved_env = resolve_env(opts.env, loaded_pack)
        env_dir = resolve_env_dir(resolved_env)
        plan, survey_job, survey_id = await _run_survey(
            opts, writers[0], resolved_env, env_dir, eff_env_type, backend, owner
        )
    jobs_dir = ensure_jobs_dir(opts.jobs_dir)
    eff_concurrent, slot_pool = prepare_pool_for_run(
        opts.concurrent,
        backend=backend,
        explicit=opts.concurrent_explicit,
        limits=opts.agent_limits,
        jobs_dir=jobs_dir,
        task_paths=source_tasks or (resolved_env,),
        on_event=opts.on_event,
    )
    eff_opts = replace(opts, concurrent=eff_concurrent)
    stage_root = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=jobs_dir))
    deadline = (
        time.monotonic() + opts.max_minutes * 60.0 if opts.max_minutes is not None else None
    )
    return _EngineRuntime(
        opts=eff_opts,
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
        slot_pool=slot_pool,
        plan=plan,
        survey_job=survey_job,
        survey_id=survey_id,
        active_targets=active_targets,
        runs_by_alias=runs_by_alias,
        source_tasks=source_tasks,
        writers=writers,
        writer_pool=WriterPool(writers),
    )


def _open_progress(
    opts: EngineOptions, state: _EngineState, existing: list[Path]
) -> Any:
    if opts.progress_file is None:
        return None
    from ..runs import open_progress_tracker

    return open_progress_tracker(opts, state, existing)


async def _run_with_tracker(
    opts: EngineOptions,
    writers: tuple[AuthorSpec, ...],
    state: _EngineState,
    active_targets: tuple[TargetSpec, ...],
    runs_by_alias: dict[str, int],
    tracker: Any,
) -> EngineSummary:
    try:
        rt = await _build_runtime(opts, writers, active_targets, runs_by_alias)
        if tracker is not None:
            tracker.bind_runtime(rt)
        try:
            async with watch_run_control(rt.opts.out, rt.slot_pool, on_event=opts.on_event):
                await _run_workers(rt, state)
        finally:
            _cleanup_stage_root(rt.stage_root, opts.keep_on_drop)
        if state.fatal_error is not None:
            raise state.fatal_error
    except BaseException as exc:
        if tracker is not None:
            tracker.record_exception(exc)
        raise
    summary = _summary_from(state)
    if tracker is not None:
        tracker.finish(summary)
    return summary


async def run_engine(opts: EngineOptions) -> EngineSummary:
    """Run the shared concurrent benchmark/factory loop (authoring or curating)."""
    _validate_options(opts)
    writers = resolve_authors(opts.authors, opts.agent, opts.model, required=not opts.from_tasks)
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
        writer_tracker=WriterTracker(writers),
    )
    tracker = _open_progress(opts, state, existing)
    if tracker is not None:
        opts = tracker.bind_options(opts)
        state.opts = opts
    if state.cap_reached():
        state.request_stop(_stop_reason_for_cap(opts))
        summary = _summary_from(state)
        if tracker is not None:
            tracker.finish(summary)
        return summary
    return await _run_with_tracker(opts, writers, state, active_targets, runs_by_alias, tracker)
