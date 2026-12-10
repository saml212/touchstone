"""Shared concurrent production engine for `touchstone benchmark` and `touchstone factory`."""

from __future__ import annotations

import asyncio
import json
import shutil
import signal
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig

from .. import author, fence, gate, policy, survey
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
from ..conditions import Condition, ModelStats, TargetSpec
from ..gate.hook import GatePhase
from ..gate.record import dispose_failed, move_failed, read_manifest
from ..gate.triage import (
    _collect_multi_target_refs,
    multi_target_triage_drop_reason,
    triage_multi_target_task,
    triage_summary,
)
from ..harden import (
    CandidateLoopResult,
    HardenDecision,
    HardenLoopConfig,
    HardenRoundResult,
    RoundGateResult,
    anti_scaffold_reason,
    decide_harden_mode,
    run_candidate_rounds,
    validate_harden_rounds,
)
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
    claim_author_unit,
    commit_heartbeat,
    make_owner,
    release_heartbeat,
    resolve_env_dir,
    run_survey_with_ledger,
    task_content_hash,
)
from ..packs import Pack, load_pack, resolve_env
from ..profiles import DEFAULT_PROFILE, get_profile, profile_manifest_fields
from ..scout import (
    ScoutLoopResult,
    run_scout_harden_loop,
    validate_scout_options,
    write_scout_manifest,
)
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
from .pool import SlotPool
from .report import (
    discover_dataset_tasks,
    discover_source_tasks,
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


def _emit(opts: EngineOptions, message: str) -> None:
    if opts.on_event is not None:
        opts.on_event(message)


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


def _dispose_path(task: Path, opts: EngineOptions) -> str:
    if opts.keep_on_drop or not task.exists():
        return ""
    if opts.failed_dir is None:
        shutil.rmtree(task, ignore_errors=True)
        return ""
    return f" (moved to {move_failed(task, opts.failed_dir)})"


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


def _stop_reason_for_cap(opts: EngineOptions) -> str:
    return "target_reached" if opts.target_kept is not None else "max_kept_reached"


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
) -> HardenDecision:
    target_outcomes = await evaluate_targets(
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
    target_outcomes = await evaluate_targets(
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
        loop_res, solver_harness, rt, state, hb, author_job, outcomes, writer
    )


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
            task, heavy_pending, solver_harness, rt, state, hb, author_job, outcomes, writer
        )
        return
    if rt.opts.harden_rounds > 0:
        assert writer is not None
        await _eval_survivor_with_hardening(
            task, heavy_pending, solver_harness, rt, state, hb, author_job, outcomes, writer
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
