"""Hardening stage and reusable bounded hardening/repair round orchestration."""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from harbor.models.trial.config import AgentConfig

from .. import policy
from ..agents import agent_config
from ..backends import Backend
from ..harness import SCIGRADE
from ..ledger import (
    LedgerRecord,
    LedgerStore,
    claim_harden_unit,
    commit_heartbeat,
    release_heartbeat,
    task_content_hash,
)
from ..writers import AuthorSpec, WriterPool
from .scaffold import (
    ScaffoldDeepenError,
    anti_scaffold_reason,
    is_scaffold_environment,
)
from .stage import (
    HARDEN_TEMPLATE,
    HardenMode,
    ResolvedHardenMode,
    build_hardening_lineage,
    collect_and_fence_hardened,
    harden,
    harden_addendum,
    harden_reason,
    infer_fence_params,
    load_triage_report,
    resolve_harden_mode,
)
from .trials import discover_harden_trials

if TYPE_CHECKING:
    from ..modes.pool import SlotPool

__all__ = [
    "HARDEN_TEMPLATE",
    "CandidateLoopResult",
    "HardenDecision",
    "HardenLoopConfig",
    "HardenMode",
    "HardenRoundResult",
    "ResolvedHardenMode",
    "RoundGateResult",
    "ScaffoldDeepenError",
    "anti_scaffold_reason",
    "build_hardening_lineage",
    "collect_and_fence_hardened",
    "decide_harden_mode",
    "discover_harden_trials",
    "harden",
    "harden_addendum",
    "harden_reason",
    "infer_fence_params",
    "is_scaffold_environment",
    "load_triage_report",
    "resolve_harden_mode",
    "run_candidate_rounds",
    "run_harden_round",
    "validate_harden_rounds",
]


@dataclass(frozen=True)
class HardenDecision:
    """Outcome of inspecting one evaluated candidate task for hardening."""

    action: Literal["keep", "harden", "drop", "transient"]
    mode: ResolvedHardenMode | None = None
    reason: str = ""
    triage_report: dict[str, Any] | None = None
    trial_refs: tuple[dict[str, Any], ...] = ()
    drop_kind: Literal["", "condition", "triage", "gate"] = ""
    extra_addendum: str = ""


@dataclass(frozen=True)
class HardenRoundResult:
    """Result of executing one hardening round (claim -> harden -> collect and fence)."""

    status: Literal["produced", "failed", "fence_dropped", "busy", "ledger_skip"]
    task: Path | None = None
    harden_job: Path | None = None
    lineage: dict[str, Any] | None = None
    reason: str = ""
    ledger_hit: bool = False


@dataclass(frozen=True)
class RoundGateResult:
    """Outcome of re-gating (or promoting) a revised task before its next evaluation round."""

    passed: bool
    heavy_pending: bool = False
    busy: bool = False
    reason: str = ""
    task: Path | None = None


@dataclass(frozen=True)
class CandidateLoopResult:
    """Final outcome after running 0..max_rounds of evaluation and bounded hardening."""

    task: Path
    round_num: int
    decision: HardenDecision
    lineage: dict[str, Any] | None = None
    harden_result: HardenRoundResult | None = None
    gate_result: RoundGateResult | None = None
    stopped_early: bool = False


@dataclass(frozen=True)
class HardenLoopConfig:
    """Shared inputs required to execute bounded hardening rounds."""

    max_rounds: int
    env: Path | None
    env_dir: Path | None
    agent: str
    model: str | None
    material: Path | None
    env_type: Any
    jobs_dir: Path | None
    quiet: bool
    pack: Path | None
    min_mutants: int
    max_words: int
    profile: str
    author_timeout: float | None
    backend: Backend
    arch: str
    ledger: LedgerStore | None
    owner: str
    internals: list[str] | None = None
    service: bool | None = None
    slot_pool: SlotPool | None = None
    on_event: Callable[[str], None] | None = None
    agent_kwargs: Mapping[str, Any] | None = None
    writer: AuthorSpec | None = None
    writer_pool: WriterPool | None = None


def _emit(cfg: HardenLoopConfig, message: str) -> None:
    if cfg.on_event is not None:
        cfg.on_event(message)


def _check_harden_bounds(harden_rounds: int) -> int:
    if (
        isinstance(harden_rounds, bool)
        or not isinstance(harden_rounds, int)
        or not 0 <= harden_rounds <= policy.MAX_HARDEN_ROUNDS
    ):
        raise ValueError(
            f"--harden-rounds must be between 0 and {policy.MAX_HARDEN_ROUNDS}, "
            f"got {harden_rounds}."
        )
    return harden_rounds


def _has_harden_writer(agent: str | None, authors: Sequence[AuthorSpec]) -> bool:
    return bool(authors) or bool(agent and agent.strip())


def validate_harden_rounds(
    harden_rounds: int,
    *,
    triage: AgentConfig | None,
    agent: str | None = None,
    authors: Sequence[AuthorSpec] = (),
    require_agent: bool = False,
    no_gate: bool = False,
    solver: AgentConfig | None = None,
    require_solver: bool = False,
) -> int:
    """Validate ``--harden-rounds`` bounds and companion flag requirements."""
    rounds = _check_harden_bounds(harden_rounds)
    if rounds == 0:
        return 0
    if no_gate:
        raise ValueError("--harden-rounds cannot be combined with --no-gate.")
    if require_solver and solver is None:
        raise ValueError(
            "--harden-rounds > 0 requires --solver-agent (cannot be combined with --no-solver)."
        )
    if triage is None:
        raise ValueError(
            "--harden-rounds > 0 requires --triage-agent "
            "(and --triage-model for named Harbor agents)."
        )
    if require_agent and not _has_harden_writer(agent, authors):
        raise ValueError("--harden-rounds > 0 requires -a/--agent or --author.")
    return rounds


def decide_harden_mode(
    triage_report: Mapping[str, Any] | None,
    *,
    prior_task: Path,
    env: Path | None,
    allow_deepen: bool = True,
) -> ResolvedHardenMode | None:
    """Decide whether a triaged task should enter hardening in ``fix`` or ``deepen`` mode.

    Returns ``None`` for ``RERUN``/``INCONCLUSIVE`` (infra/harness errors), clean ``KEEP``
    reports without defects, or ``deepen`` on tiny synthetic scaffold environments.
    """
    if not isinstance(triage_report, Mapping):
        return None
    try:
        mode = resolve_harden_mode(triage_report, "auto")
    except ValueError:
        return None
    if mode == "deepen" and (not allow_deepen or is_scaffold_environment(prior_task, env)):
        return None
    return mode


def _fence_hardened_draft(
    draft: Path, prior_task: Path, stage_dir: Path, cfg: HardenLoopConfig
) -> Path:
    eff_internals, eff_service = infer_fence_params(
        prior_task, internals=cfg.internals, service=cfg.service
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    return collect_and_fence_hardened(
        draft,
        stage_dir,
        cfg.material,
        internals=eff_internals,
        service=eff_service,
        max_words=cfg.max_words,
        profile=cfg.profile,
    )


def _lineage_for_round(
    prior_lineage: Mapping[str, Any] | None,
    *,
    prior_task: Path,
    mode: ResolvedHardenMode,
    triage_report: Mapping[str, Any],
    harden_job: Path,
) -> dict[str, Any]:
    prior_manifest = {"hardening": dict(prior_lineage)} if prior_lineage else {}
    return build_hardening_lineage(
        prior_manifest,
        prior_task=prior_task,
        mode=mode,
        reason=harden_reason(mode, triage_report),
        triage_report=triage_report,
        harden_job=harden_job,
    )


def _harden_record_usable(record: LedgerRecord) -> bool:
    raw_draft = record.payload.get("draft_path")
    return isinstance(raw_draft, str) and bool(raw_draft) and Path(raw_draft).is_dir()


def _reuse_cached_harden(
    prior_task: Path,
    triage_report: Mapping[str, Any],
    mode: ResolvedHardenMode,
    round_num: int,
    stage_dir: Path,
    prior_lineage: Mapping[str, Any] | None,
    cfg: HardenLoopConfig,
    record: LedgerRecord,
) -> HardenRoundResult:
    _emit(cfg, f"Ledger hit (harden r{round_num}): {prior_task.name} ({record.status})")
    payload = record.payload
    raw_draft = payload.get("draft_path") if record.status == "done" else None
    if not isinstance(raw_draft, str) or not raw_draft or not Path(raw_draft).is_dir():
        reason = str(payload.get("reason") or f"harden ledger {record.status}")
        return HardenRoundResult(status="ledger_skip", reason=reason, ledger_hit=True)
    harden_job = Path(str(payload.get("harden_job") or "ledger"))
    try:
        revised = _fence_hardened_draft(Path(raw_draft), prior_task, stage_dir, cfg)
    except ValueError as exc:
        return HardenRoundResult(
            status="fence_dropped", harden_job=harden_job, reason=str(exc), ledger_hit=True
        )
    lineage = _lineage_for_round(
        prior_lineage,
        prior_task=prior_task,
        mode=mode,
        triage_report=triage_report,
        harden_job=harden_job,
    )
    return HardenRoundResult(
        status="produced", task=revised, harden_job=harden_job, lineage=lineage, ledger_hit=True
    )


@contextlib.asynccontextmanager
async def _acquire_harden_slot(cfg: HardenLoopConfig) -> AsyncIterator[None]:
    """Acquire per-writer cap before SlotPool so lock order stays acyclic."""
    writer_cm = (
        cfg.writer_pool.acquire(cfg.writer)
        if cfg.writer_pool is not None
        else contextlib.nullcontext()
    )
    async with writer_cm:
        if cfg.slot_pool is None:
            yield
            return
        async with cfg.slot_pool.acquire(1, agent=cfg.agent, model=cfg.model):
            yield


def _harden_writer_identity(
    cfg: HardenLoopConfig,
) -> tuple[str | None, str | None, Mapping[str, Any] | None]:
    if cfg.writer is not None:
        return cfg.writer.canonical_agent, cfg.writer.model, cfg.writer.kwargs or None
    if not cfg.agent:
        return None, cfg.model, cfg.agent_kwargs or None
    resolved = agent_config(cfg.agent, cfg.model)
    return resolved.name or resolved.import_path or cfg.agent, cfg.model, cfg.agent_kwargs or None


async def _invoke_harden_agent(
    prior_task: Path,
    *,
    mode: ResolvedHardenMode,
    triage_report: Mapping[str, Any],
    trial_refs: Sequence[Mapping[str, Any]],
    round_num: int,
    extra_addendum: str,
    cfg: HardenLoopConfig,
) -> tuple[list[Path], Path]:
    extra_kw = {"agent_kwargs": cfg.agent_kwargs} if cfg.agent_kwargs else {}
    async with _acquire_harden_slot(cfg):
        return await harden(
            prior_task,
            cfg.env,
            cfg.agent,
            cfg.model,
            cfg.material,
            cfg.env_type,
            cfg.jobs_dir,
            cfg.quiet,
            1,
            mode=mode,
            triage_report=triage_report,
            trial_refs=trial_refs,
            internals=cfg.internals,
            service=cfg.service,
            round_num=round_num,
            extra_addendum=extra_addendum,
            pack=cfg.pack,
            min_mutants=cfg.min_mutants,
            max_words=cfg.max_words,
            backend=cfg.backend,
            profile=cfg.profile,
            timeout_sec=cfg.author_timeout,
            **extra_kw,
        )

async def _execute_claimed_harden(
    prior_task: Path,
    *,
    triage_report: Mapping[str, Any],
    trial_refs: Sequence[Mapping[str, Any]],
    mode: ResolvedHardenMode,
    round_num: int,
    stage_dir: Path,
    prior_lineage: Mapping[str, Any] | None,
    cfg: HardenLoopConfig,
    hb: Any,
    extra_addendum: str,
) -> HardenRoundResult:
    drafts, harden_job = await _invoke_harden_agent(
        prior_task,
        mode=mode,
        triage_report=triage_report,
        trial_refs=trial_refs,
        round_num=round_num,
        extra_addendum=extra_addendum,
        cfg=cfg,
    )
    if not drafts:
        reason = f"harden round {round_num} wrote no valid task (job: {harden_job})"
        payload = {
            "reason": reason,
            "harden_job": str(harden_job),
            "mode": mode,
            "round": round_num,
        }
        await commit_heartbeat(hb, "failed", payload)
        _emit(cfg, f"Dropped (harden r{round_num}): {prior_task.name}: {reason}")
        return HardenRoundResult(status="failed", harden_job=harden_job, reason=reason)
    draft = drafts[0]
    try:
        revised = _fence_hardened_draft(draft, prior_task, stage_dir, cfg)
    except ValueError as exc:
        reason = f"fence rejected: {exc}"
        payload = {
            "reason": reason,
            "harden_job": str(harden_job),
            "mode": mode,
            "round": round_num,
        }
        await commit_heartbeat(hb, "failed", payload)
        _emit(cfg, f"Dropped (harden r{round_num} fence): {draft.name}: {exc}")
        return HardenRoundResult(status="fence_dropped", harden_job=harden_job, reason=str(exc))
    lineage = _lineage_for_round(
        prior_lineage,
        prior_task=prior_task,
        mode=mode,
        triage_report=triage_report,
        harden_job=harden_job,
    )
    await commit_heartbeat(
        hb,
        "done",
        {
            "mode": mode,
            "round": round_num,
            "harden_job": str(harden_job),
            "draft_path": str(draft.resolve()),
            "revised_task": revised.name,
            "revised_hash": task_content_hash(revised),
        },
    )
    _emit(cfg, f"Hardened r{round_num} ({mode}): {prior_task.name} -> {revised.name}")
    return HardenRoundResult(
        status="produced", task=revised, harden_job=harden_job, lineage=lineage
    )


async def run_harden_round(
    prior_task: Path,
    *,
    triage_report: Mapping[str, Any],
    trial_refs: Sequence[Mapping[str, Any]],
    mode: ResolvedHardenMode,
    round_num: int,
    stage_dir: Path,
    prior_lineage: Mapping[str, Any] | None,
    cfg: HardenLoopConfig,
    extra_addendum: str = "",
) -> HardenRoundResult:
    """Claim a ``harden`` ledger lease, run ``harden()`` inside ``SlotPool``, and fence."""
    writer_agent, writer_model, writer_kwargs = _harden_writer_identity(cfg)
    claim = await claim_harden_unit(
        cfg.ledger,
        prior_task,
        triage_report,
        harden_template=HARDEN_TEMPLATE,
        round_num=round_num,
        mode=mode,
        addendum=extra_addendum,
        scigrade=SCIGRADE,
        env_dir=cfg.env_dir,
        material=cfg.material,
        pack=cfg.pack,
        profile=cfg.profile,
        owner=cfg.owner,
        arch=cfg.arch,
        backend_name=cfg.backend.name,
        agent=writer_agent,
        model=writer_model,
        kwargs=writer_kwargs,
        satisfies=_harden_record_usable,
    )
    if claim.outcome == "busy":
        who = claim.record.owner if claim.record is not None else "unknown"
        _emit(cfg, f"Ledger busy (harden r{round_num}): {prior_task.name} ({who})")
        return HardenRoundResult(status="busy", reason=f"busy (harden claimed by {who})")
    if claim.outcome == "already_done" and claim.record is not None:
        return _reuse_cached_harden(
            prior_task, triage_report, mode, round_num, stage_dir, prior_lineage, cfg, claim.record
        )
    try:
        return await _execute_claimed_harden(
            prior_task,
            triage_report=triage_report,
            trial_refs=trial_refs,
            mode=mode,
            round_num=round_num,
            stage_dir=stage_dir,
            prior_lineage=prior_lineage,
            cfg=cfg,
            hb=claim.heartbeat,
            extra_addendum=extra_addendum,
        )
    finally:
        await release_heartbeat(claim.heartbeat)


def _can_keep_going(
    can_continue: Callable[[int, HardenDecision], bool] | None,
    round_num: int,
    decision: HardenDecision,
) -> bool:
    return can_continue is None or can_continue(round_num, decision)


async def _gate_hardened_candidate(
    cur_task: Path,
    next_round: int,
    decision: HardenDecision,
    harden_res: HardenRoundResult,
    *,
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int, HardenDecision], bool] | None,
) -> tuple[CandidateLoopResult | None, Path, bool, dict[str, Any] | None]:
    assert harden_res.task is not None
    if not _can_keep_going(can_continue, next_round, decision):
        shutil.rmtree(harden_res.task, ignore_errors=True)
        done = CandidateLoopResult(
            cur_task,
            next_round - 1,
            decision,
            harden_res.lineage,
            harden_result=harden_res,
            stopped_early=True,
        )
        return done, cur_task, False, harden_res.lineage
    gate_res = await gate_revised(harden_res.task, next_round, harden_res.lineage, cur_task)
    next_task = gate_res.task or harden_res.task
    if not gate_res.passed:
        done = CandidateLoopResult(
            next_task,
            next_round,
            decision,
            harden_res.lineage,
            harden_result=harden_res,
            gate_result=gate_res,
        )
        return done, next_task, False, harden_res.lineage
    return None, next_task, gate_res.heavy_pending, harden_res.lineage


async def _step_to_next_round(
    cur_task: Path,
    round_num: int,
    decision: HardenDecision,
    cur_lineage: dict[str, Any] | None,
    *,
    cfg: HardenLoopConfig,
    stage_dir_for: Callable[[int], Path],
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int, HardenDecision], bool] | None,
    on_harden_result: Callable[[int, HardenRoundResult], None] | None,
) -> tuple[CandidateLoopResult | None, Path, bool, dict[str, Any] | None]:
    if not _can_keep_going(can_continue, round_num, decision):
        done = CandidateLoopResult(cur_task, round_num, decision, cur_lineage, stopped_early=True)
        return done, cur_task, False, cur_lineage
    next_round = round_num + 1
    assert decision.mode is not None and decision.triage_report is not None
    harden_res = await run_harden_round(
        cur_task,
        triage_report=decision.triage_report,
        trial_refs=decision.trial_refs,
        mode=decision.mode,
        round_num=next_round,
        stage_dir=stage_dir_for(next_round),
        prior_lineage=cur_lineage,
        cfg=cfg,
        extra_addendum=decision.extra_addendum,
    )
    if on_harden_result is not None:
        on_harden_result(next_round, harden_res)
    if harden_res.status != "produced" or harden_res.task is None:
        done = CandidateLoopResult(
            cur_task, round_num, decision, cur_lineage, harden_result=harden_res
        )
        return done, cur_task, False, cur_lineage
    return await _gate_hardened_candidate(
        cur_task,
        next_round,
        decision,
        harden_res,
        gate_revised=gate_revised,
        can_continue=can_continue,
    )


async def run_candidate_rounds(
    initial_task: Path,
    *,
    initial_heavy_pending: bool,
    initial_lineage: Mapping[str, Any] | None,
    cfg: HardenLoopConfig,
    stage_dir_for: Callable[[int], Path],
    evaluate_round: Callable[[Path, int, bool, dict[str, Any] | None], Awaitable[HardenDecision]],
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int, HardenDecision], bool] | None = None,
    on_harden_result: Callable[[int, HardenRoundResult], None] | None = None,
) -> CandidateLoopResult:
    """Run up to ``cfg.max_rounds`` bounded evaluation -> harden -> re-gate rounds."""
    cur_task = initial_task
    cur_heavy = initial_heavy_pending
    cur_lineage = dict(initial_lineage) if initial_lineage else None
    for round_num in range(cfg.max_rounds + 1):
        decision = await evaluate_round(cur_task, round_num, cur_heavy, cur_lineage)
        if decision.action != "harden" or round_num >= cfg.max_rounds:
            return CandidateLoopResult(cur_task, round_num, decision, cur_lineage)
        done, cur_task, cur_heavy, cur_lineage = await _step_to_next_round(
            cur_task,
            round_num,
            decision,
            cur_lineage,
            cfg=cfg,
            stage_dir_for=stage_dir_for,
            gate_revised=gate_revised,
            can_continue=can_continue,
            on_harden_result=on_harden_result,
        )
        if done is not None:
            return done
    raise AssertionError("unreachable")  # pragma: no cover
