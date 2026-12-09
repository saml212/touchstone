# SPDX-License-Identifier: Apache-2.0
"""Per-task ledger-backed execution for Stage 4 (gate and solver filter)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..harness import Harness
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    LeaseHeartbeat,
    LedgerRecord,
    LedgerStore,
    commit_claim,
    gate_key,
    gate_satisfies,
    release_claim,
    solver_key,
    solver_satisfies,
)
from ..packs import Pack
from ..policy import overrides
from .infra import require_no_infra_error
from .probes import CHEAT, NOP, ORACLE
from .record import Scorecard, _apply_gate_verdicts
from .solver import _filter_by_solver


@dataclass(frozen=True)
class GateRunSpec:
    """Parameters shared across every task in one ledger-backed gate run."""

    attempts: int
    solver: AgentConfig | None
    solver_k: int
    stress: int
    pack: Path | None
    failed_dir: Path | None
    min_mutants: int
    record: dict[str, Any]
    backend: Backend
    ledger: LedgerStore
    owner: str


@dataclass(frozen=True)
class _ModelFreeOutcome:
    passed: bool
    scores: dict[str, Any] = field(default_factory=dict)
    gate_job: str = ""
    attempts: int = 0
    reason: str = ""
    ledger_hit: bool = False
    busy: bool = False


@dataclass(frozen=True)
class _SolverOutcome:
    solved: dict[str, Any] = field(default_factory=dict)
    ledger_hit: bool = False
    busy: bool = False
    busy_reason: str = ""


def _solver_agent_id(solver: AgentConfig) -> str:
    return solver.name or solver.import_path or ""


def _model_free_from_record(record: LedgerRecord, default_attempts: int) -> _ModelFreeOutcome:
    payload = record.payload
    kept = record.status == "done" and payload.get("kept") is True
    reason = "" if kept else str(payload.get("reason") or "failed in ledger")
    return _ModelFreeOutcome(
        passed=kept,
        scores=dict(payload.get("rewards") or {}),
        gate_job=str(payload.get("gate_job") or "ledger"),
        attempts=int(payload.get("attempts", default_attempts)),
        reason=reason,
        ledger_hit=True,
    )


async def _execute_model_free(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
) -> tuple[Scorecard, Path]:
    from . import _judge_controls, _run_probes

    job_dir, result = await harness.run([task], [ORACLE, NOP], spec.attempts)
    require_no_infra_error(result.trial_results, "controls", job_dir, allow_empty=False)
    card = _judge_controls([task], result, spec.attempts)
    if loaded_pack is not None:
        card.reasons[task] += loaded_pack.vendored_reasons(task)
    await _run_probes([task], harness, card, spec.attempts, spec.stress, spec.min_mutants)
    return card, job_dir


async def _run_or_reuse_model_free(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
) -> _ModelFreeOutcome:
    g_key = gate_key(
        task,
        arch=arch,
        cheat=CHEAT,
        pack=spec.pack,
        thresholds=overrides(min_mutants=spec.min_mutants),
    )
    claim = spec.ledger.try_claim(
        "gate",
        g_key,
        spec.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=spec.backend.name,
        satisfies=lambda r: gate_satisfies(r, attempts=spec.attempts, stress=spec.stress),
    )
    if claim.outcome == "already_done":
        return _model_free_from_record(claim.record, spec.attempts)
    if claim.outcome == "busy":
        return _ModelFreeOutcome(
            passed=False,
            reason=f"busy (claimed by {claim.record.owner})",
            busy=True,
        )

    hb = LeaseHeartbeat(spec.ledger, claim).start()
    try:
        card, job_dir = await _execute_model_free(task, spec, loaded_pack, harness)
    except BaseException:
        release_claim(spec.ledger, hb)
        raise

    why = "; ".join(card.reasons[task])
    scores = dict(card.scores[task])
    payload: dict[str, Any] = {
        "kept": not why,
        "attempts": spec.attempts,
        "stress": spec.stress,
        "rewards": scores,
        "gate_job": str(job_dir),
    }
    if why:
        payload["reason"] = why
    commit_claim(spec.ledger, hb, status="failed" if why else "done", payload=payload)
    return _ModelFreeOutcome(
        passed=not why,
        scores=scores,
        gate_job=str(job_dir),
        attempts=spec.attempts,
        reason=why,
    )


def _apply_cached_solver(
    task: Path,
    solver: AgentConfig,
    record: LedgerRecord,
    default_k: int,
    card: Scorecard,
) -> _SolverOutcome:
    payload = record.payload
    passes = int(payload.get("passes", 0))
    rec_k = int(payload.get("k", default_k))
    agent_id = _solver_agent_id(solver)
    solver_job = str(payload.get("solver_job") or "ledger")
    solver_meta = payload.get("solver") or {
        "agent": agent_id or None,
        "model": solver.model_name,
        "k": rec_k,
    }
    card.scores[task]["solver_passes"] = passes
    if payload.get("too_easy") or passes >= rec_k:
        label = f"{agent_id} {solver.model_name or ''}".strip()
        fallback = f"too easy: {label} passed {passes} of {rec_k} runs (solver job: {solver_job})"
        card.reasons[task].append(str(payload.get("reason") or fallback))
    return _SolverOutcome(
        solved={"solver": solver_meta, "solver_job": solver_job},
        ledger_hit=True,
    )


def _commit_solver_outcome(
    task: Path,
    spec: GateRunSpec,
    hb: LeaseHeartbeat,
    card: Scorecard,
    solved: dict[str, Any],
) -> None:
    reasons = card.reasons[task]
    errored = any(r.startswith(("solver raised:", "solver graded only")) for r in reasons)
    if errored:
        release_claim(spec.ledger, hb)
        return
    commit_claim(
        spec.ledger,
        hb,
        status="done",
        payload={
            "passes": int(card.scores[task].get("solver_passes", 0)),
            "k": spec.solver_k,
            "too_easy": bool(reasons),
            "reason": "; ".join(reasons),
            "solver": solved.get("solver"),
            "solver_job": solved.get("solver_job", ""),
            "error": None,
        },
    )


async def _run_or_reuse_solver(
    task: Path,
    spec: GateRunSpec,
    harness: Harness,
    arch: str,
    card: Scorecard,
) -> _SolverOutcome:
    assert spec.solver is not None
    s_key = solver_key(
        task,
        arch=arch,
        agent=_solver_agent_id(spec.solver),
        model=spec.solver.model_name,
    )
    claim = spec.ledger.try_claim(
        "solver",
        s_key,
        spec.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=spec.backend.name,
        retry_failed=True,
        satisfies=lambda r: solver_satisfies(r, solver_k=spec.solver_k),
    )
    if claim.outcome == "already_done" and claim.record.status == "done":
        return _apply_cached_solver(task, spec.solver, claim.record, spec.solver_k, card)
    if claim.outcome == "busy":
        return _SolverOutcome(
            busy=True,
            busy_reason=f"busy (solver claimed by {claim.record.owner})",
        )

    hb = LeaseHeartbeat(spec.ledger, claim).start()
    try:
        solved = await _filter_by_solver([task], spec.solver, spec.solver_k, harness, card)
    except BaseException:
        release_claim(spec.ledger, hb)
        raise

    _commit_solver_outcome(task, spec, hb, card, solved)
    return _SolverOutcome(solved=solved)


def _attach_ledger_meta(
    verdict: dict[str, Any],
    mf: _ModelFreeOutcome,
    sol: _SolverOutcome,
    has_solver: bool,
) -> dict[str, Any]:
    ran_solver = mf.passed and has_solver
    full_hit = mf.ledger_hit and (not ran_solver or sol.ledger_hit)
    if full_hit:
        return {**verdict, "ledger_hit": True}
    stages = [
        name
        for name, hit in (("gate", mf.ledger_hit), ("solver", ran_solver and sol.ledger_hit))
        if hit
    ]
    return {**verdict, "ledger_hit_stages": stages} if stages else verdict


async def _gate_one_task(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
) -> dict[str, Any]:
    mf = await _run_or_reuse_model_free(task, spec, loaded_pack, harness, arch)
    if mf.busy:
        return {"kept": False, "busy": True, "reason": mf.reason, "job": ""}

    card = Scorecard(
        scores={task: dict(mf.scores)},
        reasons={task: [mf.reason] if mf.reason else []},
    )
    sol = _SolverOutcome()
    if mf.passed and spec.solver is not None:
        sol = await _run_or_reuse_solver(task, spec, harness, arch, card)
        if sol.busy:
            return {"kept": False, "busy": True, "reason": sol.busy_reason, "job": ""}

    full_record = {
        **spec.record,
        "gate_job": mf.gate_job,
        "attempts": mf.attempts,
        **sol.solved,
    }
    verdict = _apply_gate_verdicts(
        [task],
        card,
        full_record,
        failed_dir=spec.failed_dir,
        gate_policy=overrides(min_mutants=spec.min_mutants),
    )[task]
    return _attach_ledger_meta(verdict, mf, sol, spec.solver is not None)


async def gate_with_ledger(
    tasks: list[Path],
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
) -> dict[Path, dict[str, Any]]:
    """Gate tasks one by one, committing ledger records immediately as each task finishes."""
    arch = spec.backend.arch()
    verdicts: dict[Path, dict[str, Any]] = {}
    for task in tasks:
        verdicts[task] = await _gate_one_task(task, spec, loaded_pack, harness, arch)
    return verdicts
