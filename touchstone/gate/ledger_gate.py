# SPDX-License-Identifier: Apache-2.0
"""Per-task ledger-backed execution for Stage 4 (gate and solver filter)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harbor.lint.rules import RuleSpec
from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..harness import Harness
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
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
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE, overrides
from .probes import CHEAT, RED_TEAM_PROMPT
from .record import Scorecard, _apply_gate_verdicts
from .solver import _filter_by_solver, _max_solver_passes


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
    max_pass_rate: float = MAX_PASS_RATE
    fast_kill_sec: float | None = FAST_KILL_SEC
    probe_first: bool = False
    keep_on_drop: bool = False
    lint_rules: tuple[RuleSpec, ...] = ()
    red_team: AgentConfig | None = None


@dataclass(frozen=True)
class _ModelFreeOutcome:
    passed: bool
    scores: dict[str, Any] = field(default_factory=dict)
    gate_job: str | None = None
    attempts: int = 0
    reason: str = ""
    red_team_meta: dict[str, Any] = field(default_factory=dict)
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


def _extract_red_team_meta(payload: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if "red_team" in payload:
        meta["red_team"] = payload["red_team"]
    if "red_team_job" in payload:
        meta["red_team_job"] = payload["red_team_job"]
    return meta


def _model_free_from_record(record: LedgerRecord, default_attempts: int) -> _ModelFreeOutcome:
    payload = record.payload
    kept = record.status == "done" and payload.get("kept") is True
    reason = "" if kept else str(payload.get("reason") or "failed in ledger")
    gate_job = payload["gate_job"] if "gate_job" in payload else "ledger"
    return _ModelFreeOutcome(
        passed=kept,
        scores=dict(payload.get("rewards") or {}),
        gate_job=gate_job,
        attempts=int(payload.get("attempts", default_attempts)),
        reason=reason,
        red_team_meta=_extract_red_team_meta(payload),
        ledger_hit=True,
    )


def _claim_gate(task: Path, spec: GateRunSpec, arch: str) -> ClaimResult:
    rt = spec.red_team
    g_key = gate_key(
        task,
        arch=arch,
        cheat=CHEAT,
        pack=spec.pack,
        red_team=rt is not None,
        red_team_agent=_solver_agent_id(rt) if rt is not None else "",
        red_team_model=(rt.model_name or "") if rt is not None else "",
        red_team_prompt=RED_TEAM_PROMPT if rt is not None else None,
        thresholds=overrides(min_mutants=spec.min_mutants),
        probe_first=spec.probe_first,
    )
    return spec.ledger.try_claim(
        "gate",
        g_key,
        spec.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=spec.backend.name,
        satisfies=lambda r: gate_satisfies(
            r, attempts=spec.attempts, stress=spec.stress, probe_first=spec.probe_first
        ),
    )


def _red_team_incomplete(why: str, scores: dict[str, Any]) -> bool:
    if why:
        return False
    entry = scores.get("red_team")
    return isinstance(entry, dict) and entry.get("status") in {"error", "ungraded"}


def _commit_model_free(
    spec: GateRunSpec,
    hb: LeaseHeartbeat,
    task: Path,
    card: Scorecard,
    gate_job: str | None,
    red_team_meta: dict[str, Any] | None = None,
) -> _ModelFreeOutcome:
    why = "; ".join(card.reasons[task])
    scores = {k: v for k, v in card.scores[task].items() if k != "solver_passes"}
    rt_meta = dict(red_team_meta or {})
    if _red_team_incomplete(why, scores):
        release_claim(spec.ledger, hb)
    else:
        payload: dict[str, Any] = {
            "kept": not why,
            "attempts": spec.attempts,
            "stress": spec.stress,
            "rewards": scores,
            "gate_job": gate_job,
            "probe_first": spec.probe_first,
            **rt_meta,
        }
        if why:
            payload["reason"] = why
        commit_claim(spec.ledger, hb, status="failed" if why else "done", payload=payload)
    return _ModelFreeOutcome(
        passed=not why,
        scores=scores,
        gate_job=gate_job,
        attempts=spec.attempts,
        reason=why,
        red_team_meta=rt_meta,
    )


async def _execute_model_free(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
) -> tuple[Scorecard, str | None, dict[str, Any]]:
    from . import _heavy_probe_steps, _precheck_reasons, _run_controls, _run_heavy_and_red_team

    card = Scorecard(
        scores={task: {}},
        reasons={task: _precheck_reasons(task, loaded_pack, spec.lint_rules)},
    )
    ready = card.passing([task])
    gate_job = await _run_controls(ready, harness, card, spec.attempts)
    heavy = _heavy_probe_steps(spec.attempts, spec.stress, spec.min_mutants)
    rt_meta = await _run_heavy_and_red_team(ready, heavy, spec.red_team, harness, card)
    return card, gate_job, rt_meta


async def _run_or_reuse_model_free(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
) -> _ModelFreeOutcome:
    claim = _claim_gate(task, spec, arch)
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
        card, gate_job, rt_meta = await _execute_model_free(task, spec, loaded_pack, harness)
    except BaseException:
        release_claim(spec.ledger, hb)
        raise

    return _commit_model_free(spec, hb, task, card, gate_job, rt_meta)


def _apply_cached_solver(
    task: Path,
    solver: AgentConfig,
    record: LedgerRecord,
    spec: GateRunSpec,
    card: Scorecard,
) -> _SolverOutcome:
    payload = record.payload
    passes = int(payload.get("passes", 0))
    rec_k = int(payload.get("k", spec.solver_k))
    rec_rate = float(payload.get("max_pass_rate", spec.max_pass_rate))
    agent_id = _solver_agent_id(solver)
    solver_job = str(payload.get("solver_job") or "ledger")
    solver_meta = payload.get("solver") or {
        "agent": agent_id or None,
        "model": solver.model_name,
        "k": rec_k,
        "max_pass_rate": rec_rate,
    }
    card.scores[task]["solver_passes"] = passes
    max_passes = _max_solver_passes(rec_k, rec_rate)
    if payload.get("too_easy") or passes > max_passes:
        label = f"{agent_id} {solver.model_name or ''}".strip()
        fallback = (
            f"too easy: {label} passed {passes} of {rec_k} runs "
            f"(max {max_passes} of {rec_k}; solver job: {solver_job})"
        )
        card.reasons[task].append(str(payload.get("reason") or fallback))
    solved: dict[str, Any] = {"solver": solver_meta, "solver_job": solver_job}
    if payload.get("solver_jobs"):
        solved["solver_jobs"] = list(payload["solver_jobs"])
    return _SolverOutcome(solved=solved, ledger_hit=True)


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
            "max_pass_rate": spec.max_pass_rate,
            "fast_kill_sec": float(spec.fast_kill_sec) if spec.fast_kill_sec else 0.0,
            "too_easy": bool(reasons),
            "reason": "; ".join(reasons),
            "solver": solved.get("solver"),
            "solver_job": solved.get("solver_job", ""),
            "solver_jobs": solved.get("solver_jobs", []),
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
        max_pass_rate=spec.max_pass_rate,
        fast_kill_sec=spec.fast_kill_sec,
    )
    claim = spec.ledger.try_claim(
        "solver",
        s_key,
        spec.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=spec.backend.name,
        retry_failed=True,
        satisfies=lambda r: solver_satisfies(
            r,
            solver_k=spec.solver_k,
            max_pass_rate=spec.max_pass_rate,
            fast_kill_sec=spec.fast_kill_sec,
        ),
    )
    if claim.outcome == "already_done" and claim.record.status == "done":
        return _apply_cached_solver(task, spec.solver, claim.record, spec, card)
    if claim.outcome == "busy":
        return _SolverOutcome(
            busy=True,
            busy_reason=f"busy (solver claimed by {claim.record.owner})",
        )

    hb = LeaseHeartbeat(spec.ledger, claim).start()
    try:
        solved = await _filter_by_solver(
            [task],
            spec.solver,
            spec.solver_k,
            harness,
            card,
            max_pass_rate=spec.max_pass_rate,
            fast_kill_sec=spec.fast_kill_sec,
        )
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


def _finish_verdict(
    task: Path,
    spec: GateRunSpec,
    card: Scorecard,
    mf: _ModelFreeOutcome,
    sol: _SolverOutcome,
) -> dict[str, Any]:
    full_record = {
        **spec.record,
        "gate_job": mf.gate_job,
        "attempts": mf.attempts,
        **mf.red_team_meta,
        **sol.solved,
    }
    verdict = _apply_gate_verdicts(
        [task],
        card,
        full_record,
        failed_dir=spec.failed_dir,
        gate_policy=overrides(min_mutants=spec.min_mutants),
        keep_on_drop=spec.keep_on_drop,
    )[task]
    return _attach_ledger_meta(verdict, mf, sol, spec.solver is not None)


async def _finish_from_model_free(
    task: Path,
    spec: GateRunSpec,
    harness: Harness,
    arch: str,
    mf: _ModelFreeOutcome,
) -> dict[str, Any]:
    card = Scorecard(
        scores={task: dict(mf.scores)},
        reasons={task: [mf.reason] if mf.reason else []},
    )
    sol = _SolverOutcome()
    if mf.passed and spec.solver is not None:
        sol = await _run_or_reuse_solver(task, spec, harness, arch, card)
        if sol.busy:
            return {"kept": False, "busy": True, "reason": sol.busy_reason, "job": ""}
    return _finish_verdict(task, spec, card, mf, sol)


async def _run_probe_first_claimed(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
    hb: LeaseHeartbeat,
) -> dict[str, Any]:
    from . import _heavy_probe_steps, _precheck_reasons, _run_controls, _run_heavy_and_red_team

    card = Scorecard(
        scores={task: {}},
        reasons={task: _precheck_reasons(task, loaded_pack, spec.lint_rules)},
    )
    ready = card.passing([task])
    gate_job = await _run_controls(ready, harness, card, spec.attempts)
    if card.reasons[task]:
        mf = _commit_model_free(spec, hb, task, card, gate_job)
        return _finish_verdict(task, spec, card, mf, _SolverOutcome())

    sol = _SolverOutcome()
    if spec.solver is not None:
        sol = await _run_or_reuse_solver(task, spec, harness, arch, card)
        if sol.busy:
            release_claim(spec.ledger, hb)
            return {"kept": False, "busy": True, "reason": sol.busy_reason, "job": ""}
        if card.reasons[task]:
            release_claim(spec.ledger, hb)
            mf = _ModelFreeOutcome(
                passed=True,
                scores=dict(card.scores[task]),
                gate_job=gate_job,
                attempts=spec.attempts,
            )
            return _finish_verdict(task, spec, card, mf, sol)

    heavy = _heavy_probe_steps(spec.attempts, spec.stress, spec.min_mutants)
    rt_meta = await _run_heavy_and_red_team(ready, heavy, spec.red_team, harness, card)
    mf = _commit_model_free(spec, hb, task, card, gate_job, rt_meta)
    return _finish_verdict(task, spec, card, mf, sol)


async def _gate_one_probe_first(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
) -> dict[str, Any]:
    claim = _claim_gate(task, spec, arch)
    if claim.outcome == "already_done":
        mf = _model_free_from_record(claim.record, spec.attempts)
        return await _finish_from_model_free(task, spec, harness, arch, mf)
    if claim.outcome == "busy":
        return {
            "kept": False,
            "busy": True,
            "reason": f"busy (claimed by {claim.record.owner})",
            "job": "",
        }
    hb = LeaseHeartbeat(spec.ledger, claim).start()
    try:
        return await _run_probe_first_claimed(task, spec, loaded_pack, harness, arch, hb)
    except BaseException:
        release_claim(spec.ledger, hb)
        raise


async def _gate_one_task(
    task: Path,
    spec: GateRunSpec,
    loaded_pack: Pack | None,
    harness: Harness,
    arch: str,
) -> dict[str, Any]:
    if spec.probe_first:
        return await _gate_one_probe_first(task, spec, loaded_pack, harness, arch)
    mf = await _run_or_reuse_model_free(task, spec, loaded_pack, harness, arch)
    if mf.busy:
        return {"kept": False, "busy": True, "reason": mf.reason, "job": ""}
    return await _finish_from_model_free(task, spec, harness, arch, mf)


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
