# SPDX-License-Identifier: Apache-2.0
"""Optional ledger hook for Stage 4 (no-op when ledger is off, CAS claims when on)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from harbor.models.trial.config import AgentConfig

from ..backends import Backend
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    LeaseHeartbeat,
    LedgerRecord,
    LedgerStore,
    RecordKind,
    SatisfiesFn,
    commit_heartbeat,
    gate_key,
    gate_satisfies,
    offload_claim,
    release_heartbeat,
    solver_key,
    solver_satisfies,
)
from ..packs import Pack
from ..policy import FAST_KILL_SEC, MAX_PASS_RATE, overrides
from ..profiles import DEFAULT_PROFILE
from .probes import CHEAT
from .record import Scorecard
from .solver import _max_solver_passes

GatePhase = Literal["all", "fast", "heavy"]


@dataclass(frozen=True)
class GateOptions:
    """Options shared across every check in one gate run."""

    attempts: int
    solver: AgentConfig | None
    solver_k: int
    stress: int
    pack: Path | None
    loaded_pack: Pack | None
    failed_dir: Path | None
    min_mutants: int
    record: dict[str, Any]
    max_pass_rate: float = MAX_PASS_RATE
    fast_kill_sec: float | None = FAST_KILL_SEC
    probe_first: bool = False
    phase: GatePhase = "all"
    include_alternate: bool = False
    keep_on_drop: bool = False
    profile: str = DEFAULT_PROFILE
    triage: AgentConfig | None = None
    require_zero_audit: bool = True
    trial_refs_out: dict[Path, list[dict[str, Any]]] | None = None


class GateHook:
    """No-op hook when the ledger is off; subclassed for ledger-backed runs."""

    def batches(self, tasks: list[Path]) -> list[list[Path]]:
        return [tasks] if tasks else []

    async def claim_gate(
        self, batch: list[Path], card: Scorecard
    ) -> tuple[list[Path], dict[Path, str], dict[str, Any]]:
        return list(batch), {}, {}

    async def commit_gate(
        self, tasks: list[Path], card: Scorecard, gate_job: str | None
    ) -> None:
        return None

    async def release_gate(self, tasks: list[Path]) -> None:
        return None

    async def claim_solver(
        self, tasks: list[Path], card: Scorecard
    ) -> tuple[list[Path], dict[Path, str], dict[str, Any]]:
        return list(tasks), {}, {}

    async def commit_solver(
        self, tasks: list[Path], card: Scorecard, solved: dict[str, Any]
    ) -> None:
        return None

    async def release_all(self) -> None:
        return None

    def annotate(
        self, verdicts: dict[Path, dict[str, Any]], batch: list[Path]
    ) -> dict[Path, dict[str, Any]]:
        return verdicts


def _agent_id(agent: AgentConfig) -> str:
    return agent.name or agent.import_path or ""


def _apply_cached_gate(
    task: Path, record: LedgerRecord, default_attempts: int, card: Scorecard
) -> dict[str, Any]:
    payload = record.payload
    kept = record.status == "done" and payload.get("kept") is True
    card.scores[task].update(payload.get("rewards") or {})
    if not kept:
        card.reasons[task].append(str(payload.get("reason") or "failed in ledger"))
    return {
        "gate_job": payload["gate_job"] if "gate_job" in payload else "ledger",
        "attempts": int(payload.get("attempts", default_attempts)),
    }


def _restore_cached_trials(task: Path, payload: dict[str, Any], card: Scorecard) -> None:
    trials = payload.get("solver_trials")
    if isinstance(trials, list) and trials:
        card.extras.setdefault(task, {})["solver_trials"] = list(trials)


def _cached_solver_meta(
    payload: dict[str, Any], agent_id: str, model: str | None, rec_k: int, rec_rate: float
) -> dict[str, Any]:
    return payload.get("solver") or {
        "agent": agent_id or None, "model": model, "k": rec_k, "max_pass_rate": rec_rate
    }


def _apply_cached_solver(
    task: Path, solver: AgentConfig, record: LedgerRecord, cfg: GateOptions, card: Scorecard
) -> dict[str, Any]:
    payload = record.payload
    passes = int(payload.get("passes", 0))
    rec_k, rec_rate = int(payload.get("k", cfg.solver_k)), float(
        payload.get("max_pass_rate", cfg.max_pass_rate)
    )
    agent_id = _agent_id(solver)
    solver_job = str(payload.get("solver_job") or "ledger")
    card.scores[task]["solver_passes"] = passes
    _restore_cached_trials(task, payload, card)
    max_passes = _max_solver_passes(rec_k, rec_rate)
    if payload.get("too_easy") or passes > max_passes:
        label = f"{agent_id} {solver.model_name or ''}".strip()
        fallback = (
            f"too easy: {label} passed {passes} of {rec_k} runs "
            f"(max {max_passes} of {rec_k}; solver job: {solver_job})"
        )
        card.reasons[task].append(str(payload.get("reason") or fallback))
    solved: dict[str, Any] = {
        "solver": _cached_solver_meta(payload, agent_id, solver.model_name, rec_k, rec_rate),
        "solver_job": solver_job,
    }
    if payload.get("solver_jobs"):
        solved["solver_jobs"] = list(payload["solver_jobs"])
    return solved


class LedgerGateHook(GateHook):
    """Ledger hook: claims/heartbeats/commits each task immediately as it finishes."""

    def __init__(self, ledger: LedgerStore, backend: Backend, owner: str, cfg: GateOptions) -> None:
        self._ledger, self._backend, self._arch = ledger, backend, backend.arch()
        self._owner, self._cfg = owner, cfg
        self._gate_claims: dict[Path, LeaseHeartbeat] = {}
        self._solver_claims: dict[Path, LeaseHeartbeat] = {}
        self._hit_gate: set[Path] = set()
        self._hit_solver: set[Path] = set()
        self._solver_attempted: set[Path] = set()

    def batches(self, tasks: list[Path]) -> list[list[Path]]:
        return [[task] for task in tasks]

    def _try_claim(
        self, kind: RecordKind, key: str, *, retry_failed: bool = False,
        satisfies: SatisfiesFn | None = None,
    ) -> ClaimResult:
        return self._ledger.try_claim(
            kind, key, self._owner, DEFAULT_LEASE_TTL_SEC,
            arch=self._arch, backend=self._backend.name,
            retry_failed=retry_failed, satisfies=satisfies,
        )

    def _gate_key_for(self, task: Path) -> str:
        return gate_key(
            task,
            arch=self._arch,
            cheat=CHEAT,
            pack=self._cfg.pack,
            thresholds=overrides(min_mutants=self._cfg.min_mutants),
            profile=self._cfg.profile,
        )

    def _claim_gate_task(self, task: Path) -> ClaimResult:
        return self._try_claim(
            "gate",
            self._gate_key_for(task),
            satisfies=lambda r: gate_satisfies(
                r, attempts=self._cfg.attempts, stress=self._cfg.stress
            ),
        )

    async def claim_gate(
        self, batch: list[Path], card: Scorecard
    ) -> tuple[list[Path], dict[Path, str], dict[str, Any]]:
        active, busy, meta = [], {}, {}
        for task in batch:
            claim = await offload_claim(self._ledger, self._claim_gate_task, task)
            if claim.outcome == "already_done":
                self._hit_gate.add(task)
                meta.update(_apply_cached_gate(task, claim.record, self._cfg.attempts, card))
            elif claim.outcome == "busy":
                busy[task] = f"busy (claimed by {claim.record.owner})"
            else:
                self._gate_claims[task] = LeaseHeartbeat(self._ledger, claim).start()
                active.append(task)
        return active, busy, meta

    async def commit_gate(
        self, tasks: list[Path], card: Scorecard, gate_job: str | None
    ) -> None:
        for task in tasks:
            if (hb := self._gate_claims.pop(task, None)) is None:
                continue
            why = "; ".join(card.reasons[task])
            scores = {k: v for k, v in card.scores[task].items() if k != "solver_passes"}
            payload: dict[str, Any] = {
                "kept": not why, "attempts": self._cfg.attempts, "stress": self._cfg.stress,
                "rewards": scores, "gate_job": gate_job,
                **({"reason": why} if why else {}),
            }
            await commit_heartbeat(hb, "failed" if why else "done", payload)

    async def release_gate(self, tasks: list[Path]) -> None:
        for task in tasks:
            if (hb := self._gate_claims.pop(task, None)) is not None:
                await release_heartbeat(hb)

    def _claim_solver_task(self, task: Path) -> ClaimResult:
        assert self._cfg.solver is not None
        s_key = solver_key(
            task, arch=self._arch, agent=_agent_id(self._cfg.solver),
            model=self._cfg.solver.model_name,
            max_pass_rate=self._cfg.max_pass_rate, fast_kill_sec=self._cfg.fast_kill_sec,
            profile=self._cfg.profile,
            kwargs=self._cfg.solver.kwargs or None,
        )
        return self._try_claim(
            "solver", s_key, retry_failed=True,
            satisfies=lambda r: solver_satisfies(r, solver_k=self._cfg.solver_k),
        )

    async def claim_solver(
        self, tasks: list[Path], card: Scorecard
    ) -> tuple[list[Path], dict[Path, str], dict[str, Any]]:
        assert self._cfg.solver is not None
        need, busy, solved = [], {}, {}
        for task in tasks:
            self._solver_attempted.add(task)
            claim = await offload_claim(self._ledger, self._claim_solver_task, task)
            if claim.outcome == "already_done" and claim.record.status == "done":
                self._hit_solver.add(task)
                solved.update(
                    _apply_cached_solver(task, self._cfg.solver, claim.record, self._cfg, card)
                )
            elif claim.outcome == "busy":
                busy[task] = f"busy (solver claimed by {claim.record.owner})"
            else:
                self._solver_claims[task] = LeaseHeartbeat(self._ledger, claim).start()
                need.append(task)
        return need, busy, solved

    async def commit_solver(
        self, tasks: list[Path], card: Scorecard, solved: dict[str, Any]
    ) -> None:
        for task in tasks:
            if (hb := self._solver_claims.pop(task, None)) is None:
                continue
            reasons = card.reasons[task]
            if any(r.startswith(("solver raised:", "solver graded only")) for r in reasons):
                await release_heartbeat(hb)
                continue
            await commit_heartbeat(hb, "done", {
                "passes": int(card.scores[task].get("solver_passes", 0)),
                "k": self._cfg.solver_k,
                "max_pass_rate": self._cfg.max_pass_rate,
                "fast_kill_sec": float(self._cfg.fast_kill_sec) if self._cfg.fast_kill_sec else 0.0,
                "too_easy": bool(reasons), "reason": "; ".join(reasons),
                "solver": solved.get("solver"), "solver_job": solved.get("solver_job", ""),
                "solver_jobs": solved.get("solver_jobs", []),
                "solver_trials": list(card.extras.get(task, {}).get("solver_trials") or []),
                "error": None,
            })

    async def release_all(self) -> None:
        for claims in (self._solver_claims, self._gate_claims):
            while claims:
                await release_heartbeat(claims.popitem()[1])

    def _annotate_one(self, task: Path, verdict: dict[str, Any]) -> dict[str, Any]:
        if verdict.get("busy"):
            return verdict
        g_hit = task in self._hit_gate
        ran_solver = task in self._solver_attempted
        s_hit = ran_solver and task in self._hit_solver
        if g_hit and (not ran_solver or s_hit):
            return {**verdict, "ledger_hit": True}
        stages = [name for name, hit in (("gate", g_hit), ("solver", s_hit)) if hit]
        return {**verdict, "ledger_hit_stages": stages} if stages else verdict

    def annotate(
        self, verdicts: dict[Path, dict[str, Any]], batch: list[Path]
    ) -> dict[Path, dict[str, Any]]:
        return {task: self._annotate_one(task, verdicts[task]) for task in batch}
