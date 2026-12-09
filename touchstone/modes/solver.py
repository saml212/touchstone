"""Concurrent multi-model solver evaluation with ledger caching and fail-closed checks."""

from __future__ import annotations

import asyncio
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import toml

from ..conditions import ModelStats, TargetSpec
from ..gate.record import publish_metadata, read_manifest, solver_label
from ..gate.solver import (
    require_graded,
    solver_graded_reward,
    solver_trial_error,
)
from ..harness import Harness, trial_key
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    LeaseHeartbeat,
    LedgerRecord,
    LedgerStore,
    commit_heartbeat,
    eval_key,
    eval_satisfies,
    offload_claim,
    release_heartbeat,
)
from .pool import SlotPool


@dataclass(frozen=True)
class TargetEvalOutcome:
    """Outcome of evaluating one target model on one task."""

    alias: str
    stats: ModelStats | None = None
    busy: bool = False
    error: str = ""


def _agent_id(spec: TargetSpec) -> str:
    cfg = spec.agent_config()
    return cfg.name or cfg.import_path or ""


def _stats_from_record(spec: TargetSpec, record: LedgerRecord, *, needed_k: int) -> ModelStats:
    """Build deterministic ``ModelStats`` over the first ``needed_k`` cached rewards."""
    payload = record.payload
    raw_rewards = payload.get("rewards") or []
    clean = [
        float(r) for r in raw_rewards if isinstance(r, (int, float)) and not isinstance(r, bool)
    ][:needed_k]
    passes = sum(1 for r in clean if r >= 1)
    failures = sum(1 for r in clean if r < 1)
    return ModelStats(
        alias=spec.alias,
        agent=_agent_id(spec),
        model=spec.model,
        runs=needed_k,
        graded=len(clean),
        passes=passes,
        failures=failures,
        job_dir=str(payload.get("solver_job") or "ledger"),
        rewards=tuple(clean),
        ledger_hit=True,
    )


def _claim_eval_sync(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    ledger: LedgerStore,
    owner: str,
    arch: str,
) -> ClaimResult:
    e_key = eval_key(
        task,
        arch=arch,
        agent=_agent_id(spec),
        model=spec.model,
        profile=harness.profile,
    )
    return ledger.try_claim(
        "eval",
        e_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=harness.active_backend().name,
        retry_failed=True,
        satisfies=lambda r: eval_satisfies(r, needed_k=k),
    )


async def _claim_target(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    ledger: LedgerStore | None,
    owner: str,
    arch: str,
) -> tuple[TargetEvalOutcome | None, LeaseHeartbeat | None]:
    if ledger is None:
        return None, None
    claim = await offload_claim(
        ledger, _claim_eval_sync, task, spec, k, harness, ledger, owner, arch
    )
    if claim.outcome == "already_done" and claim.record.status == "done":
        cached = TargetEvalOutcome(
            alias=spec.alias, stats=_stats_from_record(spec, claim.record, needed_k=k)
        )
        return cached, None
    if claim.outcome == "busy":
        msg = f"busy (eval {spec.alias} claimed by {claim.record.owner})"
        return TargetEvalOutcome(alias=spec.alias, busy=True, error=msg), None
    return None, LeaseHeartbeat(ledger, claim).start()


def _summarize_trials(
    task: Path, spec: TargetSpec, k: int, trials: list[Any], job_dir: Path
) -> tuple[ModelStats, str]:
    target_path = task.resolve()
    matching = [t for t in trials if trial_key(t)[0] == target_path]
    rewards = [solver_graded_reward(t) for t in matching]
    clean = [float(r) for r in rewards if r is not None][:k]
    passes = sum(1 for r in clean if r >= 1)
    failures = sum(1 for r in clean if r < 1)
    first_err = next((e for t in matching if (e := solver_trial_error(t))), None)
    stats = ModelStats(
        alias=spec.alias,
        agent=_agent_id(spec),
        model=spec.model,
        runs=k,
        graded=len(clean),
        passes=passes,
        failures=failures,
        job_dir=str(job_dir),
        rewards=tuple(clean),
    )
    if len(clean) >= k:
        return stats, ""
    if first_err is not None:
        return stats, f"{spec.alias} solver raised: {first_err} (solver job: {job_dir})"
    return stats, (
        f"{spec.alias} solver graded only {len(clean)} of {k} runs (solver job: {job_dir})"
    )


async def _commit_target_stats(hb: LeaseHeartbeat | None, stats: ModelStats) -> None:
    await commit_heartbeat(
        hb,
        "done",
        {
            "agent": stats.agent or None,
            "model": stats.model,
            "k": stats.runs,
            "graded": stats.graded,
            "passes": stats.passes,
            "failures": stats.failures,
            "rewards": list(stats.rewards),
            "solver_job": stats.job_dir,
            "error": None,
        },
    )


async def _run_harbor_target(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    pool: SlotPool | None,
) -> tuple[Path, Any]:
    max_conc = harness.concurrent or k
    job_conc = max(1, min(k, max_conc))
    if pool is None:
        eff = replace(harness, concurrent=job_conc) if job_conc != harness.concurrent else harness
        return await eff.run([task], [spec.agent_config()], attempts=k)
    async with pool.acquire(job_conc) as granted:
        eff = replace(harness, concurrent=granted) if granted != harness.concurrent else harness
        return await eff.run([task], [spec.agent_config()], attempts=k)


async def _eval_one_target(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    ledger: LedgerStore | None,
    owner: str,
    arch: str,
    pool: SlotPool | None,
) -> TargetEvalOutcome:
    early, hb = await _claim_target(task, spec, k, harness, ledger, owner, arch)
    if early is not None:
        return early
    try:
        job_dir, result = await _run_harbor_target(task, spec, k, harness, pool)
        require_graded(result.trial_results, job_dir)
        stats, err = _summarize_trials(task, spec, k, result.trial_results, job_dir)
        if err:
            return TargetEvalOutcome(alias=spec.alias, stats=stats, error=err)
        await _commit_target_stats(hb, stats)
        return TargetEvalOutcome(alias=spec.alias, stats=stats)
    finally:
        await release_heartbeat(hb)


async def evaluate_targets(
    task: Path,
    targets: tuple[TargetSpec, ...],
    runs_by_alias: Mapping[str, int],
    harness: Harness,
    *,
    ledger: LedgerStore | None = None,
    owner: str = "",
    arch: str = "",
    pool: SlotPool | None = None,
) -> dict[str, TargetEvalOutcome]:
    """Evaluate all requested target models on ``task`` concurrently."""
    selected = [spec for spec in targets if spec.alias in runs_by_alias]
    if not selected:
        return {}
    outcomes = await asyncio.gather(
        *(
            _eval_one_target(
                task, spec, runs_by_alias[spec.alias], harness, ledger, owner, arch, pool
            )
            for spec in selected
        )
    )
    return {out.alias: out for out in outcomes}


def _merge_solve_rates(
    earlier: list[dict[str, Any]], stats_map: Mapping[str, ModelStats]
) -> list[dict[str, Any]]:
    merged = list(earlier)
    for st in stats_map.values():
        entry = st.solve_rate_entry()
        key = (entry["agent"], entry["model"])
        merged = [r for r in merged if (r.get("agent"), r.get("model")) != key]
        merged.append(entry)
    return merged


def _model_results_dict(stats_map: Mapping[str, ModelStats]) -> dict[str, dict[str, Any]]:
    return {
        alias: {
            "agent": solver_label({"agent": st.agent}),
            "model": st.model or "",
            "passes": st.passes,
            "failures": st.failures,
            "runs": st.runs,
            "pass_rate": round(st.pass_rate, 4),
            "job": st.job_dir,
        }
        for alias, st in sorted(stats_map.items())
    }


def record_model_rates(
    task: Path,
    stats_map: Mapping[str, ModelStats],
    extra_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Publish multi-model solve rates into ``task.toml`` and ``generation.json``."""
    earlier = read_manifest(task)
    rates = _merge_solve_rates(earlier.get("solve_rates") or [], stats_map)
    manifest = {
        **earlier,
        **(dict(extra_manifest) if extra_manifest else {}),
        "solve_rates": rates,
        "model_results": _model_results_dict(stats_map),
    }
    (task / "generation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    toml_path = task / "task.toml"
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    verification = (cfg.get("metadata") or {}).get("verification")
    if isinstance(verification, dict) and "attempts" in verification:
        attempts = int(verification["attempts"])
        rewards = {k: v for k, v in verification.items() if k != "attempts"}
        publish_metadata(task, attempts, rewards, rates)
        return
    cfg.setdefault("metadata", {})["solve_rates"] = rates
    toml_path.write_text(toml.dumps(cfg), encoding="utf-8")
