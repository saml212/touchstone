"""Concurrent multi-model solver evaluation with ledger caching and fail-closed checks."""

from __future__ import annotations

import asyncio
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import toml

from ..conditions import ModelStats, TargetSpec
from ..gate.record import _earlier_manifest, _publish, _solver_label
from ..gate.solver import (
    _require_graded,
    _solver_graded_reward,
    _solver_passes,
    _solver_trial_error,
)
from ..harness import Harness, _trial_key
from ..ledger import DEFAULT_LEASE_TTL_SEC, LeaseHeartbeat, LedgerRecord, LedgerStore, solver_key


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


def _multi_solver_satisfies(record: LedgerRecord, *, needed_k: int) -> bool:
    if record.status != "done" or record.payload.get("error") is not None:
        return False
    rec_k = int(record.payload.get("k", 0))
    graded = int(record.payload.get("graded", rec_k))
    return rec_k >= needed_k and graded >= needed_k


def _stats_from_record(spec: TargetSpec, record: LedgerRecord) -> ModelStats:
    payload = record.payload
    runs = int(payload.get("k", 0))
    graded = int(payload.get("graded", runs))
    passes = int(payload.get("passes", 0))
    failures = int(payload.get("failures", max(0, graded - passes)))
    raw_rewards = payload.get("rewards") or []
    rewards = tuple(float(r) for r in raw_rewards if isinstance(r, (int, float)))
    return ModelStats(
        alias=spec.alias,
        agent=_agent_id(spec),
        model=spec.model,
        runs=runs,
        graded=graded,
        passes=passes,
        failures=failures,
        job_dir=str(payload.get("solver_job") or "ledger"),
        rewards=rewards,
        ledger_hit=True,
    )


def _claim_target(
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
    s_key = solver_key(
        task,
        arch=arch,
        agent=_agent_id(spec),
        model=spec.model,
        max_pass_rate=1.0,
        fast_kill_sec=0.0,
        profile=harness.profile,
    )
    claim = ledger.try_claim(
        "solver",
        s_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=harness.active_backend().name,
        retry_failed=True,
        satisfies=lambda r: _multi_solver_satisfies(r, needed_k=k),
    )
    if claim.outcome == "already_done" and claim.record.status == "done":
        cached = TargetEvalOutcome(alias=spec.alias, stats=_stats_from_record(spec, claim.record))
        return cached, None
    if claim.outcome == "busy":
        msg = f"busy (solver {spec.alias} claimed by {claim.record.owner})"
        return TargetEvalOutcome(alias=spec.alias, busy=True, error=msg), None
    return None, LeaseHeartbeat(ledger, claim).start()


def _summarize_trials(
    task: Path, spec: TargetSpec, k: int, trials: list[Any], job_dir: Path
) -> tuple[ModelStats, str]:
    target_path = task.resolve()
    matching = [t for t in trials if _trial_key(t)[0] == target_path]
    rewards = [_solver_graded_reward(t) for t in matching]
    clean = [float(r) for r in rewards if r is not None]
    passes = _solver_passes(rewards)
    failures = sum(1 for r in clean if r < 1)
    first_err = next((e for t in matching if (e := _solver_trial_error(t))), None)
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


def _commit_target_stats(hb: LeaseHeartbeat | None, stats: ModelStats) -> None:
    if hb is None:
        return
    hb.commit(
        "done",
        {
            "passes": stats.passes,
            "failures": stats.failures,
            "graded": stats.graded,
            "k": stats.runs,
            "max_pass_rate": 1.0,
            "fast_kill_sec": 0.0,
            "too_easy": False,
            "reason": "",
            "rewards": list(stats.rewards),
            "solver": {
                "agent": stats.agent or None,
                "model": stats.model,
                "k": stats.runs,
                "max_pass_rate": 1.0,
            },
            "solver_job": stats.job_dir,
            "solver_jobs": [stats.job_dir],
            "error": None,
        },
    )


async def _run_harbor_target(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    sem: asyncio.Semaphore | None,
) -> tuple[Path, Any]:
    if sem is None:
        return await harness.run([task], [spec.agent_config()], attempts=k)
    async with sem:
        return await harness.run([task], [spec.agent_config()], attempts=k)


async def _eval_one_target(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    ledger: LedgerStore | None,
    owner: str,
    arch: str,
    sem: asyncio.Semaphore | None,
) -> TargetEvalOutcome:
    early, hb = _claim_target(task, spec, k, harness, ledger, owner, arch)
    if early is not None:
        return early
    try:
        job_dir, result = await _run_harbor_target(task, spec, k, harness, sem)
        _require_graded(result.trial_results, job_dir)
        stats, err = _summarize_trials(task, spec, k, result.trial_results, job_dir)
        if err:
            return TargetEvalOutcome(alias=spec.alias, stats=stats, error=err)
        _commit_target_stats(hb, stats)
        return TargetEvalOutcome(alias=spec.alias, stats=stats)
    finally:
        if hb is not None:
            hb.release()


async def evaluate_targets(
    task: Path,
    targets: tuple[TargetSpec, ...],
    runs_by_alias: Mapping[str, int],
    harness: Harness,
    *,
    ledger: LedgerStore | None = None,
    owner: str = "",
    arch: str = "",
    sem: asyncio.Semaphore | None = None,
) -> dict[str, TargetEvalOutcome]:
    """Evaluate all requested target models on ``task`` concurrently."""
    selected = [spec for spec in targets if spec.alias in runs_by_alias]
    if not selected:
        return {}
    outcomes = await asyncio.gather(
        *(
            _eval_one_target(
                task, spec, runs_by_alias[spec.alias], harness, ledger, owner, arch, sem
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
            "agent": _solver_label({"agent": st.agent}),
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
    earlier = _earlier_manifest(task)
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
        _publish(task, attempts, rewards, rates)
        return
    cfg.setdefault("metadata", {})["solve_rates"] = rates
    toml_path.write_text(toml.dumps(cfg), encoding="utf-8")
