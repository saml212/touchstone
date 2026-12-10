"""Concurrent multi-model solver evaluation with ledger caching and fail-closed checks."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import toml

from ..conditions import Condition, ModelStats, TargetSpec
from ..gate.record import (
    publish_metadata,
    read_manifest,
    solve_rate_key,
    solver_label,
    toml_safe,
)
from ..gate.solver import (
    _trial_duration_sec,
    require_graded,
    solver_trial_error,
    trial_record,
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
    short_circuited: bool = False
    fast_kill_reason: str = ""


@dataclass
class _RoundTargetState:
    spec: TargetSpec
    k: int
    rewards: list[float] = field(default_factory=list)
    metrics: list[dict[str, float]] = field(default_factory=list)
    refs: list[dict[str, Any]] = field(default_factory=list)
    durations: list[float | None] = field(default_factory=list)
    last_job: str = ""
    cached: ModelStats | None = None
    heartbeat: LeaseHeartbeat | None = None
    claimed: bool = False
    busy_error: str = ""
    error: str = ""
    fast_kill_reason: str = ""

    def is_done(self) -> bool:
        return (
            self.cached is not None
            or len(self.rewards) >= self.k
            or bool(self.busy_error)
            or bool(self.error)
        )

    def completed_count(self) -> int:
        return self.cached.graded if self.cached is not None else len(self.rewards)

    def to_stats(self, *, final: bool = False) -> ModelStats | None:
        if self.cached is not None:
            return self.cached
        if not self.rewards and not self.refs:
            return None
        passes = sum(1 for r in self.rewards if r >= 1)
        failures = sum(1 for r in self.rewards if r < 1)
        runs = len(self.rewards) if (final and not self.error and self.rewards) else self.k
        return ModelStats(
            alias=self.spec.alias,
            agent=_agent_id(self.spec),
            model=self.spec.model,
            runs=runs,
            graded=len(self.rewards),
            passes=passes,
            failures=failures,
            job_dir=self.last_job,
            rewards=tuple(self.rewards),
            metrics=_aggregate_metric_series(self.metrics),
            trials=tuple(self.refs),
            kwargs=dict(self.spec.kwargs),
        )


@dataclass(frozen=True)
class _RoundContext:
    task: Path
    runs_by_alias: Mapping[str, int]
    harness: Harness
    ledger: LedgerStore | None
    owner: str
    arch: str
    pool: SlotPool | None
    condition: Condition | None
    short_circuit: bool
    stop_on_true: bool
    fast_kill_sec: float | None


def _agent_id(spec: TargetSpec) -> str:
    cfg = spec.agent_config()
    return cfg.name or cfg.import_path or ""


def _clean_floats(raw: Any) -> list[float]:
    if not isinstance(raw, list):
        return []
    return [
        num
        for v in raw
        if not isinstance(v, bool)
        and isinstance(v, (int, float))
        and math.isfinite(num := float(v))
    ]


def _clean_metric_dict(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        k: num
        for k, v in raw.items()
        if isinstance(k, str)
        and k
        and not isinstance(v, bool)
        and isinstance(v, (int, float))
        and math.isfinite(num := float(v))
    }


def _aggregate_metric_series(
    metric_maps: list[dict[str, float]],
) -> dict[str, tuple[float, ...]]:
    if not metric_maps:
        return {}
    common = set(metric_maps[0]).intersection(*(m.keys() for m in metric_maps[1:]))
    return {name: tuple(m[name] for m in metric_maps) for name in sorted(common)}


def _trials_from_payload(payload: Mapping[str, Any], needed_k: int) -> tuple[dict[str, Any], ...]:
    raw = payload.get("trials")
    if not isinstance(raw, list):
        return ()
    return tuple(copy.deepcopy(dict(t)) for t in raw if isinstance(t, Mapping))[:needed_k]


def _metrics_from_trials(
    trials: tuple[dict[str, Any], ...], clean_len: int
) -> dict[str, tuple[float, ...]]:
    if clean_len <= 0 or len(trials) < clean_len:
        return {}
    maps = [_clean_metric_dict(t.get("metrics")) for t in trials[:clean_len]]
    return _aggregate_metric_series(maps) if all(maps) else {}


def _clean_metric_series(raw: Any, limit: int) -> tuple[float, ...] | None:
    if not isinstance(raw, list) or len(raw) < limit:
        return None
    vals = _clean_floats(raw[:limit])
    return tuple(vals) if len(vals) == limit else None


def _metrics_from_payload(
    payload: Mapping[str, Any],
    trials: tuple[dict[str, Any], ...],
    needed_k: int,
    clean_len: int,
) -> dict[str, tuple[float, ...]]:
    limit = min(needed_k, clean_len)
    if limit <= 0:
        return {}
    raw = payload.get("metrics")
    if not isinstance(raw, Mapping):
        return _metrics_from_trials(trials, limit)
    out: dict[str, tuple[float, ...]] = {}
    for name, series in raw.items():
        if isinstance(name, str) and name and (vals := _clean_metric_series(series, limit)):
            out[name] = vals
    return out


def _stats_from_record(spec: TargetSpec, record: LedgerRecord, *, needed_k: int) -> ModelStats:
    """Build deterministic ``ModelStats`` over the first ``needed_k`` cached rewards."""
    payload = record.payload
    clean = _clean_floats(payload.get("rewards"))[:needed_k]
    passes = sum(1 for r in clean if r >= 1)
    failures = sum(1 for r in clean if r < 1)
    trials = _trials_from_payload(payload, needed_k)
    metrics = _metrics_from_payload(payload, trials, needed_k, len(clean))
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
        metrics=metrics,
        trials=trials,
        kwargs=dict(spec.kwargs),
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
        kwargs=spec.kwargs or None,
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


def _collect_target_trials(
    matching: list[Any], job_dir: Path, k: int
) -> tuple[list[float], dict[str, tuple[float, ...]], tuple[dict[str, Any], ...]]:
    all_refs: list[dict[str, Any]] = []
    clean_rewards: list[float] = []
    clean_metrics: list[dict[str, float]] = []
    clean_refs: list[dict[str, Any]] = []
    for idx, trial in enumerate(matching, 1):
        _, ref = trial_record(trial, idx, job_dir)
        all_refs.append(ref)
        reward = ref["reward"]
        if reward is not None and len(clean_rewards) < k:
            clean_rewards.append(float(reward))
            clean_metrics.append(dict(ref.get("metrics") or {}))
            clean_refs.append(ref)
    selected_refs = clean_refs if len(clean_rewards) >= k else all_refs
    return clean_rewards, _aggregate_metric_series(clean_metrics), tuple(selected_refs)


def _summarize_trials(
    task: Path, spec: TargetSpec, k: int, trials: list[Any], job_dir: Path
) -> tuple[ModelStats, str]:
    target_path = task.resolve()
    matching = [t for t in trials if trial_key(t)[0] == target_path]
    clean, metrics, refs = _collect_target_trials(matching, job_dir, k)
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
        metrics=metrics,
        trials=refs,
        kwargs=dict(spec.kwargs),
    )
    if len(clean) >= k:
        return stats, ""
    if first_err is not None:
        return stats, f"{spec.alias} solver raised: {first_err} (solver job: {job_dir})"
    return stats, (
        f"{spec.alias} solver graded only {len(clean)} of {k} runs (solver job: {job_dir})"
    )


async def _commit_target_stats(hb: LeaseHeartbeat | None, stats: ModelStats) -> None:
    payload: dict[str, Any] = {
        "agent": stats.agent or None,
        "model": stats.model,
        "k": stats.runs,
        "graded": stats.graded,
        "passes": stats.passes,
        "failures": stats.failures,
        "rewards": list(stats.rewards),
        "solver_job": stats.job_dir,
        "error": None,
    }
    if stats.kwargs:
        payload["kwargs"] = copy.deepcopy(dict(stats.kwargs))
    if stats.metrics:
        payload["metrics"] = {k: list(v) for k, v in sorted(stats.metrics.items())}
    if stats.trials:
        payload["trials"] = [copy.deepcopy(dict(t)) for t in stats.trials]
    await commit_heartbeat(hb, "done", payload)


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
    async with pool.acquire(job_conc, agent=_agent_id(spec), model=spec.model) as granted:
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


def _lookup_eval_sync(
    task: Path,
    spec: TargetSpec,
    k: int,
    harness: Harness,
    ledger: LedgerStore,
    arch: str,
) -> LedgerRecord | None:
    e_key = eval_key(
        task,
        arch=arch,
        agent=_agent_id(spec),
        model=spec.model,
        profile=harness.profile,
        kwargs=spec.kwargs or None,
    )
    rec = ledger.get("eval", e_key)
    return rec if rec is not None and eval_satisfies(rec, needed_k=k) else None


def _fast_kill_message(spec: TargetSpec, fast_kill_sec: float, job_dir: str) -> str:
    label = f"{_agent_id(spec)} {spec.model or ''}".strip()
    return (
        f"too easy: {spec.alias} ({label}) passed 2 of 2 runs under {fast_kill_sec:g}s "
        f"(fast-kill; solver job: {job_dir})"
    )


def _is_fast_pass_trial(tr: Mapping[str, Any], fast_kill_sec: float) -> bool:
    reward, dur = tr.get("reward"), tr.get("agent_wall_sec")
    if reward is None or float(reward) < 1:
        return False
    return (
        not isinstance(dur, bool)
        and isinstance(dur, (int, float))
        and float(dur) < fast_kill_sec
    )


def _cached_fast_kill_hit(stats: ModelStats, fast_kill_sec: float) -> bool:
    return len(stats.trials) >= 2 and all(
        _is_fast_pass_trial(tr, fast_kill_sec) for tr in stats.trials[:2]
    )


def _fast_kill_reason(st: _RoundTargetState, fast_kill_sec: float | None) -> str:
    if not fast_kill_sec or fast_kill_sec <= 0:
        return ""
    if st.cached is not None:
        return (
            _fast_kill_message(st.spec, fast_kill_sec, st.cached.job_dir)
            if _cached_fast_kill_hit(st.cached, fast_kill_sec)
            else ""
        )
    if len(st.rewards) != 2 or not all(r >= 1 for r in st.rewards):
        return ""
    if all(d is not None and d < fast_kill_sec for d in st.durations[:2]):
        return _fast_kill_message(st.spec, fast_kill_sec, st.last_job)
    return ""


def _partial_stats_map(states: Mapping[str, _RoundTargetState]) -> dict[str, ModelStats]:
    out: dict[str, ModelStats] = {}
    for alias, st in states.items():
        if st.completed_count() > 0 and (built := st.to_stats()) is not None:
            out[alias] = built
    return out


def _condition_decided(states: Mapping[str, _RoundTargetState], ctx: _RoundContext) -> bool:
    if not ctx.short_circuit or ctx.condition is None:
        return False
    verdict = ctx.condition.evaluate_partial(
        _partial_stats_map(states), planned_runs=ctx.runs_by_alias
    )
    return verdict == "false" or (verdict == "true" and ctx.stop_on_true)


def _round_candidates(
    order: list[str], states: Mapping[str, _RoundTargetState], ctx: _RoundContext
) -> list[_RoundTargetState]:
    pending = [states[a] for a in order if not states[a].is_done()]
    if not pending or not ctx.short_circuit or ctx.condition is None:
        return pending
    relevant = ctx.condition.relevant_targets(
        _partial_stats_map(states), planned_runs=ctx.runs_by_alias
    )
    rel_pending = [st for st in pending if st.spec.alias in relevant]
    if rel_pending:
        return rel_pending
    return [] if ctx.stop_on_true else pending


async def _preload_cached_targets(
    order: list[str], states: Mapping[str, _RoundTargetState], ctx: _RoundContext
) -> bool:
    if ctx.ledger is None:
        return False
    for alias in order:
        st = states[alias]
        rec = await asyncio.to_thread(
            _lookup_eval_sync, ctx.task, st.spec, st.k, ctx.harness, ctx.ledger, ctx.arch
        )
        if rec is None:
            continue
        st.cached = _stats_from_record(st.spec, rec, needed_k=st.k)
        if why := _fast_kill_reason(st, ctx.fast_kill_sec):
            st.fast_kill_reason = why
            return True
    return _condition_decided(states, ctx)


async def _ensure_claimed(st: _RoundTargetState, ctx: _RoundContext) -> bool:
    if st.claimed or ctx.ledger is None:
        return False
    early, hb = await _claim_target(
        ctx.task, st.spec, st.k, ctx.harness, ctx.ledger, ctx.owner, ctx.arch
    )
    st.claimed = True
    if early is None:
        st.heartbeat = hb
        return False
    if early.busy:
        st.busy_error = early.error
        return True
    st.cached = early.stats
    if why := _fast_kill_reason(st, ctx.fast_kill_sec):
        st.fast_kill_reason = why
        return True
    return False


def _ungraded_error(st: _RoundTargetState, job_dir: Path, first_err: str | None = None) -> str:
    if first_err:
        return f"{st.spec.alias} solver raised: {first_err} (solver job: {job_dir})"
    return (
        f"{st.spec.alias} solver graded only {len(st.rewards)} of {st.k} runs "
        f"(solver job: {job_dir})"
    )


def _record_round_trial(
    st: _RoundTargetState, trials: list[Any], job_dir: Path, task_path: Path
) -> bool:
    matching = [t for t in trials if trial_key(t)[0] == task_path]
    st.last_job = str(job_dir)
    if not matching:
        if not st.rewards:
            require_graded(trials, job_dir)
        st.error = _ungraded_error(st, job_dir)
        return True
    trial = matching[0]
    _, ref = trial_record(trial, len(st.rewards) + 1, job_dir)
    st.refs.append(ref)
    if ref["reward"] is None:
        if not st.rewards:
            require_graded(trials, job_dir)
        st.error = _ungraded_error(st, job_dir, solver_trial_error(trial))
        return True
    st.rewards.append(float(ref["reward"]))
    st.metrics.append(dict(ref.get("metrics") or {}))
    st.durations.append(_trial_duration_sec(trial))
    return False


async def _step_one_target(
    st: _RoundTargetState, states: Mapping[str, _RoundTargetState], ctx: _RoundContext
) -> bool:
    if await _ensure_claimed(st, ctx):
        return True
    if st.cached is not None:
        return _condition_decided(states, ctx)
    job_dir, result = await _run_harbor_target(ctx.task, st.spec, 1, ctx.harness, ctx.pool)
    if _record_round_trial(st, result.trial_results, job_dir, ctx.task.resolve()):
        return True
    if len(st.rewards) >= st.k:
        full = st.to_stats(final=True)
        assert full is not None
        await _commit_target_stats(st.heartbeat, full)
        st.heartbeat = None
    if why := _fast_kill_reason(st, ctx.fast_kill_sec):
        st.fast_kill_reason = why
        return True
    return _condition_decided(states, ctx)


def _outcome_from_state(st: _RoundTargetState) -> TargetEvalOutcome:
    if st.busy_error:
        return TargetEvalOutcome(alias=st.spec.alias, busy=True, error=st.busy_error)
    if st.error:
        return TargetEvalOutcome(alias=st.spec.alias, stats=st.to_stats(final=True), error=st.error)
    incomplete = st.cached is None and len(st.rewards) < st.k
    return TargetEvalOutcome(
        alias=st.spec.alias,
        stats=st.to_stats(final=True),
        short_circuited=incomplete,
        fast_kill_reason=st.fast_kill_reason,
    )


async def _run_round_loop(
    order: list[str], states: Mapping[str, _RoundTargetState], ctx: _RoundContext
) -> None:
    if await _preload_cached_targets(order, states, ctx):
        return
    while candidates := _round_candidates(order, states, ctx):
        for st in candidates:
            if await _step_one_target(st, states, ctx):
                return


async def _evaluate_round_by_round(
    selected: list[TargetSpec], ctx: _RoundContext
) -> dict[str, TargetEvalOutcome]:
    order = [spec.alias for spec in selected]
    states = {
        spec.alias: _RoundTargetState(spec, ctx.runs_by_alias[spec.alias])
        for spec in selected
    }
    try:
        await _run_round_loop(order, states, ctx)
    finally:
        for st in states.values():
            if st.heartbeat is not None:
                hb, st.heartbeat = st.heartbeat, None
                await release_heartbeat(hb)
    return {alias: _outcome_from_state(states[alias]) for alias in order}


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
    condition: Condition | None = None,
    short_circuit: bool = False,
    stop_on_true: bool = False,
    fast_kill_sec: float | None = None,
) -> dict[str, TargetEvalOutcome]:
    """Evaluate requested target models on ``task`` (concurrently, or round-by-round when
    ``short_circuit`` or ``fast_kill_sec`` is enabled)."""
    if fast_kill_sec is not None and fast_kill_sec < 0:
        raise ValueError("fast_kill_sec must be non-negative")
    selected = [spec for spec in targets if spec.alias in runs_by_alias]
    if not selected:
        return {}
    eff_fast_kill = fast_kill_sec if fast_kill_sec else None
    if (short_circuit and condition is not None) or eff_fast_kill is not None:
        ctx = _RoundContext(
            task=task,
            runs_by_alias=runs_by_alias,
            harness=harness,
            ledger=ledger,
            owner=owner,
            arch=arch,
            pool=pool,
            condition=condition,
            short_circuit=short_circuit,
            stop_on_true=stop_on_true,
            fast_kill_sec=eff_fast_kill,
        )
        return await _evaluate_round_by_round(selected, ctx)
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
        key = solve_rate_key(entry)
        merged = [r for r in merged if solve_rate_key(r) != key]
        merged.append(entry)
    return merged


def _model_result_entry(st: ModelStats) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "agent": solver_label({"agent": st.agent}),
        "model": st.model or "",
        "passes": st.passes,
        "failures": st.failures,
        "runs": st.runs,
        "pass_rate": round(st.pass_rate, 4),
        "job": st.job_dir,
    }
    if st.kwargs:
        entry["kwargs"] = copy.deepcopy(dict(st.kwargs))
    if st.metrics:
        entry["metrics"] = {k: list(v) for k, v in sorted(st.metrics.items())}
    if st.trials:
        entry["trials"] = [copy.deepcopy(dict(t)) for t in st.trials]
    return entry


def _model_results_dict(stats_map: Mapping[str, ModelStats]) -> dict[str, dict[str, Any]]:
    return {alias: _model_result_entry(st) for alias, st in sorted(stats_map.items())}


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
    cfg.setdefault("metadata", {})["solve_rates"] = toml_safe(rates)
    toml_path.write_text(toml.dumps(cfg), encoding="utf-8")
