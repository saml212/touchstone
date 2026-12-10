"""Single-attempt multi-model scouting and signal-tracked hardening loop."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import shutil
import statistics
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from harbor.models.trial.config import AgentConfig

from . import policy
from .conditions import ModelStats, TargetSpec
from .gate.record import read_manifest, solver_label
from .gate.solver import artifact_capture_error, trial_record
from .gate.triage import _collect_multi_target_refs, triage_multi_target_task
from .harden import (
    HardenLoopConfig,
    HardenRoundResult,
    ResolvedHardenMode,
    RoundGateResult,
    anti_scaffold_reason,
    run_harden_round,
)
from .harness import Harness, _trial_reward, trial_dir_from_uri, trial_key
from .ledger import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    LeaseHeartbeat,
    LedgerStore,
    commit_heartbeat,
    offload_claim,
    release_heartbeat,
    scout_key,
    scout_satisfies,
    task_content_hash,
)

if TYPE_CHECKING:
    from .modes.pool import SlotPool

ScoutOutcomeKind = Literal[
    "unfair_failure", "all_pass", "some_pass", "none_pass_fairly", "inconclusive"
]
ScoutLoopStatus = Literal[
    "ready_to_measure",
    "stopped_round_limit",
    "stopped_no_signal",
    "stopped_scaffold",
    "stopped_inconclusive",
    "stopped_early",
    "harden_failed",
    "fence_dropped",
    "gate_failed",
    "busy",
    "error",
]

_QUOTA_PATTERNS = (
    "quota",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "429",
    "resource_exhausted",
    "too many requests",
    "insufficient_quota",
    "billing",
    "overloaded",
)
_REFUSAL_PATTERNS = (
    "refusal",
    "safety",
    "content_policy",
    "policy violation",
    "cannot assist",
)
_EMPTY_FAILURE_MODES = frozenset({"", "none", "null", "n/a"})
_SCOUT_REF_TELEMETRY_KEYS = (
    "agent_wall_sec",
    "shell_sec",
    "steps",
    "shell_calls",
    "build_test_cycles",
)


@dataclass(frozen=True)
class RoundMetrics:
    """Aggregated progress metrics for one triaged scout round."""

    fair_failures: int
    unfair_count: int
    passes: int
    solve_time_sec: float | None
    build_test_cycles: float | None
    failure_modes: frozenset[str]


@dataclass
class _ScoutRunState:
    spec: TargetSpec
    ref: dict[str, Any] | None = None
    reward: float | None = None
    job_dir: str = ""
    heartbeat: LeaseHeartbeat | None = None
    ledger_hit: bool = False
    busy_error: str = ""
    error: str = ""
    void_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _ScoutRoundExecution:
    states: dict[str, _ScoutRunState]
    triage_report: dict[str, Any] | None = None
    stats_map: dict[str, ModelStats] = field(default_factory=dict)
    busy_error: str = ""
    error: str = ""
    error_stage: Literal["", "scout", "triage"] = ""


@dataclass(frozen=True)
class _ScoutRunContext:
    solver_harness: Harness
    triage_agent: AgentConfig
    triage_harness: Harness
    harden_cfg: HardenLoopConfig
    mode: str
    max_void_retries: int
    on_scout_ledger_hit: Callable[[Path, str], None] | None = None


@dataclass(frozen=True)
class ScoutLoopResult:
    """Final outcome of running the scout-and-harden loop on one candidate task."""

    status: ScoutLoopStatus
    task: Path
    heavy_pending: bool
    round_num: int
    scout_rounds: tuple[dict[str, Any], ...]
    lineage: dict[str, Any] | None = None
    reason: str = ""
    busy_stage: Literal["", "scout", "harden", "gate"] = ""
    error_stage: Literal["", "scout", "triage"] = ""
    harden_result: HardenRoundResult | None = None
    gate_result: RoundGateResult | None = None
    last_triage_job: str = ""


def validate_scout_options(
    scouts: Sequence[TargetSpec],
    *,
    triage: AgentConfig | None,
    no_gate: bool = False,
    solver: AgentConfig | None = None,
    require_solver: bool = False,
) -> tuple[TargetSpec, ...]:
    """Validate ``--scout`` companion flag requirements."""
    if not scouts:
        return ()
    if no_gate:
        raise ValueError("--scout cannot be combined with --no-gate.")
    if require_solver and solver is None:
        raise ValueError(
            "--scout requires --solver-agent (cannot be combined with --no-solver)."
        )
    if triage is None:
        raise ValueError(
            "--scout requires --triage-agent "
            "(and --triage-model for named Harbor agents)."
        )
    return tuple(scouts)


def _agent_id(spec: TargetSpec) -> str:
    cfg = spec.agent_config()
    return cfg.name or cfg.import_path or ""


def _classify_void_text(text: str) -> str:
    low = text.lower()
    if any(tok in low for tok in _REFUSAL_PATTERNS):
        return "refusal"
    if any(tok in low for tok in _QUOTA_PATTERNS):
        return "quota"
    return "infrastructure"


def _trial_dir(trial: Any) -> Path | None:
    return trial_dir_from_uri(getattr(trial, "trial_uri", None))


def _exception_void_reason(info: Any) -> str | None:
    if info is None:
        return None
    exc_type = str(getattr(info, "exception_type", "") or "")
    exc_msg = str(getattr(info, "exception_message", "") or "")
    if exc_type == "AgentSafetyRefusalError":
        return f"refusal: {exc_msg or exc_type}"
    if exc_type == "AgentTimeoutError":
        return None
    kind = _classify_void_text(f"{exc_type} {exc_msg}")
    return f"{kind}: {exc_msg or exc_type or 'error'}"


def scout_void_reason(trial: Any) -> str | None:
    """Return a void reason (refusal, quota, infrastructure) if a scout attempt is void."""
    if (why := _exception_void_reason(getattr(trial, "exception_info", None))) is not None:
        return why
    if cap_err := artifact_capture_error(_trial_dir(trial)):
        return f"infrastructure: {cap_err}"
    if _trial_reward(trial) is None:
        return "infrastructure: ungraded trial (missing reward)"
    return None


def _triage_trial_void_reason(trial: Mapping[str, Any]) -> str | None:
    label = str(trial.get("label") or "")
    rationale = str(trial.get("rationale") or "").strip()
    checks = trial.get("checks") if isinstance(trial.get("checks"), Mapping) else {}
    if label == "HARNESS_ERROR":
        kind = _classify_void_text(rationale) if rationale else "infrastructure"
        return f"{kind}: {rationale or 'HARNESS_ERROR'}"
    if checks.get("refusals") == "FAIL" and label != "BAD_SUCCESS":
        return f"refusal: {rationale or 'refusals=FAIL'}"
    return None


def triage_void_scouts(triage_report: Mapping[str, Any]) -> dict[str, str]:
    """Return ``{alias: void_reason}`` for scout trials flagged void by triage."""
    out: dict[str, str] = {}
    for trial in triage_report.get("trials") or ():
        if not isinstance(trial, Mapping):
            continue
        alias = trial.get("target")
        if not isinstance(alias, str) or not alias:
            continue
        if (why := _triage_trial_void_reason(trial)) is not None:
            out[alias] = why
    return out


def _claim_scout_sync(
    task: Path,
    spec: TargetSpec,
    harness: Harness,
    ledger: LedgerStore,
    owner: str,
    arch: str,
    *,
    force_fresh: bool = False,
) -> ClaimResult:
    s_key = scout_key(
        task,
        arch=arch,
        agent=_agent_id(spec),
        model=spec.model,
        profile=harness.profile,
        kwargs=spec.kwargs or None,
    )
    return ledger.try_claim(
        "scout",
        s_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=harness.active_backend().name,
        retry_failed=True,
        satisfies=(lambda _r: False) if force_fresh else scout_satisfies,
    )


def _restore_cached_scout(st: _ScoutRunState, payload: Mapping[str, Any]) -> None:
    reward = float(payload["reward"])
    job_dir = str(payload.get("job") or "ledger")
    raw_trial = payload.get("trial")
    if isinstance(raw_trial, Mapping):
        ref = copy.deepcopy(dict(raw_trial))
    else:
        ref = {"round": 1, "trial_id": f"{st.spec.alias}-cached", "job": job_dir, "reward": reward}
    ref.setdefault("reward", reward)
    ref.setdefault("job", job_dir)
    st.ref = ref
    st.reward = reward
    st.job_dir = job_dir
    st.ledger_hit = True


async def _ensure_scout_claimed(
    task: Path,
    st: _ScoutRunState,
    ctx: _ScoutRunContext,
    *,
    force_fresh: bool,
) -> bool:
    ledger = ctx.harden_cfg.ledger
    if ledger is None or st.heartbeat is not None:
        return False
    claim = await offload_claim(
        ledger,
        _claim_scout_sync,
        task,
        st.spec,
        ctx.solver_harness,
        ledger,
        ctx.harden_cfg.owner,
        ctx.harden_cfg.arch,
        force_fresh=force_fresh,
    )
    if claim.outcome == "already_done" and claim.record.status == "done":
        _restore_cached_scout(st, claim.record.payload)
        return True
    if claim.outcome == "busy":
        st.busy_error = f"busy (scout {st.spec.alias} claimed by {claim.record.owner})"
        return True
    st.heartbeat = LeaseHeartbeat(ledger, claim).start()
    return False


async def _run_harbor_scout(
    task: Path, spec: TargetSpec, harness: Harness, pool: SlotPool | None
) -> tuple[Path, Any]:
    eff = replace(harness, concurrent=1) if harness.concurrent != 1 else harness
    if pool is None:
        return await eff.run([task], [spec.agent_config()], attempts=1)
    async with pool.acquire(1, agent=_agent_id(spec), model=spec.model):
        return await eff.run([task], [spec.agent_config()], attempts=1)


def _record_scout_attempt(
    st: _ScoutRunState, trials: Sequence[Any], job_dir: Path, task_path: Path
) -> bool:
    matching = [t for t in trials if trial_key(t)[0] == task_path]
    if not matching:
        st.void_reasons.append(f"infrastructure: missing trial result (job: {job_dir})")
        return False
    trial = matching[0]
    if (void_why := scout_void_reason(trial)) is not None:
        st.void_reasons.append(f"{void_why} (job: {job_dir})")
        return False
    _, ref = trial_record(trial, len(st.void_reasons) + 1, job_dir)
    st.ref = ref
    st.reward = float(ref["reward"])
    st.job_dir = str(job_dir)
    st.ledger_hit = False
    return True


async def _run_one_scout(
    task: Path,
    st: _ScoutRunState,
    ctx: _ScoutRunContext,
    *,
    force_fresh: bool = False,
) -> None:
    if await _ensure_scout_claimed(task, st, ctx, force_fresh=force_fresh):
        return
    resolved = task.resolve()
    while len(st.void_reasons) <= ctx.max_void_retries:
        job_dir, result = await _run_harbor_scout(
            task, st.spec, ctx.solver_harness, ctx.harden_cfg.slot_pool
        )
        if _record_scout_attempt(st, result.trial_results, job_dir, resolved):
            return
    last = st.void_reasons[-1] if st.void_reasons else "unknown void error"
    st.error = f"{st.spec.alias} scout void after {len(st.void_reasons)} attempt(s): {last}"


def _build_scout_stats(states: Mapping[str, _ScoutRunState]) -> dict[str, ModelStats]:
    out: dict[str, ModelStats] = {}
    for alias, st in states.items():
        assert st.reward is not None and st.ref is not None
        passed = 1 if st.reward >= 1 else 0
        out[alias] = ModelStats(
            alias=alias,
            agent=_agent_id(st.spec),
            model=st.spec.model,
            runs=1,
            graded=1,
            passes=passed,
            failures=1 - passed,
            job_dir=st.job_dir,
            rewards=(st.reward,),
            ledger_hit=st.ledger_hit,
            trials=(st.ref,),
            kwargs=dict(st.spec.kwargs),
        )
    return out


async def _run_scout_triage_call(
    task: Path,
    stats_map: Mapping[str, ModelStats],
    round_num: int,
    heavy_probes_run: bool,
    ctx: _ScoutRunContext,
) -> dict[str, Any]:
    required = tuple(stats_map) if all(s.passes == 0 for s in stats_map.values()) else ()
    cond_expr = f"scout round {round_num} (1 attempt per scout; certify 0-pass scouts)"

    async def _invoke() -> dict[str, Any]:
        return await triage_multi_target_task(
            task,
            ctx.triage_agent,
            ctx.triage_harness,
            stats_map,
            mode=f"{ctx.mode}:scout",
            condition_expr=cond_expr,
            required_targets=required,
            heavy_probes_run=heavy_probes_run,
            profile=ctx.harden_cfg.profile,
        )

    if ctx.harden_cfg.slot_pool is None:
        return await _invoke()
    triage_agent = ctx.triage_agent.name or ctx.triage_agent.import_path
    async with ctx.harden_cfg.slot_pool.acquire(
        1, agent=triage_agent, model=ctx.triage_agent.model_name
    ):
        return await _invoke()


def _scout_done_payload(st: _ScoutRunState) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "agent": _agent_id(st.spec) or None,
        "model": st.spec.model,
        "reward": st.reward,
        "job": st.job_dir,
        "trial": copy.deepcopy(st.ref) if st.ref else None,
        "void": False,
        "error": None,
    }
    if st.spec.kwargs:
        payload["kwargs"] = copy.deepcopy(dict(st.spec.kwargs))
    return payload


async def _commit_scout_heartbeats(states: Mapping[str, _ScoutRunState]) -> None:
    for st in states.values():
        if st.heartbeat is not None and st.reward is not None:
            hb, st.heartbeat = st.heartbeat, None
            await commit_heartbeat(hb, "done", _scout_done_payload(st))


async def _release_scout_heartbeats(states: Mapping[str, _ScoutRunState]) -> None:
    for st in states.values():
        if st.heartbeat is not None:
            hb, st.heartbeat = st.heartbeat, None
            await release_heartbeat(hb)


def _first_scout_issue(states: Mapping[str, _ScoutRunState]) -> tuple[str, str]:
    for st in states.values():
        if st.busy_error:
            return st.busy_error, ""
    for st in states.values():
        if st.error:
            return "", st.error
    return "", ""


def _first_task_exception(done: set[asyncio.Task[Any]]) -> BaseException | None:
    for task in done:
        if not task.cancelled() and (exc := task.exception()) is not None:
            return exc
    return None


async def _cancel_pending(pending: set[asyncio.Task[Any]]) -> None:
    for task in pending:
        if not task.done():
            task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _gather_scouts(coros: Sequence[Coroutine[Any, Any, None]]) -> None:
    if not coros:
        return
    pending = {asyncio.create_task(coro) for coro in coros}
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if (exc := _first_task_exception(done)) is not None:
                await _cancel_pending(pending)
                raise exc
    except BaseException:
        await _cancel_pending(pending)
        raise


def _apply_triage_voids(
    states: Mapping[str, _ScoutRunState],
    void_map: Mapping[str, str],
    max_void_retries: int,
) -> tuple[list[_ScoutRunState], str, Literal["", "scout", "triage"]]:
    to_rerun: list[_ScoutRunState] = []
    for alias, reason in void_map.items():
        if (st := states.get(alias)) is None:
            return [], f"scout triage returned unknown void alias {alias!r}", "triage"
        st.void_reasons.append(reason)
        st.ref = None
        st.reward = None
        st.ledger_hit = False
        if len(st.void_reasons) > max_void_retries:
            st.error = (
                f"{alias} scout void after {len(st.void_reasons)} attempt(s): {reason}"
            )
            return [], st.error, "scout"
        to_rerun.append(st)
    return to_rerun, "", ""


async def _rerun_void_scouts(
    task: Path,
    states: dict[str, _ScoutRunState],
    void_map: Mapping[str, str],
    ctx: _ScoutRunContext,
) -> _ScoutRoundExecution | None:
    to_rerun, void_err, err_stage = _apply_triage_voids(states, void_map, ctx.max_void_retries)
    if void_err:
        return _ScoutRoundExecution(states, error=void_err, error_stage=err_stage)
    await _gather_scouts([_run_one_scout(task, st, ctx, force_fresh=True) for st in to_rerun])
    busy, err = _first_scout_issue(states)
    if busy or err:
        return _ScoutRoundExecution(
            states, busy_error=busy, error=err, error_stage="scout" if err else ""
        )
    return None


async def _triage_and_rerun_voids(
    task: Path,
    states: dict[str, _ScoutRunState],
    round_num: int,
    heavy_probes_run: bool,
    ctx: _ScoutRunContext,
) -> _ScoutRoundExecution:
    max_passes = len(states) * max(0, ctx.max_void_retries) + 1
    for _ in range(max_passes):
        stats_map = _build_scout_stats(states)
        try:
            report = await _run_scout_triage_call(
                task, stats_map, round_num, heavy_probes_run, ctx
            )
        except ValueError as exc:
            return _ScoutRoundExecution(
                states, error=f"scout triage failed: {exc}", error_stage="triage"
            )
        if not (void_map := triage_void_scouts(report)):
            await _commit_scout_heartbeats(states)
            return _ScoutRoundExecution(states, triage_report=report, stats_map=stats_map)
        if (failed := await _rerun_void_scouts(task, states, void_map, ctx)) is not None:
            return failed
    return _ScoutRoundExecution(
        states,
        error=f"scout triage exceeded {max_passes} void-rerun pass(es)",
        error_stage="triage",
    )


def _notify_scout_ledger_hits(
    task: Path, states: Mapping[str, _ScoutRunState], ctx: _ScoutRunContext
) -> None:
    if ctx.on_scout_ledger_hit is None:
        return
    for alias, st in states.items():
        if st.ledger_hit:
            ctx.on_scout_ledger_hit(task, alias)


async def _execute_scout_round(
    task: Path,
    scouts: tuple[TargetSpec, ...],
    round_num: int,
    heavy_probes_run: bool,
    ctx: _ScoutRunContext,
) -> _ScoutRoundExecution:
    states = {spec.alias: _ScoutRunState(spec) for spec in scouts}
    try:
        await _gather_scouts([_run_one_scout(task, st, ctx) for st in states.values()])
        busy, err = _first_scout_issue(states)
        if busy or err:
            return _ScoutRoundExecution(
                states, busy_error=busy, error=err, error_stage="scout" if err else ""
            )
        _notify_scout_ledger_hits(task, states, ctx)
        return await _triage_and_rerun_voids(task, states, round_num, heavy_probes_run, ctx)
    finally:
        await _release_scout_heartbeats(states)


def _triage_trials_by_alias(triage_report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for item in triage_report.get("trials") or ():
        if isinstance(item, Mapping) and isinstance(alias := item.get("target"), str) and alias:
            out[alias] = item
    return out


def _nonneg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) and num >= 0 else None


def _scout_wall_sec(
    ref: Mapping[str, Any] | None, t_trial: Mapping[str, Any] | None
) -> float | None:
    for src in (ref, t_trial):
        if isinstance(src, Mapping):
            if (val := _nonneg_float(src.get("agent_wall_sec"))) is not None:
                return val
    return None


def _scout_cycles(ref: Mapping[str, Any] | None, t_trial: Mapping[str, Any] | None) -> float | None:
    candidates: tuple[tuple[Mapping[str, Any] | None, str], ...] = (
        (t_trial, "build_test_cycles"),
        (ref, "build_test_cycles"),
        (ref, "shell_calls"),
    )
    for src, key in candidates:
        if isinstance(src, Mapping) and (val := _nonneg_float(src.get(key))) is not None:
            return val
    return None


def _fallback_failure_mode(trial: Mapping[str, Any]) -> str:
    parts: list[str] = [str(trial.get("label") or "failure").lower()]
    if isinstance(exc := trial.get("exception_type"), str) and exc.strip():
        parts.append(f"exc:{exc.strip().lower()}")
    checks = trial.get("checks") if isinstance(trial.get("checks"), Mapping) else {}
    failed_checks = sorted(
        k for k, v in checks.items() if isinstance(k, str) and v == "FAIL"
    )
    if failed_checks:
        parts.append("checks:" + ",".join(failed_checks))
    return "|".join(parts)


def _trial_failure_mode(trial: Mapping[str, Any] | None) -> str | None:
    if not isinstance(trial, Mapping):
        return None
    if str(trial.get("label") or "") not in ("GOOD_FAILURE", "BAD_FAILURE"):
        return None
    raw = trial.get("failure_mode")
    if isinstance(raw, str) and (cleaned := raw.strip().lower()) not in _EMPTY_FAILURE_MODES:
        return cleaned
    return _fallback_failure_mode(trial)


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 2) if vals else None


def _scout_is_pass(st: _ScoutRunState, t_trial: Mapping[str, Any] | None) -> bool:
    if isinstance(t_trial, Mapping) and isinstance(lbl := t_trial.get("label"), str):
        return lbl == "GOOD_SUCCESS"
    return st.reward is not None and st.reward >= 1


def _accumulate_scout_metrics(
    st: _ScoutRunState,
    t_trial: Mapping[str, Any] | None,
    pass_walls: list[float],
    pass_cycles: list[float],
    all_cycles: list[float],
    modes: set[str],
) -> None:
    if (cyc := _scout_cycles(st.ref, t_trial)) is not None:
        all_cycles.append(cyc)
    if _scout_is_pass(st, t_trial):
        if (wall := _scout_wall_sec(st.ref, t_trial)) is not None:
            pass_walls.append(wall)
        if cyc is not None:
            pass_cycles.append(cyc)
    if (mode := _trial_failure_mode(t_trial)) is not None:
        modes.add(mode)


def extract_round_metrics(
    states: Mapping[str, _ScoutRunState], triage_report: Mapping[str, Any]
) -> RoundMetrics:
    """Aggregate fair failures, solve time, build-test cycles, and failure modes for a round."""
    counts = triage_report["pass_counts"]
    by_alias = _triage_trials_by_alias(triage_report)
    pass_walls: list[float] = []
    pass_cycles: list[float] = []
    all_cycles: list[float] = []
    modes: set[str] = set()
    for alias, st in states.items():
        _accumulate_scout_metrics(
            st, by_alias.get(alias), pass_walls, pass_cycles, all_cycles, modes
        )
    cycles = _median_or_none(pass_cycles) if pass_cycles else _median_or_none(all_cycles)
    return RoundMetrics(
        fair_failures=int(counts["GOOD_FAILURE"]),
        unfair_count=int(counts["BAD_FAILURE"]) + int(counts["BAD_SUCCESS"]),
        passes=int(counts["GOOD_SUCCESS"]),
        solve_time_sec=_median_or_none(pass_walls),
        build_test_cycles=cycles,
        failure_modes=frozenset(modes),
    )


def _solve_time_signaled(prev: float | None, curr: float | None) -> bool:
    if prev is None or curr is None or prev <= 0:
        return False
    return curr >= prev * policy.SCOUT_SOLVE_TIME_RATIO - 1e-9


def _cycles_signaled(prev: float | None, curr: float | None) -> bool:
    if prev is None or curr is None:
        return False
    if prev <= 0:
        return curr >= policy.SCOUT_CYCLES_RATIO
    return curr >= prev * policy.SCOUT_CYCLES_RATIO - 1e-9


def detect_round_signals(
    prev: RoundMetrics,
    curr: RoundMetrics,
    seen_failure_modes: set[str] | frozenset[str],
    *,
    prior_mode: ResolvedHardenMode | None = None,
) -> tuple[str, ...]:
    """Return signal labels showing real hardening progress since the prior scout round."""
    signals: list[str] = []
    if curr.fair_failures > prev.fair_failures:
        signals.append("extra_fair_failure")
    if _solve_time_signaled(prev.solve_time_sec, curr.solve_time_sec):
        signals.append("solve_time_up")
    if _cycles_signaled(prev.build_test_cycles, curr.build_test_cycles):
        signals.append("cycles_doubled")
    if curr.failure_modes - set(seen_failure_modes):
        signals.append("new_failure_mode")
    if prior_mode == "fix" and curr.unfair_count < prev.unfair_count:
        signals.append("fairness_repaired")
    return tuple(signals)


def _classify_zero_pass_scout(
    fairness: str, cert: Mapping[str, Any]
) -> tuple[ScoutOutcomeKind, ResolvedHardenMode | None]:
    if fairness == "FAIR" and cert.get("applies") and cert.get("certified"):
        return "none_pass_fairly", None
    if fairness == "UNFAIR" or (
        cert.get("applies") and not cert.get("certified") and cert.get("zero_harness_errors")
    ):
        return "unfair_failure", "fix"
    return "inconclusive", None


def classify_scout_outcome(
    triage_report: Mapping[str, Any], n_scouts: int
) -> tuple[ScoutOutcomeKind, ResolvedHardenMode | None]:
    """Map one triaged scout round to ``(outcome, harden_mode_or_None)``."""
    counts = triage_report["pass_counts"]
    fairness = str(triage_report.get("fairness_verdict") or "")
    controls_clean = bool(triage_report.get("controls_clean", True))
    if counts["BAD_FAILURE"] > 0 or counts["BAD_SUCCESS"] > 0 or not controls_clean:
        return "unfair_failure", "fix"
    good_pass = int(counts["GOOD_SUCCESS"])
    if good_pass == 0:
        return _classify_zero_pass_scout(fairness, triage_report["zero_of_k_certification"])
    if fairness == "UNFAIR":
        return "unfair_failure", "fix"
    if fairness == "INCONCLUSIVE":
        return "inconclusive", None
    return ("all_pass" if good_pass >= n_scouts else "some_pass"), "deepen"


def _scout_telemetry_extras(
    ref: Mapping[str, Any], t_trial: Mapping[str, Any] | None
) -> dict[str, Any]:
    extras = {
        key: ref[key]
        for key in _SCOUT_REF_TELEMETRY_KEYS
        if key in ref and ref[key] is not None
    }
    if "build_test_cycles" not in extras and (cyc := _scout_cycles(ref, t_trial)) is not None:
        extras["build_test_cycles"] = cyc
    if (fmode := _trial_failure_mode(t_trial)) is not None:
        extras["failure_mode"] = fmode
    return extras


def _scout_entry_record(
    st: _ScoutRunState, t_trial: Mapping[str, Any] | None
) -> dict[str, Any]:
    ref = st.ref or {}
    label = str(t_trial.get("label") or "") if isinstance(t_trial, Mapping) else ""
    entry: dict[str, Any] = {
        "agent": solver_label({"agent": _agent_id(st.spec)}),
        "model": st.spec.model or "",
        "reward": st.reward,
        "passed": bool(st.reward is not None and st.reward >= 1),
        "label": label,
        "job": st.job_dir,
        "trial_id": str(ref.get("trial_id") or ""),
        "void_attempts": len(st.void_reasons),
        **_scout_telemetry_extras(ref, t_trial),
    }
    if st.spec.kwargs:
        entry["kwargs"] = copy.deepcopy(dict(st.spec.kwargs))
    if st.void_reasons:
        entry["void_reasons"] = list(st.void_reasons)
    return entry


def _build_round_record(
    task: Path,
    round_num: int,
    outcome: ScoutOutcomeKind,
    action: str,
    harden_mode: ResolvedHardenMode | None,
    states: Mapping[str, _ScoutRunState],
    triage_report: Mapping[str, Any],
    metrics: RoundMetrics,
    signals: tuple[str, ...],
    consecutive_no_signal: int,
    *,
    stop_reason: str = "",
) -> dict[str, Any]:
    counts = triage_report["pass_counts"]
    by_alias = _triage_trials_by_alias(triage_report)
    record: dict[str, Any] = {
        "round": round_num,
        "task": task.name,
        "task_hash": task_content_hash(task),
        "outcome": outcome,
        "action": action,
        "harden_mode": harden_mode,
        "triage_job": str(triage_report.get("triage_job") or ""),
        "fairness_verdict": str(triage_report.get("fairness_verdict") or ""),
        "task_verdict": str(triage_report.get("task_verdict") or ""),
        "counts": {
            "passes": int(counts["GOOD_SUCCESS"]),
            "fair_failures": int(counts["GOOD_FAILURE"]),
            "unfair_failures": int(counts["BAD_FAILURE"]),
            "bad_successes": int(counts["BAD_SUCCESS"]),
            "void_attempts": sum(len(st.void_reasons) for st in states.values()),
        },
        "metrics": {
            "solve_time_sec": metrics.solve_time_sec,
            "build_test_cycles": metrics.build_test_cycles,
            "failure_modes": sorted(metrics.failure_modes),
        },
        "signals": list(signals),
        "consecutive_no_signal": consecutive_no_signal,
        "scouts": {
            alias: _scout_entry_record(st, by_alias.get(alias))
            for alias, st in sorted(states.items())
        },
    }
    if stop_reason:
        record["stop_reason"] = stop_reason
    return record


def _fmt_scout_line(
    alias: str, st: _ScoutRunState, t_trial: Mapping[str, Any] | None
) -> str:
    label = str(t_trial.get("label") or "unknown") if isinstance(t_trial, Mapping) else "unknown"
    wall = _scout_wall_sec(st.ref, t_trial)
    cyc = _scout_cycles(st.ref, t_trial)
    fmode = _trial_failure_mode(t_trial)
    bits = [label]
    if wall is not None:
        bits.append(f"{wall:g}s")
    if cyc is not None:
        bits.append(f"{cyc:g} cycles")
    if fmode:
        bits.append(f"mode={fmode}")
    return f"{alias} ({', '.join(bits)})"


def build_scout_harden_addendum(
    round_num: int,
    outcome: ScoutOutcomeKind,
    mode: ResolvedHardenMode,
    states: Mapping[str, _ScoutRunState],
    triage_report: Mapping[str, Any],
) -> str:
    """Build the scout-contrast addendum passed into ``harden()``."""
    by_alias = _triage_trials_by_alias(triage_report)
    passed = [
        _fmt_scout_line(a, st, by_alias.get(a))
        for a, st in sorted(states.items())
        if _scout_is_pass(st, by_alias.get(a))
    ]
    failed = [
        _fmt_scout_line(a, st, by_alias.get(a))
        for a, st in sorted(states.items())
        if not _scout_is_pass(st, by_alias.get(a))
    ]
    lines = [
        f"Scout round {round_num} outcome: {outcome} ({len(passed)}/{len(states)} passed).",
        f"Passing scouts: {', '.join(passed) or 'none'}.",
        f"Failing scouts: {', '.join(failed) or 'none'}.",
    ]
    if mode == "deepen":
        lines.append(
            "Before editing, explain how each passing scout solved the task and what "
            "separated passing from failing models, then make one substantial, fair change "
            "keeping solution/solve.sh and solution/alternate.sh passing."
        )
    else:
        lines.append(
            "Repair every unfair failure or verifier flaw in /privileged/triage.json while "
            "preserving the technical crux and keeping solution/solve.sh and "
            "solution/alternate.sh passing."
        )
    return "\n".join(lines)


def write_scout_manifest(
    task: Path,
    scout_rounds: Sequence[Mapping[str, Any]],
    lineage: Mapping[str, Any] | None = None,
) -> None:
    """Persist ``scout_rounds`` (and optional ``hardening``) into ``task/generation.json``."""
    if not task.is_dir() or not scout_rounds:
        return
    earlier = read_manifest(task)
    updated: dict[str, Any] = {**earlier, "scout_rounds": [dict(r) for r in scout_rounds]}
    if lineage:
        updated["hardening"] = dict(lineage)
    (task / "generation.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")


@dataclass
class _LoopTracker:
    cur_task: Path
    cur_heavy: bool
    cur_lineage: dict[str, Any] | None
    rounds_log: list[dict[str, Any]] = field(default_factory=list)
    prev_metrics: RoundMetrics | None = None
    seen_modes: set[str] = field(default_factory=set)
    consecutive_no_signal: int = 0
    last_harden_mode: ResolvedHardenMode | None = None


def _emit(cfg: HardenLoopConfig, msg: str) -> None:
    if cfg.on_event is not None:
        cfg.on_event(msg)


def _check_stop_before_harden(
    cur_task: Path,
    round_num: int,
    outcome: ScoutOutcomeKind,
    harden_mode: ResolvedHardenMode | None,
    consecutive_no_signal: int,
    harden_cfg: HardenLoopConfig,
) -> tuple[ScoutLoopStatus, str, str] | None:
    if outcome == "none_pass_fairly":
        return "ready_to_measure", "measure", ""
    if harden_mode is None:
        return "stopped_inconclusive", "stop_inconclusive", "scout triage was inconclusive"
    if harden_mode == "deepen" and (why := anti_scaffold_reason(cur_task, harden_cfg.env)):
        _emit(harden_cfg, f"Skipping harden (deepen): {cur_task.name}: {why}")
        return "stopped_scaffold", "stop_scaffold", why
    if consecutive_no_signal >= policy.SCOUT_NO_SIGNAL_ROUNDS:
        why = f"scout hardening stopped after {consecutive_no_signal} rounds without signal"
        _emit(harden_cfg, f"Stopping harden ({cur_task.name}): {why}")
        return "stopped_no_signal", "stop_no_signal", why
    if round_num >= harden_cfg.max_rounds:
        why = f"scout hardening reached round limit ({harden_cfg.max_rounds}): {outcome}"
        return "stopped_round_limit", "stop_round_limit", why
    return None


def _check_harden_failure(
    hres: HardenRoundResult, tr: _LoopTracker, round_num: int, triage_job: str
) -> ScoutLoopResult | None:
    if hres.status == "produced" and hres.task is not None:
        return None
    if hres.status == "busy":
        return ScoutLoopResult(
            "busy", tr.cur_task, tr.cur_heavy, round_num, tuple(tr.rounds_log), tr.cur_lineage,
            reason=hres.reason, busy_stage="harden", harden_result=hres, last_triage_job=triage_job,
        )
    status: ScoutLoopStatus = "fence_dropped" if hres.status == "fence_dropped" else "harden_failed"
    return ScoutLoopResult(
        status, tr.cur_task, tr.cur_heavy, round_num, tuple(tr.rounds_log), tr.cur_lineage,
        reason=hres.reason, harden_result=hres, last_triage_job=triage_job,
    )


async def _gate_scout_hardened(
    tr: _LoopTracker,
    next_round: int,
    mode: ResolvedHardenMode,
    hres: HardenRoundResult,
    triage_job: str,
    *,
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int], bool] | None,
) -> ScoutLoopResult | None:
    assert hres.task is not None
    if can_continue is not None and not can_continue(next_round):
        shutil.rmtree(hres.task, ignore_errors=True)
        return ScoutLoopResult(
            "stopped_early", tr.cur_task, tr.cur_heavy, next_round - 1,
            tuple(tr.rounds_log), hres.lineage, reason="stopped_early", harden_result=hres,
        )
    gres = await gate_revised(hres.task, next_round, hres.lineage, tr.cur_task)
    next_task = gres.task or hres.task
    if not gres.passed:
        return ScoutLoopResult(
            "busy" if gres.busy else "gate_failed",
            next_task, False, next_round, tuple(tr.rounds_log), hres.lineage,
            reason=gres.reason, busy_stage="gate" if gres.busy else "",
            harden_result=hres, gate_result=gres, last_triage_job=triage_job,
        )
    tr.cur_task, tr.cur_heavy, tr.cur_lineage, tr.last_harden_mode = (
        next_task, gres.heavy_pending, hres.lineage, mode
    )
    return None


async def _run_and_gate_scout_harden(
    tr: _LoopTracker,
    round_num: int,
    outcome: ScoutOutcomeKind,
    mode: ResolvedHardenMode,
    exec_res: _ScoutRoundExecution,
    *,
    ctx: _ScoutRunContext,
    stage_dir_for: Callable[[int], Path],
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int], bool] | None,
    on_harden_result: Callable[[int, HardenRoundResult], None] | None,
) -> ScoutLoopResult | None:
    assert exec_res.triage_report is not None
    next_round = round_num + 1
    triage_job = str(exec_res.triage_report.get("triage_job") or "")
    if can_continue is not None and not can_continue(next_round):
        return ScoutLoopResult(
            "stopped_early", tr.cur_task, tr.cur_heavy, round_num,
            tuple(tr.rounds_log), tr.cur_lineage, reason="stopped_early",
        )
    refs = _collect_multi_target_refs(tr.cur_task, exec_res.stats_map)
    addendum = build_scout_harden_addendum(
        round_num, outcome, mode, exec_res.states, exec_res.triage_report
    )
    hres = await run_harden_round(
        tr.cur_task,
        triage_report=exec_res.triage_report,
        trial_refs=refs,
        mode=mode,
        round_num=next_round,
        stage_dir=stage_dir_for(next_round),
        prior_lineage=tr.cur_lineage,
        cfg=ctx.harden_cfg,
        extra_addendum=addendum,
    )
    if on_harden_result is not None:
        on_harden_result(next_round, hres)
    if (failed := _check_harden_failure(hres, tr, round_num, triage_job)) is not None:
        return failed
    return await _gate_scout_hardened(
        tr, next_round, mode, hres, triage_job,
        gate_revised=gate_revised, can_continue=can_continue,
    )


def _update_signal_state(tr: _LoopTracker, metrics: RoundMetrics) -> tuple[str, ...]:
    if tr.prev_metrics is None:
        signals: tuple[str, ...] = ()
        tr.consecutive_no_signal = 0
    else:
        signals = detect_round_signals(
            tr.prev_metrics, metrics, tr.seen_modes, prior_mode=tr.last_harden_mode
        )
        tr.consecutive_no_signal = 0 if signals else tr.consecutive_no_signal + 1
    tr.seen_modes.update(metrics.failure_modes)
    tr.prev_metrics = metrics
    return signals


async def _step_scout_round(
    tr: _LoopTracker,
    round_num: int,
    scouts: tuple[TargetSpec, ...],
    *,
    ctx: _ScoutRunContext,
    stage_dir_for: Callable[[int], Path],
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int], bool] | None,
    on_harden_result: Callable[[int, HardenRoundResult], None] | None,
) -> ScoutLoopResult | None:
    if can_continue is not None and not can_continue(round_num):
        return ScoutLoopResult(
            "stopped_early", tr.cur_task, tr.cur_heavy, round_num,
            tuple(tr.rounds_log), tr.cur_lineage, reason="stopped_early",
        )
    exec_res = await _execute_scout_round(
        tr.cur_task, scouts, round_num, not tr.cur_heavy, ctx
    )
    if exec_res.busy_error:
        return ScoutLoopResult(
            "busy", tr.cur_task, tr.cur_heavy, round_num, tuple(tr.rounds_log), tr.cur_lineage,
            reason=exec_res.busy_error, busy_stage="scout",
        )
    if exec_res.error or exec_res.triage_report is None:
        stage = exec_res.error_stage or (
            "triage" if exec_res.triage_report is None and not exec_res.error else "scout"
        )
        return ScoutLoopResult(
            "error", tr.cur_task, tr.cur_heavy, round_num, tuple(tr.rounds_log), tr.cur_lineage,
            reason=exec_res.error or "scout triage returned no report",
            error_stage=stage,
        )
    metrics = extract_round_metrics(exec_res.states, exec_res.triage_report)
    signals = _update_signal_state(tr, metrics)
    outcome, harden_mode = classify_scout_outcome(exec_res.triage_report, len(scouts))
    triage_job = str(exec_res.triage_report.get("triage_job") or "")
    stop = _check_stop_before_harden(
        tr.cur_task, round_num, outcome, harden_mode, tr.consecutive_no_signal, ctx.harden_cfg
    )
    if stop is not None:
        status, action, reason = stop
        tr.rounds_log.append(
            _build_round_record(
                tr.cur_task, round_num, outcome, action, None, exec_res.states,
                exec_res.triage_report, metrics, signals, tr.consecutive_no_signal,
                stop_reason=reason,
            )
        )
        return ScoutLoopResult(
            status, tr.cur_task, tr.cur_heavy, round_num, tuple(tr.rounds_log),
            tr.cur_lineage, reason=reason, last_triage_job=triage_job,
        )
    assert harden_mode is not None
    tr.rounds_log.append(
        _build_round_record(
            tr.cur_task, round_num, outcome, "harden", harden_mode, exec_res.states,
            exec_res.triage_report, metrics, signals, tr.consecutive_no_signal,
        )
    )
    return await _run_and_gate_scout_harden(
        tr, round_num, outcome, harden_mode, exec_res,
        ctx=ctx, stage_dir_for=stage_dir_for, gate_revised=gate_revised,
        can_continue=can_continue, on_harden_result=on_harden_result,
    )


async def run_scout_harden_loop(
    initial_task: Path,
    scouts: tuple[TargetSpec, ...],
    *,
    initial_heavy_pending: bool,
    initial_lineage: Mapping[str, Any] | None,
    solver_harness: Harness,
    triage_agent: AgentConfig,
    triage_harness: Harness,
    harden_cfg: HardenLoopConfig,
    mode: str,
    stage_dir_for: Callable[[int], Path],
    gate_revised: Callable[[Path, int, dict[str, Any] | None, Path], Awaitable[RoundGateResult]],
    can_continue: Callable[[int], bool] | None = None,
    on_harden_result: Callable[[int, HardenRoundResult], None] | None = None,
    on_scout_ledger_hit: Callable[[Path, str], None] | None = None,
    max_void_retries: int = policy.SCOUT_MAX_VOID_RETRIES,
) -> ScoutLoopResult:
    """Run single-attempt scouting and signal-tracked hardening rounds before measurement."""
    ctx = _ScoutRunContext(
        solver_harness=solver_harness,
        triage_agent=triage_agent,
        triage_harness=triage_harness,
        harden_cfg=harden_cfg,
        mode=mode,
        max_void_retries=max_void_retries,
        on_scout_ledger_hit=on_scout_ledger_hit,
    )
    tr = _LoopTracker(
        cur_task=initial_task,
        cur_heavy=initial_heavy_pending,
        cur_lineage=dict(initial_lineage) if initial_lineage else None,
    )
    for round_num in range(harden_cfg.max_rounds + 1):
        done = await _step_scout_round(
            tr, round_num, scouts, ctx=ctx, stage_dir_for=stage_dir_for,
            gate_revised=gate_revised, can_continue=can_continue,
            on_harden_result=on_harden_result,
        )
        if done is not None:
            return done
    raise AssertionError("unreachable")  # pragma: no cover
