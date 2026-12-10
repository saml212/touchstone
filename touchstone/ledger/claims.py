"""Shared async survey/author ledger claim and heartbeat helpers."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .heartbeat import LeaseHeartbeat
from .keys import author_key, harden_key, survey_key
from .models import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimOutcome,
    ClaimResult,
    LedgerRecord,
    LedgerStore,
    RecordStatus,
    SatisfiesFn,
)


@dataclass(frozen=True)
class AuthorClaim:
    """Outcome of claiming one stage-2 author work unit in the ledger."""

    outcome: ClaimOutcome
    record: LedgerRecord | None = None
    heartbeat: LeaseHeartbeat | None = None


@dataclass(frozen=True)
class HardenClaim:
    """Outcome of claiming one harden/repair work unit in the ledger."""

    outcome: ClaimOutcome
    record: LedgerRecord | None = None
    heartbeat: LeaseHeartbeat | None = None


def resolve_env_dir(resolved_env: Path) -> Path:
    """Return the environment directory hashed for survey/author ledger keys."""
    sub = resolved_env / "environment"
    return sub if sub.is_dir() else resolved_env


def plan_digest(plan: Mapping[str, Any]) -> str:
    """Stable SHA-256 digest for a survey plan loaded from ``--survey``."""
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


async def _await_offloaded[T](
    fn: Callable[..., T], *args: Any, **kwargs: Any
) -> tuple[T, bool]:
    """Run ``fn`` on a worker thread and wait for it to finish, recording cancellation."""
    fut: asyncio.Future[T] = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    cancelled = False
    while True:
        try:
            return await asyncio.shield(fut), cancelled
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            if cancelled:
                raise asyncio.CancelledError from exc
            raise


async def _finish_offloaded[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run ``fn`` on a worker thread and finish it before propagating cancellation."""
    result, cancelled = await _await_offloaded(fn, *args, **kwargs)
    if cancelled:
        raise asyncio.CancelledError
    return result


async def _release_on_cancel(ledger: LedgerStore, claim: ClaimResult) -> None:
    if claim.outcome != "claimed" or not claim.etag:
        return
    try:
        await _await_offloaded(ledger.release, claim.record, expected_etag=claim.etag)
    except Exception as exc:
        raise asyncio.CancelledError from exc


async def offload_claim(
    ledger: LedgerStore, fn: Callable[..., ClaimResult], *args: Any, **kwargs: Any
) -> ClaimResult:
    """Run a blocking ledger claim off the event loop, releasing any lease if cancelled."""
    claim, cancelled = await _await_offloaded(fn, *args, **kwargs)
    if cancelled:
        await _release_on_cancel(ledger, claim)
        raise asyncio.CancelledError
    return claim


async def commit_heartbeat(
    hb: LeaseHeartbeat | None, status: RecordStatus, payload: dict[str, Any]
) -> bool:
    """Offload blocking heartbeat commit to a worker thread."""
    if hb is None:
        return False
    return await _finish_offloaded(hb.commit, status, payload)


async def release_heartbeat(hb: LeaseHeartbeat | None) -> None:
    """Offload blocking heartbeat release to a worker thread."""
    if hb is None:
        return
    await _finish_offloaded(hb.release)


def _reuse_survey_hit(
    record: LedgerRecord,
    check_survey: Callable[[Any], dict[str, Any]],
    on_hit: Callable[[dict[str, Any]], None] | None,
) -> tuple[dict[str, Any], Path]:
    if record.status == "done" and "plan" in record.payload:
        plan = check_survey(record.payload["plan"])
        if on_hit is not None:
            on_hit(plan)
        return plan, Path(str(record.payload.get("survey_job") or "ledger"))
    reason = record.payload.get("reason") or "earlier survey failed"
    raise ValueError(f"survey failed in ledger: {reason}")


async def _run_claimed_survey(
    ledger: LedgerStore,
    claim: ClaimResult,
    s_key: str,
    run_fn: Callable[[], Awaitable[tuple[dict[str, Any], Path]]],
) -> tuple[dict[str, Any], Path, str]:
    hb = LeaseHeartbeat(ledger, claim).start()
    try:
        plan, survey_job = await run_fn()
        await commit_heartbeat(hb, "done", {"plan": plan, "survey_job": str(survey_job)})
        return plan, survey_job, s_key
    except ValueError as exc:
        await commit_heartbeat(hb, "failed", {"reason": str(exc)})
        raise
    finally:
        await release_heartbeat(hb)


async def run_survey_with_ledger(
    survey_file: Path | None,
    run_fn: Callable[[], Awaitable[tuple[dict[str, Any], Path]]],
    *,
    load_survey: Callable[[Path], dict[str, Any]],
    check_survey: Callable[[Any], dict[str, Any]],
    ledger: LedgerStore | None,
    env_dir: Path,
    survey_template: Path,
    material: Path | None,
    pack: Path | None,
    profile: str,
    owner: str,
    arch: str,
    backend_name: str,
    on_hit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], Path, str]:
    """Load ``--survey`` or run stage-1 survey with optional non-blocking ledger caching."""
    if survey_file is not None:
        plan = load_survey(survey_file)
        return plan, survey_file, (plan_digest(plan) if ledger is not None else "")
    if ledger is None:
        plan, job_dir = await run_fn()
        return plan, job_dir, ""
    s_key = await asyncio.to_thread(
        survey_key,
        env_dir,
        survey_template=survey_template,
        material=material,
        pack=pack,
        profile=profile,
    )
    claim = await offload_claim(
        ledger,
        ledger.try_claim,
        "survey",
        s_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=backend_name,
    )
    if claim.outcome == "already_done":
        plan, job_dir = _reuse_survey_hit(claim.record, check_survey, on_hit)
        return plan, job_dir, s_key
    if claim.outcome == "busy":
        raise RuntimeError(f"survey is currently claimed by {claim.record.owner}")
    return await _run_claimed_survey(ledger, claim, s_key, run_fn)


def _claim_author_sync(
    ledger: LedgerStore,
    survey_id: str,
    job: Mapping[str, Any],
    *,
    occurrence: int,
    addendum: str,
    author_template: Path,
    scigrade: Path,
    env_dir: Path,
    material: Path | None,
    pack: Path | None,
    profile: str,
    owner: str,
    arch: str,
    backend_name: str,
    agent: str | None = None,
    model: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
) -> ClaimResult:
    a_key = author_key(
        survey_id,
        job,
        author_template=author_template,
        scigrade=scigrade,
        addendum=addendum,
        env_dir=env_dir,
        material=material,
        pack=pack,
        occurrence=occurrence,
        profile=profile,
        agent=agent,
        model=model,
        kwargs=kwargs,
    )
    return ledger.try_claim(
        "author",
        a_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=backend_name,
    )


async def claim_author_unit(
    ledger: LedgerStore | None,
    survey_id: str,
    job: Mapping[str, Any],
    *,
    occurrence: int,
    addendum: str,
    author_template: Path,
    scigrade: Path,
    env_dir: Path,
    material: Path | None,
    pack: Path | None,
    profile: str,
    owner: str,
    arch: str,
    backend_name: str,
    agent: str | None = None,
    model: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
) -> AuthorClaim:
    """Claim one stage-2 author work unit off the event loop."""
    if ledger is None:
        return AuthorClaim("claimed")
    claim = await offload_claim(
        ledger,
        _claim_author_sync,
        ledger,
        survey_id,
        job,
        occurrence=occurrence,
        addendum=addendum,
        author_template=author_template,
        scigrade=scigrade,
        env_dir=env_dir,
        material=material,
        pack=pack,
        profile=profile,
        owner=owner,
        arch=arch,
        backend_name=backend_name,
        agent=agent,
        model=model,
        kwargs=kwargs,
    )
    if claim.outcome == "claimed":
        return AuthorClaim("claimed", claim.record, LeaseHeartbeat(ledger, claim).start())
    return AuthorClaim(claim.outcome, claim.record)


def _claim_harden_sync(
    ledger: LedgerStore,
    prior_task: Path,
    triage_report: Mapping[str, Any] | Path,
    *,
    harden_template: Path,
    round_num: int,
    mode: str,
    addendum: str = "",
    scigrade: Path | None,
    env_dir: Path | None,
    material: Path | None,
    pack: Path | None,
    profile: str,
    owner: str,
    arch: str,
    backend_name: str,
    agent: str | None = None,
    model: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    satisfies: SatisfiesFn | None = None,
) -> ClaimResult:
    h_key = harden_key(
        prior_task,
        triage_report,
        harden_template=harden_template,
        round_num=round_num,
        mode=mode,
        addendum=addendum,
        scigrade=scigrade,
        env_dir=env_dir,
        material=material,
        pack=pack,
        profile=profile,
        agent=agent,
        model=model,
        kwargs=kwargs,
    )
    return ledger.try_claim(
        "harden",
        h_key,
        owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=arch,
        backend=backend_name,
        satisfies=satisfies,
    )


async def claim_harden_unit(
    ledger: LedgerStore | None,
    prior_task: Path,
    triage_report: Mapping[str, Any] | Path,
    *,
    harden_template: Path,
    round_num: int,
    mode: str,
    addendum: str = "",
    scigrade: Path | None,
    env_dir: Path | None,
    material: Path | None,
    pack: Path | None,
    profile: str,
    owner: str,
    arch: str,
    backend_name: str,
    agent: str | None = None,
    model: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    satisfies: SatisfiesFn | None = None,
) -> HardenClaim:
    """Claim one harden/repair work unit off the event loop."""
    if ledger is None:
        return HardenClaim("claimed")
    claim = await offload_claim(
        ledger,
        _claim_harden_sync,
        ledger,
        prior_task,
        triage_report,
        harden_template=harden_template,
        round_num=round_num,
        mode=mode,
        addendum=addendum,
        scigrade=scigrade,
        env_dir=env_dir,
        material=material,
        pack=pack,
        profile=profile,
        owner=owner,
        arch=arch,
        backend_name=backend_name,
        agent=agent,
        model=model,
        kwargs=kwargs,
        satisfies=satisfies,
    )
    if claim.outcome == "claimed":
        return HardenClaim("claimed", claim.record, LeaseHeartbeat(ledger, claim).start())
    return HardenClaim(claim.outcome, claim.record)
