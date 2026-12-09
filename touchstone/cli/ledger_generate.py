# SPDX-License-Identifier: Apache-2.0
"""Ledger-backed Stage 1-4 orchestration for `touchstone generate`."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.models.environment_type import EnvironmentType

from .. import author as _author
from .. import gate as _gate
from .. import policy
from .. import survey as _survey
from ..author import TEMPLATE
from ..backends import Backend
from ..harness import SCIGRADE, material_hashes
from ..ledger import (
    DEFAULT_LEASE_TTL_SEC,
    LeaseHeartbeat,
    LedgerRecord,
    LedgerStore,
    author_key,
    canonical_job_key,
    commit_claim,
    make_owner,
    release_claim,
    survey_key,
)
from ..packs import Pack
from ..survey import SURVEY
from .common import console

if TYPE_CHECKING:
    from .generate import GenerateOptions


@dataclass(frozen=True)
class _AuthorUnit:
    job_name: str
    occurrence: int
    addendum: str
    author_key: str

    @property
    def label(self) -> str:
        return f"{self.job_name}#{self.occurrence}" if self.occurrence > 0 else self.job_name


@dataclass(frozen=True)
class _LedgerGenCtx:
    opts: GenerateOptions
    loaded_pack: Pack | None
    resolved_env: Path
    env_dir: Path
    eff_env_type: EnvironmentType
    backend: Backend
    arch: str
    ledger: LedgerStore
    owner: str


def _env_dir(env: Path) -> Path:
    return env / "environment" if (env / "environment").is_dir() else env


def _plan_digest(plan: dict[str, Any]) -> str:
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _reuse_survey_record(record: LedgerRecord) -> tuple[dict[str, Any], Path]:
    if record.status == "done" and "plan" in record.payload:
        plan = _survey.check_survey(record.payload["plan"])
        console.print(
            f"[cyan]Ledger hit (survey):[/cyan] reusing cached survey "
            f"({len(plan['jobs'])} jobs, shape: {plan['shape']})"
        )
        return plan, Path(str(record.payload.get("survey_job") or "ledger"))
    reason = record.payload.get("reason") or "earlier survey failed"
    raise ValueError(f"survey failed in ledger: {reason}")


async def _survey_with_ledger(ctx: _LedgerGenCtx) -> tuple[dict[str, Any], Path, str]:
    opts = ctx.opts
    if opts.survey_file is not None:
        plan = _survey.load_survey(opts.survey_file)
        return plan, opts.survey_file, _plan_digest(plan)

    s_key = survey_key(
        ctx.env_dir,
        survey_template=SURVEY,
        material=opts.src,
        pack=opts.pack,
    )
    claim = ctx.ledger.try_claim(
        "survey",
        s_key,
        ctx.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=ctx.arch,
        backend=ctx.backend.name,
    )
    if claim.outcome == "already_done":
        plan, job_dir = _reuse_survey_record(claim.record)
        return plan, job_dir, s_key
    if claim.outcome == "busy":
        raise RuntimeError(f"survey is currently claimed by {claim.record.owner}")

    hb = LeaseHeartbeat(ctx.ledger, claim).start()
    try:
        plan, survey_job = await _survey.survey(
            ctx.resolved_env,
            opts.agent,
            opts.model,
            opts.src,
            ctx.eff_env_type,
            opts.jobs_dir,
            opts.quiet,
            pack=opts.pack,
            backend=ctx.backend,
        )
    except ValueError as exc:
        commit_claim(ctx.ledger, hb, status="failed", payload={"reason": str(exc)})
        raise
    except BaseException:
        release_claim(ctx.ledger, hb)
        raise

    commit_claim(
        ctx.ledger,
        hb,
        status="done",
        payload={"plan": plan, "survey_job": str(survey_job)},
    )
    return plan, survey_job, s_key


def _build_units(
    plan: dict[str, Any],
    survey_key_id: str,
    ctx: _LedgerGenCtx,
) -> list[_AuthorUnit]:
    from .generate import _addendum

    jobs, internals, shape = plan["jobs"], plan["internals"], plan["shape"]
    count = ctx.opts.n or len(jobs)
    counts: dict[tuple[str, ...], int] = {}
    units: list[_AuthorUnit] = []
    for job in (jobs * count)[:count]:
        cjk = canonical_job_key(job)
        occ = counts.get(cjk, 0)
        counts[cjk] = occ + 1
        addendum = _addendum(job, shape, internals)
        a_key = author_key(
            survey_key_id,
            job,
            author_template=TEMPLATE,
            scigrade=SCIGRADE,
            addendum=addendum,
            env_dir=ctx.env_dir,
            material=ctx.opts.src,
            pack=ctx.opts.pack,
            occurrence=occ,
        )
        units.append(_AuthorUnit(str(job["name"]), occ, addendum, a_key))
    return units


def _build_record(
    ctx: _LedgerGenCtx,
    plan: dict[str, Any],
    survey_job: Path,
    author_job: Path,
) -> dict[str, Any]:
    opts = ctx.opts
    changed = policy.overrides(min_mutants=opts.min_mutants, max_words=opts.max_words)
    return {
        "environment": ctx.resolved_env.resolve().name,
        "material": material_hashes(opts.src),
        "agent": opts.agent,
        "model": opts.model,
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
        **({"pack": ctx.loaded_pack.root.name} if ctx.loaded_pack is not None else {}),
        **({"policy": changed} if changed else {}),
    }


def _finalize_gated_unit(
    ctx: _LedgerGenCtx,
    hb: LeaseHeartbeat,
    verdicts: dict[Path, dict[str, Any]],
    author_job: Path,
) -> str:
    kept = [t.name for t, v in verdicts.items() if v["kept"]]
    if kept:
        commit_claim(
            ctx.ledger,
            hb,
            status="done",
            payload={"kept": True, "tasks": kept, "author_job": str(author_job)},
        )
        return "kept"
    if verdicts and all(v.get("busy") for v in verdicts.values()):
        release_claim(ctx.ledger, hb)
        return "busy"
    commit_claim(
        ctx.ledger,
        hb,
        status="failed",
        payload={
            "kept": False,
            "reasons": [v.get("reason", "") for v in verdicts.values()],
            "author_job": str(author_job),
        },
    )
    return "failed"


async def _finish_claimed_unit(
    unit: _AuthorUnit,
    ctx: _LedgerGenCtx,
    hb: LeaseHeartbeat,
    plan: dict[str, Any],
    survey_job: Path,
) -> str:
    from .generate import _collect_and_fence_one, _format_verdict, _write_ungated

    opts = ctx.opts
    produced, author_job = await _author.author(
        ctx.resolved_env,
        opts.agent,
        opts.model,
        opts.src,
        [unit.addendum],
        ctx.eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        opts.concurrent,
        pack=opts.pack,
        min_mutants=opts.min_mutants,
        backend=ctx.backend,
    )
    if not produced:
        console.print(f"[red]No task written for {unit.label} (job: {author_job})[/red]")
        commit_claim(
            ctx.ledger,
            hb,
            status="failed",
            payload={"reason": "no task written", "author_job": str(author_job)},
        )
        return "failed"

    is_service = plan["shape"] == "service"
    fenced = [
        task
        for one in produced
        if (task := _collect_and_fence_one(one, opts, plan["internals"], is_service)) is not None
    ]
    if not fenced:
        commit_claim(
            ctx.ledger,
            hb,
            status="failed",
            payload={"reason": "fence rejected", "author_job": str(author_job)},
        )
        return "failed"

    record = _build_record(ctx, plan, survey_job, author_job)
    if opts.no_gate:
        _write_ungated(fenced, record)
        commit_claim(
            ctx.ledger,
            hb,
            status="done",
            payload={
                "tasks": [t.name for t in fenced],
                "ungated": True,
                "author_job": str(author_job),
            },
        )
        return "kept"

    hb.renew_once(payload={"staged_tasks": [t.name for t in fenced], "host": socket.gethostname()})
    verdicts = await _gate.gate(
        fenced,
        ctx.eff_env_type,
        opts.jobs_dir,
        opts.quiet,
        record,
        opts.concurrent,
        opts.attempts,
        opts.solver,
        opts.solver_k,
        opts.stress,
        pack=opts.pack,
        failed_dir=opts.failed_dir,
        min_mutants=opts.min_mutants,
        max_pass_rate=opts.max_pass_rate,
        fast_kill_sec=opts.fast_kill_sec,
        probe_first=opts.probe_first,
        keep_on_drop=opts.keep_on_drop,
        red_team=opts.red_team,
        backend=ctx.backend,
        ledger=ctx.ledger,
        owner=ctx.owner,
    )
    for task, verdict in verdicts.items():
        console.print(_format_verdict(task, verdict), soft_wrap=True)
    return _finalize_gated_unit(ctx, hb, verdicts, author_job)


async def _run_one_unit(
    unit: _AuthorUnit,
    ctx: _LedgerGenCtx,
    plan: dict[str, Any],
    survey_job: Path,
) -> str:
    claim = ctx.ledger.try_claim(
        "author",
        unit.author_key,
        ctx.owner,
        DEFAULT_LEASE_TTL_SEC,
        arch=ctx.arch,
        backend=ctx.backend.name,
    )
    if claim.outcome == "already_done":
        console.print(
            f"[cyan]Ledger hit (author):[/cyan] {unit.label} ({claim.record.status})"
        )
        return "done" if claim.record.status == "done" else "failed_hit"
    if claim.outcome == "busy":
        console.print(
            f"[yellow]Ledger busy (author):[/yellow] {unit.label} "
            f"(claimed by {claim.record.owner})"
        )
        return "busy"

    hb = LeaseHeartbeat(ctx.ledger, claim).start()
    try:
        return await _finish_claimed_unit(unit, ctx, hb, plan, survey_job)
    except BaseException:
        release_claim(ctx.ledger, hb)
        raise


def _finish_batch(outcomes: list[str]) -> None:
    if "kept" in outcomes:
        return
    local_failures = sum(1 for o in outcomes if o == "failed")
    hits = sum(1 for o in outcomes if o == "done")
    busy = sum(1 for o in outcomes if o == "busy")
    if local_failures == 0 and (hits + busy) > 0:
        console.print(
            f"[blue]Ledger summary:[/blue] all jobs already handled "
            f"(hits: {hits}, busy: {busy})."
        )
        return
    raise SystemExit(1)


async def run_generate_with_ledger(
    opts: GenerateOptions,
    loaded_pack: Pack | None,
    resolved_env: Path,
    eff_env_type: EnvironmentType,
    backend: Backend,
    ledger: LedgerStore,
) -> None:
    """Run generate with just-in-time per-job ledger claiming and immediate commits."""
    ctx = _LedgerGenCtx(
        opts=opts,
        loaded_pack=loaded_pack,
        resolved_env=resolved_env,
        env_dir=_env_dir(resolved_env),
        eff_env_type=eff_env_type,
        backend=backend,
        arch=backend.arch(),
        ledger=ledger,
        owner=make_owner(),
    )
    plan, survey_job, survey_key_id = await _survey_with_ledger(ctx)
    units = _build_units(plan, survey_key_id, ctx)
    outcomes = [await _run_one_unit(unit, ctx, plan, survey_job) for unit in units]
    _finish_batch(outcomes)
