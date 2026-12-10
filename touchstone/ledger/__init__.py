"""Content-addressed task ledger for skipping finished pipeline work."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from touchstone.ledger.claims import (
    AuthorClaim,
    HardenClaim,
    claim_author_unit,
    claim_harden_unit,
    commit_heartbeat,
    offload_claim,
    plan_digest,
    release_heartbeat,
    resolve_env_dir,
    run_survey_with_ledger,
)
from touchstone.ledger.heartbeat import LeaseHeartbeat
from touchstone.ledger.keys import (
    author_key,
    canonical_job_key,
    eval_key,
    file_sha256,
    gate_key,
    harden_key,
    pack_hash,
    scout_key,
    solver_key,
    survey_key,
    task_content_hash,
    tree_hash,
)
from touchstone.ledger.models import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimOutcome,
    ClaimResult,
    LedgerRecord,
    LedgerStore,
    RecordKind,
    RecordStatus,
    SatisfiesFn,
    eval_satisfies,
    format_utc,
    gate_satisfies,
    is_lease_active,
    make_owner,
    parse_utc,
    scout_satisfies,
    solver_satisfies,
    utc_now,
)
from touchstone.ledger.s3_store import S3LedgerStore
from touchstone.ledger.sqlite_store import SqliteLedgerStore
from touchstone.settings import load_settings

__all__ = [
    "DEFAULT_LEASE_TTL_SEC",
    "AuthorClaim",
    "ClaimOutcome",
    "ClaimResult",
    "HardenClaim",
    "LeaseHeartbeat",
    "LedgerRecord",
    "LedgerStore",
    "RecordKind",
    "RecordStatus",
    "S3LedgerStore",
    "SatisfiesFn",
    "SqliteLedgerStore",
    "author_key",
    "canonical_job_key",
    "claim_author_unit",
    "claim_harden_unit",
    "commit_heartbeat",
    "eval_key",
    "eval_satisfies",
    "file_sha256",
    "format_utc",
    "gate_key",
    "gate_satisfies",
    "harden_key",
    "is_lease_active",
    "make_owner",
    "offload_claim",
    "open_ledger",
    "pack_hash",
    "parse_utc",
    "plan_digest",
    "release_heartbeat",
    "resolve_env_dir",
    "run_survey_with_ledger",
    "scout_key",
    "scout_satisfies",
    "solver_key",
    "solver_satisfies",
    "survey_key",
    "task_content_hash",
    "tree_hash",
    "utc_now",
]


def _parse_s3_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    bucket = parsed.netloc.strip()
    if not bucket:
        raise ValueError(f"S3 ledger URL requires a bucket name: {url!r}")
    return bucket, parsed.path.strip("/")


def _resolve_args(
    url: str | None,
    aws_region: str | None,
    aws_profile: str | None,
    endpoint_url: str | None,
) -> tuple[str, str | None, str | None, str | None]:
    if url is not None:
        return url, aws_region, aws_profile, endpoint_url
    cfg = load_settings().ledger
    return (
        cfg.url,
        aws_region if aws_region is not None else cfg.aws_region,
        aws_profile if aws_profile is not None else cfg.aws_profile,
        endpoint_url if endpoint_url is not None else cfg.endpoint_url,
    )


def _open_sqlite(url: str) -> SqliteLedgerStore:
    db_path = url.removeprefix("sqlite:///")
    if not db_path:
        raise ValueError(f"SQLite ledger URL requires a path: {url!r}")
    return SqliteLedgerStore(db_path)


def open_ledger(
    url: str | None = None,
    *,
    aws_region: str | None = None,
    aws_profile: str | None = None,
    endpoint_url: str | None = None,
    s3_client: Any | None = None,
) -> LedgerStore | None:
    """Open a ledger store from ``'off'``, ``'sqlite:///path'``, or ``'s3://bucket/prefix'``."""
    resolved, region, profile, endpoint = _resolve_args(url, aws_region, aws_profile, endpoint_url)
    cleaned = resolved.strip()
    if cleaned.lower() == "off":
        return None
    if cleaned.startswith("sqlite:///"):
        return _open_sqlite(cleaned)
    if cleaned.startswith("s3://"):
        bucket, prefix = _parse_s3_url(cleaned)
        return S3LedgerStore(
            bucket=bucket,
            prefix=prefix,
            region=region,
            profile=profile,
            endpoint_url=endpoint,
            client=s3_client,
        )
    raise ValueError(
        f"Unsupported ledger URL {resolved!r}. "
        "Expected 'off', 'sqlite:///path', or 's3://bucket/prefix'."
    )
