"""Data models, lease helpers, and protocol for the Touchstone task ledger."""

from __future__ import annotations

import json
import math
import os
import socket
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

RecordKind = Literal["survey", "author", "harden", "gate", "solver", "eval", "scout"]
RecordStatus = Literal["claimed", "done", "failed"]
ClaimOutcome = Literal["claimed", "already_done", "busy"]
DEFAULT_LEASE_TTL_SEC = 300

_ISO_UTC_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def format_utc(dt: datetime) -> str:
    """Format a datetime as fixed-width ISO-8601 UTC (lexicographically ordered)."""
    return dt.astimezone(UTC).strftime(_ISO_UTC_FMT)


def parse_utc(raw: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string."""
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    parsed = datetime.fromisoformat(normalized)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def is_lease_active(lease_until: str | None, now: datetime | None = None) -> bool:
    """Return True if ``lease_until`` is present and strictly in the future."""
    if not lease_until:
        return False
    return parse_utc(lease_until) > (utc_now() if now is None else now)


def make_owner() -> str:
    """Generate a unique worker identifier ``<hostname>:<pid>:<uuid8>``."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def is_owner_gone(owner: str) -> bool:
    """Return True if ``owner`` was a worker on this machine whose process has exited."""
    host, _, pid = owner.rpartition(":")[0].rpartition(":")
    if host != socket.gethostname() or not pid.isdigit():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except (OSError, OverflowError):
        return False
    return False


@dataclass(frozen=True)
class LedgerRecord:
    """One pipeline work item recorded in the task ledger."""

    kind: RecordKind
    key: str
    status: RecordStatus
    payload: dict[str, Any] = field(default_factory=dict)
    owner: str = ""
    lease_until: str | None = None
    arch: str = ""
    backend: str = ""
    schema_version: int = 1
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LedgerRecord:
        payload = data.get("payload")
        return cls(
            kind=data["kind"],
            key=str(data["key"]),
            status=data["status"],
            payload=dict(payload) if isinstance(payload, Mapping) else {},
            owner=str(data.get("owner", "")),
            lease_until=data.get("lease_until"),
            arch=str(data.get("arch", "")),
            backend=str(data.get("backend", "")),
            schema_version=int(data.get("schema_version", 1)),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> LedgerRecord:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class ClaimResult:
    """Outcome of attempting to claim a ledger work item."""

    outcome: ClaimOutcome
    record: LedgerRecord
    etag: str | None = None


SatisfiesFn = Callable[[LedgerRecord], bool]


def build_claim(
    kind: RecordKind,
    key: str,
    owner: str,
    ttl_sec: int,
    *,
    arch: str = "",
    backend: str = "",
) -> tuple[LedgerRecord, datetime]:
    now_dt = utc_now()
    now_str = format_utc(now_dt)
    record = LedgerRecord(
        kind=kind,
        key=key,
        status="claimed",
        owner=owner,
        lease_until=format_utc(now_dt + timedelta(seconds=ttl_sec)),
        arch=arch,
        backend=backend,
        created_at=now_str,
        updated_at=now_str,
    )
    return record, now_dt


def inspect_existing(
    existing: LedgerRecord,
    etag: str,
    now_dt: datetime,
    retry_failed: bool,
    satisfies: SatisfiesFn | None,
) -> ClaimResult | None:
    if existing.status == "done" and (satisfies is None or satisfies(existing)):
        return ClaimResult("already_done", existing, etag=etag)
    # A stopped or crashed run leaves its claims behind; resuming must not wait out the lease.
    held = is_lease_active(existing.lease_until, now_dt) and not is_owner_gone(existing.owner)
    if existing.status == "claimed" and held:
        return ClaimResult("busy", existing, etag=etag)
    if existing.status == "failed" and not retry_failed:
        return ClaimResult("already_done", existing, etag=etag)
    return None


def stamp_record(record: LedgerRecord) -> LedgerRecord:
    now_str = format_utc(utc_now())
    return replace(
        record,
        created_at=record.created_at or now_str,
        updated_at=record.updated_at or now_str,
    )


def lease_shifted(record: LedgerRecord, delta_sec: int, op: str) -> LedgerRecord:
    if record.status != "claimed":
        raise ValueError(f"Only 'claimed' ledger records can be {op}")
    now_dt = utc_now()
    return replace(
        record,
        lease_until=format_utc(now_dt + timedelta(seconds=delta_sec)),
        updated_at=format_utc(now_dt),
    )


def gate_satisfies(record: LedgerRecord, *, attempts: int, stress: int) -> bool:
    """Return True if a completed gate record satisfies the requested strength."""
    if record.status != "done" or record.payload.get("kept") is not True:
        return False
    return (
        int(record.payload.get("attempts", 0)) >= attempts
        and int(record.payload.get("stress", 0)) >= stress
    )


def solver_satisfies(record: LedgerRecord, *, solver_k: int) -> bool:
    """Return True if a completed solver record satisfies the requested ``solver_k``."""
    if record.status != "done" or record.payload.get("error") is not None:
        return False
    rec_k = int(record.payload.get("k", 0))
    if rec_k < solver_k:
        return False
    if rec_k > solver_k and not record.payload.get("too_easy"):
        rate = float(record.payload.get("max_pass_rate", 1.0))
        return int(record.payload.get("passes", 0)) <= math.floor(solver_k * rate + 1e-12)
    return True


def eval_satisfies(record: LedgerRecord, *, needed_k: int) -> bool:
    """Return True if a completed eval record has at least ``needed_k`` clean rewards."""
    if record.status != "done" or record.payload.get("error") is not None:
        return False
    raw = record.payload.get("rewards")
    if not isinstance(raw, list):
        return False
    clean = [r for r in raw if isinstance(r, (int, float)) and not isinstance(r, bool)]
    rec_k = int(record.payload.get("k", 0))
    graded = int(record.payload.get("graded", len(clean)))
    return rec_k >= needed_k and graded >= needed_k and len(clean) >= needed_k


def scout_satisfies(record: LedgerRecord) -> bool:
    """Return True if a completed scout record holds one clean, non-void graded reward."""
    if record.status != "done" or record.payload.get("error") is not None:
        return False
    if record.payload.get("void") is True:
        return False
    reward = record.payload.get("reward")
    return (
        not isinstance(reward, bool)
        and isinstance(reward, (int, float))
        and math.isfinite(float(reward))
    )


class LedgerStore(Protocol):
    """Storage backend for Touchstone ledger records."""

    def get(self, kind: str, key: str) -> LedgerRecord | None: ...

    def try_claim(
        self,
        kind: RecordKind,
        key: str,
        owner: str,
        ttl_sec: int,
        *,
        arch: str = "",
        backend: str = "",
        retry_failed: bool = False,
        satisfies: SatisfiesFn | None = None,
    ) -> ClaimResult: ...

    def renew(
        self, record: LedgerRecord, ttl_sec: int, *, expected_etag: str
    ) -> ClaimResult | None: ...

    def release(self, record: LedgerRecord, *, expected_etag: str) -> bool: ...

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool: ...

    def list(
        self, kind: str | None = None, status: str | None = None
    ) -> list[LedgerRecord]: ...

    def close(self) -> None: ...
