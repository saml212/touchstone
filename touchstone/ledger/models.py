"""Data models, lease helpers, and protocol for the Touchstone task ledger."""

from __future__ import annotations

import json
import math
import os
import socket
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

RecordKind = Literal["survey", "author", "gate", "solver"]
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
    ref = utc_now() if now is None else now
    return parse_utc(lease_until) > ref


def make_owner() -> str:
    """Generate a unique worker identifier ``<hostname>:<pid>:<uuid8>``."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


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
        """Serialize record to a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "key": self.key,
            "status": self.status,
            "payload": self.payload,
            "owner": self.owner,
            "lease_until": self.lease_until,
            "arch": self.arch,
            "backend": self.backend,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_json(self) -> str:
        """Serialize record to deterministic JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LedgerRecord:
        """Deserialize a record from a mapping."""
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
        """Deserialize a record from JSON text or UTF-8 bytes."""
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class ClaimResult:
    """Outcome of attempting to claim a ledger work item."""

    outcome: ClaimOutcome
    record: LedgerRecord
    etag: str | None = None


SatisfiesFn = Callable[[LedgerRecord], bool]


def _probe_first_matches(payload: Mapping[str, Any], probe_first: bool | None) -> bool:
    return (
        probe_first is None
        or "probe_first" not in payload
        or bool(payload["probe_first"]) == bool(probe_first)
    )


def gate_satisfies(
    record: LedgerRecord,
    *,
    attempts: int,
    stress: int,
    probe_first: bool | None = None,
) -> bool:
    """Return True if a completed gate record satisfies the requested strength."""
    if record.status != "done" or record.payload.get("kept") is not True:
        return False
    if not _probe_first_matches(record.payload, probe_first):
        return False
    rec_attempts = int(record.payload.get("attempts", 0))
    rec_stress = int(record.payload.get("stress", 0))
    return rec_attempts >= attempts and rec_stress >= stress


def _norm_fast_kill(value: float | None) -> float:
    return float(value) if value else 0.0


def _solver_rate_matches(
    payload: Mapping[str, Any], rec_k: int, solver_k: int, max_pass_rate: float | None
) -> bool:
    if max_pass_rate is None:
        return True
    if "max_pass_rate" in payload and float(payload["max_pass_rate"]) != float(max_pass_rate):
        return False
    if rec_k > solver_k and not payload.get("too_easy"):
        allowed = math.floor(solver_k * max_pass_rate + 1e-12)
        return int(payload.get("passes", 0)) <= allowed
    return True


def _solver_fast_kill_matches(payload: Mapping[str, Any], fast_kill_sec: float | None) -> bool:
    if fast_kill_sec is None or "fast_kill_sec" not in payload:
        return True
    return _norm_fast_kill(payload["fast_kill_sec"]) == _norm_fast_kill(fast_kill_sec)


def solver_satisfies(
    record: LedgerRecord,
    *,
    solver_k: int,
    max_pass_rate: float | None = None,
    fast_kill_sec: float | None = None,
) -> bool:
    """Return True if a completed solver record satisfies the requested ``solver_k`` and
    solver-filter thresholds."""
    if record.status != "done" or record.payload.get("error") is not None:
        return False
    rec_k = int(record.payload.get("k", 0))
    if rec_k < solver_k:
        return False
    return _solver_rate_matches(
        record.payload, rec_k, solver_k, max_pass_rate
    ) and _solver_fast_kill_matches(record.payload, fast_kill_sec)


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
        self,
        record: LedgerRecord,
        ttl_sec: int,
        *,
        expected_etag: str,
    ) -> ClaimResult | None: ...

    def release(
        self,
        record: LedgerRecord,
        *,
        expected_etag: str,
    ) -> bool: ...

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool: ...

    def list(
        self,
        kind: str | None = None,
        status: str | None = None,
    ) -> list[LedgerRecord]: ...

    def close(self) -> None: ...
