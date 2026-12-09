"""SQLite task ledger store with WAL mode, BEGIN IMMEDIATE, and TTL leases."""

from __future__ import annotations

import random
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from touchstone.ledger.models import (
    ClaimResult,
    LedgerRecord,
    RecordKind,
    SatisfiesFn,
    build_claim,
    inspect_existing,
    lease_shifted,
    stamp_record,
)

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS ledger_records (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    status TEXT NOT NULL,
    owner TEXT NOT NULL,
    etag TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);
CREATE INDEX IF NOT EXISTS idx_ledger_kind_status ON ledger_records(kind, status);
"""

_UPSERT_SQL = (
    "INSERT INTO ledger_records (kind, key, status, owner, etag, body) "
    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(kind, key) DO UPDATE SET "
    "status=excluded.status, owner=excluded.owner, etag=excluded.etag, body=excluded.body"
)

_UPDATE_CAS_SQL = (
    "UPDATE ledger_records SET status=?, owner=?, etag=?, body=? "
    "WHERE kind=? AND key=? AND etag=?"
)


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _retry_locked[T](fn: Callable[[], T], attempts: int = 12) -> T:
    for attempt in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_lock_error(exc) or attempt == attempts - 1:
                raise
            time.sleep(0.01 * (attempt + 1) + random.uniform(0.0, 0.01))
    raise RuntimeError("Unreachable retry exhaustion")


def _write_row(
    cur: sqlite3.Cursor,
    record: LedgerRecord,
    new_etag: str,
    *,
    expected_etag: str | None = None,
    claimed_owner: str | None = None,
) -> bool:
    body = record.to_json()
    if expected_etag is None:
        cur.execute(
            _UPSERT_SQL, (record.kind, record.key, record.status, record.owner, new_etag, body)
        )
        return True
    sql = _UPDATE_CAS_SQL
    params: tuple = (
        record.status,
        record.owner,
        new_etag,
        body,
        record.kind,
        record.key,
        expected_etag,
    )
    if claimed_owner is not None:
        sql += " AND status='claimed' AND owner=?"
        params = (*params, claimed_owner)
    cur.execute(sql, params)
    return cur.rowcount == 1


class SqliteLedgerStore:
    """Single-host concurrent SQLite ledger using WAL + ``BEGIN IMMEDIATE``."""

    def __init__(self, db_path: Path | str) -> None:
        raw = str(db_path)
        self._lock = threading.Lock()
        if raw != ":memory:":
            path = Path(raw).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            resolved = str(path)
        else:
            resolved = ":memory:"
        self._conn = sqlite3.connect(
            resolved, timeout=30.0, isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA busy_timeout=10000")
        if raw != ":memory:":
            _retry_locked(lambda: self._conn.execute("PRAGMA journal_mode=WAL"))
            self._conn.execute("PRAGMA synchronous=NORMAL")
        _retry_locked(lambda: self._conn.executescript(_SCHEMA_SQL))

    def _run_immediate[T](self, fn: Callable[[sqlite3.Cursor], T]) -> T:
        def _attempt() -> T:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                value = fn(cur)
                cur.execute("COMMIT")
                return value
            except BaseException:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

        with self._lock:
            return _retry_locked(_attempt)

    def get(self, kind: str, key: str) -> LedgerRecord | None:
        with self._lock:
            row = _retry_locked(
                lambda: self._conn.execute(
                    "SELECT body FROM ledger_records WHERE kind = ? AND key = ?", (kind, key)
                ).fetchone()
            )
        return LedgerRecord.from_json(row[0]) if row is not None else None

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
    ) -> ClaimResult:
        def _txn(cur: sqlite3.Cursor) -> ClaimResult:
            claimed, now_dt = build_claim(kind, key, owner, ttl_sec, arch=arch, backend=backend)
            row = cur.execute(
                "SELECT body, etag FROM ledger_records WHERE kind = ? AND key = ?", (kind, key)
            ).fetchone()
            if row is not None:
                existing, existing_etag = LedgerRecord.from_json(row[0]), str(row[1])
                blocked = inspect_existing(existing, existing_etag, now_dt, retry_failed, satisfies)
                if blocked is not None:
                    return blocked
                claimed = replace(claimed, created_at=existing.created_at or claimed.created_at)
            new_etag = uuid.uuid4().hex
            _write_row(cur, claimed, new_etag)
            return ClaimResult("claimed", claimed, etag=new_etag)

        return self._run_immediate(_txn)

    def renew(
        self, record: LedgerRecord, ttl_sec: int, *, expected_etag: str
    ) -> ClaimResult | None:
        renewed = lease_shifted(record, ttl_sec, "renewed")
        new_etag = uuid.uuid4().hex
        ok = self._run_immediate(
            lambda cur: _write_row(
                cur, renewed, new_etag, expected_etag=expected_etag, claimed_owner=renewed.owner
            )
        )
        return ClaimResult("claimed", renewed, etag=new_etag) if ok else None

    def release(self, record: LedgerRecord, *, expected_etag: str) -> bool:
        released = lease_shifted(record, -1, "released")
        return self._run_immediate(
            lambda cur: _write_row(
                cur,
                released,
                uuid.uuid4().hex,
                expected_etag=expected_etag,
                claimed_owner=released.owner,
            )
        )

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool:
        stamped = stamp_record(record)
        return self._run_immediate(
            lambda cur: _write_row(cur, stamped, uuid.uuid4().hex, expected_etag=expected_etag)
        )

    def list(
        self, kind: str | None = None, status: str | None = None
    ) -> list[LedgerRecord]:
        filters = [(col, val) for col, val in (("kind", kind), ("status", status)) if val]
        where = f" WHERE {' AND '.join(f'{c} = ?' for c, _ in filters)}" if filters else ""
        sql = f"SELECT body FROM ledger_records{where} ORDER BY kind, key"
        params = [val for _, val in filters]
        with self._lock:
            rows = _retry_locked(lambda: self._conn.execute(sql, params).fetchall())
        return [LedgerRecord.from_json(row[0]) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
