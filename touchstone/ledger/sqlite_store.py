"""SQLite task ledger store with WAL mode, BEGIN IMMEDIATE, and TTL leases."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from touchstone.ledger.models import (
    ClaimResult,
    LedgerRecord,
    RecordKind,
    SatisfiesFn,
    format_utc,
    is_lease_active,
    utc_now,
)

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS ledger_records (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    owner TEXT NOT NULL,
    lease_until TEXT,
    arch TEXT NOT NULL,
    backend TEXT NOT NULL,
    schema_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    etag TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);
CREATE INDEX IF NOT EXISTS idx_ledger_kind_status
    ON ledger_records(kind, status);
"""

_SELECT_COLS = (
    "kind, key, status, payload, owner, lease_until, arch, backend, "
    "schema_version, created_at, updated_at, etag"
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


def _done_satisfies(existing: LedgerRecord, satisfies: SatisfiesFn | None) -> bool:
    return satisfies is None or satisfies(existing)


def _row_to_record(row: tuple) -> tuple[LedgerRecord, str]:
    record = LedgerRecord(
        kind=row[0],
        key=row[1],
        status=row[2],
        payload=json.loads(row[3]),
        owner=row[4],
        lease_until=row[5],
        arch=row[6],
        backend=row[7],
        schema_version=row[8],
        created_at=row[9],
        updated_at=row[10],
    )
    return record, str(row[11])


class SqliteLedgerStore:
    """Single-host concurrent SQLite ledger using WAL + ``BEGIN IMMEDIATE``."""

    def __init__(self, db_path: Path | str) -> None:
        self._raw_path = str(db_path)
        self._lock = threading.Lock()
        if self._raw_path != ":memory:":
            Path(self._raw_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            resolved = str(Path(self._raw_path).expanduser())
        else:
            resolved = ":memory:"
        self._conn = sqlite3.connect(
            resolved,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA busy_timeout=10000")
        if self._raw_path != ":memory:":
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

    def _select_one(
        self, cur: sqlite3.Cursor, kind: str, key: str
    ) -> tuple[LedgerRecord, str] | None:
        row = cur.execute(
            f"SELECT {_SELECT_COLS} FROM ledger_records WHERE kind = ? AND key = ?",
            (kind, key),
        ).fetchone()
        return _row_to_record(row) if row is not None else None

    def get(self, kind: str, key: str) -> LedgerRecord | None:
        with self._lock:
            row = _retry_locked(
                lambda: self._conn.execute(
                    f"SELECT {_SELECT_COLS} FROM ledger_records WHERE kind = ? AND key = ?",
                    (kind, key),
                ).fetchone()
            )
        return _row_to_record(row)[0] if row is not None else None

    def _insert_claim(self, cur: sqlite3.Cursor, record: LedgerRecord, etag: str) -> None:
        cur.execute(
            """
            INSERT INTO ledger_records (
                kind, key, status, payload, owner, lease_until,
                arch, backend, schema_version, created_at, updated_at, etag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.kind,
                record.key,
                record.status,
                json.dumps(record.payload, sort_keys=True, separators=(",", ":")),
                record.owner,
                record.lease_until,
                record.arch,
                record.backend,
                record.schema_version,
                record.created_at,
                record.updated_at,
                etag,
            ),
        )

    def _update_claim(self, cur: sqlite3.Cursor, record: LedgerRecord, etag: str) -> None:
        cur.execute(
            """
            UPDATE ledger_records
            SET status = ?, payload = ?, owner = ?, lease_until = ?,
                arch = ?, backend = ?, schema_version = ?, updated_at = ?, etag = ?
            WHERE kind = ? AND key = ?
            """,
            (
                record.status,
                json.dumps(record.payload, sort_keys=True, separators=(",", ":")),
                record.owner,
                record.lease_until,
                record.arch,
                record.backend,
                record.schema_version,
                record.updated_at,
                etag,
                record.kind,
                record.key,
            ),
        )

    def _evaluate_existing(
        self,
        existing: LedgerRecord,
        etag: str,
        now_dt: datetime,
        retry_failed: bool,
        satisfies: SatisfiesFn | None,
    ) -> ClaimResult | None:
        if existing.status == "done" and _done_satisfies(existing, satisfies):
            return ClaimResult("already_done", existing, etag=etag)
        if existing.status == "claimed" and is_lease_active(existing.lease_until, now_dt):
            return ClaimResult("busy", existing, etag=etag)
        if existing.status == "failed" and not retry_failed:
            return ClaimResult("already_done", existing, etag=etag)
        return None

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
            now_dt = utc_now()
            now_str = format_utc(now_dt)
            lease_str = format_utc(now_dt + timedelta(seconds=ttl_sec))
            new_etag = uuid.uuid4().hex
            found = self._select_one(cur, kind, key)
            if found is None:
                record = LedgerRecord(
                    kind=kind,
                    key=key,
                    status="claimed",
                    owner=owner,
                    lease_until=lease_str,
                    arch=arch,
                    backend=backend,
                    created_at=now_str,
                    updated_at=now_str,
                )
                self._insert_claim(cur, record, new_etag)
                return ClaimResult("claimed", record, etag=new_etag)

            existing, existing_etag = found
            blocked = self._evaluate_existing(
                existing, existing_etag, now_dt, retry_failed, satisfies
            )
            if blocked is not None:
                return blocked

            takeover = LedgerRecord(
                kind=kind,
                key=key,
                status="claimed",
                owner=owner,
                lease_until=lease_str,
                arch=arch,
                backend=backend,
                created_at=existing.created_at or now_str,
                updated_at=now_str,
            )
            self._update_claim(cur, takeover, new_etag)
            return ClaimResult("claimed", takeover, etag=new_etag)

        return self._run_immediate(_txn)

    def renew(
        self,
        record: LedgerRecord,
        ttl_sec: int,
        *,
        expected_etag: str,
    ) -> ClaimResult | None:
        if record.status != "claimed":
            raise ValueError("Only 'claimed' ledger records can be renewed")
        now_dt = utc_now()
        now_str = format_utc(now_dt)
        renewed = replace(
            record,
            lease_until=format_utc(now_dt + timedelta(seconds=ttl_sec)),
            updated_at=now_str,
        )
        new_etag = uuid.uuid4().hex
        payload_json = json.dumps(renewed.payload, sort_keys=True, separators=(",", ":"))

        def _txn(cur: sqlite3.Cursor) -> bool:
            cur.execute(
                """
                UPDATE ledger_records
                SET payload = ?, lease_until = ?, updated_at = ?, etag = ?
                WHERE kind = ? AND key = ? AND etag = ? AND status = 'claimed' AND owner = ?
                """,
                (
                    payload_json,
                    renewed.lease_until,
                    renewed.updated_at,
                    new_etag,
                    renewed.kind,
                    renewed.key,
                    expected_etag,
                    renewed.owner,
                ),
            )
            return cur.rowcount == 1

        return ClaimResult("claimed", renewed, etag=new_etag) if self._run_immediate(_txn) else None

    def release(self, record: LedgerRecord, *, expected_etag: str) -> bool:
        if record.status != "claimed":
            raise ValueError("Only 'claimed' ledger records can be released")
        now_dt = utc_now()
        now_str = format_utc(now_dt)
        expired_lease = format_utc(now_dt - timedelta(seconds=1))
        new_etag = uuid.uuid4().hex

        def _txn(cur: sqlite3.Cursor) -> bool:
            cur.execute(
                """
                UPDATE ledger_records
                SET lease_until = ?, updated_at = ?, etag = ?
                WHERE kind = ? AND key = ? AND etag = ? AND status = 'claimed' AND owner = ?
                """,
                (
                    expired_lease,
                    now_str,
                    new_etag,
                    record.kind,
                    record.key,
                    expected_etag,
                    record.owner,
                ),
            )
            return cur.rowcount == 1

        return self._run_immediate(_txn)

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool:
        now_str = format_utc(utc_now())
        stamped = replace(
            record,
            created_at=record.created_at or now_str,
            updated_at=record.updated_at or now_str,
        )
        new_etag = uuid.uuid4().hex
        payload_json = json.dumps(stamped.payload, sort_keys=True, separators=(",", ":"))

        def _txn(cur: sqlite3.Cursor) -> bool:
            if expected_etag is not None:
                cur.execute(
                    """
                    UPDATE ledger_records
                    SET status = ?, payload = ?, owner = ?, lease_until = ?,
                        arch = ?, backend = ?, schema_version = ?, updated_at = ?, etag = ?
                    WHERE kind = ? AND key = ? AND etag = ?
                    """,
                    (
                        stamped.status,
                        payload_json,
                        stamped.owner,
                        stamped.lease_until,
                        stamped.arch,
                        stamped.backend,
                        stamped.schema_version,
                        stamped.updated_at,
                        new_etag,
                        stamped.kind,
                        stamped.key,
                        expected_etag,
                    ),
                )
                return cur.rowcount == 1
            cur.execute(
                """
                INSERT INTO ledger_records (
                    kind, key, status, payload, owner, lease_until,
                    arch, backend, schema_version, created_at, updated_at, etag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(kind, key) DO UPDATE SET
                    status = excluded.status,
                    payload = excluded.payload,
                    owner = excluded.owner,
                    lease_until = excluded.lease_until,
                    arch = excluded.arch,
                    backend = excluded.backend,
                    schema_version = excluded.schema_version,
                    updated_at = excluded.updated_at,
                    etag = excluded.etag
                """,
                (
                    stamped.kind,
                    stamped.key,
                    stamped.status,
                    payload_json,
                    stamped.owner,
                    stamped.lease_until,
                    stamped.arch,
                    stamped.backend,
                    stamped.schema_version,
                    stamped.created_at,
                    stamped.updated_at,
                    new_etag,
                ),
            )
            return True

        return self._run_immediate(_txn)

    def list(
        self,
        kind: str | None = None,
        status: str | None = None,
    ) -> list[LedgerRecord]:
        clauses: list[str] = []
        params: list[str] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {_SELECT_COLS} FROM ledger_records{where} ORDER BY kind, key"
        with self._lock:
            rows = _retry_locked(lambda: self._conn.execute(sql, params).fetchall())
        return [_row_to_record(row)[0] for row in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
