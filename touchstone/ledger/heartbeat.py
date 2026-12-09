"""Background lease heartbeat for long-running claimed ledger work items."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import TracebackType
from typing import Any

from touchstone.ledger.models import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    LedgerRecord,
    LedgerStore,
    RecordStatus,
)


class LeaseHeartbeat:
    """Periodically renews a claimed ledger lease on a daemon thread."""

    def __init__(
        self,
        store: LedgerStore,
        claim: ClaimResult,
        *,
        ttl_sec: int = DEFAULT_LEASE_TTL_SEC,
        interval_sec: float | None = None,
    ) -> None:
        if claim.outcome != "claimed" or not claim.etag:
            raise ValueError("LeaseHeartbeat requires a successful ClaimResult with an etag")
        resolved_interval = max(1.0, ttl_sec / 3.0) if interval_sec is None else interval_sec
        if ttl_sec <= 0 or resolved_interval <= 0:
            raise ValueError("LeaseHeartbeat ttl_sec and interval_sec must be > 0")
        self._store = store
        self._ttl_sec = ttl_sec
        self._interval_sec = resolved_interval
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._record: LedgerRecord = claim.record
        self._etag: str = claim.etag
        self._lost = False
        self._closed = False
        self._renewals = 0
        self._thread: threading.Thread | None = None

    @property
    def etag(self) -> str:
        with self._lock:
            return self._etag

    @property
    def record(self) -> LedgerRecord:
        with self._lock:
            return self._record

    @property
    def lost(self) -> bool:
        with self._lock:
            return self._lost

    @property
    def renewals(self) -> int:
        with self._lock:
            return self._renewals

    def renew_once(self) -> bool:
        """Attempt one CAS lease renewal; returns False if the lease was lost."""
        with self._lock:
            if self._lost:
                return False
            renewed = self._store.renew(self._record, self._ttl_sec, expected_etag=self._etag)
            if renewed is None or not renewed.etag:
                self._lost = True
                return False
            self._record, self._etag = renewed.record, renewed.etag
            self._renewals += 1
            return True

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._interval_sec):
            try:
                if not self.renew_once():
                    return
            except Exception:
                continue

    def start(self) -> LeaseHeartbeat:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"touchstone-lease-{self._record.kind}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def commit(self, status: RecordStatus, payload: dict[str, Any]) -> bool:
        """Stop renewing and CAS-commit a terminal record once (idempotent)."""
        self.stop()
        if self._closed or self.lost:
            return False
        self._closed = True
        terminal = replace(
            self.record, status=status, lease_until=None, payload=dict(payload), updated_at=""
        )
        return self._store.put(terminal, expected_etag=self.etag)

    def release(self) -> None:
        """Stop renewing and best-effort CAS-release the lease once (idempotent)."""
        self.stop()
        if self._closed or self.lost:
            return
        self._closed = True
        try:
            self._store.release(self.record, expected_etag=self.etag)
        except Exception:
            pass

    def __enter__(self) -> LeaseHeartbeat:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()


def commit_claim(
    store: LedgerStore,
    heartbeat: LeaseHeartbeat,
    *,
    status: RecordStatus,
    payload: dict[str, Any],
) -> bool:
    """Stop ``heartbeat`` and CAS-commit a terminal record if the lease is still held."""
    del store
    return heartbeat.commit(status, payload)


def release_claim(store: LedgerStore, heartbeat: LeaseHeartbeat) -> None:
    """Stop ``heartbeat`` and best-effort CAS-release the lease after an error."""
    del store
    heartbeat.release()
