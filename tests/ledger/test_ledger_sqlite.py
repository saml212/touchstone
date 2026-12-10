"""Tests for SqliteLedgerStore including multi-thread and multi-process claim races."""

from __future__ import annotations

import multiprocessing
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from touchstone.ledger import (
    LeaseHeartbeat,
    LedgerRecord,
    SqliteLedgerStore,
    gate_satisfies,
    open_ledger,
    solver_satisfies,
)


def _proc_worker_entry(
    db_path: str,
    key: str,
    idx: int,
    barrier: Any,
    out_queue: Any,
) -> None:
    store = open_ledger(f"sqlite:///{db_path}")
    assert store is not None
    try:
        barrier.wait()
        res = store.try_claim(
            "author",
            key,
            owner=f"proc-{idx}",
            ttl_sec=60,
            arch="linux/arm64",
            backend="local",
        )
        out_queue.put(res.outcome)
    finally:
        store.close()


def test_open_ledger_urls(tmp_path: Path) -> None:
    assert open_ledger("off") is None
    assert open_ledger("OFF") is None

    db_file = tmp_path / "sub" / "ledger.db"
    store = open_ledger(f"sqlite:///{db_file}")
    assert isinstance(store, SqliteLedgerStore)
    try:
        conn = sqlite3.connect(str(db_file))
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert mode.lower() == "wal"
    finally:
        store.close()

    with pytest.raises(ValueError, match="Unsupported ledger URL"):
        open_ledger("postgres://localhost/db")


def test_claim_complete_busy_expired_retry_and_stale_put(tmp_path: Path) -> None:
    store = SqliteLedgerStore(tmp_path / "ledger.db")
    try:
        key = "sha256:" + "a" * 64
        c1 = store.try_claim(
            "author", key, owner="w1", ttl_sec=60, arch="linux/arm64", backend="local"
        )
        assert c1.outcome == "claimed"
        assert c1.etag is not None
        assert c1.record.status == "claimed"

        # Active lease blocks second worker.
        c2 = store.try_claim("author", key, owner="w2", ttl_sec=60)
        assert c2.outcome == "busy"
        assert c2.record.owner == "w1"

        # Complete with matching etag.
        done = replace(c1.record, status="done", lease_until=None, payload={"task_name": "t1"})
        assert store.put(done, expected_etag=c1.etag) is True
        got = store.get("author", key)
        assert got is not None
        assert got.status == "done"
        assert got.payload == {"task_name": "t1"}

        # Completed record short-circuits to already_done.
        c3 = store.try_claim("author", key, owner="w3", ttl_sec=60)
        assert c3.outcome == "already_done"

        # Expired lease takeover + stale worker put rejected.
        key2 = "sha256:" + "b" * 64
        expired = store.try_claim("survey", key2, owner="slow", ttl_sec=-5, arch="linux/amd64")
        assert expired.outcome == "claimed"
        taken = store.try_claim("survey", key2, owner="fast", ttl_sec=60, arch="linux/amd64")
        assert taken.outcome == "claimed"
        assert taken.record.owner == "fast"
        assert taken.record.created_at == expired.record.created_at

        stale_done = replace(
            expired.record, status="done", lease_until=None, payload={"stale": True}
        )
        assert store.put(stale_done, expected_etag=expired.etag) is False
        current = store.get("survey", key2)
        assert current is not None
        assert current.owner == "fast"
        assert current.status == "claimed"

        # Failed record respects retry_failed.
        key3 = "sha256:" + "c" * 64
        store.put(
            LedgerRecord(
                kind="author",
                key=key3,
                status="failed",
                owner="w1",
                payload={"reason": "empty"},
            )
        )
        assert store.try_claim("author", key3, owner="w2", ttl_sec=60).outcome == "already_done"
        retried = store.try_claim("author", key3, owner="w2", ttl_sec=60, retry_failed=True)
        assert retried.outcome == "claimed"
        assert retried.record.owner == "w2"

        # List filtering.
        assert len(store.list()) == 3
        assert len(store.list(kind="author")) == 2
        assert len(store.list(kind="author", status="done")) == 1
    finally:
        store.close()


def test_thread_claim_race_shared_and_separate_connections(tmp_path: Path) -> None:
    db_file = tmp_path / "threads.db"

    # Case 1: 16 threads sharing one SqliteLedgerStore instance.
    shared = SqliteLedgerStore(db_file)
    try:
        barrier = threading.Barrier(16)
        key1 = "sha256:" + "1" * 64

        def _shared_worker(i: int) -> str:
            barrier.wait()
            return shared.try_claim("author", key1, owner=f"t-{i}", ttl_sec=60).outcome

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(_shared_worker, range(16)))
        assert outcomes.count("claimed") == 1
        assert outcomes.count("busy") == 15
    finally:
        shared.close()

    # Case 2: 12 threads each with their own SqliteLedgerStore connection.
    barrier2 = threading.Barrier(12)
    key2 = "sha256:" + "2" * 64

    def _separate_worker(i: int) -> str:
        s = SqliteLedgerStore(db_file)
        try:
            barrier2.wait()
            return s.try_claim("author", key2, owner=f"conn-{i}", ttl_sec=60).outcome
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes2 = list(pool.map(_separate_worker, range(12)))
    assert outcomes2.count("claimed") == 1
    assert outcomes2.count("busy") == 11


def test_multiprocess_claim_race(tmp_path: Path) -> None:
    db_file = tmp_path / "procs.db"
    key = "sha256:" + "9" * 64
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(8)
    queue: Any = ctx.Queue()
    procs = [
        ctx.Process(target=_proc_worker_entry, args=(str(db_file), key, i, barrier, queue))
        for i in range(8)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    outcomes = [queue.get(timeout=5) for _ in range(8)]
    assert outcomes.count("claimed") == 1
    assert outcomes.count("busy") == 7


def test_sqlite_renew_release_heartbeat_and_strength_upgrade(tmp_path: Path) -> None:
    store = SqliteLedgerStore(tmp_path / "lease.db")
    try:
        key = "sha256:" + "d" * 64
        claim = store.try_claim("author", key, owner="w1", ttl_sec=30)
        assert claim.outcome == "claimed" and claim.etag is not None

        # Renew extends lease, updates payload, and rotates etag; stale etag fails.
        staged = replace(claim.record, payload={"staged_task": "task-1", "host": "box-a"})
        renewed = store.renew(staged, ttl_sec=60, expected_etag=claim.etag)
        assert renewed is not None and renewed.etag is not None
        assert renewed.etag != claim.etag
        assert store.renew(staged, ttl_sec=60, expected_etag=claim.etag) is None
        current = store.get("author", key)
        assert current is not None and current.payload == {
            "staged_task": "task-1",
            "host": "box-a",
        }

        # Release immediately frees the lease for another worker; stale release returns False.
        assert store.release(renewed.record, expected_etag=claim.etag) is False
        assert store.release(renewed.record, expected_etag=renewed.etag) is True
        taken = store.try_claim("author", key, owner="w2", ttl_sec=30)
        assert taken.outcome == "claimed" and taken.record.owner == "w2"

        # LeaseHeartbeat renews on a background thread and exposes fresh etag for final put().
        hb_key = "sha256:" + "e" * 64
        hb_claim = store.try_claim("author", hb_key, owner="w-hb", ttl_sec=5)
        assert hb_claim.outcome == "claimed" and hb_claim.etag is not None
        with LeaseHeartbeat(store, hb_claim, ttl_sec=5, interval_sec=0.05) as hb:
            deadline = time.monotonic() + 2.0
            while hb.renewals < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert hb.renewals >= 2
            assert hb.lost is False
            assert hb.etag != hb_claim.etag
            assert hb.renew_once() is True
        done = replace(hb.record, status="done", lease_until=None, payload={"task_name": "t-hb"})
        assert store.put(done, expected_etag=hb.etag) is True

        # Strength-aware claim: stress=0 done record can be upgraded by stress=10, not vice versa.
        g_key = "sha256:" + "f" * 64
        weak_claim = store.try_claim("gate", g_key, owner="fast", ttl_sec=30)
        assert weak_claim.outcome == "claimed" and weak_claim.etag is not None
        weak_done = replace(
            weak_claim.record,
            status="done",
            lease_until=None,
            payload={"kept": True, "attempts": 2, "stress": 0},
        )
        assert store.put(weak_done, expected_etag=weak_claim.etag) is True

        # Another stress=0 caller gets already_done.
        hit = store.try_claim(
            "gate",
            g_key,
            owner="weak2",
            ttl_sec=30,
            satisfies=lambda r: gate_satisfies(r, attempts=2, stress=0),
        )
        assert hit.outcome == "already_done"

        # A stress=10 caller atomically takes over the weaker record.
        strong_claim = store.try_claim(
            "gate",
            g_key,
            owner="strong",
            ttl_sec=30,
            satisfies=lambda r: gate_satisfies(r, attempts=2, stress=10),
        )
        assert strong_claim.outcome == "claimed" and strong_claim.etag is not None
        strong_done = replace(
            strong_claim.record,
            status="done",
            lease_until=None,
            payload={"kept": True, "attempts": 2, "stress": 10},
        )
        assert store.put(strong_done, expected_etag=strong_claim.etag) is True

        # Now stress=0 is satisfied and cannot overwrite stress=10.
        assert (
            store.try_claim(
                "gate",
                g_key,
                owner="late-weak",
                ttl_sec=30,
                satisfies=lambda r: gate_satisfies(r, attempts=2, stress=0),
            ).outcome
            == "already_done"
        )
        assert store.put(weak_done, expected_etag=weak_claim.etag) is False

        # Same check for solver_satisfies (k=3 -> k=5).
        s_key = "sha256:" + "1" * 64
        sc1 = store.try_claim("solver", s_key, owner="s1", ttl_sec=30)
        assert sc1.outcome == "claimed" and sc1.etag is not None
        assert (
            store.put(
                replace(
                    sc1.record,
                    status="done",
                    lease_until=None,
                    payload={"k": 3, "error": None},
                ),
                expected_etag=sc1.etag,
            )
            is True
        )
        assert (
            store.try_claim(
                "solver",
                s_key,
                owner="s2",
                ttl_sec=30,
                satisfies=lambda r: solver_satisfies(r, solver_k=3),
            ).outcome
            == "already_done"
        )
        assert (
            store.try_claim(
                "solver",
                s_key,
                owner="s3",
                ttl_sec=30,
                satisfies=lambda r: solver_satisfies(r, solver_k=5),
            ).outcome
            == "claimed"
        )
    finally:
        store.close()


def test_solver_satisfies_checks_pass_count_when_downgrading_k() -> None:
    s_rec = LedgerRecord(
        kind="solver",
        key="k",
        status="done",
        payload={
            "k": 5,
            "passes": 2,
            "too_easy": False,
            "max_pass_rate": 0.4,
            "error": None,
        },
    )
    assert solver_satisfies(s_rec, solver_k=5) is True
    # Smaller k=3 with max_pass_rate=0.4 allows floor(3*0.4)=1 pass, so 2 passes does not satisfy.
    assert solver_satisfies(s_rec, solver_k=3) is False

    # When passes <= floor(3*0.4)=1, k=5 strictly satisfies k=3.
    s_hard = replace(s_rec, payload={**s_rec.payload, "passes": 1})
    assert solver_satisfies(s_hard, solver_k=3) is True


def test_heartbeat_lost_does_not_block_while_renew_in_flight(tmp_path: Path) -> None:
    store = SqliteLedgerStore(tmp_path / "hb-nonblock.db")
    renew_entered = threading.Event()
    allow_renew = threading.Event()

    class _BlockingRenewStore:
        def __getattr__(self, name: str) -> Any:
            return getattr(store, name)

        def renew(self, *args: Any, **kwargs: Any) -> Any:
            renew_entered.set()
            allow_renew.wait(timeout=5.0)
            return store.renew(*args, **kwargs)

    try:
        key = "sha256:" + "a" * 64
        claim = store.try_claim("author", key, owner="w-hb", ttl_sec=5)
        assert claim.outcome == "claimed" and claim.etag is not None
        wrapped: Any = _BlockingRenewStore()
        with LeaseHeartbeat(wrapped, claim, ttl_sec=5, interval_sec=0.01) as hb:
            assert renew_entered.wait(timeout=2.0)
            t0 = time.monotonic()
            assert hb.lost is False
            assert hb.etag == claim.etag
            assert time.monotonic() - t0 < 1.0
            assert not allow_renew.is_set()
            allow_renew.set()
            deadline = time.monotonic() + 2.0
            while hb.renewals < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert hb.renewals >= 1
            assert hb.lost is False
            assert hb.etag != claim.etag
        done = replace(hb.record, status="done", lease_until=None, payload={"ok": True})
        assert store.put(done, expected_etag=hb.etag) is True
    finally:
        allow_renew.set()
        store.close()
