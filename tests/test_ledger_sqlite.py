"""Tests for SqliteLedgerStore including multi-thread and multi-process claim races."""

from __future__ import annotations

import multiprocessing
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from touchstone.ledger import LedgerRecord, SqliteLedgerStore, open_ledger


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
