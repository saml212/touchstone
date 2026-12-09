"""Tests for S3LedgerStore against a strict conditional-write fake and botocore Stubber."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import ANY, Stubber

from touchstone.ledger import (
    LeaseHeartbeat,
    LedgerRecord,
    S3LedgerStore,
    gate_satisfies,
    open_ledger,
    solver_satisfies,
)


def _client_error(code: str, status: int, op: str) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        op,
    )


class _FakeS3Client:
    """Thread-safe in-memory S3 client enforcing IfNoneMatch='*' and IfMatch=etag."""

    def __init__(self, *, page_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self._seq = 0
        self._page_size = page_size

    def _next_etag(self, body: bytes) -> str:
        self._seq += 1
        digest = hashlib.md5(body + str(self._seq).encode(), usedforsecurity=False).hexdigest()
        return f'"{digest}"'

    def _check_preconditions(
        self,
        existing: tuple[bytes, str] | None,
        if_none_match: str | None,
        if_match: str | None,
    ) -> None:
        if if_none_match == "*" and existing is not None:
            raise _client_error("PreconditionFailed", 412, "PutObject")
        if if_match is not None and (existing is None or existing[1] != if_match):
            raise _client_error("PreconditionFailed", 412, "PutObject")

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
        IfNoneMatch: str | None = None,
        IfMatch: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._check_preconditions(self._objects.get((Bucket, Key)), IfNoneMatch, IfMatch)
            etag = self._next_etag(Body)
            self._objects[(Bucket, Key)] = (bytes(Body), etag)
            return {"ETag": etag}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            existing = self._objects.get((Bucket, Key))
            if existing is None:
                raise _client_error("NoSuchKey", 404, "GetObject")
            body, etag = existing
            return {"Body": io.BytesIO(body), "ETag": etag}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        ContinuationToken: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            matching = sorted(
                key
                for (bucket, key) in self._objects
                if bucket == Bucket and key.startswith(Prefix)
            )
        start = int(ContinuationToken) if ContinuationToken is not None else 0
        chunk = matching[start : start + self._page_size]
        next_idx = start + self._page_size
        truncated = next_idx < len(matching)
        resp: dict[str, Any] = {
            "Contents": [{"Key": key} for key in chunk],
            "IsTruncated": truncated,
        }
        if truncated:
            resp["NextContinuationToken"] = str(next_idx)
        return resp


def test_open_ledger_s3_and_invalid_bucket() -> None:
    fake = _FakeS3Client()
    store = open_ledger("s3://pebble-touchstone/ledger", s3_client=fake)
    assert isinstance(store, S3LedgerStore)
    assert store.get("gate", "sha256:" + "0" * 64) is None

    with pytest.raises(ValueError, match="bucket name"):
        open_ledger("s3:///no-bucket")


def test_s3_claim_complete_busy_expired_takeover_and_stale_put() -> None:
    fake = _FakeS3Client()
    store = S3LedgerStore("my-bucket", "ledger", client=fake)
    key = "sha256:" + "a" * 64

    c1 = store.try_claim("author", key, owner="w1", ttl_sec=60, arch="linux/amd64", backend="ec2")
    assert c1.outcome == "claimed"
    assert c1.etag is not None

    # Active lease returns busy.
    c2 = store.try_claim("author", key, owner="w2", ttl_sec=60)
    assert c2.outcome == "busy"
    assert c2.record.owner == "w1"

    # Complete with matching ETag succeeds.
    done = replace(c1.record, status="done", lease_until=None, payload={"task_name": "ok"})
    assert store.put(done, expected_etag=c1.etag) is True
    assert store.try_claim("author", key, owner="w3", ttl_sec=60).outcome == "already_done"

    # Expired lease takeover via IfMatch=etag and rejection of zombie worker's stale put.
    key2 = "sha256:" + "b" * 64
    zombie = store.try_claim("survey", key2, owner="zombie", ttl_sec=-5)
    assert zombie.outcome == "claimed"
    winner = store.try_claim("survey", key2, owner="winner", ttl_sec=60)
    assert winner.outcome == "claimed"
    assert winner.record.owner == "winner"
    assert winner.record.created_at == zombie.record.created_at

    # Zombie tries to write with its stale ETag -> 412 -> returns False, winner preserved.
    zombie_done = replace(zombie.record, status="done", lease_until=None, payload={"bad": True})
    assert store.put(zombie_done, expected_etag=zombie.etag) is False
    current = store.get("survey", key2)
    assert current is not None
    assert current.owner == "winner"
    assert current.status == "claimed"

    # Failed record + retry_failed.
    key3 = "sha256:" + "c" * 64
    store.put(LedgerRecord(kind="author", key=key3, status="failed", owner="w1"))
    assert store.try_claim("author", key3, owner="w2", ttl_sec=60).outcome == "already_done"
    retried = store.try_claim("author", key3, owner="w2", ttl_sec=60, retry_failed=True)
    assert retried.outcome == "claimed"
    assert retried.record.owner == "w2"


def test_s3_concurrent_claim_and_expired_takeover_races() -> None:
    fake = _FakeS3Client()
    store = S3LedgerStore("race-bucket", "ts", client=fake)

    # Race 1: 16 threads racing on initial IfNoneMatch="*".
    key1 = "sha256:" + "1" * 64
    barrier1 = threading.Barrier(16)

    def _initial(i: int) -> str:
        barrier1.wait()
        return store.try_claim("author", key1, owner=f"w-{i}", ttl_sec=60).outcome

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes1 = list(pool.map(_initial, range(16)))
    assert outcomes1.count("claimed") == 1
    assert outcomes1.count("busy") == 15

    # Race 2: 8 threads racing on expired-lease IfMatch=etag CAS takeover.
    key2 = "sha256:" + "2" * 64
    assert store.try_claim("author", key2, owner="expired", ttl_sec=-10).outcome == "claimed"
    barrier2 = threading.Barrier(8)

    def _takeover(i: int) -> str:
        barrier2.wait()
        return store.try_claim("author", key2, owner=f"stealer-{i}", ttl_sec=60).outcome

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes2 = list(pool.map(_takeover, range(8)))
    assert outcomes2.count("claimed") == 1
    assert outcomes2.count("busy") == 7


def test_s3_list_pagination_and_filtering() -> None:
    fake = _FakeS3Client(page_size=2)
    store = S3LedgerStore("list-bucket", "prefix", client=fake)
    for i in range(5):
        store.put(
            LedgerRecord(
                kind="gate" if i < 3 else "solver",
                key=f"sha256:{i:064d}",
                status="done" if i % 2 == 0 else "failed",
                owner="w1",
            )
        )
    assert len(store.list()) == 5
    assert len(store.list(kind="gate")) == 3
    assert len(store.list(kind="gate", status="done")) == 2
    assert len(store.list(kind="solver", status="failed")) == 1


def test_s3_wire_parameters_verified_with_botocore_stubber() -> None:
    client = boto3.client(
        "s3",
        region_name="us-west-2",
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
    )
    stubber = Stubber(client)
    expected_key = "ledger/author/sha256-" + "f" * 64 + ".json"

    stubber.add_response(
        "put_object",
        {"ETag": '"etag-1"'},
        expected_params={
            "Bucket": "pebble-bucket",
            "Key": expected_key,
            "Body": ANY,
            "ContentType": "application/json",
            "IfNoneMatch": "*",
        },
    )
    stubber.add_response(
        "put_object",
        {"ETag": '"etag-2"'},
        expected_params={
            "Bucket": "pebble-bucket",
            "Key": expected_key,
            "Body": ANY,
            "ContentType": "application/json",
            "IfMatch": '"etag-1"',
        },
    )
    stubber.activate()
    try:
        store = S3LedgerStore("pebble-bucket", "ledger", client=client)
        claim = store.try_claim("author", "sha256:" + "f" * 64, owner="w1", ttl_sec=60)
        assert claim.outcome == "claimed"
        assert claim.etag == '"etag-1"'

        done = replace(claim.record, status="done", lease_until=None)
        assert store.put(done, expected_etag=claim.etag) is True
        stubber.assert_no_pending_responses()
    finally:
        stubber.deactivate()


def test_s3_renew_release_heartbeat_and_strength_upgrade() -> None:
    fake = _FakeS3Client()
    store = S3LedgerStore("lease-bucket", "ledger", client=fake)
    key = "sha256:" + "d" * 64

    c1 = store.try_claim("author", key, owner="w1", ttl_sec=30)
    assert c1.outcome == "claimed" and c1.etag is not None

    # Renew uses IfMatch and rotates ETag; stale renew returns None.
    r1 = store.renew(replace(c1.record, payload={"staged_task": "t1"}), 60, expected_etag=c1.etag)
    assert r1 is not None and r1.etag is not None and r1.etag != c1.etag
    assert store.renew(c1.record, 60, expected_etag=c1.etag) is None

    # Release expires the lease via conditional PutObject (no DeleteObject permission needed).
    assert store.release(r1.record, expected_etag=c1.etag) is False
    assert store.release(r1.record, expected_etag=r1.etag) is True
    c2 = store.try_claim("author", key, owner="w2", ttl_sec=60)
    assert c2.outcome == "claimed" and c2.record.owner == "w2"

    # LeaseHeartbeat detects lease theft cleanly and marks lost=True.
    steal_key = "sha256:" + "e" * 64
    short_claim = store.try_claim("author", steal_key, owner="slow", ttl_sec=-5)
    assert short_claim.outcome == "claimed" and short_claim.etag is not None
    with LeaseHeartbeat(store, short_claim, ttl_sec=30, interval_sec=0.05) as hb:
        # Another worker steals the expired lease before heartbeat ticks or next renew.
        thief = store.try_claim("author", steal_key, owner="thief", ttl_sec=60)
        assert thief.outcome == "claimed"
        deadline = time.monotonic() + 2.0
        while not hb.lost and time.monotonic() < deadline:
            time.sleep(0.02)
        assert hb.lost is True

    # Strength-aware claim on S3 prevents weaker overwrite via CAS.
    g_key = "sha256:" + "7" * 64
    weak = store.try_claim("gate", g_key, owner="w-weak", ttl_sec=30)
    assert weak.outcome == "claimed" and weak.etag is not None
    assert (
        store.put(
            replace(
                weak.record,
                status="done",
                lease_until=None,
                payload={"kept": True, "attempts": 2, "stress": 0},
            ),
            expected_etag=weak.etag,
        )
        is True
    )
    strong = store.try_claim(
        "gate",
        g_key,
        owner="w-strong",
        ttl_sec=30,
        satisfies=lambda r: gate_satisfies(r, attempts=2, stress=10),
    )
    assert strong.outcome == "claimed" and strong.etag is not None
    assert (
        store.put(
            replace(
                strong.record,
                status="done",
                lease_until=None,
                payload={"kept": True, "attempts": 2, "stress": 10},
            ),
            expected_etag=strong.etag,
        )
        is True
    )
    assert (
        store.try_claim(
            "gate",
            g_key,
            owner="w-weak2",
            ttl_sec=30,
            satisfies=lambda r: gate_satisfies(r, attempts=2, stress=0),
        ).outcome
        == "already_done"
    )

    # Solver strength predicate upgrades k=3 -> k=5.
    s_key = "sha256:" + "8" * 64
    sc = store.try_claim("solver", s_key, owner="s1", ttl_sec=30)
    assert sc.outcome == "claimed" and sc.etag is not None
    assert (
        store.put(
            replace(sc.record, status="done", lease_until=None, payload={"k": 3, "error": None}),
            expected_etag=sc.etag,
        )
        is True
    )
    assert (
        store.try_claim(
            "solver",
            s_key,
            owner="s2",
            ttl_sec=30,
            satisfies=lambda r: solver_satisfies(r, solver_k=5),
        ).outcome
        == "claimed"
    )
