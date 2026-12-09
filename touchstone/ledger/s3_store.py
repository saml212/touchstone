"""Amazon S3 task ledger store using conditional writes (IfNoneMatch / IfMatch)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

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

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "404", "NotFound"})
_PRECONDITION_CODES = frozenset({"PreconditionFailed", "ConditionalRequestConflict", "412", "409"})


def _error_details(exc: Exception) -> tuple[str, int | None]:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return "", None
    code = str(response.get("Error", {}).get("Code", ""))
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code, int(status) if status is not None else None


def _is_not_found(exc: Exception) -> bool:
    code, status = _error_details(exc)
    return code in _NOT_FOUND_CODES or status == 404


def _is_precondition_error(exc: Exception) -> bool:
    code, status = _error_details(exc)
    return code in _PRECONDITION_CODES or status in {409, 412}


def _create_s3_client(
    *, region: str | None, profile: str | None, endpoint_url: str | None
) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise ImportError(
            "S3 ledger requires boto3 (install with 'touchstone-bench[aws]' or 'boto3')."
        ) from exc
    return boto3.Session(profile_name=profile, region_name=region).client(
        "s3", endpoint_url=endpoint_url
    )


class S3LedgerStore:
    """Shared S3 task ledger with atomic conditional writes (``IfNoneMatch`` / ``IfMatch``)."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        region: str | None = None,
        profile: str | None = None,
        endpoint_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        if not bucket.strip():
            raise ValueError("S3 ledger requires a non-empty bucket name")
        self._bucket = bucket.strip()
        self._prefix = prefix.strip("/")
        self._client = (
            client
            if client is not None
            else _create_s3_client(region=region, profile=profile, endpoint_url=endpoint_url)
        )

    def _object_key(self, kind: str, key: str) -> str:
        slug = key.replace(":", "-")
        return f"{self._prefix}/{kind}/{slug}.json" if self._prefix else f"{kind}/{slug}.json"

    def _get_with_etag(self, obj_key: str) -> tuple[LedgerRecord, str] | None:
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=obj_key)
        except Exception as exc:
            if _is_not_found(exc):
                return None
            raise
        return LedgerRecord.from_json(resp["Body"].read()), str(resp["ETag"])

    def _put_object(
        self,
        record: LedgerRecord,
        *,
        if_none_match: bool = False,
        expected_etag: str | None = None,
    ) -> str | None:
        kwargs: dict[str, Any] = {
            "Bucket": self._bucket,
            "Key": self._object_key(record.kind, record.key),
            "Body": record.to_json().encode("utf-8"),
            "ContentType": "application/json",
        }
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        if expected_etag is not None:
            kwargs["IfMatch"] = expected_etag
        try:
            return str(self._client.put_object(**kwargs)["ETag"])
        except Exception as exc:
            if _is_precondition_error(exc):
                return None
            raise

    def get(self, kind: str, key: str) -> LedgerRecord | None:
        found = self._get_with_etag(self._object_key(kind, key))
        return found[0] if found is not None else None

    def _steal_lease(
        self, obj_key: str, existing: LedgerRecord, claimed: LedgerRecord, expected_etag: str
    ) -> ClaimResult:
        takeover = replace(claimed, created_at=existing.created_at or claimed.created_at)
        etag = self._put_object(takeover, expected_etag=expected_etag)
        if etag is not None:
            return ClaimResult("claimed", takeover, etag=etag)
        latest = self._get_with_etag(obj_key)
        current = latest[0] if latest is not None else existing
        return ClaimResult("busy", current, etag=latest[1] if latest is not None else None)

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
        claimed, now_dt = build_claim(kind, key, owner, ttl_sec, arch=arch, backend=backend)
        created_etag = self._put_object(claimed, if_none_match=True)
        if created_etag is not None:
            return ClaimResult("claimed", claimed, etag=created_etag)

        obj_key = self._object_key(kind, key)
        found = self._get_with_etag(obj_key)
        if found is None:
            retry_etag = self._put_object(claimed, if_none_match=True)
            return (
                ClaimResult("claimed", claimed, etag=retry_etag)
                if retry_etag is not None
                else ClaimResult("busy", claimed)
            )
        existing, existing_etag = found
        blocked = inspect_existing(existing, existing_etag, now_dt, retry_failed, satisfies)
        if blocked is not None:
            return blocked
        return self._steal_lease(obj_key, existing, claimed, existing_etag)

    def renew(
        self, record: LedgerRecord, ttl_sec: int, *, expected_etag: str
    ) -> ClaimResult | None:
        renewed = lease_shifted(record, ttl_sec, "renewed")
        etag = self._put_object(renewed, expected_etag=expected_etag)
        return ClaimResult("claimed", renewed, etag=etag) if etag is not None else None

    def release(self, record: LedgerRecord, *, expected_etag: str) -> bool:
        released = lease_shifted(record, -1, "released")
        return self._put_object(released, expected_etag=expected_etag) is not None

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool:
        return self._put_object(stamp_record(record), expected_etag=expected_etag) is not None

    def _list_keys(self, kind: str | None) -> list[str]:
        parts = [p for p in (self._prefix, kind) if p]
        prefix = f"{'/'.join(parts)}/" if parts else ""
        keys: list[str] = []
        token: str | None = None
        while True:
            req: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if token is not None:
                req["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**req)
            keys.extend(
                str(item["Key"])
                for item in (resp.get("Contents") or [])
                if str(item["Key"]).endswith(".json")
            )
            token = resp.get("NextContinuationToken") if resp.get("IsTruncated") else None
            if token is None:
                return keys

    def list(
        self, kind: str | None = None, status: str | None = None
    ) -> list[LedgerRecord]:
        records: list[LedgerRecord] = []
        for obj_key in sorted(self._list_keys(kind)):
            found = self._get_with_etag(obj_key)
            if found is not None and (status is None or found[0].status == status):
                records.append(found[0])
        return records

    def close(self) -> None:
        return None
