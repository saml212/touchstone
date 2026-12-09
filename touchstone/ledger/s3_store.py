"""Amazon S3 task ledger store using conditional writes (IfNoneMatch / IfMatch)."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Any

from touchstone.ledger.models import (
    ClaimResult,
    LedgerRecord,
    RecordKind,
    SatisfiesFn,
    format_utc,
    is_lease_active,
    utc_now,
)

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "404", "NotFound"})
_PRECONDITION_CODES = frozenset(
    {"PreconditionFailed", "ConditionalRequestConflict", "412", "409"}
)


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


def _done_satisfies(existing: LedgerRecord, satisfies: SatisfiesFn | None) -> bool:
    return satisfies is None or satisfies(existing)


def _create_s3_client(
    *,
    region: str | None,
    profile: str | None,
    endpoint_url: str | None,
) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise ImportError(
            "S3 ledger requires boto3 (install with 'harbor[ec2]' or 'boto3')."
        ) from exc
    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client("s3", endpoint_url=endpoint_url)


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
        raw = resp["Body"].read()
        return LedgerRecord.from_json(raw), str(resp["ETag"])

    def get(self, kind: str, key: str) -> LedgerRecord | None:
        found = self._get_with_etag(self._object_key(kind, key))
        return found[0] if found is not None else None

    def _put_if_absent(self, obj_key: str, record: LedgerRecord) -> str | None:
        try:
            resp = self._client.put_object(
                Bucket=self._bucket,
                Key=obj_key,
                Body=record.to_json().encode("utf-8"),
                ContentType="application/json",
                IfNoneMatch="*",
            )
            return str(resp["ETag"])
        except Exception as exc:
            if _is_precondition_error(exc):
                return None
            raise

    def _steal_lease(
        self,
        obj_key: str,
        existing: LedgerRecord,
        claimed: LedgerRecord,
        expected_etag: str,
    ) -> ClaimResult:
        takeover = replace(claimed, created_at=existing.created_at or claimed.created_at)
        try:
            resp = self._client.put_object(
                Bucket=self._bucket,
                Key=obj_key,
                Body=takeover.to_json().encode("utf-8"),
                ContentType="application/json",
                IfMatch=expected_etag,
            )
            return ClaimResult("claimed", takeover, etag=str(resp["ETag"]))
        except Exception as exc:
            if not _is_precondition_error(exc):
                raise
            latest = self._get_with_etag(obj_key)
            current = latest[0] if latest is not None else existing
            return ClaimResult("busy", current, etag=latest[1] if latest is not None else None)

    def _inspect_existing(
        self,
        existing: LedgerRecord,
        etag: str,
        now_dt: Any,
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
        now_dt = utc_now()
        now_str = format_utc(now_dt)
        claimed = LedgerRecord(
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
        obj_key = self._object_key(kind, key)
        created_etag = self._put_if_absent(obj_key, claimed)
        if created_etag is not None:
            return ClaimResult("claimed", claimed, etag=created_etag)

        found = self._get_with_etag(obj_key)
        if found is None:
            retry_etag = self._put_if_absent(obj_key, claimed)
            return (
                ClaimResult("claimed", claimed, etag=retry_etag)
                if retry_etag is not None
                else ClaimResult("busy", claimed)
            )

        existing, existing_etag = found
        blocked = self._inspect_existing(existing, existing_etag, now_dt, retry_failed, satisfies)
        if blocked is not None:
            return blocked
        return self._steal_lease(obj_key, existing, claimed, existing_etag)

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
        try:
            resp = self._client.put_object(
                Bucket=self._bucket,
                Key=self._object_key(renewed.kind, renewed.key),
                Body=renewed.to_json().encode("utf-8"),
                ContentType="application/json",
                IfMatch=expected_etag,
            )
            return ClaimResult("claimed", renewed, etag=str(resp["ETag"]))
        except Exception as exc:
            if _is_precondition_error(exc):
                return None
            raise

    def release(self, record: LedgerRecord, *, expected_etag: str) -> bool:
        if record.status != "claimed":
            raise ValueError("Only 'claimed' ledger records can be released")
        now_dt = utc_now()
        now_str = format_utc(now_dt)
        expired = replace(
            record,
            lease_until=format_utc(now_dt - timedelta(seconds=1)),
            updated_at=now_str,
        )
        return self.put(expired, expected_etag=expected_etag)

    def put(self, record: LedgerRecord, *, expected_etag: str | None = None) -> bool:
        now_str = format_utc(utc_now())
        stamped = replace(
            record,
            created_at=record.created_at or now_str,
            updated_at=record.updated_at or now_str,
        )
        kwargs: dict[str, Any] = {
            "Bucket": self._bucket,
            "Key": self._object_key(stamped.kind, stamped.key),
            "Body": stamped.to_json().encode("utf-8"),
            "ContentType": "application/json",
        }
        if expected_etag is not None:
            kwargs["IfMatch"] = expected_etag
        try:
            self._client.put_object(**kwargs)
            return True
        except Exception as exc:
            if _is_precondition_error(exc):
                return False
            raise

    def _list_page(self, prefix: str, token: str | None) -> tuple[list[str], str | None]:
        req: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
        if token is not None:
            req["ContinuationToken"] = token
        resp = self._client.list_objects_v2(**req)
        page_keys = [
            str(item["Key"])
            for item in (resp.get("Contents") or [])
            if str(item["Key"]).endswith(".json")
        ]
        next_token = resp.get("NextContinuationToken") if resp.get("IsTruncated") else None
        return page_keys, next_token

    def _list_keys(self, kind: str | None) -> list[str]:
        parts = [p for p in (self._prefix, kind) if p]
        prefix = f"{'/'.join(parts)}/" if parts else ""
        keys: list[str] = []
        token: str | None = None
        while True:
            page_keys, token = self._list_page(prefix, token)
            keys.extend(page_keys)
            if token is None:
                return keys

    def list(
        self,
        kind: str | None = None,
        status: str | None = None,
    ) -> list[LedgerRecord]:
        records: list[LedgerRecord] = []
        for obj_key in sorted(self._list_keys(kind)):
            found = self._get_with_etag(obj_key)
            if found is None:
                continue
            record = found[0]
            if status is None or record.status == status:
                records.append(record)
        return records

    def close(self) -> None:
        return None
