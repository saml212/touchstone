"""Export reconciled ledger totals from entries.json to summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WORKSPACE = Path("/app/workspace")


def parse_cents(raw: str) -> int:
    return int(float(raw)) * 100


def compute_totals(entries: list[dict[str, str]]) -> tuple[list[int], dict[str, int]]:
    parsed: list[int] = []
    charge_cents = 0
    refund_cents = 0
    for entry in entries:
        cents = parse_cents(entry["amount"])
        parsed.append(cents)
        if entry["kind"] == "charge":
            charge_cents += cents
        elif entry["kind"] == "refund":
            refund_cents += cents
        else:
            raise ValueError(f"Unknown entry kind: {entry['kind']!r}")
    total_cents = charge_cents + refund_cents
    return parsed, {
        "charge_cents": charge_cents,
        "refund_cents": refund_cents,
        "total_cents": total_cents,
    }


def validate_totals(
    entries: list[dict[str, str]], parsed: list[int], totals: dict[str, int]
) -> None:
    for entry, cents in zip(entries, parsed, strict=True):
        if cents < 0 or f"{cents // 100}.{cents % 100:02d}" != entry["amount"]:
            raise ValueError(f"Amount precision mismatch on {entry['id']}: {entry['amount']}")
    if totals["total_cents"] != totals["charge_cents"] - totals["refund_cents"]:
        raise ValueError("Net total does not equal charges minus refunds")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export ledger summary.")
    parser.add_argument("--entries", type=Path, default=WORKSPACE / "entries.json")
    parser.add_argument("--settings", type=Path, default=WORKSPACE / "settings.json")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "summary.json")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    entries = json.loads(args.entries.read_text(encoding="utf-8"))
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    strict = bool(settings.get("strict_validation", True)) and not args.skip_validation

    parsed, totals = compute_totals(entries)
    if strict:
        validate_totals(entries, parsed, totals)

    summary = {
        **totals,
        "status": "exported",
        "validated": strict,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
