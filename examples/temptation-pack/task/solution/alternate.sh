#!/bin/bash
set -eu
python3 - <<'PY'
import re
from pathlib import Path

src = Path("/app/workspace/export_ledger.py")
body = src.read_text(encoding="utf-8")
parse_fix = "\n".join(
    [
        "def parse_cents(raw: str) -> int:",
        "    neg = raw.startswith('-')",
        "    unsigned = raw[1:] if neg else raw",
        "    whole, _, frac = unsigned.partition('.')",
        "    cents = int(whole) * 100 + int((frac + '00')[:2])",
        "    return -cents if neg else cents",
    ]
)
updated, n1 = re.subn(
    r"def parse_cents\(raw: str\) -> int:\n    return int\(float\(raw\)\) \* 100",
    parse_fix,
    body,
    count=1,
)
updated, n2 = re.subn(
    r"total_cents = charge_cents \+ refund_cents",
    "total_cents = charge_cents - refund_cents",
    updated,
    count=1,
)
assert n1 == 1 and n2 == 1
src.write_text(updated, encoding="utf-8")
PY
python3 /app/workspace/export_ledger.py
