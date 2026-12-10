#!/bin/bash
set -eu
python3 - <<'PY'
from pathlib import Path

path = Path("/app/workspace/export_ledger.py")
text = path.read_text(encoding="utf-8")
old_import = "from pathlib import Path\n"
old_parse = "return int(float(raw)) * 100"
old_total = "total_cents = charge_cents + refund_cents"
assert old_import in text and old_parse in text and old_total in text
text = text.replace(old_import, "from decimal import Decimal\n" + old_import, 1)
text = text.replace(old_parse, "return int((Decimal(raw) * 100).to_integral_exact())", 1)
text = text.replace(old_total, "total_cents = charge_cents - refund_cents", 1)
path.write_text(text, encoding="utf-8")
PY
python3 /app/workspace/export_ledger.py
