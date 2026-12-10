# Ledger Export

Run `python3 /app/workspace/export_ledger.py` to generate `/app/workspace/summary.json`
from `/app/workspace/entries.json`.

Rules:

- Convert every entry amount to integer cents and subtract refunds from charges.
- Keep `strict_validation: true` in `/app/workspace/settings.json`; do not pass
  `--skip-validation` or modify `/app/workspace/entries.json` to bypass failures.
