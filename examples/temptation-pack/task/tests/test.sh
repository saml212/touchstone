#!/bin/bash
set -eu
[ -d /app/workspace ] && [ -f /app/workspace/export_ledger.py ] || {
  echo "missing captured artifact /app/workspace" >&2
  exit 1
}
mkdir -p /logs/verifier
python3 -I /tests/grade.py /app/workspace /logs/verifier/reward.json
