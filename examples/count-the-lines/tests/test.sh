#!/bin/bash
# Scores 1 only when count.txt holds the number of lines in words.txt (3).
set -eu
[ -d /app/work ] && [ -f /app/work/words.txt ] || {
  echo "missing captured artifact /app/work" >&2
  exit 1
}
mkdir -p /logs/verifier
if [ -f /app/work/count.txt ] && [ "$(tr -d '[:space:]' < /app/work/count.txt)" = "3" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
