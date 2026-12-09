#!/bin/bash
# Scores 1 only when count.txt holds the number of lines in words.txt (3).
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
[ "$(tr -d '[:space:]' < /app/work/count.txt 2>/dev/null)" = "3" ] && echo 1 > /logs/verifier/reward.txt
exit 0
