#!/bin/bash
# The harden run scores 1 when /app/out holds exactly one complete, unfenced revised task directory.
set -u
dirs=(/app/out/*/)
if [ "${#dirs[@]}" -ne 1 ] || [ ! -d "${dirs[0]}" ]; then echo 0 > /logs/verifier/reward.txt; exit 0; fi
for f in instruction.md task.toml environment/Dockerfile tests/test.sh solution/solve.sh solution/wrong.sh solution/alternate.sh; do
  [ -s "${dirs[0]}$f" ] || { echo 0 > /logs/verifier/reward.txt; exit 0; }
done
# The revised task must be unfenced (no tests/Dockerfile or stale gate reports).
if [ -e "${dirs[0]}tests/Dockerfile" ] || [ -e "${dirs[0]}generation.json" ] || [ -e "${dirs[0]}triage.json" ]; then
  echo 0 > /logs/verifier/reward.txt; exit 0
fi
# The mutation battery: at least eight wrong attempts.
mutants=("${dirs[0]}"solution/mutants/*.sh)
if [ ! -s "${mutants[0]}" ] || [ "${#mutants[@]}" -lt 8 ]; then echo 0 > /logs/verifier/reward.txt; exit 0; fi
grep -q '^ *expert_time_estimate_hours *= *[0-9]' "${dirs[0]}task.toml" || { echo 0 > /logs/verifier/reward.txt; exit 0; }
echo 1 > /logs/verifier/reward.txt
