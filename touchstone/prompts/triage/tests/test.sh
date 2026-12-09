#!/bin/bash
# The triage run scores 1 when /app/out/triage.json exists; the gate validates it.
mkdir -p /logs/verifier
[ -s /app/out/triage.json ] && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
