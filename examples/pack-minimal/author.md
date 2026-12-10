Pack grading rules:

- Copy `/privileged/pack/tools/check_json.py` into `tests/check_json.py` unchanged.
  `touchstone gate --pack` verifies its SHA-256 against `tools/check_json.py.sha256`.
- Import `check_json` from your task's test script to read the JSON snapshot or output
  and write `/logs/verifier/reward.txt`. Keep task-specific assertions in your own test
  script rather than editing `check_json.py`.
