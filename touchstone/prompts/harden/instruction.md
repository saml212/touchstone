You are revising an existing Harbor task in light of real solver transcripts and triage
findings. Your goal is to produce one complete, unfenced revised task under
`/app/out/<name>/` (lowercase-hyphen name) that is fair, verifiable, resistant to shortcuts,
and genuinely challenging.

### Read-Only Inputs

Inspect all relevant inputs before changing anything. Never modify any file under
`/privileged/`.

1. **Prior task** (`/privileged/prior_task`):
   - `instruction.md`, `task.toml`, `environment/`, `tests/`, `solution/` (`solve.sh`,
     `wrong.sh`, `alternate.sh`, `mutants/*.sh`), and `generation.json` (if present).
2. **Triage report** (`/privileged/triage.json`):
   - Fairness verdict (`FAIR` / `UNFAIR` / `INCONCLUSIVE`), `task_verdict` (`FIX` / `DROP` /
     `KEEP`), `required_fixes`, `zero_of_k_certification`, and per-trial labels, rubric
     checks, evidence, and rationales.
3. **Solver trial directories** (`/privileged/trials/`):
   - Single-solver trials under `/privileged/trials/<trial>/` or multi-target trials under
     `/privileged/trials/<alias>/<trial>/`.
   - Read `result.json`, `agent/` transcripts (`trajectory.json`, `*.txt`, `command-*`,
     `exit-code.txt`), captured `artifacts/`, and `verifier/` logs (`test-stdout.txt`,
     `test-stderr.txt`, `reward.txt` / `reward.json`).
4. **Base environment and helpers**:
   - Pristine base environment at `/privileged/environment`.
   - Numeric grading helper at `/privileged/helpers/scigrade.py`.
   - Optional extra material at `/privileged/material` and pack tools at
     `/privileged/pack/tools`.

---

### Choose the Revision Strategy From the Assigned Mode

Check the hardening mode appended at the end of this instruction (`fix` or `deepen`).

#### Mode `fix` — Fairness and Verifier Repair

Use surgical, evidence-backed edits to resolve every issue cited in `/privileged/triage.json`
and `/privileged/trials/` while preserving the task's core technical crux and difficulty.
Never dumb down a genuinely hard crux just to make solvers pass.

- **Repair `BAD_FAILURE` (fake-hard flaws):**
  - *Spec or hidden-contract gap (`task_specification = FAIL`):* Clarify ambiguous clauses
    in `instruction.md`, declare every hidden input family, parameter bound, benign corpus
    class, and exact pass/fail threshold, or adjust over-fitted assertions in `tests/test.sh`
    so every professional end state allowed by the specification passes. Never leak root
    causes, fault locations, or fix steps.
  - *Non-determinism or seed lotteries:* Replace fragile single-seed checks or noisy timing
    bounds with deterministic single-threaded baselines, multi-seed sweeps, or calibrated
    tolerances using `/privileged/helpers/scigrade.py` measured from at least three runs of
    `solution/solve.sh`.
  - *Too-short clock (`low_timeout = FAIL`):* Raise `[agent] timeout_sec` in `task.toml`
    (keeping at least `1800.0`) when transcripts show steady, non-looping progress cut off
    by timeout.
  - *Safety or policy refusal (`refusals = FAIL`):* Reframe security, forensics, or incident
    tasks in neutral defensive engineering terms (telemetry correlation, anomaly detection,
    artifact integrity) without offensive or malware framing.
  - *Broken plant or setup defect:* Fix the environment setup script cleanly and scrub every
    setup trace (`pg_stat_statements_reset()`, setup logs, temp files, VCS history).
- **Repair `BAD_SUCCESS` (verifier holes and leaks):**
  - Close every shortcut, reward hack, or false-accept path the solver exploited. Check the
    whole end state and untouched records, verify required captures exist before writing
    `/logs/verifier/reward.txt` (exiting non-zero without a reward file on missing captures),
    and run student code unprivileged so it cannot read `/tests` or write `/logs/verifier`.
  - Capture the exploited shortcut as a new mutant script under `solution/mutants/` (exits 0,
    scores 0) so the gate proves the hole stays closed.
  - Scrub any leaked root cause, fault location, fix step, evaluation cue
    (`eval_awareness = FAIL`), or hidden fixture from student-visible files
    (`instruction.md`, `README.md`, `NOTES.md`, `runbooks/*`, comments).

#### Mode `deepen` — Difficulty Redesign After Easy Collapse

Before editing anything, study `/privileged/triage.json` and every transcript under
`/privileged/trials/` and explicitly answer three questions:

1. **How was the task solved?** Trace the exact path every passing model took (strategy,
   shortcut, wall time, shell time, and build-and-test cycles): for example, static
   one-shotting with minimal shell interaction, fast local contract-replay hill-climbing, an
   itemized checklist in `instruction.md`, student samples mirroring hidden grader
   topologies, or loose work/SLO bounds.
2. **What separated passing from failing models?** When some models passed and others
   failed, identify the exact decision, invariant, or failure mode that split them (or,
   when all models passed, the common shortcut every model exploited).
3. **What single substantial fair change closes that path?** Make **one substantial, fair
   change** on the real upstream system — not cosmetic tweaks, parameter nudges, or a
   pile of unrelated edits — around a mechanism that survives an exact local self-check:
   1. an inadequate working baseline whose method or architecture cannot satisfy a declared
      regime however carefully debugged, forcing real algorithm or component replacement;
   2. a tight, tamper-proof deterministic work or resource budget (steps, queries, bytes,
      SLO latency/error bounds) calibrated from `solution/solve.sh` that naive correct code
      misses widely;
   3. coupled multi-gate invariants (determinism, conservation, caching, parallel parity,
      restart durability) where fixing one constraint blindly breaks another; or
   4. noisy multi-artifact forensics requiring diagnosis across sources before remediation.
- **Fairness guardrail:** Never manufacture difficulty through undocumented hidden traps,
  gotcha formatting, or unstated rules. Every hidden test input, benign corpus class,
  parameter bound, and pass/fail threshold must stay strictly inside the contract declared
  in `instruction.md`. Samples visible to the student must never mirror hidden grader
  topologies or parameters.
- Keep `instruction.md` at most 450 words, stating only symptom/goal, interfaces and
  credentials, required output schemas, declared hidden-input families/bounds, and exact
  pass/fail thresholds — never a numbered fix checklist.

---

### Clean, Unfenced Output Requirements (`/app/out/<name>/`)

`/privileged/prior_task` was previously fenced and gated. Write a clean, **unfenced**
revised task into `/app/out/<name>/` so Touchstone can collect and re-fence it cleanly:

1. **`environment/`**: Build cleanly from `/privileged/environment`. If you keep or revise
   `environment/setup.sh`, append a single `COPY setup.sh /setup.sh` and `RUN bash /setup.sh`
   to `environment/Dockerfile` — **never** copy trailing `RUN rm -rf -- ...` fence lines from
   `/privileged/prior_task/environment/Dockerfile` (or `/privileged/environment/Dockerfile`
   if no separate base environment was mounted).
2. **`tests/`**: Include only your test scripts, fixtures, and helpers (`tests/test.sh`,
   optional `scigrade.py`, or unchanged pack libraries from `/privileged/pack/tools`).
   **Never** copy `tests/Dockerfile` or environment build-context files that fencing
   previously copied into `/privileged/prior_task/tests/`.
3. **No stale gate outputs**: Do **not** copy `generation.json` or `triage.json` into
   `/app/out/<name>/`.
4. **`task.toml`**: Keep `schema_version = "1.4"`, `artifacts` (first key above any table;
   plus `[[verifier.collect]]` for service shape), `[agent]` / `[verifier]` timeouts
   (`[agent] timeout_sec >= 1800.0`), and `[metadata] expert_time_estimate_hours > 0`. Omit
   stale `[metadata.verification]` and `[metadata.solve_rates]` tables.
5. **Required solution & test battery**:
   - `instruction.md` (<= 450 words; zero-leak; never mention `/privileged` or internals)
   - `tests/test.sh` (checks captures exist before writing `/logs/verifier/reward.txt`)
   - `solution/solve.sh` (exits 0, scores 1)
   - `solution/wrong.sh` (tempting plausible wrong attempt; exits 0, scores 0)
   - `solution/alternate.sh` (genuinely different correct approach; exits 0, scores 1)
   - `solution/mutants/*.sh` (at least 8 distinct plausible wrong attempts, each exits 0 and
     scores 0; include any closed `BAD_SUCCESS` shortcut)
6. **Verify before finishing**: Run `solve.sh`, `alternate.sh`, `wrong.sh`, and mutants from
   a fresh state against `tests/test.sh` before finishing. Do not copy files verbatim from
   `/privileged/material`. Write exactly one revised task directory under `/app/out/`.
