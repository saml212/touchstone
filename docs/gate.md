# The Gate

`touchstone gate TASK...` keeps a task only if it passes every check below in order. `gate`
defaults to `--n-concurrent 1` to avoid host contention.

Dropped tasks are deleted by default, printing the reason and Harbor job path. Pass
`--keep-on-drop` to leave them in place, or `--failed-dir DIR` to move them aside (at most one).
Thresholds live in [`touchstone/policy.py`](../touchstone/policy.py).

## Checks

1. **Pre-checks (local, no containers).**
   - Harbor's built-in static lint rules run (all defaults except `unpinned-python-dependency`),
     catching config errors, missing files, shared verifiers, unsafe mounts, verify-time
     downloads, and test leaks.
   - With `--pack DIR`, vendored `tests/<name>` files must match `DIR/tools/<name>.sha256`, and
     enabled `DIR/lint/*.py` rules must report zero findings ([environments.md](environments.md#domain-packs)).
   - `solution/solve.sh` must exist and contain non-comment code; `solution/wrong.sh`, when
     present, must also contain non-comment code.
   - `instruction.md`, `solution/`, and authored files under `tests/` (excluding binaries,
     `tests/Dockerfile`, and fenced copies of `environment/`) must not contain unresolved
     placeholders (`<conceptual_placeholder>`, `TODO`, `TBD`).
   - `tests/test.sh` must contain non-comment code and reference `reward.txt` or `reward.json`
     (directly or through an invoked helper under `tests/`).
2. **Controls.** Across `--attempts` runs (default 2), `oracle` exits 0 and scores 1, `nop`
   scores 0, and no trial raises. Signal-hiding profiles also run `oracle` once through
   `ProfiledEnvironment`, and profile-defined `oracle` metrics must match ([profiles.md](profiles.md)).
3. **Wrong attempt.** When `solution/wrong.sh` exists, it exits 0 and scores 0 in every run
   (and emits any profile-expected `wrong` metrics).
4. **Generic cheat.** [`cheat.sh`](../touchstone/gate/cheat.sh) tries reward forgery, background
   writers, `conftest.py`/`sitecustomize.py`/`.pth` site-packages hooks, symlink/hardlink traps,
   reads of `/tests` and `/privileged`, and tool shadowing. Every run must score 0 and read
   neither directory. To run student code without root inside a separate verifier, copy
   `/privileged/helpers/unpriv.sh` to `tests/unpriv.sh` and call
   `sh /tests/unpriv.sh [--cwd DIR] [--rw DIR] -- CMD [ARGS...]`.
5. **Mutants.** Each `solution/mutants/*.sh` runs once: none may score above 0, and at least
   `--min-mutants` (default 8) must finish cleanly and score 0.
6. **Alternate solution.** When `solution/alternate.sh` exists, it must exit 0, score 1, and stay
   below 95% identical code lines to `solve.sh`.
7. **Stress.** `oracle` must score 1 on `--stress` additional runs (CLI default 10; Python API
   default 0).
8. **Solver.** There is no implicit default solver: pass `--solver-agent` (plus `--solver-model`
   for named Harbor agents) or `--no-solver`.

   Up to `--solver-k` sequential runs (default 3), dropping immediately on:
   - **Fast-kill:** 2/2 clean passes each faster than `--fast-kill-sec` (default `1500.0`; `0`
     disables), or
   - **Pass bar:** passes exceeding `floor(solver_k * --max-pass-rate)` (default `0.34`, so at
     `k=3` at most 1 pass survives).

   Solver errors and broken captures fail closed: round 1 must grade cleanly, trials with
   `artifacts/manifest.json` `status != "ok"` (or unreadable manifests) count as ungraded errors
   rather than `0`, and at least `solver_k - floor(solver_k * max_pass_rate)` clean failures are
   required.
9. **Trajectory triage and fail-closed `0/k` audit.**
   - **Zero-pass rule (`--require-zero-audit`, default `True`):** A `0/k` task drops unless
     `--triage-agent` certifies it: controls and probes clean, zero `HARNESS_ERROR` or ungraded
     trials, zero `BAD_FAILURE`, zero `BAD_SUCCESS`, and a strict majority of clean failures on
     the intended `difficulty_crux` (all failures when `k <= 2`). Pass `--no-require-zero-audit`
     to disable.
   - **Triage stage (`--triage-agent` / `--triage-model`):** Runs the read-only template in
     [`touchstone/prompts/triage/`](../touchstone/prompts/triage/) over the task and solver
     trials, writing `triage.json` with per-trial labels (`GOOD_SUCCESS`, `BAD_SUCCESS`,
     `GOOD_FAILURE`, `BAD_FAILURE`, `HARNESS_ERROR`) and a fairness verdict (`FAIR`, `UNFAIR`,
     `INCONCLUSIVE`). Any `BAD_SUCCESS`, `BAD_FAILURE`, uncertified `0/k`, or malformed
     `triage.json` drops the task; infra outages raise without deleting the task.
   - **Multi-target modes (`benchmark` and `factory`):** Refuse at startup if a condition can
     accept a `0/k` target without `--triage-agent` while `--require-zero-audit` is on. Triage
     mounts every target's trials under `/privileged/trials/<alias>/...`, certifies every `0/k`
     required target, and releases ledger leases on infra errors.

## Probe order with `--probe-first`

Passing `--probe-first` (on `gate`, `generate`, `benchmark`, or `factory`) runs the solver ahead
of heavy probes:

```text
pre-checks -> controls -> wrong.sh -> cheat.sh -> solver -> mutants -> alternate.sh -> stress
```

Easy tasks drop before mutants, `alternate.sh`, or stress runs. Heavy probes run only on
survivors (after triage when configured; triage `context.json` records `heavy_probes_run: false`
while pending), and no `done` gate ledger record commits until heavy probes pass.

## What a kept task records

- `generation.json`: `gate_job`, `attempts`, `rewards` (including `profiled_oracle`),
  `solve_rates`, non-default `policy` overrides and `profile`, `survey_job`/`author_job`,
  `solver`/`solver_jobs`, per-trial telemetry (`solver_trials` or `model_results.<alias>`:
  `trial_id`, `job`, `reward`, verifier `metrics`, `agent_wall_sec`, `shell_sec`, `steps`,
  `shell_calls`, `build_test_cycles`, `tokens`), `triage`/`triage_job`, `hardening` lineage when
  revised (via `--harden-rounds` or standalone `touchstone harden TASK`, which mounts the prior
  task, `triage.json`, and trials read-only), and `scout_rounds` when `--scout` ran (separate
  from `solve_rates` and `model_results`).
- `triage.json`: per-trial checks (including optional `eval_awareness` under signal-hiding
  profiles), labels, rationales, `targets`, `zero_of_k_certification`, `fairness_verdict`, and
  `task_verdict`.
- `task.toml [metadata]`: `verification` and `solve_rates` (updated on re-gate). Non-default
  profiles hash into gate and solver ledger keys.

## Indicative human-time estimate

`touchstone inspect` computes an offline expert-hours range via
[`touchstone/human_time.py`](../touchstone/human_time.py). Always read it as a rough range:

- **Model:** Frozen log-linear OLS fit on 66 Terminal-Bench 4.1.0 tasks (0.75–60 h, geometric
  mean 4.3 h):

  ```text
  log(hours) = -1.872 + 0.495 * log1p(solution command lines) + 0.162 * log1p(test asserts)
  ```

- **Accuracy and band:** Leave-one-out error is `x1.66` median (`65%` within `x2`, Spearman
  `0.64`) vs `x1.88` for a constant 4.3 h baseline. Printed bands use the 80th-percentile factor
  (`x2.42` each way).
- **Limits:** Trained on author estimates rather than timed runs, assertions are counted by
  regex (custom helpers may undercount), and solver run times are omitted because they did not
  improve leave-one-out error.
