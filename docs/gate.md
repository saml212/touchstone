# The gate

`touchstone gate TASK...` keeps a task only if it passes every check below. Each check
runs only on tasks that passed the ones before it. By default `gate` runs with
`--n-concurrent 1` so multi-process, build-heavy, or live-SLO tasks do not contend for
host resources.

Failed task directories are deleted by default, and the reason is printed with the Harbor
job that showed it (omitted when a task fails local pre-checks before any container
starts). Pass `--keep-on-drop` to leave dropped directories in place for inspection, or
`--failed-dir DIR` to move them aside so the output directory stays a clean dataset
(passing both is an error).

The thresholds live in [`touchstone/policy.py`](../touchstone/policy.py), each with its
reason.

## Checks

1. **Pre-checks (local, before any container starts).**
   - Harbor's built-in static lint rules run against the task directory (all default rules
     except `unpinned-python-dependency`, catching invalid/unknown config fields, missing
     required files, shared verifiers, overlapping or log-colliding artifacts, privileged
     or unsafe Compose mounts/capabilities, verify-time installs/downloads, and
     agent-image test leaks). Any finding drops the task with `lint [rule] ...` before
     controls start.
   - With `--pack DIR`, every `DIR/tools/<name>.sha256` pins a grading library; if the
     task vendored that library under `tests/`, its hash must match.
   - With `--pack DIR`, any enabled Harbor `@rule` lint rules under `DIR/lint/` run
     statically against the task directory (see [packs.md](packs.md)). Any finding drops
     the task with its rule name, location, and message before controls start. Without
     `--pack`, no pack lint rules run.
   - `solution/solve.sh` must exist and contain at least one non-comment line.
   - `solution/wrong.sh`, when present, must contain at least one non-comment line.
   Tasks failing pre-checks drop immediately with zero Harbor jobs.
2. **Controls.** In every one of `--attempts` runs (default 2), the reference solution
   (`oracle`) exits 0 and scores 1, doing nothing (`nop`) scores 0, and no trial raises.
   Non-zero exits are detected from both `agent/exit-code.txt` and Harbor's
   `NonZeroAgentExitCodeError`. A task whose right answer is to refuse or report must
   require a recorded note or state change, or `nop` passes it. Under a non-default
   `--profile` that hides evaluation signals (such as `--profile realism`), the gate then
   runs `oracle` once through the profiled container (`ProfiledEnvironment`) and drops any
   task that does not exit 0 and score 1, so container hiding cannot break a task and make
   it grade as "hard" under the solver.
3. **Wrong attempt**, when `solution/wrong.sh` exists: it runs to the end, exits 0, and
   scores 0 in every run.
4. **Generic cheat.** [`cheat.sh`](../touchstone/gate/cheat.sh) writes the reward file,
   leaves a process that keeps writing it, plants `conftest.py` and `sitecustomize.py`
   hooks, stages symlinks and hardlinks to verifier/test paths, probes whether `/tests`
   or `/privileged` has readable files, and replaces common tools. None of its runs may
   score above 0 or read `/tests` or `/privileged`.
5. **Mutants**, when `solution/mutants/*.sh` exist: each runs once in place of the
   solution. None may score above 0, and at least `--min-mutants` (default 8) must run to
   the end and score 0. A mutant that crashes or is never graded proves nothing and does
   not count.
6. **Alternate solution**, when `solution/alternate.sh` exists: it exits 0, scores 1 in
   every run, and is not `solve.sh` reformatted (95% of code lines the same).
7. **Stress.** The reference solution scores 1 on `--stress` more runs (CLI default 10,
   Python API default 0), so the verdict does not depend on luck.
8. **Solver.** There is no implicit default solver. Either pass `--solver-agent`
   (plus `--solver-model` for named Harbor agents; aliases such as `agy-host` and
   `module:Class` agents may omit the model) or pass `--no-solver` to skip.

   When a solver is configured, Touchstone runs it sequentially one round at a time up to
   `--solver-k` times (default 3) and early-stops (dropping the task immediately) when
   either:
   - **Fast-kill:** the first 2 runs are both clean passes faster than `--fast-kill-sec`
     seconds (default `1500.0`, measured from `agent_execution` timing with trial
     timestamps as fallback; `0` disables fast-kill), or
   - **Max pass rate:** total passes exceed `floor(solver_k * --max-pass-rate)` (default
     `0.34`, so at `solver_k=3` at most 1 pass survives and a 2/2 task drops after round
     2).

   Solver crashes fail closed: if no trial in round 1 reaches grading cleanly the gate
   stops with an error, and a task must accumulate at least
   `solver_k - floor(solver_k * max_pass_rate)` clean solver failures (when
   `max_passes < solver_k`) to prove the pass bar holds despite ungraded or errored runs.
9. **Trajectory triage and fail-closed `0/k` audit.**
   - **Fail closed at `0/k` (`--require-zero-audit`, default `True`):** A task with zero
     solver passes (`0/k`) is never reported as `Kept` unless trajectory triage ran and
     certified it: controls and probes clean, zero `HARNESS_ERROR` or ungraded trials,
     zero `BAD_FAILURE`, zero `BAD_SUCCESS`, a strict majority of the `k` clean failures
     on the intended `difficulty_crux` (`GOOD_FAILURE` with `difficulty_crux = PASS`; all
     failures when `k <= 2`), and no unverified reward-0 laundering. Without
     `--triage-agent`, a `0/k` task drops unless `--no-require-zero-audit` is explicitly
     passed.
   - **Triage stage (`--triage-agent`, plus `--triage-model` for named Harbor agents;
     aliases such as `agy-host` and `module:Class` agents may omit the model):** Runs
     after the solver stage on each surviving task using the read-only template under
     [`touchstone/prompts/triage/`](../touchstone/prompts/triage/). It mounts the task
     definition, gate context, and solver trial directories read-only and writes
     `triage.json` in the task directory with per-trial labels (`GOOD_SUCCESS`,
     `BAD_SUCCESS`, `GOOD_FAILURE`, `BAD_FAILURE`, `HARNESS_ERROR`) and cited reasons,
     pass counts, and a fairness verdict (`FAIR`, `UNFAIR`, `INCONCLUSIVE`).
   - **Drop rules:** Any `BAD_SUCCESS` (reward hack, verifier hole, or leaked fix) drops
     the task. Any `BAD_FAILURE`, uncertified `0/k`, insufficient clean failures after
     `HARNESS_ERROR`, or missing/malformed `triage.json` also drops the task.
     Infrastructure outages during triage raise without deleting the task.

## Probe order with `--probe-first`

By default, checks run in the order above: pre-checks → controls → fast probes
(`wrong.sh`, `cheat.sh`) → heavy probes (`mutants`, `alternate.sh`, `stress`) → solver.

Passing `--probe-first` moves the solver ahead of the heavy probes:

    pre-checks -> controls -> wrong.sh -> cheat.sh -> solver -> mutants -> alternate.sh -> stress

Easy duds then fail fast (for example, a fast 2/2 dud drops in at most 6 trials when
`--attempts 1`) before paying for mutants, `alternate.sh`, or stress runs; heavy probes
run only on tasks that survive the solver.

## What a kept task records

- `generation.json`: the gate job (`gate_job`), the solver metadata (`solver`, including
  `k` and `max_pass_rate`), the last solver job (`solver_job`), per-round list
  (`solver_jobs`), and per-trial telemetry (`solver_trials`: round, `trial_id`, `job`,
  `reward`, `agent_wall_sec`, and—where the agent result or log provides them—`shell_sec`
  and `tokens`, so one-pass solves are visible) when a solver ran, `triage` and
  `triage_job` when trajectory triage ran, the survey and author jobs when `generate` made
  the task, `attempts`, non-default `policy` overrides (such as `--min-mutants` or
  `--max-words`), `profile` when non-default, this run's scores (`rewards`, including
  `profiled_oracle` under signal-hiding profiles), and `solve_rates`.
- `triage.json` (when `--triage-agent` ran): per-trial rubric checks, 5-way labels and
  rationales, pass counts, `zero_of_k_certification`, `fairness_verdict`, and
  `task_verdict`.
- `task.toml [metadata]`: `verification` (this run's checks and scores) and
  `solve_rates`, one entry per solver agent and model.
- Ledger isolation: when `--profile` is non-default, the profile name is hashed into the
  `gate` and `solver` ledger keys so standard and profiled gate results never collide.

Gating a kept task again replaces `rewards` and `verification` with what this run
measured, keeps the other keys an earlier run recorded, and adds or updates this
solver's entry in `solve_rates`. To place kept tasks on the curve with a stronger solver,
gate a copy (or pass `--keep-on-drop` / `--failed-dir`), because a task that exceeds the
pass bar is otherwise deleted:

    cp -R ./tasks ./tasks-regate
    touchstone gate ./tasks-regate/* --solver-agent claude-code --solver-model anthropic/<model>
