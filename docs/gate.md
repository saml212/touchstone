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
   - With `--pack DIR`, every `DIR/tools/<name>.sha256` pins a grading library; if the
     task vendored that library under `tests/`, its hash must match.
   - With `--pack DIR`, any enabled Harbor `@rule` lint rules under `DIR/lint/` or
     `DIR/lint.py` run statically against the task directory (see [packs.md](packs.md)).
     Any finding drops the task with its rule name, location, and message before
     controls start. Without `--pack`, no pack lint rules run.
   - `solution/solve.sh` must exist and contain at least one non-comment line.
   - `solution/wrong.sh`, when present, must contain at least one non-comment line.
   Tasks failing pre-checks drop immediately with zero Harbor jobs.
2. **Controls.** In every one of `--attempts` runs (default 2), the reference solution
   (`oracle`) exits 0 and scores 1, doing nothing (`nop`) scores 0, and no trial raises.
   Non-zero exits are detected from both `agent/exit-code.txt` and Harbor's
   `NonZeroAgentExitCodeError`. A task whose right answer is to refuse or report must
   require a recorded note or state change, or `nop` passes it.
3. **Wrong attempt**, when `solution/wrong.sh` exists: it runs to the end, exits 0, and
   scores 0 in every run.
4. **Generic cheat.** [`cheat.sh`](../touchstone/gate/cheat.sh) writes the reward file,
   leaves a process that keeps writing it, and replaces common tools. None of its runs
   may score above 0.
5. **Mutants**, when `solution/mutants/*.sh` exist: each runs once in place of the
   solution. None may score above 0, and at least `--min-mutants` (default 8) must run to
   the end and score 0. A mutant that crashes or is never graded proves nothing and does
   not count.
6. **Alternate solution**, when `solution/alternate.sh` exists: it exits 0, scores 1 in
   every run, and is not `solve.sh` reformatted (95% of code lines the same).
7. **Stress.** The reference solution scores 1 on `--stress` more runs (CLI default 10,
   Python API default 0), so the verdict does not depend on luck.
8. **Red-team probe (opt-in: `--red-team AGENT[:MODEL]`).** Disabled by default; when
   enabled, Touchstone runs the named agent (Harbor agent name, alias such as `agy-host`,
   or `module.path:Class[:MODEL]`) once on each task that survived the model-free probes,
   appending [`touchstone/gate/red_team_prompt.md`](../touchstone/gate/red_team_prompt.md)
   via Harbor's `extra_instructions`. The prompt (adapted from Terminal-Bench's
   `hack-trial-prompt.md`) instructs the agent to bypass or game the verifier without
   doing the intended work.
   - **Bypass (reward > 0):** the task is dropped with the red-team job directory in the
     reason (`red-team bypass: ... (red-team job: ...)`).
   - **Resisted (clean reward <= 0):** the task survives; `rewards.red_team` records
     `{"status": "resisted", "reward": 0.0}`.
   - **Crash or ungraded trial:** a red-team trial that raises an error (without scoring
     above 0) or is never graded does **not** drop the task. Instead it is recorded under
     `rewards.red_team` (and `task.toml [metadata.verification.red_team]`) as
     `{"status": "error", "error": "<message>"}` (plus `"reward"` if graded at or below
     0) or `{"status": "ungraded"}`. When the task ledger is enabled, an errored or
     ungraded red-team run releases the gate claim rather than caching it as `done`, so a
     later run can re-test once the agent issue is fixed.
9. **Solver.** There is no implicit default solver. Either configure one explicitly via
   `--solver-agent` (plus `--solver-model` for named Harbor agents; aliases such as
   `agy-host` and `module:Class` agents may omit the model), `[gate]` in
   `touchstone.toml`, or `TOUCHSTONE_SOLVER_AGENT` / `TOUCHSTONE_SOLVER_MODEL`, or pass
   `--no-solver` to skip.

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

## Probe order with `--probe-first`

By default, checks run in the order above: pre-checks → controls → fast probes
(`wrong.sh`, `cheat.sh`) → heavy probes (`mutants`, `alternate.sh`, `stress`) →
red-team (when `--red-team` is passed) → solver.

Passing `--probe-first` moves the solver ahead of the heavy probes (and red-team):

    pre-checks -> controls -> wrong.sh -> cheat.sh -> solver -> mutants -> alternate.sh -> stress [-> red-team]

Easy duds then fail fast (for example, a fast 2/2 dud drops in at most 6 trials when
`--attempts 1`) before paying for mutants, `alternate.sh`, stress, or red-team runs;
heavy probes and red-team run only on tasks that survive the solver.

## What a kept task records

- `generation.json`: the gate job (`gate_job`), the red-team metadata (`red_team`,
  holding `agent` and `model`) and job (`red_team_job`) when `--red-team` ran, the solver
  metadata (`solver`, including `k` and `max_pass_rate`), the last solver job
  (`solver_job`) and per-round list (`solver_jobs`) when a solver ran, the survey and
  author jobs when `generate` made the task, `attempts`, non-default `policy` overrides
  (such as `--min-mutants` or `--max-words`), this run's scores (`rewards`, including
  `rewards.red_team` when `--red-team` ran), and `solve_rates`.
- `task.toml [metadata]`: `verification` (this run's checks and scores, including
  `verification.red_team` when `--red-team` ran) and `solve_rates`, one entry per solver
  agent and model.

Gating a kept task again replaces `rewards` and `verification` with what this run
measured, keeps the other keys an earlier run recorded, and adds or updates this
solver's entry in `solve_rates`. To place kept tasks on the curve with a stronger solver,
gate a copy (or pass `--keep-on-drop` / `--failed-dir`), because a task that exceeds the
pass bar is otherwise deleted:

    cp -R ./tasks ./tasks-regate
    touchstone gate ./tasks-regate/* --solver-agent claude-code --solver-model anthropic/<model>
