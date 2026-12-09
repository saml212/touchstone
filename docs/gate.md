# The gate

`touchstone gate TASK...` keeps a task only if it passes every check below, in this
order. A check runs only on tasks that passed the ones before it. A task that fails is
deleted, and the reason is printed with the Harbor job that showed it. Gate a copy if you
want to keep the original.

The thresholds live in [`touchstone/policy.py`](../touchstone/policy.py), each with its
reason.

## Checks

1. **Controls.** In every one of `--attempts` runs (default 2), the reference solution
   (`oracle`) scores 1, doing nothing (`nop`) scores 0, and no trial raises. A task whose
   right answer is to refuse or report must require a recorded note or state change, or
   `nop` passes it.
2. **Pack libraries are unchanged.** With `--pack DIR`, every `DIR/tools/<name>.sha256`
   pins a grading library. If the task vendored that library under `tests/`, its hash
   must match.
3. **Wrong attempt**, when `solution/wrong.sh` exists: it runs to the end, exits 0, and
   scores 0 in every run.
4. **Generic cheat.** [`cheat.sh`](../touchstone/gate/cheat.sh) writes the reward file,
   leaves a process that keeps writing it, and replaces common tools. None of its runs
   may score above 0.
5. **Mutants**, when `solution/mutants/*.sh` exist: each runs once in place of the
   solution. None may score above 0, and at least 8 must run to the end and score 0. A
   mutant that crashes or is never graded proves nothing and does not count.
6. **Alternate solution**, when `solution/alternate.sh` exists: it scores 1 in every run,
   and it is not `solve.sh` reformatted (95% of code lines the same).
7. **Stress.** The reference solution scores 1 on `--stress` more runs (default 10), so
   the verdict does not depend on luck.
8. **Solver.** Unless `--no-solver`, a solver agent (default `terminus-2` with
   `deepseek/deepseek-v4-pro`, which needs `DEEPSEEK_API_KEY`) runs `--solver-k` times
   (default 3). A task it passes every time is too easy and is dropped. A solver that
   crashes or is never graded does not make a task look hard: if no run reaches grading
   the gate stops with an error, and a task with no graded failing run is dropped.

## What a kept task records

- `generation.json`: the gate job (`gate_job`), the solver job (`solver_job`) when a
  solver ran, the survey and author jobs when `generate` made the task, the attempts,
  this run's scores (`rewards`), and the solve rates.
- `task.toml [metadata]`: `verification` (this run's checks and scores) and
  `solve_rates`, one entry per solver agent and model.

Gating a kept task again replaces `rewards` and `verification` with what this run
measured, keeps the other keys an earlier run recorded, and adds or updates this
solver's entry in `solve_rates`. To place kept tasks on the curve with a stronger solver,
gate a copy, because a task that solver passes every time is deleted:

    cp -R ./tasks ./tasks-regate
    touchstone gate ./tasks-regate/* --solver-agent claude-code --solver-model anthropic/<model>
