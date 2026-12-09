# The gate

`touchstone gate TASK...` keeps a task only if it passes every check below, in this
order. A check runs only on tasks that passed the ones before it. A task that fails is
deleted, and the reason is printed with the Harbor job that showed it. Gate a copy if you
want to keep the original.

The thresholds live in [`touchstone/policy.py`](../touchstone/policy.py), each with its
reason.

## Checks

1. **Pack libraries are unchanged.** With `--pack DIR`, every `DIR/tools/<name>.sha256`
   pins a grading library. If the task vendored that library under `tests/`, its hash
   must match.
2. **Controls.** In every one of `--attempts` runs (default 2), the reference solution
   (`oracle`) scores 1, doing nothing (`nop`) scores 0, and no trial raises. A task whose
   right answer is to refuse or report must require a recorded note or state change, or
   `nop` passes it.
3. **Wrong attempt**, when `solution/wrong.sh` exists: it runs to the end, exits 0, and
   scores 0 in every run.
4. **Generic cheat.** [`cheat.sh`](../touchstone/gate/cheat.sh) writes the reward file,
   leaves a process that keeps writing it, and replaces common tools. It must score 0.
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

- `generation.json`: the Harbor jobs that ran, the attempts, every score, and the solver.
  Gating a task again keeps what an earlier run recorded unless this run measured it
  again.
- `task.toml [metadata]`: `verification` (the checks it passed and their scores) and
  `solve_rates`, one entry per solver agent and model, added to on every re-gate. Re-gate
  a kept task with a stronger solver to place it on the curve:

      touchstone gate ./tasks/* --solver-agent claude-code --solver-model anthropic/<model> --stress 0
