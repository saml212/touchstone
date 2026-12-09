# Operating Touchstone

This page is for an agent (or a person) who has an environment and needs a benchmark out
of it. [`AGENTS.md`](../AGENTS.md) is for changing Touchstone itself.

## Before you start

- An environment directory with a `Dockerfile`, or a pack that ships one
  ([environments.md](environments.md), [packs.md](packs.md)).
- A Docker daemon, or a backend configured in `touchstone.toml`
  ([backends.md](backends.md)).
- Credentials for one authoring agent, exported in your shell (for `claude-code`,
  `ANTHROPIC_API_KEY`).
- For the solver filter, credentials for the solver too.

## The loop

1. **Survey.** Run stage 1 alone so you can read the plan before paying for authoring.

       touchstone survey -e ./env -a <agent> -m <model> -o survey.json

2. **Check `survey.json`.** It holds `shape` (`code` or `service`), `internals` (paths
   deleted from the student's image for the service shape), and `jobs`. Read the jobs.
   Each should be real work on this system with a result a test can check. Delete jobs
   that are trivia, duplicates, or depend on something the student cannot reach. If most
   jobs are weak, fix the environment or the pack's `survey.md` and survey again.

3. **Generate.** Author, fence, and gate from the survey you checked.

       touchstone generate -e ./env -o ./tasks -a <agent> -m <model> \
         --survey survey.json -n 5 --solver-agent <solver> --solver-model <solver-model>

   Start small (`-n 2` to `-n 5`). Add `--failed-dir ./rejected` to keep dropped tasks for
   reading; without it they are deleted. A first pass with `--no-solver` checks that tasks
   are sound before you spend solver runs on difficulty.

4. **Inspect.** `touchstone inspect ./tasks` prints each kept task's checks, solve rates,
   and an indicative expert-time band. It reads files only.

5. **Re-gate with a stronger solver.** A task that exceeds the pass bar is dropped, so
   gate a copy when you only want the solve rate:

       cp -R ./tasks ./tasks-regate
       touchstone gate ./tasks-regate/* --solver-agent <agent> --solver-model <stronger-model>

   Each solver adds one entry to `solve_rates` in `task.toml`.

6. **Repeat** from step 3 with more jobs until you have the tasks you need.

Reruns are cheap. The ledger skips any survey, authoring run, or gate whose inputs have
not changed and prints `(ledger hit)`.

## Scaling with `benchmark` and `factory`

Once your survey looks solid, use `benchmark` or `factory` to scale across concurrent authors
and concurrent multi-model solver runs (locally, on SSH Docker hosts, or on EC2 with
`--n-concurrent`):

### Benchmark mode

Select the target models, hardness band(s), and desired task count:

    touchstone benchmark -e ./env --survey survey.json -o ./bench \
      -a claude-code -m <author-model> \
      --target opus=claude-code:<model-a> \
      --target neon=codex:<model-b> \
      --band 0.1-0.6 --band opus=0.0-0.5 \
      --count 20 --solver-k 3 --n-concurrent 12

- Each target is `[alias=]agent[:model]` (aliases such as `agy-host` and `module:Class` agents
  may omit `:model`; named Harbor agents require one).
- `--band MIN-MAX` constrains the mean pass rate across all target models; `--band ALIAS=MIN-MAX`
  constrains one model. Repeat `--band` to combine constraints.
- Every kept task passes the full model-free gate first, then runs all target models concurrently.
  Solver crashes fail closed and release ledger leases instead of counting as hard.
- Stops cleanly once `--count` tasks are in `./bench` and writes `./bench/benchmark.json`,
  `./bench/results.md`, and a Rich per-model summary table while keeping `./bench` a clean
  Harbor dataset.

### Task factory mode

Run autonomously until stopped (`Ctrl-C` / `SIGTERM`) or a budget (`--max-tasks`, `--max-kept`,
`--max-minutes`), banking every kept task into `--bank DIR`:

    touchstone factory -e ./env --survey survey.json --bank ./bank \
      -a claude-code -m <author-model> \
      --target opus=claude-code:<model-a> \
      --target neon=codex:<model-b> \
      --when "fails(opus, 3) and fails(neon, 3)" \
      --n-concurrent 12 --max-tasks 50

- Keep expressions support `fails(m, n)`, `passes(m, n)`, `all_fail(m[, n])`,
  `band(m, low, high)`, `overall_band(low, high)`, `rate(m)`, `overall_rate()`,
  `fail_count(m)`, `pass_count(m)`, chained comparisons, and `and`/`or`/`not`.
  For example: `fails(opus, 3) or fails(neon, 3)`, `fails(opus, 3) and passes(neon, 1)`, or
  `0.0 <= rate(opus) <= 0.34`.
- The bank (`--bank DIR` + `bank.json`) and the ledger (`sqlite://` or shared `s3://`) ensure
  restarts and multiple workers never repeat finished survey, author, gate, or solver work, and
  duplicate task content is never banked twice.
- Interrupting cleanly (`Ctrl-C` / `SIGTERM`) cancels in-flight workers, releases active ledger
  leases, reaps ephemeral EC2 instances, and preserves every task already banked.

### Behavioral evaluations (`--profile realism`)

Add `--profile realism` to `survey`, `generate`, `gate`, `benchmark`, or `factory` when testing
behavior (such as cheating propensity or policy boundaries) where Harbor's test cues would alter
agent behavior. Realism strips `/logs/verifier`, `/logs/artifacts`, `/tests`, task-derived
Compose/container names, eval env vars, `agy-host` task headers, and eval-signaling wording in
`instruction.md` while keeping separate-verifier grading intact. See
[profiles.md](profiles.md) for every signal removed and residual Harbor limitations.

## Reading drop reasons

Every drop prints one reason and the Harbor job directory that showed it. Open that job's
trial logs before changing anything.

| Reason starts with | What it means | What to do |
|---|---|---|
| `solution/solve.sh is missing` or `is empty` | The author did not finish. | Author the job again. |
| `oracle exited N` or `oracle scored` below 1 | The reference solution does not pass its own test. | Usually a broken task. Read the verifier log; re-author. |
| `nop scored` above 0 | Doing nothing passes. | The test checks too little. Re-author. |
| `wrong attempt scored` above 0 | The tempting wrong answer (`wrong.sh`) passes. | The test is too loose. Re-author. |
| `the test can be gamed` | The generic cheat passed. | The verifier trusts something the student controls. Re-author. |
| `the test accepts a wrong solution: <mutants>` | A mutant passed. | Same: the test misses a fault it should catch. |
| `only K of N mutants ran to the end` | Too few mutants proved anything. | Mutants crash or the author wrote too few. Re-author. |
| `the test rejects a correct solution: alternate.sh` | A different correct approach fails. | The test is tied to one implementation. Re-author. |
| `flaky: the reference solution scored 1 in K of N stress runs` | The verdict depends on luck. | Timing or ordering in the test or environment. Re-author, or fix the environment. |
| `too easy: <solver> passed` | The solver beat the pass bar. | Expected for some tasks. Use harder jobs, not a weaker bar. |
| `solver raised` or `solver graded only` | The solver did not run cleanly. | An infrastructure or credentials problem, not a verdict. Fix it and gate again. |
| `0 of K solver passes requires certified triage` | Zero-pass tasks fail closed without trajectory triage. | Pass `--triage-agent` (and `--triage-model`) to audit the 0/k failures. |
| `uncertified 0 of K` or `triage found ... BAD_FAILURE` | Triage found fake-hard failures (spec/grader defect, refusal, harness error, or crux not reached). | Read `triage.json`, fix the task/spec or drop it, then re-gate. |
| `triage found ... BAD_SUCCESS` | Triage found a reward hack, verifier hole, or leaked fix. | Close the verifier hole, add it as a mutant, and re-gate. |
| `lint [rule] file:line` | A Harbor built-in or pack lint rule found something. | Fix what the rule names, or the pack rule. |

Errors that mention the backend, Docker, or credentials are not drops. The task directory
stays and nothing is recorded as a verdict; fix the cause and rerun. If you interrupt a
run, check `docker ps` for a container it left behind.

## When to stop

- **Enough kept tasks.** You have the number you set out to make, and `inspect` shows
  solve rates at or below the bar for the solver you care about.
- **The yield has gone flat.** Two rounds in a row keep nothing, or drop for the same
  reason. More runs will not help; change the input. Weak jobs point at the survey or the
  pack's `survey.md`; loose tests point at `author.md`; flaky runs point at the
  environment.
- **Everything is too easy.** The environment has no hard work left at this solver's
  level. Add depth to the environment before generating more.

Do not lower thresholds to raise the yield. They are in
[`touchstone/policy.py`](../touchstone/policy.py), each with its reason, and non-default
values are recorded in every task.

## How long it takes

Rough figures; they depend on the environment's build time and the models.

- Gate trial on the example task, no model calls: a few minutes on a laptop.
- Survey: one agent run, usually 5 to 20 minutes.
- Authoring: one agent run per task, usually 10 to 40 minutes each.
- Gate without a solver: 10 to 30 container runs per task.
- Solver filter: up to three solver runs per task. A task worth keeping often takes the
  solver 25 minutes or more per run, so budget hours for a batch.
- Ephemeral cloud VMs add boot time to every run. On EC2 the same gate trial took 40 minutes
  where local Docker took under 5. See [backends.md](backends.md) for the long-lived host
  option.
