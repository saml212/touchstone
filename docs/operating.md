# Running Touchstone

Turn a Docker environment into a verified Harbor dataset. For contributing to Touchstone, see
[AGENTS.md](../AGENTS.md).

## Before you start

- An environment directory with a `Dockerfile`, or a domain pack ([environments.md](environments.md)).
- Local Docker, or a backend in `touchstone.toml` ([backends.md](backends.md)).
- Model credentials—API keys or signed-in harness auth ([backends.md](backends.md#agent-authentication)).

Verify setup first:

```bash
touchstone check
```

## Guided and agent workflow (recommended)

Both coding agents and humans use the same run file (`touchstone-run.toml`) and detached run
controls. Coding agents should start with `touchstone guide` (or
[`skills/touchstone/SKILL.md`](../skills/touchstone/SKILL.md)) and pass `--json` on setup and
run commands so stdout is one JSON object (`"version": 1`) and logs go to stderr.

### 1. Create a run file

- **In a terminal:** run `touchstone init` and press Enter to accept recommended defaults.
- **With an agent:** run `touchstone init --questions --json`, ask the person only for items
  marked `ask_person: true` (goal, models under test, difficulty, spending/time limits), and
  write `touchstone-run.toml` via `touchstone init --answers answers.json --json` (or `-` for
  stdin). Name models only; Touchstone chooses an installed, signed-in harness for each. When a
  triage agent is available, `init` recommends `harden_rounds = 5` (stopping early once a task
  stops improving) and one scout attempt per target model.

Preview the resolved plan before spending:

```bash
touchstone run touchstone-run.toml --dry-run --json
```

### 2. Run, monitor, and resume

```bash
touchstone run touchstone-run.toml --detach --json
touchstone status ./tasks/.touchstone --json
touchstone wait ./tasks/.touchstone --timeout 300 --json
touchstone set ./tasks n_concurrent=6 --json
touchstone stop ./tasks/.touchstone
```

- Run state and logs live under `<out>/.touchstone/` (`run.json`, `progress.json`,
  `result.json`, `run.log`, and `ledger.db`). Omit `--detach` to stay in the foreground.
- Re-running `touchstone run touchstone-run.toml` attaches if active, or resumes from the
  ledger and existing kept tasks without repeating finished work.
- `status` and `wait` report `state` (`running`, `goal_met`, `limit_reached`, `stopped`,
  `crashed`), kept vs goal, drop reasons, active stages, per-model pass rates, blockers, and
  `next`. Runs stop at the goal or budget (exit codes: `0` goal met, `2` limit reached, `3`
  stopped, `1` crashed); Touchstone never lowers difficulty or checks to finish.
- Adjust concurrency on a live run with `touchstone set RUN n_concurrent=N [--json]`.
- Inspect kept tasks offline with `touchstone inspect ./tasks` (`--json` for JSON).

## Direct CLI commands

Use individual subcommands when scripting or running one stage at a time.

### Single-environment loop

```bash
touchstone survey -e ./env -a <agent> -m <model> -o survey.json
touchstone generate -e ./env -o ./tasks -a <agent> -m <model> \
  --survey survey.json -n 5 \
  --solver-agent <solver> --solver-model <solver-model> \
  --triage-agent <triage> --triage-model <triage-model>
touchstone inspect ./tasks
```

Review `survey.json` (`shape`, `internals`, `jobs`) before generating, and drop trivial or
duplicate jobs. Pass `--no-solver` on a first pass to verify soundness without solver calls,
`--failed-dir ./rejected` to keep dropped tasks, and `--author-timeout SEC` on larger repos.

To measure an existing set against a stronger solver, gate a copy (tasks beating the pass bar
are dropped):

```bash
cp -R ./tasks ./tasks-regate
touchstone gate ./tasks-regate/* --solver-agent <agent> --solver-model <stronger-model>
```

To repair or deepen one triaged task directly (for example from `--failed-dir`):

```bash
touchstone harden ./rejected/my-task -e ./env -o ./tasks \
  -a <agent> -m <model> \
  --solver-agent <solver> --solver-model <solver-model> \
  --triage-agent <triage> --triage-model <triage-model>
```

`--mode` defaults to `auto` (`FIX`/`UNFAIR` -> `fix`; `DROP` or clean passes -> `deepen`).
Pass `--triage PATH`, repeatable `--trials DIR`, or `--no-gate` when needed.

### Multi-model `benchmark` and `factory`

`benchmark` stops once `--count` tasks land inside `--band` rules and writes `benchmark.json`
and `results.md`:

```bash
touchstone benchmark -e ./env --survey survey.json -o ./bench \
  -a claude-code -m <author-model> \
  --target a=claude-code:<model-a> \
  --target b=codex:<model-b>?reasoning_effort=xhigh \
  --band 0.1-0.6 --band a=0.0-0.5 \
  --triage-agent claude-code --triage-model <triage-model> \
  --count 20 --solver-k 3 --n-concurrent 12
```

`factory` runs until stopped or a budget (`--max-tasks`, `--max-kept`, `--max-minutes`),
banking tasks matching `--when` into `--bank DIR` (`bank.json`):

```bash
touchstone factory -e ./env --survey survey.json --bank ./bank \
  -a claude-code -m <author-model> \
  --target a=claude-code:<model-a> --target b=codex:<model-b> \
  --when "fails(a, 3) and fails(b, 3)" \
  --triage-agent claude-code --triage-model <triage-model> \
  --n-concurrent 12 --max-tasks 50
```

- `--target`: `ALIAS=agent:model` or `agent:model` (host aliases like `agy-host` may omit
  `:model`), with optional `?k=v&...` Harbor agent options.
- `--when` expressions support `fails(m, n)`, `passes(m, n)`, `all_fail(m[, n])`,
  `band(m, low, high)`, `overall_band(low, high)`, `rate(m)`, `overall_rate()`,
  `fail_count(m)`, `pass_count(m)`, `metric_rate(m, 'name')`, `metric_mean(m, 'name')`,
  `metric_count(m, 'name')`, `overall_metric_rate('name')`, comparisons, and `and`/`or`/`not`.
- **Curating existing tasks:** pass repeatable `--from-tasks DIR` instead of `-e` (and omit
  `-a` unless `--harden-rounds > 0`) to gate, evaluate, triage, and deduplicate existing tasks
  without modifying source directories.
- **Multiple writers (`--author`):** pass repeatable `--author [ALIAS=]agent[:model][?k=v&...][*N]`
  on `generate`, `benchmark`, or `factory` (mutually exclusive with `-a/-m`) to share surveyed
  jobs fairly across writers. `*N` caps concurrent runs for that writer; each task is hardened
  by its own writer and reported per writer in `benchmark.json`, `results.md`, `bank.json`, and
  `touchstone inspect`.
- **Concurrency, disk floor, and limits:** `--n-concurrent` defaults to `4` (lowered
  automatically if local Docker cannot hold `4`, or pass `--n-concurrent auto` to size from
  backend CPUs/RAM). Trials pause automatically below `5.0 GiB` free disk under `--jobs-dir`.
  Repeat `--limit agent[:model]=N` to cap one account or model without stalling others.
- **Compute and hardening options:** `--probe-first` delays heavy probes until after solver
  filtering ([gate.md](gate.md#probe-order-with-probe-first)); `--short-circuit` stops target
  rounds once the condition is decided; `--fast-kill-sec SEC` drops tasks passing 2/2 clean runs
  under `SEC`s; `--harden-rounds N` (max `5`, requires `--triage-agent`) revises failing tasks
  from transcripts and `triage.json`; `--profile NAME_OR_PATH` applies evaluation profiles
  ([profiles.md](profiles.md)).
- Any condition accepting `0/k` passes requires `--triage-agent` unless `--no-require-zero-audit`
  is passed ([gate.md](gate.md#checks)).

### Scouting and hardening (`--scout`)

Add repeatable `--scout ALIAS=agent:model` (requires `--triage-agent`) on `generate`,
`benchmark`, or `factory` to run one quick attempt each by several models per round before full
evaluation (in `touchstone init`, `harden_rounds = 5` and target scouts are recommended whenever
a triage agent is available):

```bash
touchstone factory -e ./env --survey survey.json --bank ./bank \
  -a claude-code -m <author-model> \
  --scout s1=claude-code:<model-a> --scout s2=codex:<model-b> \
  --target a=claude-code:<model-a> --target b=codex:<model-b> \
  --when "fails(a, 3) and fails(b, 3)" \
  --triage-agent claude-code --triage-model <triage-model> \
  --harden-rounds 5 --n-concurrent 12
```

- Each round re-proves controls, the reference solution, and `alternate.sh`, runs one attempt
  per scout, and triages all scout transcripts (void refusal, quota, or infra attempts rerun
  without counting).
- Unfair failures run surgical repair; when any scout passes, Touchstone studies how it was
  solved and what separated passing from failing models, then makes one substantial fair change,
  up to five rounds.
- Stops early after two rounds without progress (no extra fair failure, solve time up under 50%,
  build-and-test cycles under double, no new failure mode). Once no scout passes fairly, fresh
  full target measurement runs. Scout runs use isolated ledger keys and stay in `scout_rounds`,
  separate from reported pass rates and the keep rule.

## Reading drop reasons

Every drop prints a reason and Harbor job path. Inspect trial logs before editing prompts or
environments.

| Reason starts with | Meaning | Action |
|---|---|---|
| `solution/solve.sh is missing` or `is empty` | Author did not finish. | Re-author the job. |
| `oracle exited N` or `oracle scored` below 1 | Reference solution fails its own test. | Read verifier log; re-author. |
| `nop scored` above 0 | Doing nothing passes. | Tighten tests; re-author. |
| `wrong attempt scored` above 0 | `wrong.sh` passes. | Tighten tests; re-author. |
| `the test can be gamed` | Generic cheat passed. | Stop trusting student-controlled state. |
| `the test accepts a wrong solution:` | A mutant passed. | Test misses a real fault. |
| `only K of N mutants ran to the end` | Too few valid mutants. | Fix crashing or missing mutants. |
| `the test rejects a correct solution:` | `alternate.sh` failed. | Test is over-fitted to one solution. |
| `flaky:` | Stress runs disagreed. | Fix timing or ordering nondeterminism. |
| `too easy:` | Solver beat the pass bar. | Use harder jobs or `--harden-rounds`. |
| `solver raised` or `solver graded only` | Infra or credential error. | Fix setup and re-gate (not a verdict). |
| `0 of K` / `0/k ... requires certified triage` | Zero-pass task needs triage. | Pass `--triage-agent`. |
| `uncertified 0` or `triage found ... BAD_FAILURE` | Fake-hard failure (spec, grader, refusal, or harness). | Read `triage.json`; fix or drop. |
| `triage found ... BAD_SUCCESS` | Reward hack, verifier hole, or leak. | Close hole and add a mutant. |
| `missing metric` | Referenced metric absent from a trial. | Emit key in `reward.json` or fix `--when`. |
| `placeholder marker in` | Unresolved placeholder (`TODO`, `TBD`, `<conceptual_placeholder>`) in task files. | Replace placeholder text with real task content. |
| `tests/test.sh is empty` or `never references reward` | Verifier writes no reward file. | Write `/logs/verifier/reward.txt` or `reward.json` from `tests/test.sh` or a helper. |
| `lint [rule] file:line` | Built-in or pack lint failed. | Fix the reported file and line. |

Infrastructure and credential errors stop without deleting tasks or recording terminal verdicts.

## When to stop and rough timing

Stop once your goal is met, when two rounds drop everything for the same reason (fix the survey,
environment, or pack instead of retrying), or when every job is too easy. Never loosen
[`touchstone/policy.py`](../touchstone/policy.py) thresholds to raise yield.

Rough timings (varying by image build speed and models):

- Smoke gate on `examples/count-the-lines` (`--no-solver --stress 0`): a few minutes.
- Survey: 5–20 min; authoring: 10–40 min per task; model-free gate: 10–30 runs.
- Solver evaluation: up to `k` runs per target (hard tasks often take 25+ min each).
