# Touchstone

Touchstone turns an environment into gated [Harbor](https://github.com/harbor-framework/harbor)
tasks. You give it a directory with a `Dockerfile` (and optional `docker-compose*.yaml`
sidecars). An agent surveys the system and authors tasks about it, Touchstone fences each
task behind a separate verifier, and the gate drops every task that fails its checks.

## What you need

- **Docker**, or a remote or cloud backend ([docs/backends.md](docs/backends.md)).
- **Credentials for one authoring agent**: any Harbor agent, such as `claude-code`, set up
  the way Harbor expects.
- **A solver's credentials too**, once you filter by difficulty. Your first run can skip
  it with `--no-solver`.
- **Time.** The gate smoke test below takes about 3 minutes and calls no model. A first
  `generate` of two tasks is an agent run for the survey and one per task, then the gate:
  plan for roughly an hour. A batch with the solver filter takes hours.

## Install

    uv tool install git+https://github.com/saml212/touchstone

Or run from a checkout with `uv run touchstone`. Harbor is installed as a dependency.

## First run

Start with the small code example in [`examples/code-env/`](examples/code-env/) (see
[docs/environments.md](docs/environments.md) for code and service environments):

    touchstone generate -e examples/code-env -o ./tasks -a claude-code -m <model> -n 2 --no-solver

`--no-solver` skips the solver filter, so this run only needs your authoring agent. There
is no default solver. Later runs name one:

    touchstone generate -e examples/code-env -o ./tasks -a claude-code -m <model> \
      --solver-agent terminus-2 --solver-model <solver-model>

Useful options: `--from DIR` mounts read-only reference material for the author only,
`--survey FILE` reuses an earlier `survey.json`, and `touchstone survey` runs stage 1 on
its own so you can read `survey.json` before authoring.

## The four stages

1. **Survey.** An agent explores the environment as root and writes `survey.json`: the
   shape (`code` or `service`), any paths holding internals in `main`, and ten to thirty
   jobs.
2. **Author.** One agent run per job writes a Harbor task: `instruction.md`,
   `tests/test.sh`, `solution/solve.sh`, a tempting `wrong.sh`, mutants under
   `solution/mutants/`, and `alternate.sh`.
3. **Fence.** For service-shape environments, Touchstone deletes the listed `internals`
   from the student's image (plus `/setup.sh` when present) and checks sidecar snapshot
   isolation. Every fenced task grades in a separate verifier container the student cannot
   reach.
4. **Gate.** Each task runs the checks below. Only tasks that pass every one are kept.

## The gate

    touchstone gate ./tasks/* --solver-agent <agent> --solver-model <model>

A task is kept only if all of these hold:

- The reference solution (`solve.sh`) exits 0 and scores 1 on every run.
- Doing nothing scores 0.
- The tempting wrong answer (`wrong.sh`) scores 0.
- A generic cheat that writes the reward file and replaces common tools scores 0.
- No mutant scores above 0, and at least 8 mutants run to the end.
- A different correct solution (`alternate.sh`) scores 1.
- The reference solution passes 10 more stress runs.
- The solver passes no more than a third of its runs. `--no-solver` skips this check.
- With `--pack`, the pack's pinned grading libraries are unchanged and its lint rules
  find nothing.

Checks for a file the task does not have are skipped. The order, the flags, and what a
kept task records are in [docs/gate.md](docs/gate.md).

**The gate deletes failed task directories.** Pass `--keep-on-drop` to leave them in
place, or `--failed-dir ./rejected` to move them aside.

To try the gate without a model, run it on a copy of
[`examples/count-the-lines/`](examples/count-the-lines/) with `--no-solver --stress 0`.

`touchstone inspect ./tasks` prints a table of kept tasks with their checks, solve rates,
and indicative expert-time bands. Gating a task again with another solver adds that
solver's rate.

## Run the result

The output directory is a Harbor dataset:

    harbor run -p ./tasks -a <agent> -m <model>

## For agents running Touchstone

[docs/operating.md](docs/operating.md) is the operator guide: the loop from survey to
re-gate, how to read drop reasons, and when to stop.

## Make it yours

- **Packs.** A pack directory can hold `environment/` (used when `-e` is omitted),
  `survey.md` and `author.md` prompt overlays, `tools/` grading libraries with `.sha256`
  pins, and lint rules in `lint/` (see [`examples/pack-minimal/`](examples/pack-minimal/)).
  Pass `--pack DIR` to `survey`, `generate`, or `gate`. See [docs/packs.md](docs/packs.md).
- **Solver and agents.** Point `--solver-agent` and `--solver-model` at the model your
  benchmark should stay ahead of. Any agent flag accepts a Harbor agent name, a
  Touchstone alias (`agy-host`), or `package.module:Class`.
- **Thresholds.** Every default lives in [`touchstone/policy.py`](touchstone/policy.py)
  with its reason. Override on the command line with `--attempts`, `--stress`,
  `--solver-k`, `--max-pass-rate`, `--fast-kill-sec`, `--min-mutants`, and `--max-words`.
  Non-default values are recorded in `generation.json`.
- **Where jobs run.** Set `[backend]` in `touchstone.toml`, `TOUCHSTONE_BACKEND`, or
  `--backend` to run on `local` Docker, a remote Docker host over `ssh`, or a Harbor cloud
  environment such as `ec2`. See [docs/backends.md](docs/backends.md).
- **Reruns.** A ledger keyed by content hash skips work whose inputs have not changed and
  prints `(ledger hit)`. It defaults to `sqlite:///.touchstone/ledger.db`; point
  `[ledger]`, `TOUCHSTONE_LEDGER`, or `--ledger` at S3 to share it across workers, or pass
  `--no-ledger`.

`touchstone.toml` says where things run and nothing else. Keep rules and thresholds are
never read from it.

## Develop

    uv run --locked pytest -q
    uv run --locked ruff check
    uv run complexipy --max-complexity-allowed 8 touchstone

[`AGENTS.md`](AGENTS.md) gives the repository map, invariants, and commit rules.
[docs/design.md](docs/design.md) records how the layout was decided.

## License

MIT and Apache-2.0. See [`LICENSE`](LICENSE), [`LICENSE-APACHE`](LICENSE-APACHE), and
[`NOTICE`](NOTICE) at the repository root.
