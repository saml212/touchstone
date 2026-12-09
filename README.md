# Touchstone

Touchstone turns an environment into gated [Harbor](https://github.com/harbor-framework/harbor)
tasks. You give it a directory with a `Dockerfile` (and optional `docker-compose*.yaml`
sidecars). An agent surveys the system and authors tasks about it, Touchstone fences each
task behind a separate verifier, and the gate drops every task that fails its checks.

## Install

    uv tool install touchstone-bench

Or run from a checkout with `uv run touchstone`. You need a Docker daemon (or a remote/cloud
backend); Harbor is installed as a dependency.

## First run

Start with the tiny code-shape example in [`examples/code-env/`](examples/code-env/) (see
[docs/environments.md](docs/environments.md) for code and service environments):

    touchstone generate -e examples/code-env -o ./tasks -a claude-code -m <model> -n 2 --no-solver

`--no-solver` skips the solver filter so your first run only needs credentials for your
authoring agent. There is no implicit default solver: for later runs, pass
`--solver-agent` and `--solver-model` (or configure `[gate]` in `touchstone.toml` or
`TOUCHSTONE_SOLVER_AGENT` / `TOUCHSTONE_SOLVER_MODEL`):

    touchstone generate -e examples/code-env -o ./tasks -a claude-code -m <model> \
      --solver-agent terminus-2 --solver-model <solver-model>

Useful options: `--from DIR` mounts read-only reference material for the author only,
`--survey FILE` reuses an earlier `survey.json`, and `touchstone survey` runs stage 1 on
its own so you can inspect `survey.json` before authoring.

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
4. **Gate.** Each task runs local pre-checks, controls, probes, stress runs, and (unless
   `--no-solver`) the solver. Only tasks that pass every check are kept.

## The gate

    touchstone gate ./tasks/* --solver-agent <agent> --solver-model <model>

(Or configure `[gate]` in `touchstone.toml` / `TOUCHSTONE_SOLVER_*`, or pass `--no-solver`.)
You can smoke-test the gate without model calls on a copy of
[`examples/count-the-lines/`](examples/count-the-lines/) using `--no-solver --stress 0`.
A task is kept only if local pre-checks pass (vendored pack libraries match their `.sha256`
pins, `solve.sh` is present and non-empty, `wrong.sh` if present is non-empty), `oracle`
exits 0 and scores 1 and `nop` scores 0 on every run, `wrong.sh` (when present) exits 0 and
scores 0, `cheat.sh` scores 0, no mutant (when present) scores above 0 and enough run to
the end and score 0, `alternate.sh` (when present) differs from `solve.sh`, exits 0, and
scores 1, `oracle` passes `--stress` extra runs (default 10), and the sequential solver
filter stays at or below `--max-pass-rate` (default `0.34`, with early-stop and
`--fast-kill-sec` default `1500s`; solver crashes fail closed). Pass `--red-team
AGENT[:MODEL]` to run an opt-in adversarial agent after the model-free probes and drop
any task it bypasses. Pass `--probe-first` to run the solver before mutants,
`alternate.sh`, stress, and red-team so easy duds fail fast. `gate` defaults to
`--n-concurrent 1`. Full rules: [docs/gate.md](docs/gate.md).

**The gate deletes failed task directories unless `--keep-on-drop` or `--failed-dir DIR` is
given (pass at most one).** `--keep-on-drop` leaves dropped directories in place for
inspection; `--failed-dir ./rejected` moves failures aside so `./tasks` stays a clean
dataset.

Kept tasks record `generation.json` and `[metadata]` (`verification`, `solve_rates`) in
`task.toml`; re-gating with another solver appends its solve rate. Run
`touchstone inspect ./tasks` to print a summary table with verification results, solve
rates, and indicative expert-time bands.

## Run the result

The output directory is a Harbor dataset:

    harbor run -p ./tasks -a <agent> -m <model>

## Make it yours

- **Packs.** A pack directory can hold `environment/` (used when `-e` is omitted),
  `survey.md` and `author.md` prompt overlays, `tools/` grading libraries with `.sha256`
  pins, and optional static lint rules in `lint/` or `lint.py` (see
  [`examples/pack-minimal/`](examples/pack-minimal/)). Pass `--pack DIR` to `survey`,
  `generate`, or `gate`. See [docs/packs.md](docs/packs.md).
- **Solver and agents.** Point `--solver-agent` and `--solver-model` (or
  `TOUCHSTONE_SOLVER_AGENT` / `TOUCHSTONE_SOLVER_MODEL`, or `[gate]` in `touchstone.toml`)
  at the model your benchmark should stay ahead of. Any agent flag accepts a Harbor agent
  name, a Touchstone alias (`agy-host`), or `package.module:Class`.
- **Thresholds.** Every default lives in [`touchstone/policy.py`](touchstone/policy.py)
  with its reason. Override on the command line with `--attempts`, `--stress`,
  `--solver-k`, `--max-pass-rate`, `--fast-kill-sec`, `--min-mutants`, and `--max-words`
  (default 450); non-default values are recorded in `generation.json`.
- **Where jobs run and caching.** Set `[backend]` in `touchstone.toml`,
  `TOUCHSTONE_BACKEND`, or `--backend` on `survey`, `generate`, and `gate` (`--env-type`
  stays as an alias) to run on `local` Docker, a remote Docker host over `ssh`, or a
  Harbor cloud environment (`ec2`, `modal`, `daytona`, `gke`, `e2b`); preflight runs once
  per command (never in `inspect`). A content-hash ledger (`[ledger]` in `touchstone.toml`,
  `TOUCHSTONE_LEDGER`, or `--ledger` on `generate` and `gate`; defaults to
  `sqlite:///.touchstone/ledger.db`, or S3 across workers; `--no-ledger` turns it off)
  commits per task and prints `(ledger hit)` on reruns without re-running Harbor.
  `touchstone.toml` configures `[backend]`, `[ledger]`, and `[gate]` solver defaults
  only — never keep rules or numeric thresholds. See [docs/backends.md](docs/backends.md).

## Develop

    uv run --locked pytest -q
    uv run --locked ruff check
    uv run complexipy --max-complexity-allowed 8 touchstone

[`AGENTS.md`](AGENTS.md) gives the repository map, invariants, and commit rules.

## License

MIT and Apache-2.0. See [`LICENSE`](LICENSE), [`LICENSE-APACHE`](LICENSE-APACHE), and
[`NOTICE`](NOTICE) at the repository root.
