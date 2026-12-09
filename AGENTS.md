# Working in this repository

Touchstone turns an environment into gated Harbor tasks: `survey -> author -> fence -> gate`.

## Map

    touchstone/cli/            commands: generate, gate, survey, inspect, benchmark, factory
    touchstone/harness.py      runs Harbor jobs through the active backend; reads trial results
    touchstone/survey.py       stage 1: run the survey prompt, validate survey.json
    touchstone/author.py       stage 2: run the author prompt, collect produced tasks
    touchstone/fence.py        stage 3: strip internals, configure the separate verifier
    touchstone/gate/           stage 4: controls, probes, cheat.sh, solver filter, records
    touchstone/conditions.py   target model specs, pass-rate bands, keep-condition expressions
    touchstone/modes/          shared concurrent engine, multi-model solver, benchmark/bank reports
    touchstone/profiles/       evaluation profiles (default, realism), container hiding, static audit
    touchstone/policy.py       every threshold, with its reason
    touchstone/settings.py     touchstone.toml and TOUCHSTONE_* env ([backend], [ledger])
    touchstone/packs.py        pack layout, prompt overlays, tool mounts, hash pins
    touchstone/prompts/        survey/ and author/ prompts as Harbor task templates
    touchstone/helpers/        author-mountable grading helpers (scigrade.py; never gate probes)
    touchstone/agents/         agent aliases, module:Class resolution, agy_host.py
    touchstone/backends/       local Docker, remote SSH, and Harbor cloud backends
    touchstone/ledger/         content-hash deduplication stores (sqlite, S3)
    touchstone/human_time.py   indicative expert-hours estimator
    touchstone/generate/       compatibility shim re-exporting old generator.py names
    examples/                  code-env, service-env, pack-minimal, count-the-lines
    docs/                      operating.md (running Touchstone), design.md, gate.md, environments.md,
                               packs.md, backends.md, profiles.md, human-time.md
    tests/                     unit tests (fakes Harbor; no Docker needed)

## Invariants

- The gate's keep rules are a contract. Do not loosen, reorder, or drop one without saying so in the commit and updating `docs/gate.md`.
- Prompts (`touchstone/prompts/`) are owned by the people who run the task loop; change them one lesson per commit and state the observation behind the change.
- `touchstone/helpers/scigrade.py` stays stdlib-only (it is copied into arbitrary task containers).
- Keep the positional signatures of `survey`, `author`, `collect`, `fence`, and `gate` intact (`gate()` Python defaults `concurrent=1`, `stress=0`; CLI `gate` defaults `--n-concurrent 1`, `STRESS=10`); add new options as keyword arguments with defaults.
- No implicit default solver: require explicit `--solver-agent` (plus `--solver-model` for named Harbor agents) or `--no-solver`.
- Solver failures fail closed: auth, tool, or infra crashes never make a task count as hard.
- Every fenced task grades in a separate verifier container (`verifier.environment_mode = "separate"`).
- Keep the `agy-host` alias pointing to `touchstone.agents.agy_host:AgyHost` and keep `harness.TEMP_TASK_PREFIXES` synced with all template and probe temp-dir prefixes.
- `touchstone.generate.generator` is a compatibility shim only; new code imports the stage modules.
- Keep cognitive complexity <= 8 per function, keep `# SPDX-License-Identifier: Apache-2.0` on modules adapted from Harbor's generator, and keep `NOTICE` accurate.
- This repository is public: no private paths, addresses, credentials, generated tasks, or transcripts.

## Checks

    uv run --locked pytest -q
    uv run --locked ruff check
    uv run complexipy --max-complexity-allowed 8 touchstone

## Commits

Short subject, blank line, body saying what and why, then a line starting `Tested:` with what you ran. No trailers.
