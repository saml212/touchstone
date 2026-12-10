# Working in this repository

Touchstone turns a Docker environment into verified Harbor tasks: `survey -> author -> fence -> gate`.

## Map

    touchstone/cli/          guide, check, init, run, status, set, survey, generate, gate, harden, modes, inspect
    touchstone/gate/         controls, probes, cheat.sh, solver, triage, records
    touchstone/harden/       harden stage, anti-scaffold check, trials, round loop
    touchstone/modes/        engine, pool, multi-model solver, reports
    touchstone/profiles/     profiles, signal hiding, static audit
    touchstone/prompts/      survey/, author/, harden/, triage/ templates
    touchstone/helpers/      scigrade.py, unpriv.sh
    touchstone/agents/       aliases, auth, harnesses, agy_host.py
    touchstone/backends/     local Docker, SSH, Harbor cloud backends
    touchstone/ledger/       dedupe stores (sqlite, S3)
    touchstone/*.py          survey, author, fence, scout, runfile, runs, capacity, writers, harness, conditions, packs, policy, settings, human_time
    skills/                  agent skill (touchstone/SKILL.md)
    examples/                code-env, service-env, pack-minimal, count-the-lines, temptation-pack
    docs/                    operating.md, environments.md, gate.md, profiles.md, backends.md
    tests/                   offline unit tests (no Docker needed)

## Invariants

- Gate keep rules are a contract; note changes in commits and update `docs/gate.md`.
- Change `touchstone/prompts/` one lesson per commit and state the observation.
- Keep `scigrade.py` stdlib-only and `unpriv.sh` POSIX `/bin/sh`-only.
- Keep positional signatures of `survey`, `author`, `collect`, `fence`, and `gate` intact (`gate()` defaults `concurrent=1`, `stress=0`; CLI `gate` defaults `--n-concurrent 1`, `STRESS=10`); add new options as keyword arguments.
- Require explicit `--solver-agent` (plus `--solver-model` for named Harbor agents) or `--no-solver`; solver errors fail closed.
- Every fenced task uses `verifier.environment_mode = "separate"`.
- Keep `agy-host` pointing to `touchstone.agents.agy_host:AgyHost` and `harness.TEMP_TASK_PREFIXES` synced with all temp-dir prefixes.
- Keep cognitive complexity <= 8 per function, `# SPDX-License-Identifier: Apache-2.0` on Harbor-derived modules, and `licenses/NOTICE` accurate.
- Public repo: no private paths, addresses, credentials, generated tasks, or transcripts.

## Checks

    uv run --locked pytest -q
    uv run --locked ruff check .
    uv run --locked complexipy --max-complexity-allowed 8 touchstone

## Commits

Short subject, blank line, body saying what and why, then `Tested:` with what you ran. No trailers.
