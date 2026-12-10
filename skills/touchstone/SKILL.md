---
name: touchstone
description: Turn a Docker environment into hard, verified Harbor tasks for AI agents. Use when asked to generate, calibrate, or curate a benchmark or task bank with Touchstone.
---

# Touchstone Agent Guide

## When to use Touchstone

Turn a Docker environment (codebase or Compose service) into hard, verified Harbor tasks,
a multi-model benchmark, or a task bank, or curate existing Harbor tasks. Skip for prompt-only
tests without Docker. Install with `uv tool install touchstone-bench` (or clone the repo for
examples and contributing).

## Command sequence

Pass `--json` so stdout is one JSON object (`"version": 1`) and logs go to stderr. Errors
return `code`, `message`, and `next_command`; follow `next_command` instead of guessing flags.

```bash
touchstone check --json
touchstone init --questions --json
touchstone init --answers answers.json --json
touchstone run touchstone-run.toml --dry-run --json
touchstone run touchstone-run.toml --detach --json
touchstone status ./tasks/.touchstone --json
touchstone wait ./tasks/.touchstone --timeout 300 --json
touchstone stop ./tasks/.touchstone
```

- `check`: verify backend and credentials first.
- `init --questions` / `--answers`: get detected setup and choices, then write
  `touchstone-run.toml` (`-` reads stdin) or get all fixes at once.
- `run --dry-run` / `--detach`: confirm writers, solvers, harnesses, keep rule, limits, and
  accounts before spending, then run in the background (re-running resumes cleanly).
- `inspect`: read kept tasks offline (`touchstone inspect ./tasks --json`).

## What to ask the person

Ask only for choices marked `ask_person: true`:
- What is your goal: build a fixed-size benchmark or run a continuous task factory?
- Which Docker environment directory should tasks be built from (empty if curating from_tasks or using a pack with environment/)?
- Which models should tasks be tested against? Name models (e.g. claude-opus-5-5, gpt-6.2-astra) or [alias=]harness:model specs.
- How many kept tasks do you want in the benchmark?
- What pass-rate band should kept benchmark tasks fall in? Use MIN-MAX (overall) or ALIAS=MIN-MAX (per model).
- What keep condition should the factory use (e.g. 'fails(a, 3) and fails(b, 3)')?
- Spending cap: maximum candidate tasks to author or curate (empty for no cap)?
- Factory cap: maximum new tasks to add to the bank (empty for no cap)?
- Time limit in minutes (empty for no time limit)?

Take Touchstone's recommended defaults for everything else (parallel default of 4,
backend, harness, and study-and-harden scouting: one attempt each by several models, study how
they solved it, make one fair change, up to five rounds, stopping early if progress stalls)
unless the person says otherwise.

## What never to do

- Never lower difficulty thresholds, disable zero-pass triage, or relax gate checks.
- Never hide a failed check, drop reason, or triage defect.
- Never spend past task or time limits, or start a run before confirming `--dry-run`.
- Never print, ask for, or write API keys or tokens into files; ask the person to sign in
  or export env vars.
- Never run interactive `touchstone init` without a terminal or long jobs in a foreground shell.

## How to read status

`status` and `wait` return `state` (`running`, `goal_met`, `limit_reached`, `stopped`,
`crashed`), kept vs goal, drop counts and reasons, active stages/rounds, per-model pass rates,
blockers (`slot`, `rate_limit`, `disk`, `sign_in`), stalled jobs, and `next`.

- While `running`, call `wait --timeout 300 --json` instead of polling.
- Follow `next`: ask the person if blocked on sign-in or setup; resume `crashed` runs with
  `touchstone run touchstone-run.toml --detach --json`; resize live concurrency only when needed
  (`touchstone set ./tasks n_concurrent=6 --json`).
- When done, report kept task paths, per-model pass rates with attempt counts, and drop reasons.
