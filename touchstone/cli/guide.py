"""CLI command: `touchstone guide` (one-page guide for coding agents)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import typer

from ..capacity import DEFAULT_CONCURRENT
from . import app
from .init import QUESTION_SPECS

GUIDE_WORD_LIMIT = 600

_TEMPLATE = """\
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
{ask_person}

Take Touchstone's recommended defaults for everything else (parallel default of {n_concurrent},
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
"""


def _ask_person_bullets(questions: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        f"- {raw.strip()}"
        for item in questions
        if item.get("ask_person")
        and isinstance((raw := item.get("question")), str)
        and raw.strip()
    ]
    return "\n".join(lines)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _default_concurrent(questions: Sequence[Mapping[str, Any]]) -> int:
    for item in questions:
        if item.get("id") == "concurrent":
            if (val := _positive_int(item.get("recommended"))) is not None:
                return val
    return DEFAULT_CONCURRENT


def render_guide(questions: Sequence[Mapping[str, Any]] | None = None) -> str:
    """Render the one-page agent guide from the shared question definitions."""
    source = tuple(q.to_dict() for q in QUESTION_SPECS) if questions is None else questions
    return _TEMPLATE.format(
        ask_person=_ask_person_bullets(source),
        n_concurrent=_default_concurrent(source),
    )


@app.command(short_help="Print the one-page guide for coding agents.")
def guide() -> None:
    """Print the concise agent operating guide for Touchstone."""
    typer.echo(render_guide(), nl=False)
