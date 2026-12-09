# Packs

A pack bundles domain context for a family of environments: an optional default
environment, prompt overlays for the survey and author stages, read-only grading
libraries that the gate verifies by hash, and optional static lint rules.

Packs are passed with `--pack DIR` to `touchstone survey`, `touchstone generate`, and
`touchstone gate`. `generate --pack DIR` applies the pack to survey and author and
forwards `--pack` to gate.

## Directory layout

Every entry in a pack directory is optional:

```text
my-pack/
  environment/              default environment when -e/--env is omitted (must hold Dockerfile)
  survey.md                 text appended to the built-in survey prompt
  author.md                 text appended to the built-in author prompt (before the job addendum)
  tools/                    mounted read-only for the author at /privileged/pack/tools
    my_grade.py             grading library the author copies into tests/ unchanged
    my_grade.py.sha256      SHA-256 pin checked by the gate against tests/my_grade.py
  lint/                     optional directory of Harbor @rule Python modules (*.py; _*.py ignored)
    no_todo.py              example static lint rule run in gate pre-checks
  lint.py                   optional single-file alternative (or complement) to lint/
```

## How each piece works

### `environment/`

When `-e/--env` is not given to `touchstone generate --pack DIR` or
`touchstone survey --pack DIR`, Touchstone uses `DIR/environment/`. An explicit
`-e/--env` always takes precedence over `DIR/environment/`. If neither `-e` nor
`DIR/environment/Dockerfile` exists, the command fails before starting any job.

### `survey.md` and `author.md`

- `survey.md`, when present and non-empty, is appended to the built-in survey
  instruction.
- `author.md`, when present and non-empty, is appended to the built-in author
  instruction, ahead of the per-job assignment (`Assigned job:`, `Shape:`, `Internals:`).
- The built-in prompt files under `touchstone/prompts/` are never modified by a pack.

### `tools/` (author mount and gate hash pins)

- **Author stage:** When `DIR/tools/` exists, Touchstone mounts it read-only inside the
  author container at `/privileged/pack/tools`. This path is separate from
  `/privileged/helpers/scigrade.py`, so a pack can never shadow the built-in `scigrade.py`
  helper. Touchstone also appends a short note to the author prompt naming
  `/privileged/pack/tools` and reminding the author to copy any pack grading library into
  `tests/` unchanged. `survey` does not mount `tools/`.
- **Gate stage:** For every `DIR/tools/*.sha256` file, the gate checks whether the task
  contains `tests/<name>`. If it does, its SHA-256 must match the pinned digest or the
  task is dropped (`tests/<name> differs from the pack's library`). Tasks that do not
  vendor `<name>` are unaffected.
- Pin files use standard `sha256sum` format:

  ```text
  <64-char-hex-digest>  my_grade.py
  ```

  (A bare digest with no filename uses the `.sha256` file's stem as `<name>`.)

  Create a pin with:

  ```sh
  (cd my-pack/tools && shasum -a 256 my_grade.py > my_grade.py.sha256)
  ```

### `lint/` and `lint.py` (static gate lint rules)

A pack may include static lint rules in `DIR/lint/*.py` (files starting with `_` are
treated as helper modules and not scanned directly) and/or `DIR/lint.py`, using Harbor's
`harbor.lint.rules` `@rule` API:

```python
from pathlib import Path

from harbor.lint.rules import Finding, Location, rule


@rule(
    name="my-pack/no-todo",
    description="Fail when instruction.md contains TODO placeholders.",
)
def no_todo(task: Path) -> list[Finding]:
    instruction = task / "instruction.md"
    if not instruction.is_file():
        return []
    return [
        Finding(
            message="TODO left in instruction.md.",
            location=Location(file="instruction.md", line=n),
        )
        for n, line in enumerate(instruction.read_text(encoding="utf-8").splitlines(), 1)
        if "TODO" in line
    ]
```

- **Rule contract:** Every rule name must include a namespace (for example
  `my-pack/no-todo`) and be unique across the pack. Rules receive the resolved task
  directory and return a sequence of `Finding` objects or plain strings. Rules with
  `enabled=False` are loaded but skipped.
- **When they run:** Pack lint rules run locally during the gate's pre-checks, before
  any container starts. Only the pack's own enabled rules run here (Harbor's built-in
  rules are not injected automatically). Any finding drops the task immediately with a
  reason such as `lint [my-pack/no-todo] instruction.md:3: TODO left in instruction.md.`
  and zero Harbor jobs.
- **Trust & errors:** Passing `--pack DIR` to `touchstone gate` or `touchstone generate`
  imports and executes Python code from `DIR/lint/` and `DIR/lint.py` on the local
  machine; use only packs you trust. Invalid rule files (import errors, unnamespaced or
  duplicate rule names, or exceptions raised inside a rule) abort the gate run before
  deleting tasks.
- **Ledger caching:** Both `DIR/lint/` and `DIR/lint.py` are hashed into the gate ledger
  key, so adding or editing a rule automatically re-runs gating.
- See [`examples/pack-minimal/lint/no_todo.py`](../examples/pack-minimal/lint/no_todo.py)
  for a working example.

## What a pack cannot do

A pack adds domain guidance, pinned grading helpers, and additive static lint rules; it
**cannot** loosen gate keep rules, disable probes, or override thresholds (`MIN_MUTANTS`,
`MAX_WORDS`, `ATTEMPTS`, `STRESS`, `SOLVER_K`, `MAX_PASS_RATE`, `FAST_KILL_SEC`,
`MIN_AGENT_SEC`). There is no `pack.toml`, and any extra config files placed in a pack
directory are ignored. Non-default thresholds must be passed explicitly on the command
line (and are recorded in `generation.json`).

## Usage

```sh
# Survey using the pack's environment/ and survey.md
touchstone survey --pack ./my-pack -a claude-code -o survey.json

# Generate (uses my-pack/environment/, appends survey.md/author.md, mounts tools/, forwards --pack to gate)
touchstone generate --pack ./my-pack -o ./tasks -a claude-code --no-solver

# Override the environment while still using the pack's prompts, tools, and pins
touchstone generate -e ./other-env --pack ./my-pack -o ./tasks -a claude-code --no-solver

# Gate existing tasks against the pack's tools/*.sha256 pins
touchstone gate --pack ./my-pack --no-solver ./tasks/*
```
