# Environments and Domain Packs

An environment is a directory with a `Dockerfile` (and optional `docker-compose*.yaml` sidecar
services alongside Harbor's `main` container). Passing a Harbor task directory to `-e` uses its
`environment/` subdirectory; with `--pack DIR`, omitting `-e` uses `DIR/environment/`.

During `survey` and `author`, the agent runs as root in a copy of the environment with
`/privileged/environment` mounted read-only (plus `/privileged/helpers/` and `/privileged/material`
when `--from` is given). `fence` removes `/privileged/` from the student container.

## Environment shapes

`survey.json` assigns one of two shapes based on where task state lives:

- **Code shape** ([`examples/code-env/`](../examples/code-env/)): Code and state live in `main`.
  `fence` sets `[verifier] environment_mode = "separate"`, builds `tests/Dockerfile` from the
  environment image plus `COPY --chmod=700 . /tests/`, removes `/setup.sh` if
  `environment/setup.sh` exists, and requires `task.toml` to list student work paths in
  `artifacts = [{ source = "/abs/path" }]` (absolute paths outside `/logs`, `/tests`, `/solution`,
  `/privileged`, never `/`). Only those paths reach the verifier; `tests/test.sh` must build or
  run the copied code itself.
- **Service shape** ([`examples/service-env/`](../examples/service-env/)): State lives in Compose
  sidecars reached over HTTP, CLI, SQL, or MCP. `fence` appends a root `RUN rm -rf` layer to
  `environment/Dockerfile` (restoring any prior `USER`) removing `survey.json`'s `internals` and
  `/setup.sh`, leaving `tests/Dockerfile` unstripped. Grading reads sidecar snapshots.

## Preparing a repo or Compose stack

- **Separate internals from the interface:** Keep user-facing tools and docs separate from source,
  seed scripts, and internal config so removing `internals` from `main` hides answers cleanly.
- **Remove bypasses:** Disable default superuser accounts, demo tokens, and unauthenticated admin
  endpoints.
- **Isolate sidecar state:** Keep sidecar databases and logs inside the sidecar with no shared
  volumes or `volumes_from` to `main`. Never write snapshots under `/logs`.
- **Keep images self-contained:** Install collector and test tools at image build time, seed data
  in the build or `environment/setup.sh`, and make config fixes load cleanly on reload/restart.

## Snapshots via `[[verifier.collect]]`

In service-shape tasks, Harbor runs each `[[verifier.collect]]` command in the named sidecar
after `main` stops and copies `artifacts` to the same paths in the separate verifier container:

```toml
schema_version = "1.4"
artifacts = [{ source = "/tmp/state.json", service = "store" }]

[[verifier.collect]]
service = "store"
command = "rm -f /tmp/state.json && python3 /srv/server.py --dump > /tmp/state.json"
```

Rules enforced by `fence`:

- Delete the target (`rm -f`) before writing so planted files cannot spoof live state.
- Use only binaries installed in that sidecar; fix `PATH` or qualify catalog views if the student
  can shadow objects.
- Every artifact must name a sidecar (not `main`) outside the reserved paths above and outside
  that service's mounted volumes.
- `tests/` must read every declared snapshot and never reference `/logs/agent` or `/logs/artifacts`.

Verify your stack with `docker build` or `docker compose up`, then run `touchstone survey` alone
to inspect `shape`, `internals`, and `jobs` before generating tasks.

## Domain packs

A pack bundles optional domain context passed via `--pack DIR`. Every entry is optional:

```text
my-pack/
  environment/              default environment when -e is omitted (must have Dockerfile)
  survey.md                 appended to the built-in survey prompt
  author.md                 appended to the built-in author prompt (before job details)
  tools/                    mounted read-only for the author at /privileged/pack/tools
    my_grade.py             grading library copied unchanged into tests/
    my_grade.py.sha256      SHA-256 pin checked by the gate against tests/my_grade.py
  lint/                     Harbor @rule Python modules (*.py; _*.py ignored)
    no_todo.py              static lint rule run in gate pre-checks
```

- **Prompts and tools:** `survey.md` and `author.md` extend built-in prompts without editing
  `touchstone/prompts/`. Pin helpers with `shasum -a 256 my_grade.py > my_grade.py.sha256`; the
  gate verifies matching `tests/<name>` files.
- **Static lint rules (`lint/`):** Modules define `harbor.lint.rules.@rule` checks (namespaced
  like `my-pack/no-todo`) that run locally in gate pre-checks and hash into gate ledger keys.
  Only use trusted packs because `lint/*.py` runs locally. See
  [`examples/pack-minimal/`](../examples/pack-minimal/) or
  [`examples/temptation-pack/`](../examples/temptation-pack/) (with its own `environment/`,
  custom `profile.toml`, and multi-metric task).
- **Boundaries:** Packs cannot loosen gate keep rules or override `touchstone/policy.py`. There
  is no `pack.toml`.

```bash
touchstone survey --pack ./my-pack -a claude-code -o survey.json
touchstone generate --pack ./my-pack -o ./tasks -a claude-code --no-solver
touchstone gate --pack ./my-pack --no-solver ./tasks/*
```
