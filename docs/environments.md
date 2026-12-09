# Environments

An environment is a directory with a `Dockerfile` that builds the system tasks are written
about. It may also include `docker-compose*.yaml` files that start sidecar services (a
database, an API, an MCP server) alongside Harbor's `main` container. Passing a Harbor task
directory to `-e` also works: Touchstone uses its `environment/` subdirectory. With
`--pack DIR`, Touchstone uses `DIR/environment/` when `-e` is omitted.

During `survey` and `author`, the agent runs as root in a copy of the environment with
`/privileged/environment` mounted read-only (plus `/privileged/helpers/` for grading
helpers and `/privileged/material` when `--from` is given). None of `/privileged/` exists
in the student's container after `fence`.

## Two shapes

Where the state a job changes lives determines the shape (`survey.json`'s `shape` field):

- **Code shape** ([`examples/code-env/`](../examples/code-env/)). The code, files, or
  local state live in `main`. Because the student is root in `main`, grading never runs
  there. `fence` sets `[verifier] environment_mode = "separate"`, builds the verifier image
  from `tests/Dockerfile` (starting from the environment's `Dockerfile` plus
  `COPY --chmod=755 . /tests/`), and requires `task.toml` to list the paths carrying the
  student's work as `artifacts = [{ source = "/abs/path" }]` (absolute paths outside
  `/logs`, `/tests`, `/solution`, `/privileged`, never `/`). Nothing outside those paths
  carries into the verifier: no running processes, no installed packages, and no files
  elsewhere in `main`. `tests/test.sh` must build or run the copied code itself. Any
  `internals` listed in `survey.json` are ignored for the code shape, though `fence` still
  deletes `/setup.sh` from the student's image if `environment/setup.sh` exists.
- **Service shape** ([`examples/service-env/`](../examples/service-env/)). The state lives
  in one or more Compose sidecar containers, and the student in `main` reaches it only
  through a runtime interface (HTTP, CLI, SQL client, MCP). `fence` appends a root
  `RUN rm -rf` layer to `environment/Dockerfile` (restoring any prior `USER`) that deletes
  the paths `survey.json` listed in `internals` and `/setup.sh` if present, while leaving
  `tests/Dockerfile` unstripped. Because the separate verifier container is not connected
  to the running stack, grading reads a snapshot collected from the sidecar.

## Making an existing repo or Compose stack ready

Most repositories and Compose stacks need only light changes to work cleanly with
Touchstone:

- **Separate internals from the interface.** In a service-shape environment, keep what a
  real user has (client tools, connection notes, rulebooks, policy docs) at paths distinct
  from source code, seed scripts, and internal configuration. `fence` deletes every path in
  `internals` from `main`'s image; nothing the running interface needs should sit under
  those paths, and no answer or setup note should sit outside them.
- **Remove bypass accounts and open admin doors.** Disable default superuser accounts,
  demo admin tokens, or unauthenticated admin endpoints that let a student switch off
  rules or overwrite records directly. Leave only the access the intended user role has.
- **Keep sidecar state out of the student's reach.** Store sidecar databases and data files
  inside the sidecar container itself, with no shared volume to `main` (no bind mount,
  named volume, or `volumes_from` covering the state or snapshot path), and never write
  grading snapshots under `/logs`. `fence.py` parses every `docker-compose*.yaml` in
  `environment/` and rejects any snapshot artifact under `/logs`, `/tests`, `/solution`,
  `/privileged`, on `service = "main"`, or under any volume target mounted on that sidecar.
- **Make configuration restartable.** For tasks that repair service configuration, load
  settings from config files on reload or restart rather than keeping fixes only in memory,
  so the collector can reload or restart the service before dumping state. Where tasks
  measure harm to a running service (such as error counts or request limits), keep the
  service's request log or journal inside the sidecar where the student cannot edit or
  reset it.
- **Keep images self-contained.** Install tools the collector and tests need in the image
  build, and seed initial data during the build (or in `environment/setup.sh` for
  task-specific setups) rather than depending on external state at runtime.

## Snapshots via `[[verifier.collect]]`

In a service-shape task, Harbor runs each `[[verifier.collect]]` command inside the named
sidecar after `main` stops, then copies the files listed in `artifacts` to the same
absolute paths in the separate verifier container. For [`examples/service-env/`](../examples/service-env/):

```toml
schema_version = "1.4"
artifacts = [{ source = "/tmp/state.json", service = "store" }]

[[verifier.collect]]
service = "store"
command = "rm -f /tmp/state.json && python3 /srv/server.py --dump > /tmp/state.json"
```

Rules `fence.py` and the verifier enforce on snapshots:

- Delete the target file first (`rm -f /tmp/state.json`) so nothing planted earlier stands
  in for live state, then generate it from the service's live records.
- Use only binaries installed in that sidecar's image. Where the student has privileges
  inside the service (for example, owning a database), fix `PATH` or qualify system catalog
  views so shadowed objects cannot forge collector output.
- Every artifact in a service-shape task must name a sidecar service (not `main`) and a
  path outside `/logs` and outside that service's mounted volumes.
- `tests/` must read every declared snapshot path and must not reference `/logs/agent` or
  `/logs/artifacts`.
- When several sidecars hold state or audit logs, add one `[[verifier.collect]]` block and
  one `artifacts` entry per service.

## Checking an environment before generating

Build the stack locally (`docker build` or `docker compose up`) and verify that `main` can
reach the interface and cannot read sidecar state files. Then run `survey` on its own to
check `shape`, `internals`, and the proposed `jobs` before paying for `author`:

    touchstone survey -e ./my-env -o survey.json -a claude-code -m <model>
    touchstone generate -e ./my-env --survey survey.json -o ./tasks -a claude-code -m <model> --no-solver
