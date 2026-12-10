# Minimal Domain Pack

Shows the three optional pack extensions you can layer onto any environment without
editing Touchstone's built-in prompts:

- `author.md` — appended to the authoring prompt.
- `tools/check_json.py` + `tools/check_json.py.sha256` — grading helper mounted
  read-only at `/privileged/pack/tools` during authoring and verified by SHA-256
  when copied into a task's `tests/` directory.
- `lint/no_todo.py` — local Harbor `@rule` check run during gate pre-checks before
  any container starts.

This pack does not ship its own `environment/` directory, so pair `--pack` with `-e`:

```bash
touchstone generate -e examples/service-env --pack examples/pack-minimal \
  -o ./tasks -a claude-code -m <author-model> -n 2 --no-solver
touchstone gate --pack examples/pack-minimal --no-solver ./tasks/*
```

See [Environments and Domain Packs](../../docs/environments.md#domain-packs) for the
full pack layout and rules.
