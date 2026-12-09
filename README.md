# Touchstone

**Turn any Docker environment into hard, verified tasks for AI agents.**

Point Touchstone at a codebase or a running service. Agents write tasks for it, attack their
own graders, and run the models you want to test. You get a
[Harbor](https://github.com/harbor-framework/harbor) dataset of tasks that can be solved,
resist cheating, and are as hard as you asked for.

## Quickstart

You need Docker, [uv](https://docs.astral.sh/uv/) and a model API key.

```bash
git clone https://github.com/saml212/touchstone && cd touchstone
uv tool install .
export ANTHROPIC_API_KEY=...

touchstone generate -e examples/code-env -o ./tasks \
  -a claude-code -m anthropic/claude-opus-5-5 -n 2 --no-solver
touchstone inspect ./tasks
```

This writes up to two tasks in about an hour. `--no-solver` skips measuring how hard they are. To use your own system, point `-e` at any
folder with a `Dockerfile`.

## Build a benchmark

Choose the models and how often they should pass. Touchstone writes and tests tasks in parallel
until it has enough.

```bash
touchstone benchmark -e ./my-env -o ./bench --count 10 \
  -a claude-code -m <author-model> \
  --target a=claude-code:<model-a> --target b=codex:<model-b> \
  --band 0.0-0.33
```

## Run a task factory

Keep making tasks, and bank only the ones that meet your condition.

```bash
touchstone factory -e ./my-env --bank ./bank \
  -a claude-code -m <author-model> \
  --target a=claude-code:<model-a> --target b=codex:<model-b> \
  --when "fails(a, 3) and fails(b, 3)"
```

## How it works

1. **Survey:** an agent explores the environment and lists real jobs worth doing.
2. **Author:** one agent per job writes the task, its tests and a solution.
3. **Fence:** grading moves to a separate container the solver can't reach.
4. **Gate:** the solution must pass, cheats and broken solutions must fail, and your models are
   measured.

## Learn more

- [Running Touchstone](docs/operating.md), step by step, for people and agents
- [Bringing your own environment](docs/environments.md)
- [What every kept task has passed](docs/gate.md)
- [Hiding signs of evaluation](docs/profiles.md) from the model
- [Scaling out](docs/backends.md) over SSH or cloud sandboxes
- [Customizing for a domain](docs/packs.md)

To work on Touchstone itself, start with [AGENTS.md](AGENTS.md).

Licensed under [MIT](LICENSE), with parts under [Apache-2.0](licenses/LICENSE-APACHE).
