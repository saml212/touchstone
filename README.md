# Touchstone

Turn any Docker environment into hard, verified tasks for AI agents.

Point Touchstone at a codebase or running service. It explores the system, writes tasks with tests and working solutions, checks that they cannot be gamed, and tests them on your models. You get a [Harbor](https://github.com/harbor-framework/harbor) dataset at the difficulty you asked for.

## Give this to your agent

Install Touchstone and have your coding agent run `touchstone guide` (or point it at [`skills/touchstone/SKILL.md`](skills/touchstone/SKILL.md)):

```bash
uv tool install touchstone-bench
touchstone guide
```

Then ask:

> Use Touchstone to build 10 hard tasks for `./my-env` targeting `<model-a>` and `<model-b>`, stopping after 30 attempts.

Your agent checks setup, asks only for your goal, models, difficulty, and limits, confirms the plan, and runs in the background.

## Run it yourself

You need Docker, [uv](https://docs.astral.sh/uv/), and API keys or a signed-in coding agent.

```bash
touchstone check
touchstone init
touchstone run touchstone-run.toml
```

`touchstone init` asks the same questions in your terminal (Enter accepts defaults) and writes `touchstone-run.toml`. Add `--detach` to run in the background and check with `touchstone status`. For direct flags, see [Running Touchstone](docs/operating.md).

## How it works

1. **Explore:** an agent inspects your environment and proposes real work.
2. **Write:** one agent per task writes the prompt, tests, and solution.
3. **Isolate:** grading moves to a separate container the solver cannot reach.
4. **Verify:** the solution passes repeatedly, broken attempts and cheats fail, and your models are measured.
5. **Review:** failing runs are checked for unfair tests, and easy tasks can be tightened.

## Learn more

- [Agent skill](skills/touchstone/SKILL.md)
- [Running Touchstone](docs/operating.md) — setup, background runs, and CLI flags
- [Environments and packs](docs/environments.md) — your repo, service, or pack
- [How tasks are checked](docs/gate.md) — every rule a kept task passes
- [Evaluation profiles](docs/profiles.md) — hiding test cues and custom metrics
- [Backends and scaling](docs/backends.md) — local Docker, SSH, cloud, and ledgers

Contributing: [AGENTS.md](AGENTS.md). For examples or development, clone the repo: `git clone https://github.com/saml212/touchstone && cd touchstone && uv tool install .`. License: [MIT](LICENSE) and [Apache-2.0](licenses/LICENSE-APACHE).
