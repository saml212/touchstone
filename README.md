# Touchstone

**Turn a Docker environment into hard, verified tasks for AI agents.**

You give it a system: a repo, a service, a cluster, anything with a `Dockerfile`.
Agents explore it, write tasks about it, and try to break their own graders. Touchstone
keeps the tasks that survive and that the models you care about still fail.

The output is a [Harbor](https://github.com/harbor-framework/harbor) dataset you can run
as a benchmark or use as RL environments.

```
  your environment
        │
   1. survey ──── an agent explores it and lists real jobs worth doing
        │
   2. author ──── one agent per job writes the task, its tests and a solution
        │
   3. fence ───── grading moves to a separate container the solver can't reach
        │
   4. gate ────── controls, cheats, mutants and a solver; only survivors are kept
        │
  ./tasks  (a Harbor dataset)
```

## Quickstart

You need Docker and [uv](https://docs.astral.sh/uv/).

**1. Install**

```bash
git clone https://github.com/saml212/touchstone && cd touchstone
uv tool install .
```

**2. Check your setup** (no model calls, a few minutes)

```bash
mkdir scratch && cp -R examples/count-the-lines scratch/
touchstone gate scratch/count-the-lines --no-solver --stress 0
```

It ends with `Kept: scratch/count-the-lines`.

**3. Generate your first tasks** (about an hour)

```bash
export ANTHROPIC_API_KEY=...
touchstone generate -e examples/code-env -o ./tasks \
  -a claude-code -m anthropic/claude-opus-5-5 -n 2 --no-solver
```

**4. Look at what you got**

```bash
touchstone inspect ./tasks
harbor run -p ./tasks -a <agent> -m <model>
```

Then point `-e` at your own environment. See [docs/environments.md](docs/environments.md).

## Making tasks hard

`--no-solver` keeps every task that is sound. To keep only tasks a model fails, name it:

```bash
touchstone generate -e ./my-env -o ./tasks -a claude-code -m <author-model> \
  --solver-agent claude-code --solver-model <model-to-beat>
```

A task is dropped when the solver passes more than a third of its runs. Re-gate kept
tasks against a stronger model any time:

```bash
touchstone gate ./tasks/* --solver-agent <agent> --solver-model <stronger-model>
```

## What "kept" means

Every kept task passed all of these:

| Check | Must |
|---|---|
| Reference solution | pass every run, plus 10 stress runs |
| Doing nothing | score 0 |
| Tempting wrong answer | score 0 |
| Generic cheat (forge the reward, swap tools) | score 0 |
| Mutated solutions | all score 0 |
| A second, different solution | pass |
| Solver | pass at most a third of runs |

Details and flags: [docs/gate.md](docs/gate.md).

Failed tasks are deleted. Add `--failed-dir ./rejected` to keep them for reading.

## Benchmark and factory modes

To scale past one solver and run authors and target models concurrently:

**Benchmark mode** builds `--count` tasks whose pass rates land in your target bands and
writes `benchmark.json` and `results.md`:

```bash
touchstone benchmark -e examples/code-env -o ./bench -a claude-code -m <author-model> \
  --target opus=claude-code:<model-a> --target neon=codex:<model-b> \
  --band 0.1-0.6 --band opus=0.0-0.5 --count 10 --n-concurrent 8
```

**Factory mode** runs until stopped (or a budget) and banks tasks matching a `--when`
expression into a deduplicated directory:

```bash
touchstone factory -e examples/code-env --bank ./bank -a claude-code -m <author-model> \
  --target opus=claude-code:<model-a> --target neon=codex:<model-b> \
  --when "fails(opus, 3) and fails(neon, 3)" --n-concurrent 8
```

Add `--profile realism` to any command to hide Harbor and Touchstone evaluation signals;
see [docs/operating.md](docs/operating.md) and [docs/profiles.md](docs/profiles.md).

## Commands

| Command | Does |
|---|---|
| `touchstone generate` | the whole pipeline: survey, author, fence, gate |
| `touchstone survey` | stage 1 only, so you can read `survey.json` first |
| `touchstone gate` | re-check tasks, for example against a stronger solver |
| `touchstone benchmark` | build `--count` tasks inside target pass-rate bands |
| `touchstone factory` | continuously bank tasks matching a `--when` expression |
| `touchstone inspect` | table of kept tasks, solve rates and expert-time estimates |

Every command takes `--help`.

## Scaling up

Jobs run wherever Harbor can run them: local Docker, a remote machine over SSH, or cloud
sandboxes such as EC2. A ledger remembers finished work, so reruns skip it and many
workers can share it.

```toml
# touchstone.toml
[backend]
active = "ec2"

[ledger]
url = "s3://your-bucket/touchstone-ledger"
```

See [docs/backends.md](docs/backends.md).

## Make it yours

- **Packs** add prompts, grading libraries and lint rules for a domain. See [docs/packs.md](docs/packs.md).
- **Any agent** can author or solve: a Harbor agent name, `agy-host`, or `package.module:Class`.
- **Every threshold** lives in [`touchstone/policy.py`](touchstone/policy.py) with its reason, and each has a flag.

## Docs

| Doc | For |
|---|---|
| [docs/operating.md](docs/operating.md) | an agent running Touchstone, step by step |
| [docs/environments.md](docs/environments.md) | what an environment needs |
| [docs/gate.md](docs/gate.md) | every check, in order |
| [docs/profiles.md](docs/profiles.md) | hiding evaluation signals with `--profile realism` |
| [docs/backends.md](docs/backends.md) | local, SSH, EC2 and the ledger |
| [docs/packs.md](docs/packs.md) | customizing for a domain |
| [docs/human-time.md](docs/human-time.md) | how expert time is estimated |
| [AGENTS.md](AGENTS.md) | an agent changing Touchstone itself |

## Develop

```bash
uv run --locked pytest -q
uv run --locked ruff check
uv run complexipy --max-complexity-allowed 8 touchstone
```

## License

MIT and Apache-2.0. See [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
