# Design

Touchstone turns an environment and compute into gated Harbor tasks, and a set of gated
tasks into a benchmark. This document records the design agreed in the December 2026
refactor and why. It was written by two peers, Claude and Gemini Neon, who reviewed the
repository independently, critiqued each other's proposals, and settled every
disagreement below. Before release the two re-checked every addition on its merits and
removed several; rows 21 to 28 record that. The working logs (proposals, critiques, research, sign-offs) are
kept outside the repository.

## The pipeline

    environment ──survey──▶ jobs ──author──▶ tasks ──fence──▶ fenced tasks ──gate──▶ kept tasks

1. **Survey.** An agent explores the environment as root and writes `survey.json`: the
   shape (`service` or `code`), the paths that hold internals, and ten to thirty jobs.
2. **Author.** One agent run per job writes a Harbor task: instruction, test, reference
   solution, a tempting wrong attempt, mutants and an alternate solution.
3. **Fence.** Internals are deleted from the student's image, and grading moves to a
   separate verifier container the student cannot reach.
4. **Gate.** The task is run against controls and probes, then against a solver. A task
   that fails any check is not kept. The keep rules are in [gate.md](gate.md).

Each stage is a module, and each Harbor job goes through one runner. Where the jobs run
(local Docker, a remote Docker host, a cloud) is a backend chosen by configuration.
What has already been done is recorded in a ledger keyed by content hash, so repeated
runs and many workers on many machines skip finished work.

## Layout

    touchstone/
      cli/                commands: generate, gate, survey, inspect
      harness.py          runs one Harbor job through the active backend; reads results
      survey.py           stage 1
      author.py           stage 2 (and collect)
      fence.py            stage 3
      gate/               stage 4
        __init__.py       gate(): pre-checks, controls, pack check, order of probes, verdicts
        probes.py         wrong, cheat, mutants, alternate, stress
        solver.py         the solver filter: rounds, max pass rate, early stop, fast kill
        triage.py         post-solver trajectory triage emitting triage.json per task
        record.py         generation.json and task.toml [metadata]; dropped tasks
        hook.py           the optional ledger hook: claim, skip what is done, record per task
        cheat.sh          the generic cheat attempt
      policy.py           every threshold, with its reason
      settings.py         touchstone.toml and TOUCHSTONE_* env: [backend] and [ledger]
      packs.py            the pack contract
      prompts/survey/     survey prompt, as a Harbor task template
      prompts/author/     author prompt, as a Harbor task template
      prompts/triage/     post-solver trajectory triage prompt, as a Harbor task template
      helpers/            files mounted read-only for the author (scigrade.py)
      agents/             agent aliases, module:Class resolution, agy_host.py
      backends/           local, remote over SSH, and Harbor cloud environments
      ledger/             content-hash keys; sqlite and S3 stores
      human_time.py       expert-hours estimate (indicative)
      generate/           compatibility shim only (see Compatibility)
    examples/             a code environment, a service environment, a minimal pack,
                          and count-the-lines, a small task for trying the gate
    docs/                 this file, operating.md, gate.md, packs.md, environments.md,
                          backends.md, human-time.md

## Decisions

Each row gives both positions and the outcome. "Both" means the two proposals agreed
from the start.

| # | Question | Claude | Neon | Decision and why |
|---|---|---|---|---|
| 1 | The September capture/survey/review/train product (85% of the code, untouched since 2026-09-26; the pipeline imports none of it) | Remove in one isolated commit | Remove all of it | **Both.** One commit, so it is reviewable and revertable. It stays in history at tag `v0.1.13`. |
| 2 | Where the stage modules live | Top level | Top level, plus a shim at `touchstone/generate/` | **Neon.** The loop's own scripts import `touchstone.generate.generator` and `touchstone.cli.generate`, so both shims stay until those callers move. |
| 3 | Simplify gate internals (`Harness`, `Runs`, `TwinProbe`) or move them intact | Simplify (prototype: 126 fewer lines, 151 tests unchanged) | Move intact for merge safety, then conceded | **Claude.** Neon's count of the loop's last ten commits: seven touched only prompts, one added a 15-line helper. Merge risk is low; the symbol map below covers ports. |
| 4 | Gate as one file or a package | Package, then conceded to one file | One file, then conceded to a package | **Package.** Both moved; the deciding fact is size: after simplification the gate is still about 480 lines, twice any other module. |
| 5 | `prompts/` or `templates/` | `prompts/`, then conceded | `templates/`, then conceded | **`prompts/`.** The files are the product's prompts; that is what a reader looks for. Child directories keep the names `survey` and `author` (temp-dir prefixes depend on them). |
| 6 | Where `cheat.sh` lives | `helpers/` | `gate/` | **Neon.** `helpers/` is mounted into the author's container; an adversarial gate fixture does not belong in a mounted directory. |
| 7 | Where agent aliases live | `agents/` | runner | **Claude** (Neon agreed). Agent resolution sits next to the agents. |
| 8 | Thresholds | `policy.py` + a few flags | `touchstone.toml` + `pack.toml` + env, five levels; then moved to `policy.py` | **`policy.py` + flags.** A config file that changes keep rules makes a verdict hard to audit. Non-default values are recorded in `generation.json` (Neon's addition). |
| 9 | A config file at all | Removed `config.py`; accepted a file once backends needed one | Designed `[backend]` and `[ledger]` in `touchstone.toml`, dropped thresholds from it | **`touchstone.toml` holds only where things run**: `[backend]` and `[ledger]`. Never keep rules. Precedence: flag > env > file > default. |
| 10 | Packs | `survey.md`/`author.md` overlays, `environment/` as the default `-e` | Overlays, plus mount `tools/` for the author, plus `pack.toml`; adopted the `environment/` default | **Both, without `pack.toml`.** `environment/` is the default environment; `tools/` is mounted for the author, because the author prompt already tells authors to copy the pack's grading library, which only works if it is mounted. A pack adds prompts, tools and lint rules; it cannot loosen the gate. |
| 11 | Commands | `generate`, `gate`, maybe `survey` | `generate`, `gate`, `survey`, `inspect`, `doctor`; then dropped `doctor` | **`generate`, `gate`, `survey`, `inspect`.** Backend preflight runs at the start of `generate`, `gate` and `survey` instead of a `doctor`; `inspect` only reads files and works offline. |
| 12 | `human_time` in `inspect` | Keep it out: a 2.4x error band looks official in a summary | Show it, labelled indicative | **Neon.** `inspect` prints the band (low to high), never a single number. |
| 13 | Survey dedupe floor (old audit finding 6) | Fix now | Fix now, then: warn only | **Neon.** A test pins the current contract, and saved surveys may rely on it. Warn when fewer than five distinct jobs remain. |
| 14 | Failed tasks | `--keep-failed` | `--keep-failed` and `--failed-dir DIR` | **`--failed-dir DIR`**, so the output directory stays a clean Harbor dataset. Default unchanged: failed tasks are deleted. `pebble/generator-quality` later added `--keep-on-drop`, which leaves them in place; the two cannot be combined. |
| 15 | `examples/` | Smoke task kept outside the repo | Code env, service env, minimal pack in the repo | **Neon.** Small, hand-written, statically tested. |
| 16 | Licence files | Not addressed | Root `LICENSE-APACHE` and `NOTICE`, corrected | **Neon.** The NOTICE claimed the templates were unchanged; they have changed. |
| 17 | Version | 0.2.0 | Not addressed, then agreed | **0.2.0.** The command set and import surface change. |
| 18 | Feature commits | Separate from the structural refactor | Interleaved, then agreed | **Separate.** Structure first, every test unchanged; each addition in its own commit. |
| 19 | Remote Docker host | Not addressed | Run one Harbor job on the host over SSH with rsync, not `DOCKER_HOST=ssh://` | **Neon.** A remote daemon resolves bind mounts on the wrong machine. |
| 20 | Ledger store | Not addressed | sqlite locally, S3 with conditional writes when shared | **Neon.** No server. `boto3` is declared through an optional `aws` extra (Harbor's `ec2` extra), not left to arrive transitively. |
| 21 | What to take from outside research now | Pack lint rules now, the rest on a roadmap (an opt-in red-team probe was built and then dropped on re-check) | Ranked by impact: rewardkit worker, hacker/fixer loop, lint, solver-failure classifier; agreed to keep simplified pack lint rules (`lint/` via Harbor's `@rule` API) and drop `--red-team` | **Pack lint rules (`lint/`) only.** Deterministic, zero-LLM, and reuses Harbor 0.28's `@rule` API. `--red-team` was dropped because without trajectory review it deletes legitimate solves; `rewardkit.Worker` belongs to the prompt owners; the repair loop and solver-failure classifier stay on the roadmap. |
| 22 | AWS at scale. Fenced tasks grade in a separate verifier, so ephemeral `ec2` boots two VMs per trial (measured: one small task gated in 2434 s on 12 `c7i.large` VMs, against about 160 s on local Docker) | Long-lived EC2 Docker hosts reached through `ssh` are the main AWS path; ephemeral `ec2` stays for isolation | Agreed; added a multi-host `ssh` pool, then proposed removing it on re-check | **Both.** One worker per long-lived host, sharing an S3 ledger: warm layer cache and no per-trial boots. The pool is gone: Touchstone awaits one job at a time, so spreading jobs over hosts added no parallelism and lost cache locality. Ephemeral `ec2` tags every instance with `project=touchstone` and a per-run tag and terminates them when the run ends, including on error or interrupt (checked on AWS). |
| 23 | A default solver in `touchstone.toml` (`[gate] solver_agent`, `solver_model`, and `TOUCHSTONE_SOLVER_*`) | Proposed it; on re-check, remove | Agreed with guardrails; on re-check, remove | **Removed.** While the refactor ran, `pebble/generator-quality` made the solver a required flag (`--solver-agent` or `--no-solver`) on purpose. A file default would undo that and hide which solver produced a solve rate. Decision 9 stands as written: the file says where things run and nothing else. |
| 24 | `--max-words` on `gate` | Fence rule only | Added a word-count check to every gate run | **Claude** (Neon agreed and removed it). A check on every gate run is a new keep rule: a hand-written task that gates today would be deleted tomorrow. The limit stays where tasks are written, in `fence`. |
| 25 | The ledger under crashes, many workers and infrastructure errors | Verified the stores (S3 against a real bucket: 1 of 16 racers claims, a stale etag is refused, an expired lease is stolen once) | Claim each job separately, renew leases while work runs, write each task's record when it finishes, release the claim instead of recording a verdict after an infrastructure failure, hash every input that changes an outcome into the key | **Neon** (Claude verified). A crash loses at most the jobs in flight, and an outage never marks a good task as failed for every worker. |
| 26 | Simplicity. Neon's last review found three hotspots: gate and generate each had a second copy for the ledger, `privileged.py` wrapped every method of the environment it held, and `ssh.py` was larger than its job | Asked Neon to lead, reviewed each diff | Rewrote all three | **Both.** One gate path and one generate path, with the ledger as a hook that does nothing when it is off. `privileged.py` returns the inner environment with uploads attached. `ssh.py` keeps one host, one staging layout and the variable names Harbor itself resolves. About 1,700 fewer lines in `touchstone/`. |
| 27 | One ledger record per gated task, or two (model-free gate, solver) | One record with every setting in the key | Two kinds, with a short rule for when an earlier record is strict enough | **Neon.** Gating a task again with another solver is the normal way to place it on the curve, and with two records that run reuses the model-free gate. |
| 28 | The opt-in red-team probe (`--red-team`) built under decision 21 | Keep: opt-in and additive | Drop | **Neon.** The probe dropped any task where the red-team agent scored above 0, and nothing read the trajectory, so an agent that simply solved the task got it deleted. It had never run on a real task. It returns with the repair loop on the roadmap, with trajectory review. |

## Execution backends

One switch, `[backend] active` in `touchstone.toml`, `TOUCHSTONE_BACKEND`, or
`--backend`, selects where Harbor jobs run. The CLI is the same everywhere.

- `local`: Harbor's Docker environment on this machine (colima on a Mac, or Linux).
- `ssh`: one Harbor job at a time on a remote Docker host, such as a Mac mini on
  Tailscale. Inputs go over with rsync, `harbor run --config` runs there, results come
  back, paths are remapped.
- any Harbor environment type (`ec2`, `modal`, `daytona`, `gke`, `e2b`, ...): passed
  through to Harbor with its options from `[backend.<type>]`. AWS EC2 is the documented
  cloud path; its default instance type (`m7i-flex.large`) is x86-64, which also verifies
  tasks on amd64.

Harbor's cloud environments either turn read-only host mounts into empty directories
(the Docker-in-Docker ones) or ignore them (`gke`, `modal` direct), so the files the
survey and author runs see under `/privileged/` are uploaded after the container starts
by a small wrapper environment. See [backends.md](backends.md).

## Ledger

One record per unit of work (claimed, done or failed), keyed by a hash of what produces it:

| kind | key hashes | lets a worker skip |
|---|---|---|
| survey | environment tree, material tree, survey prompt, pack survey overlay | the survey |
| author | survey key, environment and material trees, job, its addendum and which repeat it is, author prompt, pack overlay and tools, helpers | authoring a job |
| gate | task content (without gate output), architecture, cheat, pack pins and lint rules, non-default thresholds | the model-free gate |
| solver | task content (without gate output), architecture, solver agent and model, max pass rate, fast-kill time | the solver runs |

A worker claims a key with a lease before doing the work, so two workers do not author
the same job. A looser run never satisfies a stricter one: fewer attempts or stress runs,
or a smaller solver k, than the request asks for means the work runs again. Leases are
renewed while work runs, each task's record is written when that task finishes, and an
infrastructure failure releases the claim instead of recording a verdict. Local store: sqlite in WAL mode. Shared store: S3 with conditional writes
(`If-None-Match`, `If-Match`). `--no-ledger` turns it off.

## What we took from where

Researched in December 2026. Only Apache-2.0 and MIT code is copied, with attribution in
`NOTICE`. Projects without an Apache-2.0 or MIT licence informed ideas only.

| Source | Licence | Taken |
|---|---|---|
| Harbor's task generator (the saml212/harbor fork, b8835d6) | Apache-2.0 | The pipeline itself, ported in 2026-12 and changed since. |
| Harbor 0.28 (harbor-framework/harbor) | Apache-2.0 | Environment types and the EC2 environment (backends), the `harbor lint` rule API (lint rules in packs). Used as a dependency, not copied. `rewardkit.Worker` is on the roadmap. |
| Terminal-Bench (harbor-framework/terminal-bench) | Apache-2.0 | The cheat taxonomy behind `cheat.sh` (issue 2086). |
| harden-v0 (few-sh/harden-v0) | Apache-2.0 | Roadmap only: iterative hacker/fixer verifier-hardening loop. |
| SWE-gen (abundant-ai/SWE-gen), SETA (camel-ai/seta) | Apache-2.0 | Roadmap only: solver-failure classification (spec bug versus genuine difficulty). |

## Roadmap (not in this refactor)

- Run the student's code in tests through `rewardkit.Worker` instead of hand-written
  privilege dropping (a prompt change, for the prompt owners; Linux/Colima/EC2).
- A bounded hacker/fixer repair loop instead of deleting tasks a probe defeats.
- Classify solver failures (spec bug versus genuine difficulty) before counting them.

## Compatibility

Unchanged: `touchstone generate` and `touchstone gate` and every flag they had,
including those added on `pebble/generator-quality` while the refactor ran
(`--max-pass-rate`, `--fast-kill-sec`, `--probe-first`, `--keep-on-drop`,
`--n-concurrent`, and the required solver), which were merged and ported into the
new layout,
`--pack`, `--solver-agent agy-host`, the alias target
`touchstone.agents.agy_host:AgyHost`, the prompt text, every keep rule, the shapes of
`generation.json` and `task.toml [metadata]`, and the positional signatures of `survey`,
`author`, `collect`, `fence` and `gate`.

Shim, kept until the loop's scripts move: `touchstone.generate.generator` re-exports
the old names. `touchstone.cli.generate` keeps its path (`run_async`, `_report`).

Added and then removed during this refactor (none of these was ever on `main`): the
`[gate]` section of `touchstone.toml` and `TOUCHSTONE_SOLVER_AGENT` /
`TOUCHSTONE_SOLVER_MODEL` (decision 23), `[backend.ssh] hosts` and
`keep_remote_on_error` (decision 22), `--red-team` (decision 28), and the single-file
`lint.py` form of pack lint rules (use `lint/`).

Removed: `init`, `version` (use `--version`), `demo`, `serve`, `bench`, `jobs`, `doctor`, `review`, the old
`survey <repo>`, `survey-bench`, `train`, and `touchstone.trace()` with the rest of the
September product (tag `v0.1.13`).

### Moved and renamed

| Before | After |
|---|---|
| `touchstone/generate/generator.py` | `harness.py`, `survey.py`, `author.py`, `fence.py`, `gate/`, `policy.py`, `agents/__init__.py` (the old path re-exports them) |
| `touchstone/generate/survey/`, `author/` | `touchstone/prompts/survey/`, `prompts/author/` |
| `touchstone/generate/cheat.sh` | `touchstone/gate/cheat.sh` |
| `touchstone/generate/helpers/scigrade.py` | `touchstone/helpers/scigrade.py` (mount path unchanged) |
| `touchstone/generate/human_time.py` | `touchstone/human_time.py` |
| `touchstone/generate/HUMAN_TIME_METHOD.md` | `docs/human-time.md` |
| `touchstone/generate/LICENSE`, `NOTICE` | `LICENSE-APACHE`, `NOTICE` |
| `tests/test_generate.py` | `tests/test_{survey,author,fence,gate,solver,cli}.py` |

### Where the old generator's functions went

Every function of `touchstone/generate/generator.py` kept its name, except where noted.

| Module | Functions |
|---|---|
| `harness.py` | `_build_template_tasks`, `_exit_codes`, `_files`, `_job_name`, `_mkdir`, `_mount`, `_read_exit_code`, `_reward_runs`, `_run_template`, `_trial_errors`, `_trial_key`, `_trial_reward`, `_verdict`, `material_hashes`; `_run`, `_rewards` and `_own_twins` became `Harness.run` and `Runs` |
| `survey.py` | `_job_key`, `_valid_internal`, `_valid_jobs`, `check_survey`, `dedupe_jobs`, `load_survey`, `survey` |
| `author.py` | `_collect_one`, `_validate_copies`, `author`, `collect`, `mutants` |
| `fence.py` | `_check_expert_time`, `_check_instruction`, `_check_snapshot`, `_check_workspace`, `_load_task_toml`, `_mounts`, `_needs_snapshot`, `_prepare_separate_verifier`, `_service_targets`, `_snapshot_sound`, `_strip_dockerfile`, `_verifier_copies`, `_volume_target`, `_workspace_sound`, `fence` |
| `gate/__init__.py` | `gate`, `_control_reason`, `_vendored_reasons`; `_gate_reasons` became `_judge_controls`; `_run_probes` became `_run_probe_steps` with fast and heavy steps |
| `gate/probes.py` | `_alternate_reason`, `_code_lines`, `_mutant_fate`, `_mutant_reason`, `_probe_mutants`, `_run_twins`, `_stress`, `_wrong_reason`, `same_script`; `_probe_wrong_attempts`, `_probe_cheats` and `_probe_alternates` became `WRONG_PROBE`, `CHEAT_PROBE` and `ALTERNATE_PROBE` |
| `gate/solver.py` | `_filter_by_solver`, `_require_graded`, `_solver_graded_reward`, `_solver_passes`, `_solver_trial_error`; `_solver_drop_reason` and `_solver_task_runs` became the round-by-round helpers ported from `generator-quality` |
| `gate/record.py` | `_apply_gate_verdicts`, `_earlier_manifest`, `_publish`, `_solve_rates`, `_solver_label` |
| `packs.py` | `_pinned` |
| `agents/__init__.py` | `agent_config` |

