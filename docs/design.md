# Design

Touchstone turns an environment and compute into gated Harbor tasks, and a set of gated
tasks into a benchmark. This document records the design agreed in the December 2026
refactor and why. It was written by two peers, Claude and Gemini Neon, who reviewed the
repository independently, critiqued each other's proposals, and settled every
disagreement below. The working logs (proposals, critiques, research, sign-offs) are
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
      cli/                commands: generate, gate, survey, inspect; ledger_generate.py runs
                          generate one job at a time against the ledger
      harness.py          runs one Harbor job through the active backend; reads results
      survey.py           stage 1
      author.py           stage 2 (and collect)
      fence.py            stage 3
      gate/               stage 4
        __init__.py       gate(): pre-checks, controls, pack check, order of probes, verdicts
        probes.py         wrong, cheat, mutants, alternate, stress
        solver.py         the solver filter: rounds, max pass rate, early stop, fast kill
        record.py         generation.json and task.toml [metadata]; dropped tasks
        ledger_gate.py    gate with the ledger: claim, skip what is done, record per task
        infra.py          tells an infrastructure failure from a task failure
        cheat.sh          the generic cheat attempt
      policy.py           every threshold, with its reason
      settings.py         touchstone.toml and TOUCHSTONE_* env: [backend], [ledger], and
                          the solver in [gate]
      packs.py            the pack contract
      prompts/survey/     survey prompt, as a Harbor task template
      prompts/author/     author prompt, as a Harbor task template
      helpers/            files mounted read-only for the author (scigrade.py)
      agents/             agent aliases, module:Class resolution, agy_host.py
      backends/           local, remote over SSH, and Harbor cloud environments
      ledger/             content-hash keys; sqlite and S3 stores
      human_time.py       expert-hours estimate (indicative)
      generate/           compatibility shim only (see Compatibility)
    examples/             a code environment, a service environment, a minimal pack
    docs/                 this file, gate.md, packs.md, environments.md, backends.md,
                          human-time.md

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
| 14 | Failed tasks | `--keep-failed` | `--keep-failed` and `--failed-dir DIR` | **`--failed-dir DIR` only.** The output directory stays a clean Harbor dataset; one flag is enough. Default unchanged: failed tasks are deleted. |
| 15 | `examples/` | Smoke task kept outside the repo | Code env, service env, minimal pack in the repo | **Neon.** Small, hand-written, statically tested. |
| 16 | Licence files | Not addressed | Root `LICENSE-APACHE` and `NOTICE`, corrected | **Neon.** The NOTICE claimed the templates were unchanged; they have changed. |
| 17 | Version | 0.2.0 | Not addressed, then agreed | **0.2.0.** The command set and import surface change. |
| 18 | Feature commits | Separate from the structural refactor | Interleaved, then agreed | **Separate.** Structure first, every test unchanged; each addition in its own commit. |
| 19 | Remote Docker host | Not addressed | Run one Harbor job on the host over SSH with rsync, not `DOCKER_HOST=ssh://` | **Neon.** A remote daemon resolves bind mounts on the wrong machine. |
| 20 | Ledger store | Not addressed | sqlite locally, S3 with conditional writes when shared | **Neon.** No server. `boto3` is declared through an optional `aws` extra (Harbor's `ec2` extra), not left to arrive transitively. |
| 21 | What to take from outside research now | Red-team probe and pack lint rules now, the rest on a roadmap | Ranked by impact: rewardkit worker, hacker/fixer loop, lint, solver-failure classifier (a ranking, not a request to bundle them into this refactor) | **Red-team probe and lint now.** Both are additive and opt-in. The rewardkit worker is a prompt change, which belongs to the prompt owners; the repair loop and classifier are larger than a refactor should carry. |
| 22 | AWS at scale (raised by Hydrogen: ephemeral `ec2` boots two VMs per trial because fenced tasks grade in a separate verifier, about 660 VMs for a 10-task gate) | Long-lived EC2 Docker hosts reached through `ssh` are the primary AWS path; ephemeral `ec2` stays for isolation | Agreed, and added a multi-host `ssh` pool | **Claude, built by Neon.** Warm layer cache and no per-trial boots. Ephemeral `ec2` is kept and made safe: every instance carries `project=touchstone` and a per-run tag and is terminated when the run ends, on errors too. Tested on a real AWS account. |
| 23 | Default solver (raised by Hydrogen: a hard-coded solver means every worker repeats `--solver-*` as models change) | `[gate] solver_agent` and `solver_model` may be set in `touchstone.toml`; numeric thresholds may not | Agreed, with two guardrails: `[gate]` rejects every numeric threshold, and a CLI `--solver-agent` never pairs with a file model set for another agent | **Both.** The solver is a calibration choice, not a keep rule, and every solve rate records which solver produced it. This narrows decision 9: the file may now also name the solver. |
| 24 | `--max-words` on `gate` | Fence rule only | Added a word-count check to every gate run | **Claude** (Neon agreed and removed it). A check on every gate run is a new keep rule: a hand-written task that gates today would be deleted tomorrow. The limit stays where tasks are written, in `fence`. |
| 25 | Ledger under failure (raised by Hydrogen) | Not addressed | Claim jobs as concurrency frees a slot, heartbeat leases, write each task's record when it finishes, write no gate record after an infrastructure error, include every input that changes an outcome in the key | **Neon.** A crash loses at most the jobs in flight, and an infrastructure failure never marks a good task as dropped for every worker. |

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
| gate | task content (without gate output), architecture, cheat, pack pins and lint rules, non-default thresholds, probe order, red-team on or off | the model-free gate |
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
| Harbor 0.28 (harbor-framework/harbor) | Apache-2.0 | Environment types and the EC2 environment (backends), the `harbor lint` rule API (lint rules in packs). Used as a dependency, not copied. |
| Terminal-Bench (harbor-framework/terminal-bench) | Apache-2.0 | The red-team prompt (`docs/prompts/hack-trial-prompt.md`) for the optional red-team probe; the cheat taxonomy behind `cheat.sh`. |
| harden-v0 (few-sh/harden-v0) | Apache-2.0 | The idea that an agent, not a fixed script, finds task-specific holes. Its repair loop is on the roadmap. |
| Artificial Analysis Optima | none | Ideas only: clean-control jobs where the right answer is "nothing to change". On the roadmap. |
| SWE-gen, SETA, SWE-smith, R2E-Gym, SWE-rebench V2, SWE-bench-Live | Apache-2.0 / MIT | Roadmap only: solver-failure classification, programmatic mutants, clarity rubrics. |

## Roadmap (not in this refactor)

- Run the student's code in tests through `rewardkit.Worker` instead of hand-written
  privilege dropping (a prompt change, for the prompt owners).
- A hacker/fixer repair loop instead of deleting tasks a probe defeats.
- Classify solver failures (spec bug versus real difficulty) before counting them.
- Programmatic mutants for code-shape tasks.
- Clean-control jobs in the survey.
- A Postgres ledger store, if S3 is not enough.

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

