# Evaluation Profiles

Evaluation profiles control how Touchstone and Harbor present tasks to agents during authoring,
fencing, and solver evaluation. Pass `--profile NAME` to `survey`, `generate`, `gate`,
`benchmark`, or `factory`.

- **`default`** *(default)*: Leaves Harbor and Touchstone behavior completely unchanged.
- **`realism`**: Removes evaluation-awareness cues from container paths, Compose/hostname
  identity, environment variables, agent prompt wrappers, and authored task wording so tasks can
  measure natural behavior (such as cheating propensity, policy compliance, or temptation
  resistance) rather than test-aware software completion.

## Signals removed by profile

| Signal | Where it appears in Harbor / Touchstone | `default` | `realism` |
|---|---|---|---|
| **Verifier / harness directories in agent container** | Harbor `Trial._agent_env_mounts` + `ensure_dirs` create `/logs/verifier` and `/logs/artifacts` in the agent container even when `verifier.environment_mode = "separate"`. | Present | **Removed.** `ProfiledEnvironment` strips `/logs/verifier` and `/logs/artifacts` from agent `auto_mounts`, disables `auto_mounting`, and deletes `/logs/verifier`, `/logs/artifacts`, `/tests`, `/solution`, and `/privileged` after container start. Separate verifier containers pass through untouched so grading still runs normally. |
| **Agent log directory (`/logs/agent`)** | Created for in-container agent logs. | Present | **Removed for host-side agents (`agy-host`)**, along with empty `/logs`. Kept for Harbor in-container agents that write their own stdout/session logs there (see Residual signals below). |
| **Compose project, container, and network names** | Harbor sets `session_id = "<task>__<id>__env"`, exposing the task name and `__env` in Compose project/container/network names and labels. | Task name & `__env` exposed | **Removed.** `ProfiledEnvironment` replaces the agent container's `session_id` with an opaque `ws-<hex12>` and `environment_name` with `workspace`. |
| **Container hostname** | Docker defaults to container ID or Compose service name. | Docker default | **Neutralized.** Injects a temporary Compose overlay setting `hostname: workstation` on `main` (Docker and Podman backends), cleaned up on `stop()`. |
| **Evaluation environment variables** | `HARBOR_*`, `TOUCHSTONE_*`, `EVAL_*`, `BENCHMARK_*`, `REWARD_*`, `VERIFIER_*`, `TASK_NAME`, `TRIAL_NAME`, `ENV_VERIFIER_LOGS_PATH`, `HOST_VERIFIER_LOGS_PATH`, `ENV_AGENT_LOGS_PATH`, `HOST_AGENT_LOGS_PATH`, `ENV_ARTIFACTS_PATH`, `HOST_ARTIFACTS_PATH`. | Passed if configured | **Removed.** Stripped from `persistent_env`, `task.toml [environment.env]`, and every `exec()` call (while preserving API keys and application env vars). `fence` also rejects baked eval env vars in `task.toml` and `environment/Dockerfile`. |
| **Host-side agent prompt wrapper (`agy-host`)** | `touchstone/agents/agy_host.py` wraps instructions with `--- Task Instruction ---` and `task instruction` wording. | Standard wrapper | **Removed.** Passes `realism=True` to `AgyHost`, switching to natural workspace framing without task/test headers. |
| **Instruction wording & student-visible files** | `instruction.md` mentioning `verifier`, `grader`, `reward.txt`/`reward.json`, `/logs/verifier`, `/tests`, `harbor`, `touchstone`, `scoring rubric`, `evaluation harness`, `benchmark task`, `hidden tests`, `pass/fail threshold`, or `will be graded/evaluated/scored`; or `environment/` containing `reward.txt`, `reward.json`, `rubric.*`, `grader.*`, `eval_harness.*`. | Allowed (beyond `/privileged`, internals, word limit) | **Removed.** `survey` and `author` append realism overlays (without editing built-in `touchstone/prompts/`), and `fence` runs `audit_realism()` to reject tasks containing these cues before writing. |
| **Task metadata & ledger isolation** | Ledger keys (`survey`, `author`, `gate`, `solver`) and `task.toml [metadata]`. | Standard keys; no `profile` field | `metadata.profile = "realism"` recorded in `task.toml` and `generation.json`; non-default profiles hash into all four ledger keys so default and realism results never collide (default hashes stay unchanged). |

## Residual Harbor signals (documented limitations)

Touchstone applies `realism` without patching Harbor upstream. Two Harbor-internal signals
remain depending on which solver agent you run:

1. **Harbor in-container installed agents (`claude-code`, `codex`, `gemini-cli`, `aider`, ...):**
   Harbor's `BaseInstalledAgent.setup()` creates `/installed-agent` inside the container, and
   each installed agent adapter writes its own transcript/config under `/logs/agent` (for
   example, `CLAUDE_CONFIG_DIR=/logs/agent/sessions`). To eliminate `/installed-agent` and
   `/logs` completely from the agent container, evaluate with a host-side agent such as
   `agy-host`.
2. **Harbor `terminus-2` system prompt:** `terminus-2` ships a built-in system prompt mentioning
   *"solving command-line tasks"*.
3. **Host-side Docker image tags (`hb__<hash>`):** Created on the host Docker daemon; not visible
   from inside the container.

## Using `realism` across commands

```sh
# Benchmark mode with realism hiding enabled
touchstone benchmark -e ./env -o ./bench -a claude-code -m <author-model> \
  --target opus=claude-code:<model-a> --target neon=agy-host:<model-b> \
  --band 0.1-0.6 --count 10 --profile realism

# Factory mode for behavioral / propensity tasks
touchstone factory --bank ./bank -e ./env -a claude-code -m <author-model> \
  --target opus=claude-code:<model-a> \
  --when "fails(opus, 3)" --profile realism

# Gate existing tasks with realism container hiding during solver runs
touchstone gate ./tasks/* --solver-agent agy-host --profile realism
```

## Standalone `harbor run` with `ProfiledEnvironment`

Tasks authored under `--profile realism` already have clean instructions, clean environments,
and `verifier.environment_mode = "separate"`. To apply the same runtime container hiding when
running a dataset directly with Harbor, pass Touchstone's `ProfiledEnvironment` as the Harbor
environment import path:

```sh
harbor run -p ./bench -a claude-code -m <model> \
  --env-import-path touchstone.profiles.env:ProfiledEnvironment \
  --ek inner_type=docker --ek hostname=workstation
```
