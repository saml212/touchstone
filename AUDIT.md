# Audit of `d6f11ec..2200ac4`

Scope: `git diff d6f11ec..2200ac4` (`e907a31`, `1744620`, `2200ac4`) across `touchstone/generate/generator.py`, `touchstone/cli/generate.py`, `touchstone/generate/survey/instruction.md`, `touchstone/generate/author/instruction.md`, and `tests/test_generate.py`, audited against installed `harbor==0.23.0` (`.venv/lib/python3.13/site-packages/harbor`).

Baseline test suite at `2200ac4`: `uv run --locked pytest -q` passed (831 passed, 2 skipped), `ruff check touchstone tests` clean, `complexipy --max-complexity-allowed 8` clean on touched files.

Findings are ranked from highest to lowest severity. Every finding includes exact `file:line` references at `2200ac4`, a concrete failing input, and a minimal reproduction.

---

## 1. Critical — Harbor 0.23.0 installed-agent solver crashes still run the verifier, bypassing `_require_graded` and keeping every easy task

- **Locations**:
  - `touchstone/generate/generator.py:632-639` (`_require_graded`)
  - `touchstone/generate/generator.py:661-670` (`_filter_by_solver`)
  - Harbor 0.23.0: `harbor/trial/single_step.py:41-52, 75-88`, `harbor/agents/installed/base.py:34-164, 953-962`, `harbor/models/verifier/result.py:4-5`
- **Defect**:
  In Harbor 0.23.0, `SingleStepTrial._run_agent()` catches `(AgentTimeoutError, NonZeroAgentExitCodeError)`, records `self.result.exception_info`, and returns normally; `SingleStepTrial._run()` then **still executes `self._run_verifier()`**. Every installed CLI agent (`claude-code`, `codex`, `opencode`, `aider`, `gemini-cli`, `cline-cli`, etc.) classifies missing API keys (`AgentAuthenticationError`), bad models (`ModelNotFoundError`), usage/rate limits (`ApiUsageLimitError`, `ApiRateLimitError`), network failures (`NetworkConnectionError`), and CLI crashes as subclasses of `NonZeroAgentExitCodeError`. None of these agents override `BaseAgent.preflight()` to check credentials before queueing.

  Because any task reaching `_filter_by_solver` already passed the `nop` control, running the verifier on the untouched container produces `VerifierResult(rewards={"reward": 0.0})`. `_require_graded()` checks only `any(t.verifier_result for t in trials)`, which evaluates to `True`, and `_filter_by_solver()` never inspects `trial.exception_info`.

  Separately, `VerifierResult(rewards=None)` and `VerifierResult(rewards={})` are Pydantic `BaseModel` instances whose `bool(...)` is `True`, even though `_reward_runs()` extracts `None` for them — so a verifier missing the `"reward"` key also satisfies `any(t.verifier_result for t in trials)`.
- **Concrete failing input**:
  `touchstone gate <easy-task> --solver-agent claude-code --solver-model claude-haiku` with no `ANTHROPIC_API_KEY` (or an invalid model name), or any `TrialResult` where `exception_info.exception_type == "AgentAuthenticationError"` and `verifier_result == VerifierResult(rewards={"reward": 0.0})`.
- **Reproduction**:
  Running a real Harbor `SingleStepTrial` whose `BaseInstalledAgent.run()` raises `AgentAuthenticationError("Invalid API key")` yields:
  ```text
  exception_type=AgentAuthenticationError verifier_result=rewards={'reward': 0.0}
  ```
  Feeding 3 such trials into `gate([easy], ..., solver=AgentConfig(name="claude-code", model_name="claude-haiku"))` does **not** raise `RuntimeError("solver never reached grading")` and instead keeps the trivial task:
  ```text
  {'kept': True, 'rewards': {'oracle': 1, 'nop': 0, 'wrong': 0, 'solver_passes': 0}}
  ```
- **Resolution**: Clear defect — fixed in a dedicated commit. Treat a solver trial as validly graded only when `(t.verifier_result.rewards or {}).get("reward") is not None` and `t.exception_info` is either `None` or a legitimate non-infrastructure solver failure (`AgentTimeoutError`, `AgentSafetyRefusalError`).

---

## 2. Critical — Solver filter keeps easy or ungraded tasks on empty `trial_results`, per-task solver crashes, or partial/missing solver runs

- **Locations**:
  - `touchstone/generate/generator.py:635-636` (`_require_graded`)
  - `touchstone/generate/generator.py:661-670` (`_filter_by_solver`)
- **Defect**:
  1. **Empty `trial_results`**: `_require_graded()` starts with `if not trials or any(t.verifier_result for t in trials): return`. `_filter_by_solver()` already returns early when `not survivors` (line 656), so `trials == []` means the solver job produced zero trial results despite non-empty survivors. Returning silently gives every survivor `passes = 0 < k` and keeps all of them.
  2. **Per-task crashes hidden by another task in the batch**: `_require_graded()` checks `any(...)` across the whole job, not per task. If task A reaches grading (`[1.0, 1.0, 1.0]`, dropped as too easy) while task B fails every solver run (`[None, None, None]` with `RuntimeError: tmux failed`), `_require_graded()` passes and task B is **kept** with `solver_passes: 0` despite never being graded once.
  3. **Partial crashes or missing runs on an easy task**: If an easy task (`k = 3`) passes 2 of 2 completed runs and crashes on run 3 (`[1.0, 1.0, None]` with `RateLimitError: 429`) — or only 2 of 3 trials are returned (`[1.0, 1.0]`) — `_solver_passes()` returns `2 < 3` and `_filter_by_solver()` **keeps** the task even though the solver never failed a single completed run (`0` clean graded failures).
- **Concrete failing inputs**:
  - (a) `survivors = [easy]`, `solver_k = 3`, `result.trial_results = []`.
  - (b) `survivors = [easy1, easy2]`, `solver_k = 3`, `easy1` trials `[1.0, 1.0, (None, RateLimitError("429"))]`, `easy2` trials `[(None, RuntimeError("tmux failed"))] * 3`.
- **Reproduction**:
  - (a) returns `{'kept': True, 'rewards': {'oracle': 1, 'nop': 0, 'wrong': 0, 'solver_passes': 0}}` instead of raising `RuntimeError`.
  - (b) returns `{'easy1': {'kept': True, ..., 'solver_passes': 2}, 'easy2': {'kept': True, ..., 'solver_passes': 0}}` — both easy/unverified tasks are kept.
- **Resolution**: Clear defect — fixed in dedicated commits. Raise in `_require_graded()` when `trials` is empty or has no validly graded trials; in `_filter_by_solver()`, require at least one clean graded non-passing run (`reward < 1` without a non-timeout/non-refusal error) to keep a task (preserving `[1.0, 0.0, None]` as kept because run 2 cleanly failed, while dropping `[1.0, 1.0, None]`, `[1.0, 1.0]`, and `[None, None, None]`).

---

## 3. High — Sequential `_run()` phases collide on Harbor's 1-second default `JobConfig.job_name` and crash with `FileExistsError`

- **Locations**:
  - `touchstone/generate/generator.py:145-165` (`_run`), called up to 3× in `gate()` (lines 717, 596, 658) and up to 5× in `generate()`
  - Harbor 0.23.0: `harbor/models/job/config.py:399-401`, `harbor/job.py:248-259, 998-1000`
- **Defect**:
  `_run()` builds `JobConfig(...)` without passing `job_name`, so Harbor defaults to `datetime.now().strftime("%Y-%m-%d__%H-%M-%S")` (1-second resolution). In `gate()`, controls, wrong-attempt probing, and the cheap-solver filter all write into the same `jobs_dir` back-to-back. If two phases (or two concurrent `touchstone gate` processes sharing `--jobs-dir`) start in the same wall-clock second, `Job.create()` sees the prior job's `config.json`, detects `existing_config != self.config`, and raises `FileExistsError: Job directory ... already exists and cannot be resumed with a different config.` (If configs happen to match, Harbor silently resumes the prior finished job instead of running a new one.)
- **Concrete failing input**:
  Two sequential `Job.create(JobConfig(jobs_dir=jobs_dir, ...))` calls in the same second with different `agents` (controls `[oracle, nop]` followed by wrong-attempt `[oracle]`).
- **Reproduction**:
  ```python
  j1 = await Job.create(JobConfig(quiet=True, jobs_dir=jobs_dir, agents=[AgentConfig(name="oracle"), AgentConfig(name="nop")], tasks=[TaskConfig(path=t1)], n_attempts=2))
  j1._job_config_path.write_text(j1.config.model_dump_json(indent=4, exclude_defaults=True))
  j2 = await Job.create(JobConfig(quiet=True, jobs_dir=jobs_dir, agents=[AgentConfig(name="oracle")], tasks=[TaskConfig(path=t1)], n_attempts=2))
  # Raises: FileExistsError: Job directory .../jobs/2026-12-03__21-51-35 already exists and cannot be resumed with a different config.
  ```
- **Resolution**: Clear defect — fixed in a dedicated commit by setting a unique `job_name` (timestamp + short random hex suffix) in `_run()`.

---

## 4. Medium — `_job_key` / `dedupe_jobs` drops valid survey jobs with blank or whitespace `records`, contradicting its docstring and `survey/instruction.md`

- **Locations**:
  - `touchstone/generate/generator.py:242-258` (`_job_key`, `dedupe_jobs`)
  - `touchstone/generate/survey/instruction.md:78-79`
- **Defect**:
  `dedupe_jobs`'s docstring states: *"Keep the first job for each (rule, kind of record); a job without both stays."* `survey/instruction.md:78` allows up to two jobs on the same rule as long as they do not share both rule and record kind. However, `_job_key` checks:
  ```python
  if isinstance(rule, str) and isinstance(records, str) and rule.strip():
      return (rule.strip().lower(), records.strip().lower())
  ```
  omitting `and records.strip()`. Two jobs that share `rule` and have empty/whitespace `records` both map to `(rule.strip().lower(), "")`, so the second job is silently dropped even though neither has a record kind.
- **Concrete failing input**:
  ```python
  jobs = [
      {"name": "j0", "description": "d", "rule": "cutoff", "records": ""},
      {"name": "j1", "description": "d", "rule": "cutoff", "records": "   "},
  ]
  ```
- **Reproduction**:
  `[j["name"] for j in g.dedupe_jobs(jobs)]` returns `['j0']` instead of `['j0', 'j1']`.
- **Resolution**: Clear defect — fixed in a dedicated commit by adding `and records.strip()` in `_job_key`.

---

## 5. Medium — Unresolved `Path.name` in `gate()` and `_probe_wrong_attempts()` crashes on `.`, escapes temp dir on `..`, and corrupts keying on symlink aliases

- **Locations**:
  - `touchstone/generate/generator.py:711-712` (`gate`)
  - `touchstone/generate/generator.py:592-594` (`_probe_wrong_attempts`)
- **Defect**:
  `gate()` validates uniqueness on unresolved `{t.name for t in tasks}`, and `_probe_wrong_attempts()` builds twin directories via `(Path(tmp) / task.name).resolve()`.
  1. `gate([Path(".")], ...)` (e.g. `cd my-task && touchstone gate .`) has `Path(".").name == ""`, so `Path(tmp) / ""` is `Path(tmp)` itself and `shutil.copytree(task, twin)` crashes with `FileExistsError`.
  2. `gate([task, symlink_to_task], ...)` has distinct `.name` values (`"real-task"` vs `"alias-task"`) and passes line 711, but `_trial_key()` keys by `path.resolve()`, merging both tasks' runs under one key and crashing `_apply_gate_verdicts()` with `FileNotFoundError` when deleting.
  3. A path ending in `..` (e.g., `Path("a/sub/..")`) has `task.name == ".."`, resolving `Path(tmp) / ".."` outside `tmp` into `jobs_dir`.
- **Concrete failing inputs**:
  - (a) `os.chdir(task); await g.gate([Path(".")], "docker", jobs_dir, True)` on a task with `solution/wrong.sh`.
  - (b) `alias.symlink_to(task); await g.gate([task, alias], "docker", jobs_dir, True)` when the task fails controls.
- **Reproduction**:
  - (a) raises `FileExistsError: [Errno 17] File exists: '.../jobs/wrong-...'`.
  - (b) raises `FileNotFoundError: [Errno 2] No such file or directory: PosixPath('.../alias-task')`.
- **Resolution**: Clear defect — fixed in a dedicated commit by resolving task paths/names in `gate()` uniqueness validation (also rejecting empty resolved names) and using `task.resolve().name` in `_probe_wrong_attempts()`.

---

## 6. Medium (Open / Design Decision) — `check_survey` validates the 5-job minimum before `dedupe_jobs`, allowing duplicate jobs to collapse a survey to 1 job

- **Locations**:
  - `touchstone/generate/generator.py:227-236, 261-276` (`_valid_jobs`, `check_survey`)
  - `touchstone/generate/survey/instruction.md:62, 78-79`
  - Existing test: `tests/test_generate.py:710-722` (`TestSurveyMix.test_dedupes_jobs_on_rule_and_record_kind`)
- **Defect**:
  `check_survey()` runs `_valid_jobs(jobs)` (which requires `len(jobs) >= 5`) *before* calling `dedupe_jobs(jobs)`. A survey with 5 jobs that all share `(rule, records)` passes `_valid_jobs()` and is returned with `len(plan["jobs"]) == 1`. Separately, `survey/instruction.md:78` states *"At most two jobs turn on the same rule"*, which `dedupe_jobs` does not enforce (only `(rule, records)` uniqueness is enforced).
- **Concrete failing input**:
  ```python
  dup_jobs = [{"name": f"j{i}", "description": "d", "rule": "same", "records": "same"} for i in range(5)]
  plan = g.check_survey({"shape": "code", "internals": [], "jobs": dup_jobs})
  ```
- **Reproduction**:
  `len(plan["jobs"])` is `1` (downstream `_build_addenda(plan, n=10)` then repeats that single job 10 times).
- **Resolution**: Left open for decision — not changed on this branch because `tests/test_generate.py:710-722` explicitly calls `check_survey()` with 6 jobs (2 duplicates) and asserts 4 jobs are returned. If the 5-job floor should apply post-dedupe, update `check_survey()` to check `len(deduped) >= 5` and expand that fixture to 5+ unique jobs.

---

## 7. Low-Medium — `_exit_codes` misclassifies `"0"` in `agent/exit-code.txt` as non-zero and crashes the whole gate batch on empty or non-integer content

- **Locations**:
  - `touchstone/generate/generator.py:129-137` (`_exit_codes`)
  - `touchstone/generate/generator.py:618-624` (`_wrong_reason`)
  - Harbor 0.23.0: `harbor/trial/trial.py:1756-1760`, `harbor/agents/oracle.py:151-153`
- **Defect**:
  In Docker, `/logs/agent` is bind-mounted writable to `trial_dir/agent`, and `OracleAgent.run()` writes `agent/exit-code.txt` only when `result.return_code != 0`. `_exit_codes()` unconditionally parses `int(path.read_text().strip())` whenever the file exists:
  1. If `agent/exit-code.txt` contains `"0\n"`, `_exit_codes()` records `[0]`, which is truthy in `_wrong_reason()`, dropping the task with the contradictory reason `"wrong attempt exited 0 (wrong.sh must run to the end and exit 0)"`.
  2. If `agent/exit-code.txt` is empty or non-integer (e.g. `""` or truncated/corrupt output), `int(...)` raises an unhandled `ValueError` that aborts `gate()` for every task in the batch.
- **Concrete failing inputs**:
  - (a) `trial_dir/agent/exit-code.txt` containing `"0\n"`.
  - (b) `trial_dir/agent/exit-code.txt` containing `""`.
- **Reproduction**:
  - (a) `_wrong_reason(...)` returns `(0, 'wrong attempt exited 0 (wrong.sh must run to the end and exit 0)')`.
  - (b) `_exit_codes(...)` raises `ValueError: invalid literal for int() with base 10: ''`.
- **Resolution**: Clear defect — fixed in a dedicated commit by ignoring `0` and handling unparseable `exit-code.txt` per-trial without crashing the batch.

---

## 8. Low — Edge-case formatting bugs in `_gate_reasons`, `_addendum`, and `_filter_by_solver`

- **Locations**:
  - `touchstone/generate/generator.py:571` (`_gate_reasons`)
  - `touchstone/cli/generate.py:61-62` (`_addendum`)
  - `touchstone/generate/generator.py:663, 672` (`_filter_by_solver`)
- **Defects & concrete failing inputs**:
  1. `_gate_reasons` appends `_NOP_HINT` (`"(doing nothing must fail; a refusal must leave a recorded note or state)"`) unconditionally whenever `a == "nop"`, even when `nop` had a missing run rather than a non-zero score: `runs = {(path, "nop"): [0.0]}` with `attempts = 2` produces `"nop ran 1 of 2 times (doing nothing must fail; a refusal must leave a recorded note or state)"`.
  2. `_addendum` checks `if job.get("rule"):` rather than stripping whitespace (unlike `_job_key` at `generator.py:244`). Input `{"name": "a", "description": "d", "rule": "   "}` emits `"Rule (for your test; see when it may appear in instruction.md):    "`.
  3. `_filter_by_solver` builds `label = f"{solver.name} {solver.model_name or ''}".strip()` and records `"agent": solver.name`. For an `import_path`-only `AgentConfig(import_path="pkg:Agent", model_name="m")` (`solver.name is None`), `label` renders `"None m"` and `generation.json["solver"]["agent"]` records `None`.
- **Resolution**: Clear minor defects — fixed in a dedicated commit with unit tests.
