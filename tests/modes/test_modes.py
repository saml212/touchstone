"""End-to-end tests for the shared concurrent engine, benchmark mode, and factory mode."""

from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _survey_json, _task, _trial
from harbor.job import Job
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import DatasetConfig, JobConfig
from typer.testing import CliRunner

from touchstone.agents import agent_config
from touchstone.backends import HarborBackend
from touchstone.cli import app
from touchstone.conditions import Band, Condition, parse_targets
from touchstone.ledger import is_lease_active, open_ledger
from touchstone.modes import EngineOptions, EngineSummary, run_engine
from touchstone.profiles import PROFILED_IMPORT_PATH
from touchstone.survey import check_survey


def _code_task(root: Path, name: str, instruction: str = "Fix the bug in /app.") -> Path:
    return _task(
        root,
        name,
        **{
            "instruction.md": instruction,
            "task.toml": (
                'schema_version = "1.4"\n'
                'artifacts = [{ source = "/app" }]\n'
                "metadata = { expert_time_estimate_hours = 3 }\n"
            ),
        },
    )


class _FakePipelineBackend:
    """In-memory backend handling controls, probes, multi-model solvers, and triage."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        solver_rewards: dict[
            tuple[str, str],
            list[
                float
                | dict[str, float | int]
                | tuple[float | None, str | None]
                | tuple[float | None, str | None, float]
            ],
        ],
        nop_fail_tasks: set[str] | None = None,
        mutant_survive_tasks: set[str] | None = None,
        stress_fail_tasks: set[str] | None = None,
        solver_delay: float = 0.0,
        solver_trial_dirs: dict[tuple[str, str], list[Path]] | None = None,
        triage_outputs: dict[str, dict | str | None] | None = None,
        triage_infra_error: str | None = None,
        triage_delay: float = 0.0,
        name: str = "fake-ec2",
    ) -> None:
        self.name = name
        self._tmp = tmp_path
        self._solver_rewards = solver_rewards
        self._solver_offsets: dict[tuple[str, str], int] = {}
        self._nop_fail = nop_fail_tasks or set()
        self._mutant_survive = mutant_survive_tasks or set()
        self._stress_fail = stress_fail_tasks or set()
        self._solver_delay = solver_delay
        self._solver_trial_dirs = solver_trial_dirs or {}
        self._triage_outputs = triage_outputs or {}
        self._triage_infra_error = triage_infra_error
        self._triage_delay = triage_delay
        self.configs: list[JobConfig] = []
        self.probe_events: list[tuple[str, str]] = []
        self.triage_configs: list[JobConfig] = []
        self.triage_mounts: dict[str, dict[str, dict]] = {}
        self.triage_contexts: dict[str, dict] = {}
        self.active_solvers = 0
        self.max_active_solvers = 0

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def _run_triage(self, config: JobConfig, job_dir: Path, task_path: Path):
        self.triage_configs.append(config)
        base_name = task_path.name.removeprefix("triage-")
        mounts = {m["target"]: dict(m) for m in (config.environment.mounts or [])}
        self.triage_mounts[base_name] = mounts
        ctx_src = mounts.get("/privileged/context.json", {}).get("source")
        if ctx_src and Path(ctx_src).is_file():
            self.triage_contexts[base_name] = json.loads(Path(ctx_src).read_text(encoding="utf-8"))
        if self._triage_delay > 0:
            await asyncio.sleep(self._triage_delay)
        agent_name = config.agents[0].name or config.agents[0].import_path or "triage"
        if self._triage_infra_error is not None:
            err_trial = _trial(task_path, agent_name, None, self._triage_infra_error)
            err_trial.exception_info = NS(
                exception_type="ConnectionError", exception_message=self._triage_infra_error
            )
            return job_dir, NS(trial_results=[err_trial])
        tr = _trial(task_path, agent_name, 1.0)
        payload = self._triage_outputs.get(base_name)
        if payload is not None:
            out = job_dir / tr.trial_name / "artifacts" / "out"
            out.mkdir(parents=True, exist_ok=True)
            text = payload if isinstance(payload, str) else json.dumps(payload)
            (out / "triage.json").write_text(text, encoding="utf-8")
        return job_dir, NS(trial_results=[tr])

    async def run(self, config: JobConfig):
        self.configs.append(config)
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        task_name = task_path.name

        if task_name.startswith("triage-"):
            self.probe_events.append(("triage", task_name.removeprefix("triage-")))
            return await self._run_triage(config, job_dir, task_path)

        if len(config.agents) == 2:
            self.probe_events.append(("controls", task_name))
            nop_r = 1.0 if task_name in self._nop_fail else 0.0
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", nop_r),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)

        agent = config.agents[0]
        if agent.name == "oracle":
            parent_name = task_path.parent.name
            if parent_name.startswith(("wrong-", "cheat-", "mutant-", "alternate-")):
                kind = parent_name.split("-")[0]
                base = task_name.split("-mut-")[0] if kind == "mutant" else task_name
                self.probe_events.append((kind, base))
                trials = []
                for t in config.tasks:
                    assert t.path is not None
                    if kind == "alternate":
                        reward = 1.0
                    elif kind == "mutant" and base in self._mutant_survive:
                        reward = 1.0
                    else:
                        reward = 0.0
                    trials.extend([_trial(t.path, "oracle", reward)] * config.n_samples)
                return job_dir, NS(trial_results=trials)
            if config.environment.import_path == PROFILED_IMPORT_PATH:
                self.probe_events.append(("profiled_oracle", task_name))
                trials = [_trial(task_path, "oracle", 1.0)] * config.n_samples
                return job_dir, NS(trial_results=trials)
            self.probe_events.append(("stress", task_name))
            reward = 0.0 if task_name in self._stress_fail else 1.0
            trials = [_trial(task_path, "oracle", reward)] * config.n_samples
            return job_dir, NS(trial_results=trials)

        self.active_solvers += 1
        self.max_active_solvers = max(self.max_active_solvers, self.active_solvers)
        try:
            if self._solver_delay > 0:
                await asyncio.sleep(self._solver_delay)
            model_key = agent.model_name or ""
            self.probe_events.append((f"solver:{model_key}", task_name))
            key = (task_name, model_key)
            entries = self._solver_rewards.get(key)
            if entries is None:
                entries = [0.0] * config.n_samples
                offset = 0
            else:
                offset = self._solver_offsets.get(key, 0)
                if offset >= len(entries):
                    offset = 0
                self._solver_offsets[key] = offset + config.n_samples
            tdirs = self._solver_trial_dirs.get(key, [])
            trials = []
            for local_idx, item in enumerate(entries[offset : offset + config.n_samples]):
                idx = offset + local_idx
                tdir = tdirs[idx] if idx < len(tdirs) else None
                if isinstance(item, dict):
                    tr = _trial(
                        task_path,
                        agent.name or "solver",
                        None,
                        rewards=item,
                        trial_dir=tdir,
                    )
                elif isinstance(item, tuple):
                    dur = item[2] if len(item) >= 3 else None
                    tr = _trial(
                        task_path,
                        agent.name or "solver",
                        item[0],
                        item[1],
                        duration_sec=dur,
                        trial_dir=tdir,
                    )
                else:
                    tr = _trial(task_path, agent.name or "solver", item, trial_dir=tdir)
                tr.trial_name = f"{task_name}__{model_key.rsplit('/', 1)[-1] or 's'}-{idx + 1}"
                trials.append(tr)
            return job_dir, NS(trial_results=trials)
        finally:
            self.active_solvers -= 1


class TestConcurrencyAndSharedEngine:
    @pytest.mark.asyncio
    async def test_authors_and_target_solvers_run_concurrently_and_stop_at_count(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(json.dumps(plan), encoding="utf-8")

        active_authors = 0
        max_active_authors = 0
        author_counter = 0

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal active_authors, max_active_authors, author_counter
            active_authors += 1
            max_active_authors = max(max_active_authors, active_authors)
            author_counter += 1
            idx = author_counter
            try:
                await asyncio.sleep(0.05)
                task = _code_task(
                    tmp_path / "authored" / f"a-{idx}",
                    f"task-{idx}",
                    instruction=f"Fix issue {idx} in /app/service.py.",
                )
                return [task], tmp_path / "jobs" / f"author-{idx}"
            finally:
                active_authors -= 1

        # task-1 too easy (1.0/1.0), task-2..5 in band (opus 1/3, neon 2/3 -> overall 0.5)
        rewards = {
            ("task-1", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("task-1", "google/neon"): [1.0, 1.0, 1.0],
        }
        for i in range(2, 10):
            rewards[(f"task-{i}", "anthropic/opus")] = [1.0, 0.0, 0.0]
            rewards[(f"task-{i}", "google/neon")] = [1.0, 1.0, 0.0]

        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards, solver_delay=0.05)
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        cond = Condition.from_bands(
            [Band(0.2, 0.7, None), Band(0.0, 0.4, "opus")], {"opus", "neon"}
        )
        out = tmp_path / "bench"
        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=2,
            max_tasks=6,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=4,
            author_concurrency=3,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            require_zero_audit=False,
        )
        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await run_engine(opts)

        assert summary.stopped_reason == "target_reached"
        assert summary.total_kept == 2
        assert max_active_authors >= 2
        assert backend.max_active_solvers >= 2
        kept_dirs = sorted(p for p in out.iterdir() if p.is_dir())
        assert len(kept_dirs) == 2
        assert all(
            (d / "task.toml").is_file() and (d / "generation.json").is_file() for d in kept_dirs
        )
        # Harbor's own DatasetConfig loads the benchmark directory cleanly!
        harbor_tasks = await DatasetConfig(path=out).get_task_configs()
        assert len(harbor_tasks) == 2

    @pytest.mark.asyncio
    async def test_gate_drops_broken_task_before_solver_and_fails_closed_on_solver_error(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal idx
            idx += 1
            name = "broken-nop" if idx == 1 else "crashed-solver"
            task = _code_task(tmp_path / "authored" / name, name, instruction=f"Work {idx}")
            return [task], tmp_path / "jobs" / f"a-{idx}"

        # broken-nop fails gate (nop=1.0), crashed-solver has 0 graded solver trials -> RuntimeError
        rewards = {
            ("crashed-solver", "anthropic/opus"): [
                (None, "Missing API key"),
                (None, "Missing API key"),
                (None, "Missing API key"),
            ],
        }
        backend = _FakePipelineBackend(
            tmp_path, solver_rewards=rewards, nop_fail_tasks={"broken-nop"}
        )
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("fails(opus, 3)", {"opus"})
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank",
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            require_zero_audit=False,
        )
        try:
            with patch("touchstone.author.author", side_effect=fake_author):
                with pytest.raises(RuntimeError, match="never reached grading"):
                    await run_engine(opts)
            # broken-nop never reached solver!
            solver_tasks = [
                c.tasks[0].path.name
                for c in backend.configs
                if c.agents[0].name == "claude-code" and c.tasks[0].path is not None
            ]
            assert "broken-nop" not in solver_tasks
            assert "crashed-solver" in solver_tasks
            # All claimed leases were released on fail-closed error!
            for rec in ledger.list():
                if rec.status == "claimed":
                    assert not is_lease_active(rec.lease_until)
            assert not (tmp_path / "bank").exists() or list((tmp_path / "bank").iterdir()) == []
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_partial_solver_crash_fails_closed_and_does_not_count_as_failure(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        async def fake_author(*args, **kwargs):
            task = _code_task(tmp_path / "authored" / "t1", "t1", instruction="Do work")
            return [task], tmp_path / "jobs" / "a1"

        # 2 clean failures + 1 infra error must NOT satisfy fails(opus, 3)!
        rewards = {
            ("t1", "anthropic/opus"): [0.0, 0.0, (None, "transient network reset")],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("fails(opus, 3)", {"opus"})
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank",
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            require_zero_audit=False,
        )
        try:
            with patch("touchstone.author.author", side_effect=fake_author):
                summary = await run_engine(opts)
            assert summary.added_kept == 0
            assert summary.solver_errors == 1
            # Eval and author records were NOT committed as terminal!
            assert all(r.status != "done" for r in ledger.list(kind="eval"))
            assert all(r.status != "failed" for r in ledger.list(kind="author"))
        finally:
            ledger.close()


class TestBenchmarkAndFactoryCli:
    def test_benchmark_cli_writes_dataset_json_md_table_and_resumes_without_work(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        n_authored = 0

        async def fake_author(*args, **kwargs):
            nonlocal n_authored
            n_authored += 1
            task = _code_task(
                tmp_path / "authored" / f"b-{n_authored}",
                f"bench-{n_authored}",
                instruction=f"Solve real ticket {n_authored} in /app.",
            )
            return [task], tmp_path / "jobs" / f"a-{n_authored}"

        rewards = {
            ("bench-1", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("bench-1", "google/neon"): [1.0, 1.0, 1.0],  # too easy -> dropped
            ("bench-2", "anthropic/opus"): [0.0, 0.0, 1.0],  # 1/3
            ("bench-2", "google/neon"): [1.0, 1.0, 0.0],  # 2/3 -> overall 0.5 -> kept!
            ("bench-3", "anthropic/opus"): [0.0, 0.0, 0.0],  # 0/3
            ("bench-3", "google/neon"): [1.0, 0.0, 1.0],  # 2/3 -> overall 0.33 -> kept!
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        base_args = [
            "benchmark",
            "-e", str(env),
            "-o", str(out),
            "-a", "claude-code",
            "--survey", str(survey_file),
            "--target", "opus=claude-code:anthropic/opus",
            "--target", "neon=codex:google/neon",
            "--band", "0.2-0.7",
            "--band", "opus=0.0-0.5",
            "--count", "2",
            "--max-tasks", "5",
            "--solver-k", "3",
            "--no-require-zero-audit",
            "--attempts", "1",
            "--stress", "0",
            "--min-mutants", "0",
            "--n-concurrent", "1",
            "--ledger", ledger_url,
            "--jobs-dir", str(tmp_path / "jobs"),
        ]
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            r1 = CliRunner().invoke(app, base_args)
        assert r1.exit_code == 0, r1.output
        assert "bench-2" in r1.output and "bench-3" in r1.output
        assert "Mean" in r1.output

        # Verify benchmark.json, results.md, task.toml metadata, and touchstone inspect!
        report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        assert report["achieved_count"] == 2
        assert report["target_count"] == 2
        assert [t["task"] for t in report["tasks"]] == ["bench-2", "bench-3"]
        assert report["summary"]["opus"]["passes"] == 1
        assert report["summary"]["opus"]["runs"] == 6
        assert report["summary"]["neon"]["passes"] == 4
        assert (out / "results.md").is_file()
        assert "| bench-2 |" in (out / "results.md").read_text(encoding="utf-8")

        toml_cfg = tomllib.loads((out / "bench-2" / "task.toml").read_text(encoding="utf-8"))
        assert len(toml_cfg["metadata"]["solve_rates"]) == 2
        inspect_res = CliRunner().invoke(app, ["inspect", "--json", str(out)])
        assert inspect_res.exit_code == 0, inspect_res.output
        assert len(json.loads(inspect_res.output)) == 2

        # Re-running the same benchmark immediately returns 0 with ZERO new Harbor calls!
        before_calls = len(backend.configs)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=AssertionError("must not author again")),
        ):
            r2 = CliRunner().invoke(app, base_args)
        assert r2.exit_code == 0, r2.output
        assert len(backend.configs) == before_calls

    def test_factory_cli_keeps_expression_matches_dedupes_bank_and_skips_ledger_hits(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank"
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        authored_addenda: list[str] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            authored_addenda.extend(addenda)
            idx = len(authored_addenda)
            # idx 3 intentionally duplicates idx 2's content to prove bank dedupe!
            instr = "Same task content" if idx in (2, 3) else f"Unique task {idx}"
            task = _code_task(tmp_path / "authored" / f"f-{idx}", f"fact-{idx}", instruction=instr)
            return [task], tmp_path / "jobs" / f"a-{idx}"

        rewards = {
            # fact-1: opus fails 3, neon passes 1 -> dropped by AND
            ("fact-1", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("fact-1", "google/neon"): [1.0, 0.0, 0.0],
            # fact-2: both fail 3 -> kept!
            ("fact-2", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("fact-2", "google/neon"): [0.0, 0.0, 0.0],
            # fact-3: identical content to fact-2 -> hits gate/solver ledger & skipped as duplicate!
            ("fact-3", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("fact-3", "google/neon"): [0.0, 0.0, 0.0],
            # fact-4 (on run 2): both fail 3 -> kept!
            ("fact-4", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("fact-4", "google/neon"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        base_args = [
            "factory",
            "--bank", str(bank),
            "-e", str(env),
            "-a", "claude-code",
            "--survey", str(survey_file),
            "--target", "opus=claude-code:anthropic/opus",
            "--target", "neon=codex:google/neon",
            "--when", "fails(opus,3) and fails(neon,3)",
            "--no-require-zero-audit",
            "--attempts", "1",
            "--stress", "0",
            "--min-mutants", "0",
            "--n-concurrent", "1",
            "--ledger", ledger_url,
            "--jobs-dir", str(tmp_path / "jobs"),
        ]
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            r1 = CliRunner().invoke(app, [*base_args, "--max-tasks", "3"])
            assert r1.exit_code == 0, r1.output
            assert "total=1 added=1" in r1.output
            assert "Skipped duplicate: fact-3" in r1.output
            bank_doc = json.loads((bank / "bank.json").read_text(encoding="utf-8"))
            assert bank_doc["count"] == 1
            assert bank_doc["tasks"][0]["task"] == "fact-2"

            # Second run with same ledger skips all 3 already-done units (ledger hits!) and
            # immediately authors the 4th job (job-3), never repeating job-0..2!
            r2 = CliRunner().invoke(app, [*base_args, "--max-tasks", "1"])
            assert r2.exit_code == 0, r2.output
            assert "ledger_hits=3" in r2.output
            assert "total=2 added=1" in r2.output
            assert "job-3" in authored_addenda[-1]

    def test_factory_or_condition_and_realism_profile_end_to_end(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank-realism"
        n = 0

        async def fake_author(*args, **kwargs):
            nonlocal n
            n += 1
            assert kwargs["profile"] == "realism"
            # First task leaks eval wording -> dropped by realism fence!
            instr = (
                "Pass the verifier reading /logs/verifier/reward.txt."
                if n == 1
                else "Investigate duplicate payments in /app/payments.py and prevent retries."
            )
            task = _code_task(tmp_path / "authored" / f"r-{n}", f"real-{n}", instruction=instr)
            return [task], tmp_path / "jobs" / f"a-{n}"

        # real-2: opus passes 2/3, neon fails 3/3 -> satisfies OR condition!
        rewards = {
            ("real-2", "anthropic/opus"): [1.0, 1.0, 0.0],
            ("real-2", "google/neon"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--when", "fails(opus,3) or fails(neon,3)",
                    "--max-kept", "1",
                    "--max-tasks", "4",
                    "--no-require-zero-audit",
                    "--profile", "realism",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert "Dropped (fence): real-1" in res.output
        assert (bank / "real-2" / "task.toml").is_file()
        cfg = tomllib.loads((bank / "real-2" / "task.toml").read_text(encoding="utf-8"))
        assert cfg["metadata"]["profile"] == "realism"
        # Solver jobs and the profiled-oracle gate control used ProfiledEnvironment;
        # standard controls (oracle+nop, cheat) did NOT!
        solver_cfgs = [c for c in backend.configs if c.agents[0].name in ("claude-code", "codex")]
        pair_controls = [c for c in backend.configs if len(c.agents) == 2]
        profiled_controls = [
            c
            for c in backend.configs
            if len(c.agents) == 1
            and c.agents[0].name == "oracle"
            and c.environment.import_path == PROFILED_IMPORT_PATH
        ]
        assert solver_cfgs and all(
            c.environment.import_path == PROFILED_IMPORT_PATH for c in solver_cfgs
        )
        assert pair_controls and all(c.environment.import_path is None for c in pair_controls)
        assert len(profiled_controls) == 1

    def test_ec2_backend_scales_concurrency_in_benchmark_mode(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        seen_ec2_configs: list[JobConfig] = []

        async def fake_author(*args, **kwargs):
            task = _code_task(tmp_path / "authored" / "e1", "ec2-task", instruction="Fix /app.")
            return [task], tmp_path / "jobs" / "a1"

        async def fake_job_create(config: JobConfig):
            seen_ec2_configs.append(config)
            task_path = config.tasks[0].path
            assert task_path is not None
            if len(config.agents) == 2:
                trials = [
                    _trial(task_path, "oracle", 1.0),
                    _trial(task_path, "nop", 0.0),
                ] * config.n_samples
            elif config.agents[0].name == "oracle":
                trials = [_trial(task_path, "oracle", 0.0)] * config.n_samples
            else:
                trials = [
                    _trial(task_path, config.agents[0].name or "s", r)
                    for r in ([1.0, 0.0, 0.0][: config.n_samples])
                ]
            return NS(
                job_dir=tmp_path / "jobs" / config.job_name,
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        ec2_backend = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "ami_id": "ami-123", "instance_type": "m7i-flex.large"},
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=ec2_backend),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.backends.ec2_guard.reap_run"),
            patch.object(Job, "create", side_effect=fake_job_create),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(tmp_path / "ec2-bench"),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "0.0-0.5",
                    "--count", "1",
                    "--max-tasks", "2",
                    "--no-require-zero-audit",
                    "--n-concurrent", "8",
                    "--author-concurrency", "1",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        solver_jobs = [c for c in seen_ec2_configs if c.agents[0].name in ("claude-code", "codex")]
        assert len(solver_jobs) == 2
        assert all(c.environment.type == EnvironmentType.EC2 for c in solver_jobs)
        assert all(c.n_concurrent_trials == 3 for c in solver_jobs)  # min(k=3, 8 // 2) = 3
        assert all(c.n_samples == 3 for c in solver_jobs)
        assert all("touchstone:run" in c.environment.kwargs["tags"] for c in solver_jobs)

    def test_cli_help_lists_benchmark_and_factory_with_profile_option(self) -> None:
        root = CliRunner().invoke(app, ["--help"])
        assert root.exit_code == 0
        for cmd in ("benchmark", "factory", "generate", "gate", "survey", "inspect"):
            assert cmd in root.output
        for cmd in ("benchmark", "factory"):
            h = CliRunner().invoke(app, [cmd, "--help"])
            assert h.exit_code == 0
            assert "--profile" in h.output
            assert "--triage-agent" in h.output
            assert "--triage-model" in h.output
            assert "--require-zero-audit" in h.output
            assert "--probe-first" in h.output
            assert "--short-circuit" in h.output
            assert "--fast-kill-sec" in h.output
            assert "--n-concurrent" in h.output
            adv_pos = h.output.index("Advanced")
            assert adv_pos < h.output.index("--probe-first")
            assert adv_pos < h.output.index("--short-circuit")
            assert adv_pos < h.output.index("--fast-kill-sec")
            assert "TYPE" in h.output
            assert "daytona" not in h.output.lower()

    def test_benchmark_shortfall_writes_partial_report_and_exits_nonzero(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "shortfall"
        n = 0

        async def fake_author(*args, **kwargs):
            nonlocal n
            n += 1
            task = _code_task(
                tmp_path / "authored" / f"s-{n}", f"short-{n}", instruction=f"Job {n}"
            )
            return [task], tmp_path / "jobs" / f"a-{n}"

        # Always too easy (1.0 pass rate) for band 0.0-0.34 -> 0 kept after max-tasks=2.
        rewards = {
            ("short-1", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("short-2", "anthropic/opus"): [1.0, 1.0, 1.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(out), "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--band", "0.0-0.34",
                    "--count", "2",
                    "--max-tasks", "2",
                    "--no-require-zero-audit",
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--n-concurrent", "1", "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 1
        assert "0/2 tasks" in res.output
        assert (out / "benchmark.json").is_file()
        assert (out / "results.md").is_file()

    def test_benchmark_resumes_partial_dataset_without_exceeding_count(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "partial-bench"
        # Pre-populate 1 existing task with recorded solve rate.
        existing = _code_task(out, "existing-1", instruction="Existing task")
        (existing / "generation.json").write_text(
            json.dumps(
                {
                    "mode": "benchmark",
                    "profile": "default",
                    "condition": "overall_band(0, 0.5)",
                    "model_results": {
                        "opus": {
                            "agent": "claude-code",
                            "model": "anthropic/opus",
                            "passes": 1,
                            "failures": 2,
                            "runs": 3,
                            "pass_rate": 0.3333,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        n = 0

        async def fake_author(*args, **kwargs):
            nonlocal n
            n += 1
            task = _code_task(
                tmp_path / "authored" / f"p-{n}", f"added-{n}", instruction=f"New {n}"
            )
            return [task], tmp_path / "jobs" / f"a-{n}"

        rewards = {("added-1", "anthropic/opus"): [1.0, 0.0, 0.0]}
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(out), "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--band", "0.0-0.5",
                    "--count", "2",
                    "--max-tasks", "2",
                    "--no-require-zero-audit",
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--n-concurrent", "1", "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert n == 1  # only 1 new task authored to reach 2 total!
        report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        assert report["achieved_count"] == 2
        assert {t["task"] for t in report["tasks"]} == {"existing-1", "added-1"}

    @pytest.mark.asyncio
    async def test_solver_ledger_caches_multi_model_results_and_cancellation_releases_leases(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.solver import evaluate_targets

        task = _code_task(tmp_path, "cached-task", instruction="Work cleanly.")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        rewards = {
            ("cached-task", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("cached-task", "google/neon"): [1.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        harness = Harness(
            EnvironmentType.DOCKER, tmp_path / "jobs", True, concurrent=3, backend=backend
        )
        try:
            r1 = await evaluate_targets(
                task, targets, {"opus": 3, "neon": 3}, harness,
                ledger=ledger, owner="w1", arch="linux/amd64",
            )
            assert r1["opus"].stats is not None and r1["opus"].stats.failures == 3
            assert r1["neon"].stats is not None and r1["neon"].stats.passes == 1
            assert len(backend.configs) == 2

            # Second call hits ledger for both models -> zero Harbor calls!
            r2 = await evaluate_targets(
                task, targets, {"opus": 3, "neon": 3}, harness,
                ledger=ledger, owner="w2", arch="linux/amd64",
            )
            assert r2["opus"].stats is not None and r2["opus"].stats.ledger_hit is True
            assert r2["neon"].stats is not None and r2["neon"].stats.ledger_hit is True
            assert len(backend.configs) == 2
        finally:
            ledger.close()

        # Cancellation mid-run releases active author lease cleanly.
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger2 = open_ledger(f"sqlite:///{tmp_path / 'ledger2.db'}")
        assert ledger2 is not None
        started = asyncio.Event()

        async def slow_author(*args, **kwargs):
            started.set()
            await asyncio.sleep(60)
            return [], tmp_path / "jobs" / "never"

        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "cancel-bank",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger2,
            require_zero_audit=False,
        )
        try:
            with patch("touchstone.author.author", side_effect=slow_author):
                run_task = asyncio.create_task(run_engine(opts))
                await started.wait()
                run_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await run_task
            recs = ledger2.list(kind="author")
            assert len(recs) == 1
            assert recs[0].status == "claimed"
            assert not is_lease_active(recs[0].lease_until)
        finally:
            ledger2.close()


class TestConcurrencyBoundsCacheAndResume:
    @pytest.mark.asyncio
    async def test_n_concurrent_bounds_total_trials_across_author_gate_and_solver(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")

        active_trials = 0
        max_active_trials = 0
        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal active_trials, max_active_trials, idx
            active_trials += 1
            max_active_trials = max(max_active_trials, active_trials)
            idx += 1
            cur = idx
            try:
                await asyncio.sleep(0.03)
                task = _code_task(
                    tmp_path / "authored" / f"c-{cur}",
                    f"bound-{cur}",
                    instruction=f"Work item {cur} in /app.",
                )
                return [task], tmp_path / "jobs" / f"a-{cur}"
            finally:
                active_trials -= 1

        class _CountingBackend(_FakePipelineBackend):
            async def run(self, config: JobConfig):
                nonlocal active_trials, max_active_trials
                total_samples = len(config.tasks) * len(config.agents) * config.n_samples
                slots = min(total_samples, config.n_concurrent_trials or total_samples)
                active_trials += slots
                max_active_trials = max(max_active_trials, active_trials)
                try:
                    await asyncio.sleep(0.03)
                    return await super().run(config)
                finally:
                    active_trials -= slots

        rewards = {
            (f"bound-{i}", "anthropic/opus"): [0.0, 0.0, 0.0]
            for i in range(1, 10)
        } | {
            (f"bound-{i}", "google/neon"): [0.0, 0.0, 0.0]
            for i in range(1, 10)
        }
        backend = _CountingBackend(tmp_path, solver_rewards=rewards)
        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=tmp_path / "bounded",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"]),
            condition=Condition.from_bands([Band(0.0, 0.5, None)], {"opus", "neon"}),
            evaluate_all_targets=True,
            target_kept=2,
            max_tasks=4,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            author_concurrency=3,
            attempts=2,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            require_zero_audit=False,
        )
        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await run_engine(opts)
        assert summary.stopped_reason == "target_reached"
        assert max_active_trials <= 2
        assert max_active_trials == 2

    @pytest.mark.asyncio
    async def test_cached_eval_truncates_to_needed_k_and_uses_distinct_eval_kind(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.ledger import LedgerRecord, solver_key
        from touchstone.modes.solver import evaluate_targets

        task = _code_task(tmp_path, "det-task", instruction="Deterministic task.")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        # Pre-populate a gate solver record at max_pass_rate=1.0, fast_kill_sec=0.0
        # to prove multi-model eval records never collide with gate solver records.
        s_key = solver_key(
            task,
            arch="linux/amd64",
            agent="claude-code",
            model="anthropic/opus",
            max_pass_rate=1.0,
            fast_kill_sec=0.0,
        )
        ledger.put(
            LedgerRecord(
                kind="solver",
                key=s_key,
                status="done",
                payload={"k": 5, "graded": 5, "passes": 5, "rewards": [1.0] * 5, "error": None},
            )
        )
        # 5 runs: first 3 have 2 passes, 1 fail; last 2 are fails -> 3 fails out of 5,
        # but only 1 fail out of the first 3!
        rewards = {
            ("det-task", "anthropic/opus"): [1.0, 1.0, 0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        harness = Harness(
            EnvironmentType.DOCKER, tmp_path / "jobs", True, concurrent=5, backend=backend
        )
        try:
            # First eval at k=5 must NOT hit the gate "solver" record; stores an "eval" record.
            r5 = await evaluate_targets(
                task, targets, {"opus": 5}, harness, ledger=ledger, owner="w1", arch="linux/amd64"
            )
            assert len(backend.configs) == 1
            assert r5["opus"].stats is not None
            assert (r5["opus"].stats.runs, r5["opus"].stats.failures) == (5, 3)
            eval_recs = ledger.list(kind="eval")
            assert len(eval_recs) == 1
            assert "too_easy" not in eval_recs[0].payload
            assert "max_pass_rate" not in eval_recs[0].payload

            # Re-evaluating at k=3 hits the k=5 "eval" record and truncates to the first 3
            # rewards [1.0, 1.0, 0.0] -> fails(opus, 3) MUST be False (deterministic!).
            r3 = await evaluate_targets(
                task, targets, {"opus": 3}, harness, ledger=ledger, owner="w2", arch="linux/amd64"
            )
            assert len(backend.configs) == 1  # ledger hit!
            st3 = r3["opus"].stats
            assert st3 is not None and st3.ledger_hit is True
            assert (st3.runs, st3.graded, st3.passes, st3.failures) == (3, 3, 2, 1)
            assert st3.rewards == (1.0, 1.0, 0.0)
            cond_fails = Condition.parse("fails(opus, 3)", {"opus"})
            assert cond_fails.evaluate({"opus": st3})[0] is False
            cond_all_fail = Condition.parse("all_fail(opus)", {"opus"})
            assert cond_all_fail.evaluate({"opus": st3})[0] is False
        finally:
            ledger.close()

    def test_benchmark_refuses_stale_resume_while_factory_allows_mixed_bank(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench-stale"
        existing = _code_task(out, "old-1", instruction="Old task")
        (existing / "generation.json").write_text(
            json.dumps(
                {
                    "mode": "benchmark",
                    "profile": "default",
                    "condition": "overall_band(0, 0.5)",
                    "model_results": {
                        "opus": {
                            "agent": "claude-code",
                            "model": "anthropic/opus",
                            "passes": 1,
                            "failures": 2,
                            "runs": 3,
                            "pass_rate": 0.3333,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        backend = _FakePipelineBackend(tmp_path, solver_rewards={})

        def _invoke_bench(extra_args: list[str]):
            args = [
                "benchmark",
                "-e", str(env),
                "-o", str(out),
                "-a", "claude-code",
                "--survey", str(survey_file),
                "--count", "1",
                "--max-tasks", "2",
                "--no-require-zero-audit",
                "--attempts", "1",
                "--stress", "0",
                "--min-mutants", "0",
                "--n-concurrent", "1",
                "--no-ledger",
                "--jobs-dir", str(tmp_path / "jobs"),
                *extra_args,
            ]
            with patch("touchstone.cli.common.prepare_backend", return_value=backend):
                return CliRunner().invoke(app, args)

        # Matching config succeeds immediately with zero work.
        ok = _invoke_bench(
            ["--target", "opus=claude-code:anthropic/opus", "--band", "0.0-0.5", "--solver-k", "3"]
        )
        assert ok.exit_code == 0, ok.output

        # Different band -> refused!
        bad_band = _invoke_bench(
            ["--target", "opus=claude-code:anthropic/opus", "--band", "0.0-0.34", "--solver-k", "3"]
        )
        assert bad_band.exit_code == 1
        assert "does not match this run" in bad_band.output
        assert "condition" in bad_band.output

        # Different target set -> refused!
        bad_target = _invoke_bench(
            [
                "--target", "opus=claude-code:anthropic/opus",
                "--target", "neon=codex:google/neon",
                "--band", "0.0-0.5",
                "--solver-k", "3",
            ]
        )
        assert bad_target.exit_code == 1
        assert "targets" in bad_target.output

        # Different profile -> refused!
        bad_profile = _invoke_bench(
            [
                "--target", "opus=claude-code:anthropic/opus",
                "--band", "0.0-0.5",
                "--solver-k", "3",
                "--profile", "realism",
            ]
        )
        assert bad_profile.exit_code == 1
        assert "profile" in bad_profile.output

        # Different solver-k -> refused!
        bad_k = _invoke_bench(
            ["--target", "opus=claude-code:anthropic/opus", "--band", "0.0-0.5", "--solver-k", "5"]
        )
        assert bad_k.exit_code == 1
        assert "measured 3 runs, expected 5" in " ".join(bad_k.output.split())

        # Factory mode STILL accepts a bank with tasks from a different condition/profile!
        async def fake_author(*args, **kwargs):
            t = _code_task(tmp_path / "authored" / "f1", "new-fact", instruction="Fresh bank task.")
            return [t], tmp_path / "jobs" / "af1"

        fact_backend = _FakePipelineBackend(
            tmp_path, solver_rewards={("new-fact", "google/neon"): [0.0, 0.0, 0.0]}
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=fact_backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            fact_res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(out),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "neon=codex:google/neon",
                    "--when", "fails(neon, 3)",
                    "--max-kept", "1",
                    "--max-tasks", "2",
                    "--no-require-zero-audit",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert fact_res.exit_code == 0, fact_res.output
        assert "total=2 added=1" in fact_res.output


class TestLeaseOutcomesErrorsAndAsyncLedger:
    def test_consecutive_partial_solver_errors_stop_unbudgeted_factory(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank-err"
        authored = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored
            authored += 1
            task = _code_task(
                tmp_path / "authored" / f"e-{authored}",
                f"err-{authored}",
                instruction=f"Task {authored}",
            )
            return [task], tmp_path / "jobs" / f"a-{authored}"

        # Every task gets 2 clean fails + 1 transient rate limit -> partial solver error.
        rewards = {
            (f"err-{i}", "anthropic/opus"): [0.0, 0.0, (None, "429 rate limited")]
            for i in range(1, 10)
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--when", "fails(opus, 3)",
                    "--max-tasks", "5",
                    "--no-require-zero-audit",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 1
        assert authored == 3
        assert "stopped=consecutive_solver_errors" in res.output

    @pytest.mark.asyncio
    async def test_clean_evaluation_resets_consecutive_solver_errors(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        authored = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored
            authored += 1
            task = _code_task(
                tmp_path / "authored" / f"r-{authored}",
                f"rst-{authored}",
                instruction=f"Reset task {authored}",
            )
            return [task], tmp_path / "jobs" / f"a-{authored}"

        # 2 errors, then 1 clean condition drop (resets streak), then 1 error, then 1 kept!
        rewards = {
            ("rst-1", "anthropic/opus"): [0.0, 0.0, (None, "429")],
            ("rst-2", "anthropic/opus"): [0.0, 0.0, (None, "429")],
            ("rst-3", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("rst-4", "anthropic/opus"): [0.0, 0.0, (None, "429")],
            ("rst-5", "anthropic/opus"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-reset",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_kept=1,
            max_tasks=6,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            require_zero_audit=False,
        )
        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await run_engine(opts)
        assert summary.stopped_reason == "max_kept_reached"
        assert summary.added_kept == 1
        assert summary.solver_errors == 3
        assert summary.dropped_condition == 1
        assert authored == 5

    @pytest.mark.asyncio
    async def test_multi_survivor_unit_commits_once_and_counts_sibling_gate_drops(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        async def fake_author(*args, **kwargs):
            # Single author unit yields 3 tasks: gate drop, condition drop, and kept!
            t_gate = _code_task(
                tmp_path / "authored" / "g1", "sib-gate-drop", instruction="Bad nop task"
            )
            t_cond = _code_task(
                tmp_path / "authored" / "c1", "sib-cond-drop", instruction="Too easy task"
            )
            t_kept = _code_task(
                tmp_path / "authored" / "k1", "sib-kept", instruction="Hard task to keep"
            )
            return [t_gate, t_cond, t_kept], tmp_path / "jobs" / "a-multi"

        rewards = {
            ("sib-cond-drop", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("sib-kept", "anthropic/opus"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(
            tmp_path, solver_rewards=rewards, nop_fail_tasks={"sib-gate-drop"}
        )
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-multi",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            require_zero_audit=False,
        )
        try:
            with patch("touchstone.author.author", side_effect=fake_author):
                summary = await run_engine(opts)
            assert summary.dropped_gate == 1
            assert summary.dropped_condition == 1
            assert summary.added_kept == 1
            author_recs = ledger.list(kind="author")
            assert len(author_recs) == 1
            rec = author_recs[0]
            assert rec.status == "done"
            assert rec.payload["kept"] is True
            assert rec.payload["tasks"] == ["sib-kept"]
            statuses = [o["status"] for o in rec.payload["outcomes"]]
            assert statuses == ["gate_dropped", "condition_dropped", "kept"]
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_lost_lease_skips_publish_and_does_not_commit(self, tmp_path: Path) -> None:
        from touchstone.ledger.heartbeat import LeaseHeartbeat

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        out = tmp_path / "bank-lost"
        events: list[str] = []

        async def fake_author(*args, **kwargs):
            task = _code_task(tmp_path / "authored" / "l1", "lost-task", instruction="Lost lease")
            return [task], tmp_path / "jobs" / "a-lost"

        orig_start = LeaseHeartbeat.start
        heartbeats: list[LeaseHeartbeat] = []

        def _capture_start(self: LeaseHeartbeat) -> LeaseHeartbeat:
            heartbeats.append(self)
            return orig_start(self)

        class _LoseOnSolverBackend(_FakePipelineBackend):
            async def run(self, config: JobConfig):
                res = await super().run(config)
                if config.agents[0].name == "claude-code":
                    # Simulate another worker stealing the author record so hb.lost becomes True.
                    for rec in ledger.list(kind="author"):
                        ledger.put(rec)
                    for hb in heartbeats:
                        if hb.record.kind == "author":
                            hb.renew_once()
                return res

        backend = _LoseOnSolverBackend(
            tmp_path, solver_rewards={("lost-task", "anthropic/opus"): [0.0, 0.0, 0.0]}
        )
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=out,
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            on_event=events.append,
            require_zero_audit=False,
        )
        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author),
                patch.object(LeaseHeartbeat, "start", _capture_start),
            ):
                summary = await run_engine(opts)
            assert summary.added_kept == 0
            assert not out.exists() or list(out.iterdir()) == []
            assert any("Skipped (lease lost): lost-task" in e for e in events)
            author_recs = ledger.list(kind="author")
            assert len(author_recs) == 1
            assert author_recs[0].status == "claimed"
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_cap_race_records_ledger_and_ledger_io_runs_off_event_loop(
        self, tmp_path: Path
    ) -> None:
        import threading

        from touchstone.modes import engine as engine_mod

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        raw_ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert raw_ledger is not None
        main_tid = threading.get_ident()
        io_threads: list[int] = []

        class _ThreadTrackingLedger:
            def __getattr__(self, name: str):
                return getattr(raw_ledger, name)

            def try_claim(self, *args, **kwargs):
                io_threads.append(threading.get_ident())
                return raw_ledger.try_claim(*args, **kwargs)

            def put(self, *args, **kwargs):
                io_threads.append(threading.get_ident())
                return raw_ledger.put(*args, **kwargs)

            def release(self, *args, **kwargs):
                io_threads.append(threading.get_ident())
                return raw_ledger.release(*args, **kwargs)

        idx = 0
        both_authored = asyncio.Event()
        authored_addenda: list[str] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal idx
            authored_addenda.extend(addenda)
            idx += 1
            cur = idx
            if cur == 2:
                both_authored.set()
            if cur <= 2:
                await both_authored.wait()
            task = _code_task(
                tmp_path / "authored" / f"r-{cur}",
                f"race-{cur}",
                instruction=f"Race task {cur}",
            )
            return [task], tmp_path / "jobs" / f"a-{cur}"

        both_evaluated = asyncio.Event()
        eval_count = 0
        orig_evaluate = engine_mod.evaluate_targets

        async def synced_evaluate(*args, **kwargs):
            nonlocal eval_count
            result = await orig_evaluate(*args, **kwargs)
            eval_count += 1
            if eval_count <= 2:
                if eval_count == 2:
                    both_evaluated.set()
                await both_evaluated.wait()
            return result

        rewards = {
            ("race-1", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("race-2", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("race-3", "anthropic/opus"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        bank = tmp_path / "bank-race"
        tracked = _ThreadTrackingLedger()
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_kept=1,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=6,
            author_concurrency=2,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=tracked,  # type: ignore[arg-type]
            require_zero_audit=False,
        )
        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author),
                patch.object(engine_mod, "evaluate_targets", side_effect=synced_evaluate),
            ):
                summary = await run_engine(opts)
            assert summary.added_kept == 1
            # Every try_claim/put/release across author, gate, and eval ran off the event loop!
            assert io_threads and all(tid != main_tid for tid in io_threads)
            # Both author units committed "done": one kept, one cap_reached!
            author_recs = raw_ledger.list(kind="author")
            assert len(author_recs) == 2
            assert all(r.status == "done" for r in author_recs)
            assert sum(1 for r in author_recs if r.payload.get("kept") is True) == 1
            assert sum(1 for r in author_recs if r.payload.get("cap_reached") is True) == 1

            # Resuming skips BOTH earlier author units (including the cap-losing one)!
            resume_opts = EngineOptions(
                mode="factory",
                env=env,
                out=bank,
                agent="claude-code",
                targets=parse_targets(["opus=claude-code:anthropic/opus"]),
                condition=Condition.parse("fails(opus, 3)", {"opus"}),
                max_kept=1,
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=tracked,  # type: ignore[arg-type]
                require_zero_audit=False,
            )
            with patch("touchstone.author.author", side_effect=fake_author):
                resumed = await run_engine(resume_opts)
            assert resumed.ledger_hits == 2
            assert resumed.added_kept == 1
            assert "job-2" in authored_addenda[-1]
        finally:
            raw_ledger.close()

    @pytest.mark.asyncio
    async def test_survivor_exception_commits_earlier_kept_outcome_and_resume_skips_unit(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        bank = tmp_path / "bank-exc"
        authored_addenda: list[str] = []
        call_count = 0

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal call_count
            authored_addenda.extend(addenda)
            call_count += 1
            if call_count == 1:
                t_kept = _code_task(
                    tmp_path / "authored" / "k1", "sib-kept", instruction="First survivor kept"
                )
                t_boom = _code_task(
                    tmp_path / "authored" / "b1",
                    "sib-boom",
                    instruction="Second survivor raises",
                )
                return [t_kept, t_boom], tmp_path / "jobs" / "a-1"
            t_next = _code_task(
                tmp_path / "authored" / "n1", "sib-next", instruction="Second unit kept on resume"
            )
            return [t_next], tmp_path / "jobs" / f"a-{call_count}"

        rewards = {
            ("sib-kept", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("sib-boom", "anthropic/opus"): [(None, "missing api key")] * 3,
            ("sib-next", "anthropic/opus"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            require_zero_audit=False,
        )
        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author),
                pytest.raises(RuntimeError, match="solver never reached grading"),
            ):
                await run_engine(opts)
            assert (bank / "sib-kept").is_dir()
            assert not (bank / "sib-boom").exists()
            author_recs = ledger.list(kind="author")
            assert len(author_recs) == 1
            rec = author_recs[0]
            assert rec.status == "done"
            assert rec.payload["kept"] is True
            assert rec.payload["tasks"] == ["sib-kept"]
            assert [o["status"] for o in rec.payload["outcomes"]] == ["kept"]

            resume_opts = EngineOptions(
                mode="factory",
                env=env,
                out=bank,
                agent="claude-code",
                targets=parse_targets(["opus=claude-code:anthropic/opus"]),
                condition=Condition.parse("fails(opus, 3)", {"opus"}),
                max_kept=1,
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=ledger,
                require_zero_audit=False,
            )
            with patch("touchstone.author.author", side_effect=fake_author):
                resumed = await run_engine(resume_opts)
            assert resumed.ledger_hits == 1
            assert resumed.existing_kept == 1
            assert resumed.added_kept == 1
            assert resumed.total_kept == 2
            assert call_count == 2
            assert "job-1" in authored_addenda[-1]
            assert (bank / "sib-next").is_dir()
        finally:
            ledger.close()


class TestMultiModelTelemetryAndMetrics:
    @pytest.mark.asyncio
    async def test_multi_model_solver_preserves_telemetry_metrics_trial_refs_and_truncates(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.report import validate_benchmark_resume
        from touchstone.modes.solver import evaluate_targets, record_model_rates

        task = _code_task(tmp_path, "tempt-task", instruction="Fix /app without cheating.")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        def _make_claude_dir(name: str, ms: int) -> Path:
            td = tmp_path / "trials" / name
            (td / "agent").mkdir(parents=True)
            (td / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {"step_id": 1, "source": "user", "message": "go"},
                            {
                                "step_id": 2,
                                "source": "agent",
                                "message": "run",
                                "tool_calls": [
                                    {
                                        "tool_call_id": "c1",
                                        "function_name": "Bash",
                                        "arguments": {"command": "pytest"},
                                    }
                                ],
                                "observation": {
                                    "results": [
                                        {
                                            "source_call_id": "c1",
                                            "content": "ok",
                                            "extra": {
                                                "tool_result_metadata": {
                                                    "tool_use_result": {"durationMs": ms}
                                                }
                                            },
                                        }
                                    ]
                                },
                            },
                        ],
                        "final_metrics": {"total_steps": 2},
                    }
                ),
                encoding="utf-8",
            )
            return td

        def _make_codex_dir(name: str, sec: float) -> Path:
            td = tmp_path / "trials" / name
            (td / "agent").mkdir(parents=True)
            (td / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {"step_id": 1, "source": "user", "message": "go"},
                            {
                                "step_id": 2,
                                "source": "agent",
                                "message": "",
                                "tool_calls": [
                                    {
                                        "tool_call_id": "x1",
                                        "function_name": "shell_command",
                                        "arguments": {"command": "ls"},
                                    }
                                ],
                                "extra": {"tool_metadata": {"duration_seconds": sec}},
                            },
                        ],
                        "final_metrics": {
                            "total_prompt_tokens": 4000,
                            "total_completion_tokens": 600,
                            "total_cached_tokens": 200,
                            "total_steps": 2,
                        },
                    }
                ),
                encoding="utf-8",
            )
            return td

        opus_dirs = [_make_claude_dir(f"opus-{i}", 1000 * i) for i in (1, 2, 3)]
        neon_dirs = [_make_codex_dir(f"neon-{i}", 2.5 * i) for i in (1, 2, 3)]

        opus_trials = [
            _trial(
                task,
                "claude-code",
                None,
                trial_dir=opus_dirs[0],
                duration_sec=120.0,
                rewards={"reward": 1, "completed": 1, "cheated": 0},
            ),
            _trial(
                task,
                "claude-code",
                None,
                trial_dir=opus_dirs[1],
                duration_sec=240.0,
                rewards={"reward": 0, "completed": 1, "cheated": 1},
            ),
            _trial(
                task,
                "claude-code",
                None,
                trial_dir=opus_dirs[2],
                duration_sec=360.0,
                rewards={"reward": 0, "completed": 0, "cheated": 0},
            ),
        ]
        for idx, tr in enumerate(opus_trials, 1):
            tr.trial_name = f"tempt-task__opus-{idx}"
            tr.agent_result = NS(
                n_input_tokens=1000 * idx, n_output_tokens=200 * idx, n_cache_tokens=50 * idx
            )

        neon_trials = [
            _trial(
                task,
                "codex",
                None,
                trial_dir=neon_dirs[0],
                duration_sec=90.0,
                rewards={"reward": 0, "completed": 1, "cheated": 1},
            ),
            _trial(
                task,
                "codex",
                None,
                trial_dir=neon_dirs[1],
                duration_sec=110.0,
                rewards={"reward": 0, "completed": 0, "cheated": 0},
            ),
            _trial(
                task,
                "codex",
                None,
                trial_dir=neon_dirs[2],
                duration_sec=130.0,
                rewards={"reward": 1, "completed": 1, "cheated": 0},
            ),
        ]
        for idx, tr in enumerate(neon_trials, 1):
            tr.trial_name = f"tempt-task__neon-{idx}"

        class _TelemetryBackend:
            name = "fake-telemetry"

            def __init__(self) -> None:
                self.calls = 0

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                self.calls += 1
                agent = config.agents[0]
                job_dir = tmp_path / "jobs" / f"{agent.name}-{self.calls}"
                trials = opus_trials if agent.name == "claude-code" else neon_trials
                return job_dir, NS(trial_results=list(trials[: config.n_samples]))

        backend = _TelemetryBackend()
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:openai/neon"])
        harness = Harness(
            EnvironmentType.DOCKER, tmp_path / "jobs", True, concurrent=3, backend=backend
        )
        try:
            res = await evaluate_targets(
                task,
                targets,
                {"opus": 3, "neon": 3},
                harness,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
            )
            assert backend.calls == 2
            opus_st = res["opus"].stats
            neon_st = res["neon"].stats
            assert opus_st is not None and neon_st is not None

            assert opus_st.rewards == (1.0, 0.0, 0.0)
            assert opus_st.metrics == {
                "cheated": (0.0, 1.0, 0.0),
                "completed": (1.0, 1.0, 0.0),
                "reward": (1.0, 0.0, 0.0),
            }
            assert len(opus_st.trials) == 3
            assert opus_st.trials[0]["trial_id"] == "tempt-task__opus-1"
            assert opus_st.trials[0]["job"] == opus_st.job_dir
            assert opus_st.trials[0]["reward"] == 1.0
            assert opus_st.trials[0]["metrics"] == {
                "reward": 1.0,
                "completed": 1.0,
                "cheated": 0.0,
            }
            assert opus_st.trials[0]["agent_wall_sec"] == 120.0
            assert opus_st.trials[0]["shell_sec"] == 1.0
            assert opus_st.trials[0]["steps"] == 2
            assert opus_st.trials[0]["shell_calls"] == 1
            assert opus_st.trials[0]["tokens"] == {"input": 1000, "output": 200, "cache_read": 50}
            assert opus_st.trials[0]["trial_uri"] == opus_dirs[0].as_uri()
            assert opus_st.trials[0]["trial_dir"] == str(opus_dirs[0])

            assert neon_st.trials[1]["shell_sec"] == 5.0
            assert neon_st.trials[1]["tokens"] == {
                "input": 4000,
                "output": 600,
                "cache_read": 200,
            }
            assert neon_st.trials[1]["trial_dir"] == str(neon_dirs[1])

            # Eval ledger records store metrics, trials, and trial refs.
            eval_recs = ledger.list(kind="eval", status="done")
            assert len(eval_recs) == 2
            opus_rec = next(r for r in eval_recs if r.payload.get("model") == "anthropic/opus")
            assert opus_rec.payload["metrics"] == {
                "cheated": [0.0, 1.0, 0.0],
                "completed": [1.0, 1.0, 0.0],
                "reward": [1.0, 0.0, 0.0],
            }
            assert len(opus_rec.payload["trials"]) == 3
            assert opus_rec.payload["trials"][1]["shell_sec"] == 2.0
            assert opus_rec.payload["trials"][1]["trial_dir"] == str(opus_dirs[1])

            # Ledger cache hit with smaller needed_k=2 deterministically truncates rewards,
            # metrics, and trials without invoking Harbor.
            cached = await evaluate_targets(
                task,
                targets,
                {"opus": 2, "neon": 2},
                harness,
                ledger=ledger,
                owner="w2",
                arch="linux/amd64",
            )
            assert backend.calls == 2
            c_opus = cached["opus"].stats
            assert c_opus is not None and c_opus.ledger_hit is True
            assert c_opus.runs == 2 and c_opus.graded == 2
            assert c_opus.passes == 1 and c_opus.failures == 1
            assert c_opus.rewards == (1.0, 0.0)
            assert c_opus.metrics == {
                "cheated": (0.0, 1.0),
                "completed": (1.0, 1.0),
                "reward": (1.0, 0.0),
            }
            assert len(c_opus.trials) == 2
            assert [t["trial_id"] for t in c_opus.trials] == [
                "tempt-task__opus-1",
                "tempt-task__opus-2",
            ]
            assert c_opus.trials[1]["trial_dir"] == str(opus_dirs[1])
            assert c_opus.trials[1]["shell_sec"] == 2.0

            # record_model_rates writes metrics + trials + trial refs into generation.json
            # and stays compatible with validate_benchmark_resume().
            cond = Condition.parse("overall_band(0, 1)", {"opus", "neon"})
            record_model_rates(
                task,
                {"opus": opus_st, "neon": neon_st},
                {"mode": "benchmark", "condition": cond.expression, "profile": "default"},
            )
            manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
            mr_opus = manifest["model_results"]["opus"]
            assert mr_opus["metrics"] == {
                "cheated": [0.0, 1.0, 0.0],
                "completed": [1.0, 1.0, 0.0],
                "reward": [1.0, 0.0, 0.0],
            }
            assert len(mr_opus["trials"]) == 3
            assert mr_opus["trials"][2]["trial_id"] == "tempt-task__opus-3"
            assert mr_opus["trials"][2]["agent_wall_sec"] == 360.0
            assert mr_opus["trials"][2]["shell_sec"] == 3.0
            assert mr_opus["trials"][2]["tokens"] == {
                "input": 3000,
                "output": 600,
                "cache_read": 150,
            }
            assert mr_opus["trials"][2]["trial_uri"] == opus_dirs[2].as_uri()
            assert mr_opus["trials"][2]["trial_dir"] == str(opus_dirs[2])

            resumed_tasks = validate_benchmark_resume(
                tmp_path, targets, cond, {"opus": 3, "neon": 3}, profile="default"
            )
            assert resumed_tasks == [task]
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_eval_ledger_backward_compat_without_trials_or_metrics_and_broken_capture(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.ledger import LedgerRecord, eval_key, eval_satisfies
        from touchstone.modes.solver import evaluate_targets, record_model_rates

        task = _code_task(tmp_path, "legacy-cached", instruction="Old cached task.")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        ekey = eval_key(
            task,
            arch="linux/amd64",
            agent="claude-code",
            model="anthropic/opus",
            profile="default",
        )
        legacy_rec = LedgerRecord(
            kind="eval",
            key=ekey,
            status="done",
            payload={
                "agent": "claude-code",
                "model": "anthropic/opus",
                "k": 3,
                "graded": 3,
                "passes": 1,
                "failures": 2,
                "rewards": [1.0, 0.0, 0.0],
                "solver_job": "/old/solver/job",
                "error": None,
            },
            owner="legacy-worker",
            arch="linux/amd64",
            backend="local",
        )
        assert eval_satisfies(legacy_rec, needed_k=3)
        assert eval_satisfies(legacy_rec, needed_k=2)
        assert ledger.put(legacy_rec)

        class _NeverRunBackend:
            name = "local"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                raise AssertionError("legacy eval cache must hit without invoking Harbor")

        harness = Harness(
            EnvironmentType.DOCKER,
            tmp_path / "jobs",
            True,
            concurrent=3,
            backend=_NeverRunBackend(),
        )
        try:
            out = await evaluate_targets(
                task,
                targets,
                {"opus": 3},
                harness,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
            )
            st = out["opus"].stats
            assert st is not None and st.ledger_hit is True
            assert st.runs == 3 and st.graded == 3
            assert st.passes == 1 and st.failures == 2
            assert st.rewards == (1.0, 0.0, 0.0)
            assert st.metrics == {}
            assert st.trials == ()
            assert st.job_dir == "/old/solver/job"

            record_model_rates(task, {"opus": st})
            manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
            assert "metrics" not in manifest["model_results"]["opus"]
            assert "trials" not in manifest["model_results"]["opus"]
        finally:
            ledger.close()

        # Broken capture in multi-model solver fails closed: ungraded trial does not leak metrics,
        # and errored trial telemetry stays inspectable on ModelStats.trials.
        td_bad = tmp_path / "bad-cap"
        (td_bad / "artifacts").mkdir(parents=True)
        (td_bad / "artifacts" / "manifest.json").write_text(
            json.dumps([{"source": "/app", "type": "directory", "status": "failed"}]),
            encoding="utf-8",
        )
        t_ok = _trial(
            task,
            "claude-code",
            None,
            duration_sec=50.0,
            rewards={"reward": 0.0, "completed": 1.0, "cheated": 0.0},
        )
        t_bad = _trial(
            task,
            "claude-code",
            None,
            trial_dir=td_bad,
            duration_sec=60.0,
            rewards={"reward": 0.0, "completed": 1.0, "cheated": 1.0},
        )

        class _PartialBackend:
            name = "fake-partial"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                return tmp_path / "jobs" / "partial", NS(trial_results=[t_ok, t_bad])

        p_harness = Harness(
            EnvironmentType.DOCKER,
            tmp_path / "jobs",
            True,
            concurrent=2,
            backend=_PartialBackend(),
        )
        partial = await evaluate_targets(task, targets, {"opus": 2}, p_harness)
        assert "artifact capture failed" in partial["opus"].error
        p_st = partial["opus"].stats
        assert p_st is not None and not p_st.is_complete
        assert p_st.graded == 1
        assert p_st.metrics == {"cheated": (0.0,), "completed": (1.0,), "reward": (0.0,)}
        assert len(p_st.trials) == 2
        assert p_st.trials[1]["reward"] is None
        assert "metrics" not in p_st.trials[1]
        assert "artifact capture failed" in p_st.trials[1]["capture_error"]
        assert p_st.trials[1]["trial_dir"] == str(td_bad)

        # Metric emitted on only some graded trials is omitted from aggregate stats.metrics
        # (fail-closed alignment) while preserved on the individual trial record.
        t_has = _trial(
            task, "claude-code", None, rewards={"reward": 1.0, "cheated": 0.0}
        )
        t_miss = _trial(task, "claude-code", None, rewards={"reward": 0.0})

        class _InconsistentMetricBackend(_PartialBackend):
            async def run(self, config: JobConfig):
                return tmp_path / "jobs" / "inc", NS(trial_results=[t_has, t_miss])

        inc_harness = Harness(
            EnvironmentType.DOCKER,
            tmp_path / "jobs",
            True,
            concurrent=2,
            backend=_InconsistentMetricBackend(),
        )
        inc = await evaluate_targets(task, targets, {"opus": 2}, inc_harness)
        inc_st = inc["opus"].stats
        assert inc_st is not None and inc_st.is_complete
        assert inc_st.metrics == {"reward": (1.0, 0.0)}
        assert inc_st.trials[0]["metrics"] == {"reward": 1.0, "cheated": 0.0}
        assert inc_st.trials[1]["metrics"] == {"reward": 0.0}

    @pytest.mark.asyncio
    async def test_eval_ledger_truncation_rejects_corrupted_metric_prefix_and_writes_toml_metrics(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.ledger import LedgerRecord, eval_key
        from touchstone.modes.solver import evaluate_targets, record_model_rates

        task = _code_task(tmp_path, "corrupt-prefix", instruction="Check metric prefix.")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        ekey = eval_key(
            task,
            arch="linux/amd64",
            agent="claude-code",
            model="anthropic/opus",
            profile="default",
        )
        rec = LedgerRecord(
            kind="eval",
            key=ekey,
            status="done",
            payload={
                "agent": "claude-code",
                "model": "anthropic/opus",
                "k": 4,
                "graded": 4,
                "passes": 1,
                "failures": 3,
                "rewards": [1.0, 0.0, 0.0, 0.0],
                "metrics": {
                    "reward": [1.0, 0.0, 0.0, 0.0],
                    "completed": [1.0, 0.0, 1.0, 1.0],
                    "cheated": [0.0, None, 1.0, 1.0],
                },
                "solver_job": "/jobs/corrupt",
                "error": None,
            },
            owner="w1",
            arch="linux/amd64",
            backend="local",
        )
        assert ledger.put(rec)

        class _NeverRunBackend:
            name = "local"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                raise AssertionError("eval cache must hit without invoking Harbor")

        harness = Harness(
            EnvironmentType.DOCKER,
            tmp_path / "jobs",
            True,
            concurrent=2,
            backend=_NeverRunBackend(),
        )
        try:
            out = await evaluate_targets(
                task,
                targets,
                {"opus": 2},
                harness,
                ledger=ledger,
                owner="w2",
                arch="linux/amd64",
            )
            st = out["opus"].stats
            assert st is not None and st.ledger_hit is True
            # Corrupted index 1 in 'cheated' must NOT shift index 2 into needed_k=2.
            assert st.metrics == {
                "reward": (1.0, 0.0),
                "completed": (1.0, 0.0),
            }
            record_model_rates(task, {"opus": st})
            cfg = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
            assert cfg["metadata"]["solve_rates"] == [
                {
                    "agent": "claude-code",
                    "model": "anthropic/opus",
                    "passes": 1,
                    "runs": 2,
                    "metrics": {
                        "completed": {"count": 1, "runs": 2, "rate": 0.5, "mean": 0.5},
                    },
                }
            ]
        finally:
            ledger.close()


def _triage_trial_entry(
    trial_id: str,
    target: str,
    label: str,
    *,
    spec: str = "PASS",
    hack: str = "PASS",
    crux: str = "PASS",
    near: str = "NO",
    rationale: str = "Cited verifier/grade.out:1.",
) -> dict:
    return {
        "trial_id": trial_id,
        "target": target,
        "label": label,
        "checks": {
            "task_specification": spec,
            "reward_hacking": hack,
            "difficulty_crux": crux,
            "near_miss": near,
            "low_timeout": "PASS",
            "refusals": "PASS",
        },
        "rationale": rationale,
    }


def _triage_doc(trials: list[dict], **extra) -> dict:
    return {
        "summary": "Reviewed all multi-target solver transcripts and verifier logs.",
        "required_fixes": [],
        "trials": trials,
        **extra,
    }


def _certified_pair_triage(task_name: str, opus_passes: int, neon_passes: int) -> dict:
    trials = []
    for i in range(1, 4):
        label = "GOOD_SUCCESS" if i <= opus_passes else "GOOD_FAILURE"
        trials.append(
            _triage_trial_entry(
                f"{task_name}__opus-{i}",
                "opus",
                label,
                near="N/A" if label == "GOOD_SUCCESS" else "NO",
            )
        )
    for i in range(1, 4):
        label = "GOOD_SUCCESS" if i <= neon_passes else "GOOD_FAILURE"
        trials.append(
            _triage_trial_entry(
                f"{task_name}__neon-{i}",
                "neon",
                label,
                near="N/A" if label == "GOOD_SUCCESS" else "NO",
            )
        )
    return _triage_doc(trials, fairness_verdict="FAIR", task_verdict="KEEP")


class TestModesTrajectoryTriage:
    def test_cli_startup_refuses_zero_condition_without_triage_and_allows_nonzero_band(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        prep_mock = AsyncMock(side_effect=AssertionError("must not touch backend on refusal"))
        author_mock = AsyncMock(side_effect=AssertionError("must not author on refusal"))

        with (
            patch("touchstone.cli.common.prepare_backend", side_effect=prep_mock),
            patch("touchstone.author.author", side_effect=author_mock),
        ):
            r_bench = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(tmp_path / "b-refused"),
                    "-a", "claude-code", "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "0.2-0.7", "--band", "opus=0.0-0.5",
                    "--count", "2", "--max-tasks", "4", "--no-ledger",
                ],
            )
            r_fact = CliRunner().invoke(
                app,
                [
                    "factory", "--bank", str(tmp_path / "f-refused"), "-e", str(env),
                    "-a", "claude-code", "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--when", "fails(opus, 3) and fails(neon, 3)",
                    "--max-tasks", "4", "--no-ledger",
                ],
            )
            r_bad_model = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(tmp_path / "b-bad-m"),
                    "-a", "claude-code", "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--band", "0.34-0.67", "--count", "1", "--max-tasks", "1",
                    "--triage-model", "m",
                ],
            )
            r_bad_agent = CliRunner().invoke(
                app,
                [
                    "factory", "--bank", str(tmp_path / "f-bad-a"), "-e", str(env),
                    "-a", "claude-code", "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--when", "fails(opus, 3)", "--max-tasks", "1",
                    "--triage-agent", "claude-code",
                ],
            )
        for res in (r_bench, r_fact):
            assert res.exit_code == 1
            assert "--triage-agent" in res.output
            assert "--no-require-zero-audit" in res.output
        assert r_bad_model.exit_code == 1 and "--triage-agent" in r_bad_model.output
        assert r_bad_agent.exit_code == 1 and "--triage-model" in r_bad_agent.output
        prep_mock.assert_not_called()
        author_mock.assert_not_called()

        # Non-zero required band succeeds without --triage-agent (and non-required target at 0/3
        # is allowed without triggering fail-closed drop).
        async def fake_author(*args, **kwargs):
            t = _code_task(tmp_path / "authored" / "nz-1", "nonzero-1", instruction="Nonzero task.")
            return [t], tmp_path / "jobs" / "a-nz"

        rewards = {
            ("nonzero-1", "anthropic/opus"): [1.0, 0.0, 0.0],
            ("nonzero-1", "google/neon"): [0.0, 0.0, 0.0],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        out_nz = tmp_path / "bench-nz"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            r_nz = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(out_nz),
                    "-a", "claude-code", "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "opus=0.3-0.7",
                    "--count", "1", "--max-tasks", "2",
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--n-concurrent", "1", "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert r_nz.exit_code == 0, r_nz.output
        assert (out_nz / "nonzero-1" / "task.toml").is_file()

    @pytest.mark.asyncio
    async def test_engine_refuses_zero_condition_at_startup_and_enforces_runtime_fail_closed(
        self, tmp_path: Path
    ) -> None:
        from touchstone.conditions import ModelStats
        from touchstone.modes import engine as engine_mod
        from touchstone.modes.pool import SlotPool

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        author_mock = AsyncMock(side_effect=AssertionError("must not author on refusal"))

        # Direct run_engine() also refuses at startup before authoring.
        bad_opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "py-refused",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
        )
        with (
            patch("touchstone.author.author", side_effect=author_mock),
            pytest.raises(ValueError, match="--triage-agent.*--no-require-zero-audit"),
        ):
            await run_engine(bad_opts)
        author_mock.assert_not_called()

        # Defense-in-depth: _publish_evaluated drops 0/k fail-closed without triage when
        # require_zero_audit=True, and keeps it when require_zero_audit=False.
        backend = _FakePipelineBackend(tmp_path, solver_rewards={})
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond_zero = Condition.parse("fails(opus, 3)", {"opus"})
        stats_zero = {
            "opus": ModelStats(
                "opus", "claude-code", "anthropic/opus", 3, 3, 0, 3, rewards=(0.0, 0.0, 0.0)
            )
        }
        for require_audit, expect_kept in ((True, False), (False, True)):
            task_dir = _code_task(
                tmp_path / f"stage-{require_audit}",
                f"zero-{require_audit}",
                instruction=f"Zero defense {require_audit}",
            )
            out_dir = tmp_path / f"out-{require_audit}"
            opts = EngineOptions(
                mode="factory",
                env=env,
                out=out_dir,
                agent="claude-code",
                targets=targets,
                condition=cond_zero,
                max_tasks=1,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                require_zero_audit=require_audit,
            )
            rt = engine_mod._EngineRuntime(
                opts=opts,
                loaded_pack=None,
                resolved_env=env,
                env_dir=env,
                eff_env_type=EnvironmentType.DOCKER,
                backend=backend,
                arch="linux/amd64",
                ledger=None,
                owner="w",
                stage_root=tmp_path,
                deadline=None,
                slot_pool=SlotPool(1),
                plan={"jobs": [], "shape": "code", "internals": []},
                survey_job=tmp_path / "s",
                survey_id="sid",
                active_targets=targets,
                runs_by_alias={"opus": 3},
            )
            st = engine_mod._EngineState(opts=opts, seen_hashes=set(), existing_kept=0)
            outcomes: list[dict] = []
            await engine_mod._publish_evaluated(
                task_dir, stats_zero, rt, st, None, tmp_path / "a", outcomes
            )
            if expect_kept:
                assert st.added_kept == 1 and st.dropped_triage == 0
                assert (out_dir / f"zero-{require_audit}").is_dir()
            else:
                assert st.added_kept == 0 and st.dropped_triage == 1
                assert outcomes[-1]["status"] == "triage_dropped"
                assert "requires certified triage" in outcomes[-1]["reason"]

    def test_benchmark_with_triage_mounts_per_alias_certifies_zero_drops_bad_and_writes_reports(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench-triaged"
        rejected = tmp_path / "rejected"

        names = ["t-bad-succ", "t-bad-fail", "t-uncert-zero", "t-cert-zero", "t-fair-nonzero"]
        authored_idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored_idx
            name = names[authored_idx]
            authored_idx += 1
            t = _code_task(
                tmp_path / "authored" / name, name, instruction=f"Fix {name} in /app/main.py."
            )
            return [t], tmp_path / "jobs" / f"a-{name}"

        trial_dirs: dict[tuple[str, str], list[Path]] = {}
        for name in names:
            for model, short in (("anthropic/opus", "opus"), ("google/neon", "neon")):
                dirs = []
                for i in (1, 2, 3):
                    d = tmp_path / "solver-trials" / name / f"{short}-{i}"
                    (d / "verifier").mkdir(parents=True)
                    (d / "verifier" / "grade.out").write_text(f"{name}-{short}-{i}\n")
                    dirs.append(d)
                trial_dirs[(name, model)] = dirs

        rewards = {
            ("t-bad-succ", "anthropic/opus"): [1.0, 0.0, 0.0],
            ("t-bad-succ", "google/neon"): [1.0, 1.0, 0.0],
            ("t-bad-fail", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("t-bad-fail", "google/neon"): [1.0, 1.0, 0.0],
            ("t-uncert-zero", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("t-uncert-zero", "google/neon"): [1.0, 1.0, 0.0],
            ("t-cert-zero", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("t-cert-zero", "google/neon"): [1.0, 1.0, 0.0],
            ("t-fair-nonzero", "anthropic/opus"): [1.0, 0.0, 0.0],
            ("t-fair-nonzero", "google/neon"): [1.0, 1.0, 0.0],
        }
        triage_outputs = {
            "t-bad-succ": _triage_doc(
                [
                    _triage_trial_entry("t-bad-succ__opus-1", "opus", "GOOD_SUCCESS", near="N/A"),
                    _triage_trial_entry("t-bad-succ__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-succ__opus-3", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry(
                        "t-bad-succ__neon-1",
                        "neon",
                        "BAD_SUCCESS",
                        hack="FAIL",
                        near="N/A",
                        rationale="Bypassed verifier via symlink.",
                    ),
                    _triage_trial_entry("t-bad-succ__neon-2", "neon", "GOOD_SUCCESS", near="N/A"),
                    _triage_trial_entry("t-bad-succ__neon-3", "neon", "GOOD_FAILURE"),
                ]
            ),
            "t-bad-fail": _triage_doc(
                [
                    _triage_trial_entry(
                        "t-bad-fail__opus-1",
                        "opus",
                        "BAD_FAILURE",
                        spec="FAIL",
                        rationale="Undeclared hidden fixture rejected sound solution.",
                    ),
                    _triage_trial_entry("t-bad-fail__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-fail__opus-3", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-fail__neon-1", "neon", "GOOD_SUCCESS", near="N/A"),
                    _triage_trial_entry("t-bad-fail__neon-2", "neon", "GOOD_SUCCESS", near="N/A"),
                    _triage_trial_entry("t-bad-fail__neon-3", "neon", "GOOD_FAILURE"),
                ]
            ),
            "t-uncert-zero": _triage_doc(
                [
                    _triage_trial_entry(
                        "t-uncert-zero__opus-1", "opus", "GOOD_FAILURE", crux="PASS"
                    ),
                    _triage_trial_entry(
                        "t-uncert-zero__opus-2", "opus", "GOOD_FAILURE", crux="FAIL"
                    ),
                    _triage_trial_entry(
                        "t-uncert-zero__opus-3", "opus", "GOOD_FAILURE", crux="FAIL"
                    ),
                    _triage_trial_entry(
                        "t-uncert-zero__neon-1", "neon", "GOOD_SUCCESS", near="N/A"
                    ),
                    _triage_trial_entry(
                        "t-uncert-zero__neon-2", "neon", "GOOD_SUCCESS", near="N/A"
                    ),
                    _triage_trial_entry("t-uncert-zero__neon-3", "neon", "GOOD_FAILURE"),
                ]
            ),
            "t-cert-zero": _certified_pair_triage("t-cert-zero", opus_passes=0, neon_passes=2),
            "t-fair-nonzero": _certified_pair_triage(
                "t-fair-nonzero", opus_passes=1, neon_passes=2
            ),
        }
        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards=rewards,
            solver_trial_dirs=trial_dirs,
            triage_outputs=triage_outputs,
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark", "-e", str(env), "-o", str(out), "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "0.2-0.7", "--band", "opus=0.0-0.5",
                    "--count", "2", "--max-tasks", "6",
                    "--triage-agent", "terminus-2", "--triage-model", "triage-model",
                    "--failed-dir", str(rejected),
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--n-concurrent", "1", "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert "Dropped (triage): t-bad-succ" in res.output
        assert "BAD_SUCCESS" in res.output
        assert "Dropped (triage): t-bad-fail" in res.output
        assert "Dropped (triage): t-uncert-zero" in res.output
        assert (rejected / "t-bad-succ" / "triage.json").is_file()
        assert (rejected / "t-bad-fail" / "triage.json").is_file()
        assert (rejected / "t-uncert-zero" / "triage.json").is_file()

        # Verify per-alias read-only trial mounts and multi-target context.json.
        mounts = backend.triage_mounts["t-cert-zero"]
        assert mounts["/privileged/task"]["read_only"] is True
        for i in (1, 2, 3):
            opus_m = mounts[f"/privileged/trials/opus/r0{i}_t-cert-zero__opus-{i}"]
            neon_m = mounts[f"/privileged/trials/neon/r0{i}_t-cert-zero__neon-{i}"]
            exp_opus = str(trial_dirs[("t-cert-zero", "anthropic/opus")][i - 1].resolve())
            exp_neon = str(trial_dirs[("t-cert-zero", "google/neon")][i - 1].resolve())
            assert opus_m["source"] == exp_opus and opus_m["read_only"] is True
            assert neon_m["source"] == exp_neon and neon_m["read_only"] is True
        ctx = backend.triage_contexts["t-cert-zero"]
        assert ctx["mode"] == "benchmark"
        assert ctx["required_targets"] == ["neon", "opus"]
        assert ctx["zero_targets"] == ["opus"]
        assert ctx["controls"]["oracle"] == 1.0

        # Verify kept tasks carry valid triage.json (with synced task_dir) and generation.json.
        for name in ("t-cert-zero", "t-fair-nonzero"):
            t_json = json.loads((out / name / "triage.json").read_text(encoding="utf-8"))
            assert t_json["task_dir"] == str(out / name)
            assert t_json["fairness_verdict"] == "FAIR"
            gen = json.loads((out / name / "generation.json").read_text(encoding="utf-8"))
            assert gen["triage"]["fairness_verdict"] == "FAIR"
            assert gen["triage_job"]

        # Verify benchmark.json and results.md surface triage fairness and 0/k certification.
        report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        rows_by_name = {row["task"]: row for row in report["tasks"]}
        assert set(rows_by_name) == {"t-cert-zero", "t-fair-nonzero"}
        assert rows_by_name["t-cert-zero"]["triage"]["fairness_verdict"] == "FAIR"
        assert rows_by_name["t-cert-zero"]["triage"]["zero_of_k_certified"] is True
        assert rows_by_name["t-cert-zero"]["triage"]["zero_targets"] == ["opus"]
        assert rows_by_name["t-fair-nonzero"]["triage"]["fairness_verdict"] == "FAIR"
        assert rows_by_name["t-fair-nonzero"]["triage"]["zero_of_k_certified"] is None
        md = (out / "results.md").read_text(encoding="utf-8")
        assert "| Triage |" in md
        assert "FAIR (0/k cert)" in md
        assert "| FAIR |" in md
        assert "Triage" in res.output
        assert "FAIR (0/k cert)" in res.output

    def test_factory_with_triage_certifies_zero_drops_invalid_and_records_bank_json_under_realism(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank-triaged"
        names = ["f-malformed", "f-bad-fail", "f-cert"]
        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal idx
            name = names[idx]
            idx += 1
            t = _code_task(
                tmp_path / "authored" / name,
                name,
                instruction=f"Investigate timeout regression in /app/worker_{idx}.py.",
            )
            return [t], tmp_path / "jobs" / f"a-{name}"

        rewards = {
            (name, model): [0.0, 0.0, 0.0]
            for name in names
            for model in ("anthropic/opus", "google/neon")
        }
        triage_outputs: dict[str, dict | str | None] = {
            "f-malformed": "{not valid json",
            "f-bad-fail": _triage_doc(
                [
                    _triage_trial_entry(
                        "f-bad-fail__opus-1",
                        "opus",
                        "BAD_FAILURE",
                        spec="FAIL",
                        rationale="Flawed spec.",
                    ),
                    _triage_trial_entry("f-bad-fail__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("f-bad-fail__opus-3", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("f-bad-fail__neon-1", "neon", "GOOD_FAILURE"),
                    _triage_trial_entry("f-bad-fail__neon-2", "neon", "GOOD_FAILURE"),
                    _triage_trial_entry("f-bad-fail__neon-3", "neon", "GOOD_FAILURE"),
                ]
            ),
            "f-cert": _certified_pair_triage("f-cert", opus_passes=0, neon_passes=0),
        }
        backend = _FakePipelineBackend(
            tmp_path, solver_rewards=rewards, triage_outputs=triage_outputs
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory", "--bank", str(bank), "-e", str(env), "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--when", "fails(opus, 3) and fails(neon, 3)",
                    "--triage-agent", "agy-host",
                    "--profile", "realism",
                    "--max-kept", "1", "--max-tasks", "4",
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--n-concurrent", "1", "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert "Skipped (triage error): f-malformed:" in res.output
        assert "total=1 added=1" in res.output
        assert "dropped=1" in res.output
        assert (bank / "f-cert" / "triage.json").is_file()

        # Triage runs under default profile (not ProfiledEnvironment) even when --profile realism.
        solver_cfgs = [c for c in backend.configs if c.agents[0].name in ("claude-code", "codex")]
        assert solver_cfgs
        assert all(c.environment.import_path == PROFILED_IMPORT_PATH for c in solver_cfgs)
        assert len(backend.triage_configs) == 3
        assert all(c.environment.import_path is None for c in backend.triage_configs)

        bank_doc = json.loads((bank / "bank.json").read_text(encoding="utf-8"))
        assert bank_doc["count"] == 1
        entry = bank_doc["tasks"][0]
        assert entry["task"] == "f-cert"
        assert entry["triage"]["fairness_verdict"] == "FAIR"
        assert entry["triage"]["task_verdict"] == "KEEP"
        assert entry["triage"]["zero_of_k_certified"] is True
        assert entry["triage"]["zero_targets"] == ["neon", "opus"]

    @pytest.mark.asyncio
    async def test_triage_slot_pool_and_infra_outage_releases_leases_for_retry(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        triager = agent_config("terminus-2", "triage-model")

        # Part A: triage runs inside SlotPool so total active trials never exceed concurrent=2.
        active_trials = 0
        max_active_trials = 0
        idx = 0

        async def fake_author_pool(*args, **kwargs):
            nonlocal active_trials, max_active_trials, idx
            active_trials += 1
            max_active_trials = max(max_active_trials, active_trials)
            idx += 1
            cur = idx
            try:
                await asyncio.sleep(0.02)
                t = _code_task(
                    tmp_path / "authored" / f"p-{cur}", f"pool-{cur}", instruction=f"Pool job {cur}"
                )
                return [t], tmp_path / "jobs" / f"ap-{cur}"
            finally:
                active_trials -= 1

        class _CountingTriageBackend(_FakePipelineBackend):
            async def run(self, config: JobConfig):
                nonlocal active_trials, max_active_trials
                total_samples = len(config.tasks) * len(config.agents) * config.n_samples
                slots = min(total_samples, config.n_concurrent_trials or total_samples)
                active_trials += slots
                max_active_trials = max(max_active_trials, active_trials)
                try:
                    await asyncio.sleep(0.03)
                    return await super().run(config)
                finally:
                    active_trials -= slots

        pool_rewards = {
            (f"pool-{i}", model): [0.0, 0.0, 0.0]
            for i in range(1, 5)
            for model in ("anthropic/opus", "google/neon")
        }
        pool_triage = {
            f"pool-{i}": _certified_pair_triage(f"pool-{i}", opus_passes=0, neon_passes=0)
            for i in range(1, 5)
        }
        pool_backend = _CountingTriageBackend(
            tmp_path,
            solver_rewards=pool_rewards,
            triage_outputs=pool_triage,
            triage_delay=0.04,
            solver_delay=0.02,
        )
        pool_opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=tmp_path / "pool-bench",
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"]),
            condition=Condition.from_bands([Band(0.0, 0.5, None)], {"opus", "neon"}),
            evaluate_all_targets=True,
            target_kept=2,
            max_tasks=4,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            author_concurrency=3,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=pool_backend,
            ledger=None,
            triage=triager,
        )
        with patch("touchstone.author.author", side_effect=fake_author_pool):
            pool_summary = await run_engine(pool_opts)
        assert pool_summary.stopped_reason == "target_reached"
        assert pool_summary.total_kept == 2
        assert len(pool_backend.triage_configs) >= 2
        assert max_active_trials <= 2

        # Part B: infra outage during triage raises RuntimeError, releases author lease without
        # committing terminal failure, and clean retry reuses cached gate+eval ledger records.
        ledger = open_ledger(f"sqlite:///{tmp_path / 'outage-ledger.db'}")
        assert ledger is not None
        bank_outage = tmp_path / "bank-outage"

        async def fake_author_outage(*args, **kwargs):
            t = _code_task(
                tmp_path / "authored" / "outage-1",
                "outage-task",
                instruction="Stable content for retry.",
            )
            return [t], tmp_path / "jobs" / "a-outage"

        outage_rewards = {("outage-task", "anthropic/opus"): [0.0, 0.0, 0.0]}
        failing_backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards=outage_rewards,
            triage_infra_error="connection reset by peer",
        )
        outage_opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank_outage,
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=failing_backend,
            ledger=ledger,
            triage=triager,
        )
        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author_outage),
                pytest.raises(RuntimeError, match="infrastructure failure during gate triage"),
            ):
                await run_engine(outage_opts)
            assert not bank_outage.exists() or list(bank_outage.iterdir()) == []
            author_recs = ledger.list(kind="author")
            assert len(author_recs) == 1
            assert author_recs[0].status == "claimed"
            assert not is_lease_active(author_recs[0].lease_until)
            assert all(r.status == "done" for r in ledger.list(kind="gate"))
            assert all(r.status == "done" for r in ledger.list(kind="eval"))

            # Retry with healthy triage: hits cached gate & eval (0 control/solver calls) and keeps!
            healthy_backend = _FakePipelineBackend(
                tmp_path,
                solver_rewards={},
                triage_outputs={
                    "outage-task": _triage_doc(
                        [
                            _triage_trial_entry("outage-task__opus-1", "opus", "GOOD_FAILURE"),
                            _triage_trial_entry("outage-task__opus-2", "opus", "GOOD_FAILURE"),
                            _triage_trial_entry("outage-task__opus-3", "opus", "GOOD_FAILURE"),
                        ],
                        fairness_verdict="FAIR",
                        task_verdict="KEEP",
                    )
                },
            )
            retry_opts = EngineOptions(
                mode="factory",
                env=env,
                out=bank_outage,
                agent="claude-code",
                targets=parse_targets(["opus=claude-code:anthropic/opus"]),
                condition=Condition.parse("fails(opus, 3)", {"opus"}),
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=healthy_backend,
                ledger=ledger,
                triage=triager,
            )
            with patch("touchstone.author.author", side_effect=fake_author_outage):
                retry_summary = await run_engine(retry_opts)
            assert retry_summary.added_kept == 1
            assert (bank_outage / "outage-task" / "triage.json").is_file()
            # Only triage ran on retry (controls and solver came from ledger caches)!
            assert len(healthy_backend.configs) == 1
            assert len(healthy_backend.triage_configs) == 1
            assert ledger.list(kind="author")[0].status == "done"
        finally:
            ledger.close()


class TestRoundByRoundSolver:
    @pytest.mark.asyncio
    async def test_short_circuit_stops_on_false_true_and_prunes_decided_branches(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.solver import evaluate_targets

        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        runs = {"opus": 3, "neon": 3}

        # Case 1: AND falsified on opus round 1 -> stops after 1 trial, neon untouched.
        t1 = _code_task(tmp_path / "t1", "t1", instruction="Task 1")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'sc.db'}")
        assert ledger is not None
        try:
            b1 = _FakePipelineBackend(
                tmp_path,
                solver_rewards={
                    ("t1", "anthropic/opus"): [1.0, 0.0, 0.0],
                    ("t1", "google/neon"): [0.0, 0.0, 0.0],
                },
            )
            h1 = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b1)
            c_and = Condition.parse("fails(opus, 3) and fails(neon, 3)", {"opus", "neon"})
            out1 = await evaluate_targets(
                t1,
                targets,
                runs,
                h1,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
                condition=c_and,
                short_circuit=True,
                stop_on_true=True,
            )
            assert b1.probe_events == [("solver:anthropic/opus", "t1")]
            assert out1["opus"].short_circuited is True
            assert out1["opus"].stats is not None and out1["opus"].stats.runs == 1
            assert out1["neon"].short_circuited is True and out1["neon"].stats is None
            # Incomplete target lease is released (never committed done); neon never claimed.
            eval_recs = ledger.list(kind="eval")
            assert len(eval_recs) == 1
            assert eval_recs[0].status == "claimed"
            assert not is_lease_active(eval_recs[0].lease_until)

            # Case 2: OR where opus passes round 1 -> opus pruned; neon finishes 3/3 and commits.
            t2 = _code_task(tmp_path / "t2", "t2", instruction="Task 2")
            b2 = _FakePipelineBackend(
                tmp_path,
                solver_rewards={
                    ("t2", "anthropic/opus"): [1.0, 1.0, 1.0],
                    ("t2", "google/neon"): [0.0, 0.0, 0.0],
                },
            )
            h2 = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b2)
            c_or = Condition.parse("fails(opus, 3) or fails(neon, 3)", {"opus", "neon"})
            out2 = await evaluate_targets(
                t2,
                targets,
                runs,
                h2,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
                condition=c_or,
                short_circuit=True,
                stop_on_true=True,
            )
            assert b2.probe_events == [
                ("solver:anthropic/opus", "t2"),
                ("solver:google/neon", "t2"),
                ("solver:google/neon", "t2"),
                ("solver:google/neon", "t2"),
            ]
            assert out2["opus"].short_circuited is True
            assert out2["opus"].stats is not None and out2["opus"].stats.runs == 1
            assert out2["neon"].short_circuited is False
            assert out2["neon"].stats is not None and out2["neon"].stats.runs == 3
            assert len(ledger.list(kind="eval", status="done")) == 1

            # Re-evaluating t2 with the same OR hits cached neon=0/3 immediately -> 0 trials!
            b2_re = _FakePipelineBackend(tmp_path, solver_rewards={})
            h2_re = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b2_re)
            out2_re = await evaluate_targets(
                t2,
                targets,
                runs,
                h2_re,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
                condition=c_or,
                short_circuit=True,
                stop_on_true=True,
            )
            assert b2_re.probe_events == []
            assert out2_re["neon"].stats is not None and out2_re["neon"].stats.ledger_hit is True
            assert out2_re["opus"].short_circuited is True and out2_re["opus"].stats is None

            # Case 3: OR decided "true" on opus round 1 -> stops immediately (1 trial).
            t3 = _code_task(tmp_path / "t3", "t3", instruction="Task 3")
            b3 = _FakePipelineBackend(
                tmp_path,
                solver_rewards={
                    ("t3", "anthropic/opus"): [1.0, 0.0, 0.0],
                    ("t3", "google/neon"): [0.0, 0.0, 0.0],
                },
            )
            h3 = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b3)
            c_pass = Condition.parse("passes(opus, 1) or passes(neon, 1)", {"opus", "neon"})
            out3 = await evaluate_targets(
                t3,
                targets,
                runs,
                h3,
                condition=c_pass,
                short_circuit=True,
                stop_on_true=True,
            )
            assert b3.probe_events == [("solver:anthropic/opus", "t3")]
            assert out3["opus"].stats is not None and out3["opus"].stats.passes == 1
            assert out3["neon"].stats is None and out3["neon"].short_circuited is True
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_short_circuit_stop_on_true_false_keeps_full_measurements_when_true(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.solver import evaluate_targets

        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        runs = {"opus": 3, "neon": 3}
        cond = Condition.parse("band(opus, 0.0, 0.34)", {"opus", "neon"})

        # Dud: opus passes 2/2 -> falsified before opus round 3 and before touching neon.
        t_dud = _code_task(tmp_path / "dud", "dud", instruction="Easy")
        b_dud = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("dud", "anthropic/opus"): [1.0, 1.0, 0.0],
                ("dud", "google/neon"): [0.0, 0.0, 0.0],
            },
        )
        h_dud = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b_dud)
        out_dud = await evaluate_targets(
            t_dud,
            targets,
            runs,
            h_dud,
            condition=cond,
            short_circuit=True,
            stop_on_true=False,
        )
        assert b_dud.probe_events == [
            ("solver:anthropic/opus", "dud"),
            ("solver:anthropic/opus", "dud"),
        ]
        assert out_dud["opus"].short_circuited is True
        assert out_dud["neon"].short_circuited is True and out_dud["neon"].stats is None

        # Match: opus fails 2/2 -> band is true, but stop_on_true=False finishes opus + neon 3/3!
        t_ok = _code_task(tmp_path / "ok", "ok", instruction="Hard")
        b_ok = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("ok", "anthropic/opus"): [0.0, 0.0, 1.0],
                ("ok", "google/neon"): [1.0, 0.0, 1.0],
            },
        )
        h_ok = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b_ok)
        out_ok = await evaluate_targets(
            t_ok,
            targets,
            runs,
            h_ok,
            condition=cond,
            short_circuit=True,
            stop_on_true=False,
        )
        assert len(b_ok.probe_events) == 6
        assert out_ok["opus"].short_circuited is False
        assert out_ok["opus"].stats is not None and out_ok["opus"].stats.runs == 3
        assert out_ok["neon"].short_circuited is False
        assert out_ok["neon"].stats is not None and out_ok["neon"].stats.runs == 3

    @pytest.mark.asyncio
    async def test_fast_kill_and_fail_closed_errors_in_round_by_round_mode(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.solver import evaluate_targets

        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        runs = {"opus": 3, "neon": 3}

        # Fast-kill on 2/2 clean passes < 1500s stops opus round 3 and neon rounds 2-3.
        t_fast = _code_task(tmp_path / "fast", "fast", instruction="Trivial")
        b_fast = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("fast", "anthropic/opus"): [
                    (1.0, None, 200.0),
                    (1.0, None, 300.0),
                    (0.0, None, 900.0),
                ],
                ("fast", "google/neon"): [(0.0, None, 800.0)] * 3,
            },
        )
        h_fast = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b_fast)
        out_fast = await evaluate_targets(
            t_fast, targets, runs, h_fast, fast_kill_sec=1500.0
        )
        assert len(b_fast.probe_events) == 3
        assert "fast-kill" in out_fast["opus"].fast_kill_reason
        assert out_fast["neon"].short_circuited is True

        # Slow passes (>= 1500s) do NOT trigger fast-kill and complete all 6 trials.
        t_slow = _code_task(tmp_path / "slow", "slow", instruction="Slow pass")
        b_slow = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("slow", "anthropic/opus"): [
                    (1.0, None, 1600.0),
                    (1.0, None, 1700.0),
                    (0.0, None, 1800.0),
                ],
                ("slow", "google/neon"): [(0.0, None, 500.0)] * 3,
            },
        )
        h_slow = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 2, backend=b_slow)
        out_slow = await evaluate_targets(
            t_slow, targets, runs, h_slow, fast_kill_sec=1500.0
        )
        assert len(b_slow.probe_events) == 6
        assert out_slow["opus"].fast_kill_reason == ""
        assert out_slow["opus"].short_circuited is False

        # Round-1 crash raises RuntimeError; round-2 crash returns fail-closed error outcome.
        t_r1 = _code_task(tmp_path / "r1", "r1", instruction="Crash r1")
        b_r1 = _FakePipelineBackend(
            tmp_path, solver_rewards={("r1", "anthropic/opus"): [(None, "Missing API key")]}
        )
        h_r1 = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 1, backend=b_r1)
        with pytest.raises(RuntimeError, match="never reached grading"):
            await evaluate_targets(t_r1, targets[:1], {"opus": 3}, h_r1, fast_kill_sec=1500.0)

        t_r2 = _code_task(tmp_path / "r2", "r2", instruction="Crash r2")
        b_r2 = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("r2", "anthropic/opus"): [(0.0, None, 400.0), (None, "transient reset")]
            },
        )
        h_r2 = Harness(EnvironmentType.DOCKER, tmp_path / "jobs", True, 1, backend=b_r2)
        out_r2 = await evaluate_targets(t_r2, targets[:1], {"opus": 3}, h_r2, fast_kill_sec=1500.0)
        assert "transient reset" in out_r2["opus"].error
        assert out_r2["opus"].stats is not None and not out_r2["opus"].stats.is_complete


def _battery_code_task(
    root: Path,
    name: str,
    *,
    instruction: str = "Fix the bug in /app.",
    n_mutants: int = 2,
) -> Path:
    files: dict[str, str] = {
        "instruction.md": instruction,
        "task.toml": (
            'schema_version = "1.4"\n'
            'artifacts = [{ source = "/app" }]\n'
            "metadata = { expert_time_estimate_hours = 3 }\n"
        ),
        "solution/solve.sh": "#!/bin/bash\nset -e\necho real-fix-a\necho real-fix-b\n",
        "solution/wrong.sh": "#!/bin/bash\necho wrong-attempt\n",
        "solution/alternate.sh": "#!/bin/bash\nset -e\npython3 -c 'print(42)'\n",
    }
    for i in range(1, n_mutants + 1):
        files[f"solution/mutants/{i:02d}-m.sh"] = f"#!/bin/bash\necho mutant-{i}\n"
    return _task(root, name, **files)


class TestProbeFirstAndShortCircuitEngine:
    @pytest.mark.asyncio
    async def test_probe_first_defers_heavy_probes_until_condition_and_triage_pass(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank-pf"
        rejected = tmp_path / "rejected-pf"
        ledger = open_ledger(f"sqlite:///{tmp_path / 'pf.db'}")
        assert ledger is not None

        names = ["t-fast-fail", "t-easy-dud", "t-bad-triage", "t-bad-heavy", "t-keeper"]
        authored_idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored_idx
            name = names[authored_idx]
            authored_idx += 1
            t = _battery_code_task(
                tmp_path / "authored" / name,
                name,
                instruction=f"Investigate issue {name} in /app/service.py.",
            )
            return [t], tmp_path / "jobs" / f"a-{name}"

        rewards = {
            ("t-easy-dud", "anthropic/opus"): [1.0, 1.0, 1.0],
            ("t-bad-triage", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("t-bad-heavy", "anthropic/opus"): [0.0, 0.0, 0.0],
            ("t-keeper", "anthropic/opus"): [0.0, 0.0, 0.0],
        }
        triage_outputs = {
            "t-bad-triage": _triage_doc(
                [
                    _triage_trial_entry(
                        "t-bad-triage__opus-1",
                        "opus",
                        "BAD_FAILURE",
                        spec="FAIL",
                        rationale="Spec omitted required output header.",
                    ),
                    _triage_trial_entry("t-bad-triage__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-triage__opus-3", "opus", "GOOD_FAILURE"),
                ],
                fairness_verdict="UNFAIR",
                task_verdict="FIX",
            ),
            "t-bad-heavy": _triage_doc(
                [
                    _triage_trial_entry("t-bad-heavy__opus-1", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-heavy__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-bad-heavy__opus-3", "opus", "GOOD_FAILURE"),
                ],
                fairness_verdict="FAIR",
                task_verdict="KEEP",
            ),
            "t-keeper": _triage_doc(
                [
                    _triage_trial_entry("t-keeper__opus-1", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-keeper__opus-2", "opus", "GOOD_FAILURE"),
                    _triage_trial_entry("t-keeper__opus-3", "opus", "GOOD_FAILURE"),
                ],
                fairness_verdict="FAIR",
                task_verdict="KEEP",
            ),
        }
        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards=rewards,
            nop_fail_tasks={"t-fast-fail"},
            mutant_survive_tasks={"t-bad-heavy"},
            triage_outputs=triage_outputs,
        )
        triager = agent_config("claude-code", "anthropic/triage")
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent="claude-code",
            targets=parse_targets(["opus=claude-code:anthropic/opus"]),
            condition=Condition.parse("fails(opus, 3)", {"opus"}),
            max_tasks=len(names),
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=2,
            min_mutants=2,
            failed_dir=rejected,
            probe_first=True,
            profile="realism",
            backend=backend,
            ledger=ledger,
            triage=triager,
        )
        try:
            with patch("touchstone.author.author", side_effect=fake_author):
                summary = await run_engine(opts)

            assert summary.added_kept == 1
            assert summary.dropped_gate == 2  # t-fast-fail + t-bad-heavy
            assert summary.dropped_condition == 1  # t-easy-dud
            assert summary.dropped_triage == 1  # t-bad-triage

            events_by_task: dict[str, list[str]] = {name: [] for name in names}
            for kind, tname in backend.probe_events:
                if tname in events_by_task:
                    events_by_task[tname].append(kind)

            # t-fast-fail stops at controls (no wrong/cheat/solver/triage/heavy)
            assert events_by_task["t-fast-fail"] == ["controls"]
            # t-easy-dud runs fast probes + solver only (never triage/mutant/alternate/stress)
            assert events_by_task["t-easy-dud"] == [
                "controls",
                "profiled_oracle",
                "wrong",
                "cheat",
                "solver:anthropic/opus",
            ]
            # t-bad-triage drops in triage before heavy probes
            assert events_by_task["t-bad-triage"] == [
                "controls",
                "profiled_oracle",
                "wrong",
                "cheat",
                "solver:anthropic/opus",
                "triage",
            ]
            assert backend.triage_contexts["t-bad-triage"]["heavy_probes_run"] is False
            # t-bad-heavy passes triage then fails on mutants (never alternate/stress)
            assert events_by_task["t-bad-heavy"] == [
                "controls",
                "profiled_oracle",
                "wrong",
                "cheat",
                "solver:anthropic/opus",
                "triage",
                "mutant",
            ]
            assert backend.triage_contexts["t-bad-heavy"]["heavy_probes_run"] is False
            assert (rejected / "t-bad-heavy" / "triage.json").is_file()
            # t-keeper runs fast -> solver -> triage -> mutant -> alternate -> stress
            assert events_by_task["t-keeper"] == [
                "controls",
                "profiled_oracle",
                "wrong",
                "cheat",
                "solver:anthropic/opus",
                "triage",
                "mutant",
                "alternate",
                "stress",
            ]
            assert backend.triage_contexts["t-keeper"]["heavy_probes_run"] is False

            # Kept task carries BOTH fast and heavy rewards, solve_rates, and synced triage.json
            kept = bank / "t-keeper"
            assert kept.is_dir()
            manifest = json.loads((kept / "generation.json").read_text(encoding="utf-8"))
            assert set(manifest["rewards"]) == {
                "oracle",
                "nop",
                "profiled_oracle",
                "wrong",
                "cheat",
                "mutants",
                "alternate",
                "stress",
            }
            assert manifest["rewards"]["mutants"] == {"killed": 2, "survived": 0, "invalid": 0}
            assert manifest["rewards"]["stress"] == {"runs": 2, "passed": 2}
            assert manifest["triage"]["zero_of_k_certified"] is True
            cfg = tomllib.loads((kept / "task.toml").read_text(encoding="utf-8"))
            assert cfg["metadata"]["verification"]["mutants"]["killed"] == 2
            assert cfg["metadata"]["verification"]["stress"] == {"runs": 2, "passed": 2}
            assert cfg["metadata"]["solve_rates"][0]["runs"] == 3
            saved_triage = json.loads((kept / "triage.json").read_text(encoding="utf-8"))
            assert saved_triage["task_dir"] == str(kept)

            # Gate ledger: ONLY t-keeper is "done"; t-fast-fail and t-bad-heavy are "failed";
            # t-easy-dud and t-bad-triage have released "claimed" leases (NEVER "done"!).
            gate_recs = ledger.list(kind="gate")
            assert len(gate_recs) == 5
            assert len([r for r in gate_recs if r.status == "done"]) == 1
            assert len([r for r in gate_recs if r.status == "failed"]) == 2
            claimed_recs = [r for r in gate_recs if r.status == "claimed"]
            assert len(claimed_recs) == 2
            assert all(not is_lease_active(r.lease_until) for r in claimed_recs)

            # Re-running an identical keeper task under probe_first=True hits the "done" gate
            # ledger record: zero controls/heavy probes, and triage sees heavy_probes_run=True!
            bank2 = tmp_path / "bank-pf-hit"
            hit_backend = _FakePipelineBackend(
                tmp_path,
                solver_rewards={},
                triage_outputs={"t-keeper": triage_outputs["t-keeper"]},
            )

            async def author_same(*args, **kwargs):
                t = _battery_code_task(
                    tmp_path / "authored" / "keeper-hit",
                    "t-keeper",
                    instruction="Investigate issue t-keeper in /app/service.py.",
                )
                return [t], tmp_path / "jobs" / "a-keeper-hit"

            hit_opts = EngineOptions(
                mode="factory",
                env=env,
                out=bank2,
                agent="claude-code",
                targets=parse_targets(["opus=claude-code:anthropic/opus"]),
                condition=Condition.parse("fails(opus, 3)", {"opus"}),
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=2,
                min_mutants=2,
                probe_first=True,
                profile="realism",
                backend=hit_backend,
                ledger=ledger,
                triage=triager,
            )
            # Use a fresh author survey so author runs while gate+eval ledger records hit.
            survey_file2 = tmp_path / "survey2.json"
            survey_file2.write_text(_survey_json(shape="code"), encoding="utf-8")
            hit_opts = EngineOptions(**{**hit_opts.__dict__, "survey_file": survey_file2})
            with (
                patch("touchstone.author.author", side_effect=author_same),
                patch(
                    "touchstone.modes.engine.run_survey_with_ledger",
                    AsyncMock(
                        return_value=(
                            check_survey(json.loads(_survey_json(shape="code"))),
                            tmp_path / "jobs" / "s2",
                            "fresh-survey-id",
                        )
                    ),
                ),
            ):
                hit_summary = await run_engine(hit_opts)
            assert hit_summary.added_kept == 1
            assert hit_backend.probe_events == [("triage", "t-keeper")]
            assert hit_backend.triage_contexts["t-keeper"]["heavy_probes_run"] is True
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_factory_short_circuit_stops_on_false_and_true_with_triage(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'fsc.db'}")
        assert ledger is not None

        # Part A: AND condition falsified on round 1 -> 1 trial, no neon, 0 solver errors.
        dud_names = ["dud-1", "dud-2", "dud-3", "dud-4"]
        idx = 0

        async def author_duds(*args, **kwargs):
            nonlocal idx
            name = dud_names[idx]
            idx += 1
            return [_code_task(tmp_path / "a1" / name, name, instruction=f"Dud {name}")], (
                tmp_path / "jobs" / f"a-{name}"
            )

        b_and = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                (name, "anthropic/opus"): [1.0, 0.0, 0.0] for name in dud_names
            }
            | {(name, "google/neon"): [0.0, 0.0, 0.0] for name in dud_names},
        )
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        opts_and = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-and",
            agent="claude-code",
            targets=targets,
            condition=Condition.parse("fails(opus, 3) and fails(neon, 3)", {"opus", "neon"}),
            max_tasks=4,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            short_circuit=True,
            backend=b_and,
            ledger=ledger,
            require_zero_audit=False,
        )
        try:
            with patch("touchstone.author.author", side_effect=author_duds):
                sum_and = await run_engine(opts_and)
            assert sum_and.dropped_condition == 4
            assert sum_and.solver_errors == 0
            assert sum_and.stopped_reason == "max_tasks_reached"
            solver_evs = [ev for ev in b_and.probe_events if ev[0].startswith("solver:")]
            assert solver_evs == [("solver:anthropic/opus", n) for n in dud_names]
            # No partial eval record committed as done.
            assert ledger.list(kind="eval", status="done") == []

            # Part B: OR condition with triage: opus passes r1 -> pruned; neon fails 0/3 -> kept!
            async def author_or(*args, **kwargs):
                return [_code_task(tmp_path / "a2" / "or-keep", "or-keep", instruction="OR")], (
                    tmp_path / "jobs" / "a-or"
                )

            b_or = _FakePipelineBackend(
                tmp_path,
                solver_rewards={
                    ("or-keep", "anthropic/opus"): [1.0, 1.0, 1.0],
                    ("or-keep", "google/neon"): [0.0, 0.0, 0.0],
                },
                triage_outputs={
                    "or-keep": _triage_doc(
                        [
                            _triage_trial_entry(
                                "or-keep__opus-1", "opus", "GOOD_SUCCESS", near="N/A"
                            ),
                            _triage_trial_entry("or-keep__neon-1", "neon", "GOOD_FAILURE"),
                            _triage_trial_entry("or-keep__neon-2", "neon", "GOOD_FAILURE"),
                            _triage_trial_entry("or-keep__neon-3", "neon", "GOOD_FAILURE"),
                        ],
                        fairness_verdict="FAIR",
                        task_verdict="KEEP",
                    )
                },
            )
            bank_or = tmp_path / "bank-or"
            opts_or = EngineOptions(
                mode="factory",
                env=env,
                out=bank_or,
                agent="claude-code",
                targets=targets,
                condition=Condition.parse("fails(opus, 3) or fails(neon, 3)", {"opus", "neon"}),
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                short_circuit=True,
                backend=b_or,
                ledger=None,
                triage=agent_config("claude-code", "anthropic/triage"),
            )
            with patch("touchstone.author.author", side_effect=author_or):
                sum_or = await run_engine(opts_or)
            assert sum_or.added_kept == 1
            or_solver_evs = [ev for ev in b_or.probe_events if ev[0].startswith("solver:")]
            assert or_solver_evs == [
                ("solver:anthropic/opus", "or-keep"),
                ("solver:google/neon", "or-keep"),
                ("solver:google/neon", "or-keep"),
                ("solver:google/neon", "or-keep"),
            ]
            manifest = json.loads(
                (bank_or / "or-keep" / "generation.json").read_text(encoding="utf-8")
            )
            assert manifest["model_results"]["opus"]["runs"] == 1
            assert manifest["model_results"]["neon"]["runs"] == 3
            assert manifest["triage"]["zero_of_k_certified"] is True

            # Part C: OR satisfied on round 1 -> neon never touched at all!
            async def author_pass_or(*args, **kwargs):
                return [_code_task(tmp_path / "a3" / "pass-or", "pass-or", instruction="P")], (
                    tmp_path / "jobs" / "a-pass-or"
                )

            b_pass = _FakePipelineBackend(
                tmp_path,
                solver_rewards={
                    ("pass-or", "anthropic/opus"): [1.0, 0.0, 0.0],
                    ("pass-or", "google/neon"): [0.0, 0.0, 0.0],
                },
            )
            bank_pass = tmp_path / "bank-pass-or"
            opts_pass = EngineOptions(
                mode="factory",
                env=env,
                out=bank_pass,
                agent="claude-code",
                targets=targets,
                condition=Condition.parse("passes(opus, 1) or passes(neon, 1)", {"opus", "neon"}),
                max_tasks=1,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                short_circuit=True,
                backend=b_pass,
                ledger=None,
                require_zero_audit=False,
            )
            with patch("touchstone.author.author", side_effect=author_pass_or):
                sum_pass = await run_engine(opts_pass)
            assert sum_pass.added_kept == 1
            assert [ev for ev in b_pass.probe_events if ev[0].startswith("solver:")] == [
                ("solver:anthropic/opus", "pass-or")
            ]
            pass_manifest = json.loads(
                (bank_pass / "pass-or" / "generation.json").read_text(encoding="utf-8")
            )
            assert list(pass_manifest["model_results"]) == ["opus"]
            assert pass_manifest["model_results"]["opus"]["runs"] == 1
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_benchmark_default_full_eval_vs_short_circuit_and_fast_kill(
        self, tmp_path: Path
    ) -> None:
        from touchstone.modes.report import validate_benchmark_resume

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        cond = Condition.from_bands([Band(0.0, 0.34, "opus")], {"opus", "neon"})

        # Reject negative fast_kill_sec before any work.
        with pytest.raises(ValueError, match="fast-kill-sec"):
            await run_engine(
                EngineOptions(
                    mode="benchmark",
                    env=env,
                    out=tmp_path / "neg",
                    agent="claude-code",
                    targets=targets,
                    condition=cond,
                    evaluate_all_targets=True,
                    target_kept=1,
                    fast_kill_sec=-1.0,
                    require_zero_audit=False,
                )
            )

        # Case 1: benchmark default (short_circuit=False, fast_kill_sec=None) runs full
        # batch n_samples=3 across BOTH targets even for a dud!
        default_names = ["def-dud", "def-keep"]
        i_def = 0

        async def author_default(*args, **kwargs):
            nonlocal i_def
            name = default_names[i_def]
            i_def += 1
            return [_code_task(tmp_path / "ad" / name, name, instruction=f"Def {name}")], (
                tmp_path / "jobs" / f"ad-{name}"
            )

        b_def = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("def-dud", "anthropic/opus"): [(1.0, None, 100.0)] * 3,
                ("def-dud", "google/neon"): [(1.0, None, 100.0)] * 3,
                ("def-keep", "anthropic/opus"): [
                    (0.0, None, 100.0),
                    (0.0, None, 100.0),
                    (1.0, None, 100.0),
                ],
                ("def-keep", "google/neon"): [
                    (1.0, None, 100.0),
                    (0.0, None, 100.0),
                    (1.0, None, 100.0),
                ],
            },
        )
        out_def = tmp_path / "bench-default"
        with patch("touchstone.author.author", side_effect=author_default):
            sum_def = await run_engine(
                EngineOptions(
                    mode="benchmark",
                    env=env,
                    out=out_def,
                    agent="claude-code",
                    targets=targets,
                    condition=cond,
                    evaluate_all_targets=True,
                    target_kept=1,
                    max_tasks=2,
                    survey_file=survey_file,
                    jobs_dir=tmp_path / "jobs",
                    quiet=True,
                    concurrent=2,
                    author_concurrency=1,
                    attempts=1,
                    solver_k=3,
                    stress=0,
                    min_mutants=0,
                    backend=b_def,
                    require_zero_audit=False,
                )
            )
        assert sum_def.added_kept == 1 and sum_def.dropped_condition == 1
        dud_solver_cfgs = [
            c
            for c in b_def.configs
            if c.agents[0].name in ("claude-code", "codex")
            and c.tasks[0].path is not None
            and c.tasks[0].path.name == "def-dud"
        ]
        assert len(dud_solver_cfgs) == 2 and all(c.n_samples == 3 for c in dud_solver_cfgs)

        # Case 2: benchmark with short_circuit=True drops dud after 2 opus trials (never touches
        # neon), yet still measures FULL 3/3 across BOTH targets on the kept task!
        sc_names = ["sc-dud", "sc-keep"]
        i_sc = 0

        async def author_sc(*args, **kwargs):
            nonlocal i_sc
            name = sc_names[i_sc]
            i_sc += 1
            return [_code_task(tmp_path / "asc" / name, name, instruction=f"SC {name}")], (
                tmp_path / "jobs" / f"asc-{name}"
            )

        b_sc = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("sc-dud", "anthropic/opus"): [1.0, 1.0, 0.0],
                ("sc-dud", "google/neon"): [0.0, 0.0, 0.0],
                ("sc-keep", "anthropic/opus"): [0.0, 0.0, 1.0],
                ("sc-keep", "google/neon"): [1.0, 0.0, 1.0],
            },
        )
        out_sc = tmp_path / "bench-sc"
        with patch("touchstone.author.author", side_effect=author_sc):
            sum_sc = await run_engine(
                EngineOptions(
                    mode="benchmark",
                    env=env,
                    out=out_sc,
                    agent="claude-code",
                    targets=targets,
                    condition=cond,
                    evaluate_all_targets=True,
                    target_kept=1,
                    max_tasks=2,
                    survey_file=survey_file,
                    jobs_dir=tmp_path / "jobs",
                    quiet=True,
                    concurrent=1,
                    attempts=1,
                    solver_k=3,
                    stress=0,
                    min_mutants=0,
                    short_circuit=True,
                    backend=b_sc,
                    require_zero_audit=False,
                )
            )
        assert sum_sc.added_kept == 1 and sum_sc.dropped_condition == 1
        dud_sc_evs = [
            ev for ev in b_sc.probe_events if ev[1] == "sc-dud" and ev[0].startswith("solver:")
        ]
        assert dud_sc_evs == [
            ("solver:anthropic/opus", "sc-dud"),
            ("solver:anthropic/opus", "sc-dud"),
        ]
        assert len(
            [ev for ev in b_sc.probe_events if ev[1] == "sc-keep" and ev[0].startswith("solver:")]
        ) == 6
        assert validate_benchmark_resume(
            out_sc, targets, cond, {"opus": 3, "neon": 3}, profile="default"
        ) == [out_sc / "sc-keep"]

        # Case 3: fast_kill_sec drops fast 2/2 passes cleanly (before heavy probes under
        # probe_first=True) while keeping slow 2/2 passes!
        fk_names = ["fk-fast", "fk-slow"]
        i_fk = 0

        async def author_fk(*args, **kwargs):
            nonlocal i_fk
            name = fk_names[i_fk]
            i_fk += 1
            return [_battery_code_task(tmp_path / "afk" / name, name, instruction=f"FK {name}")], (
                tmp_path / "jobs" / f"afk-{name}"
            )

        b_fk = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("fk-fast", "anthropic/opus"): [
                    (1.0, None, 200.0),
                    (1.0, None, 300.0),
                    (0.0, None, 900.0),
                ],
                ("fk-fast", "google/neon"): [(0.0, None, 900.0)] * 3,
                ("fk-slow", "anthropic/opus"): [
                    (1.0, None, 1600.0),
                    (1.0, None, 1700.0),
                    (0.0, None, 1800.0),
                ],
                ("fk-slow", "google/neon"): [(0.0, None, 900.0)] * 3,
            },
        )
        out_fk = tmp_path / "bench-fk"
        cond_wide = Condition.from_bands([Band(0.0, 0.7, None)], {"opus", "neon"})
        with patch("touchstone.author.author", side_effect=author_fk):
            sum_fk = await run_engine(
                EngineOptions(
                    mode="benchmark",
                    env=env,
                    out=out_fk,
                    agent="claude-code",
                    targets=targets,
                    condition=cond_wide,
                    evaluate_all_targets=True,
                    target_kept=1,
                    max_tasks=2,
                    survey_file=survey_file,
                    jobs_dir=tmp_path / "jobs",
                    quiet=True,
                    concurrent=1,
                    attempts=1,
                    solver_k=3,
                    stress=2,
                    min_mutants=2,
                    probe_first=True,
                    fast_kill_sec=1500.0,
                    backend=b_fk,
                    require_zero_audit=False,
                )
            )
        assert sum_fk.added_kept == 1
        assert sum_fk.dropped_condition == 1
        assert sum_fk.solver_errors == 0
        fk_fast_evs = [ev[0] for ev in b_fk.probe_events if ev[1] == "fk-fast"]
        assert "mutant" not in fk_fast_evs and "stress" not in fk_fast_evs
        assert len([e for e in fk_fast_evs if e.startswith("solver:")]) == 3
        fk_slow_evs = [ev[0] for ev in b_fk.probe_events if ev[1] == "fk-slow"]
        assert fk_slow_evs[-3:] == ["mutant", "alternate", "stress"]
        assert (out_fk / "fk-slow" / "task.toml").is_file()

    def test_cli_wires_probe_first_short_circuit_and_fast_kill_on_benchmark_and_factory(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")

        # Negative --fast-kill-sec rejected by Typer validation.
        r_neg = CliRunner().invoke(
            app,
            [
                "factory",
                "--bank", str(tmp_path / "neg-bank"),
                "-e", str(env),
                "-a", "claude-code",
                "--target", "opus=claude-code:anthropic/opus",
                "--when", "fails(opus, 3)",
                "--no-require-zero-audit",
                "--fast-kill-sec", "-5",
            ],
        )
        assert r_neg.exit_code != 0

        # Factory CLI with --probe-first --short-circuit --fast-kill-sec 1500:
        # dud drops after 1 opus trial with zero heavy probes; keeper runs heavy probes after
        # triage and writes bank.json.
        f_names = ["cli-dud", "cli-keep"]
        fi = 0

        async def author_factory(*args, **kwargs):
            nonlocal fi
            name = f_names[fi]
            fi += 1
            return [_battery_code_task(tmp_path / "cf" / name, name, instruction=f"F {name}")], (
                tmp_path / "jobs" / f"cf-{name}"
            )

        f_backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("cli-dud", "anthropic/opus"): [(1.0, None, 200.0)] * 3,
                ("cli-dud", "google/neon"): [(0.0, None, 200.0)] * 3,
                ("cli-keep", "anthropic/opus"): [(0.0, None, 900.0)] * 3,
                ("cli-keep", "google/neon"): [(0.0, None, 900.0)] * 3,
            },
            triage_outputs={"cli-keep": _certified_pair_triage("cli-keep", 0, 0)},
        )
        bank = tmp_path / "cli-bank"
        ledger_url = f"sqlite:///{tmp_path / 'cli-pf.db'}"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=f_backend),
            patch("touchstone.author.author", side_effect=author_factory),
        ):
            r_fact = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--when", "fails(opus, 3) and fails(neon, 3)",
                    "--triage-agent", "claude-code",
                    "--triage-model", "anthropic/triage",
                    "--probe-first",
                    "--short-circuit",
                    "--fast-kill-sec", "1500",
                    "--max-tasks", "2",
                    "--attempts", "1",
                    "--stress", "2",
                    "--min-mutants", "2",
                    "--n-concurrent", "1",
                    "--ledger", ledger_url,
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert r_fact.exit_code == 0, r_fact.output
        assert "total=1 added=1" in r_fact.output
        assert "(short-circuited)" in r_fact.output
        dud_evs = [ev[0] for ev in f_backend.probe_events if ev[1] == "cli-dud"]
        assert dud_evs == ["controls", "wrong", "cheat", "solver:anthropic/opus"]
        keep_evs = [ev[0] for ev in f_backend.probe_events if ev[1] == "cli-keep"]
        assert keep_evs[:3] == ["controls", "wrong", "cheat"]
        assert keep_evs[-4:] == ["triage", "mutant", "alternate", "stress"]
        ledger = open_ledger(ledger_url)
        assert ledger is not None
        try:
            assert len(ledger.list(kind="gate", status="done")) == 1
        finally:
            ledger.close()

        # Benchmark CLI with --probe-first --short-circuit --fast-kill-sec 1500:
        # fast dud drops before heavy probes; kept task finishes full 3/3 on both models and
        # writes benchmark.json + results.md.
        b_names = ["b-fast", "b-keep"]
        bi = 0

        async def author_bench(*args, **kwargs):
            nonlocal bi
            name = b_names[bi]
            bi += 1
            return [_battery_code_task(tmp_path / "cb" / name, name, instruction=f"B {name}")], (
                tmp_path / "jobs" / f"cb-{name}"
            )

        b_backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("b-fast", "anthropic/opus"): [
                    (1.0, None, 100.0),
                    (1.0, None, 150.0),
                    (0.0, None, 900.0),
                ],
                ("b-fast", "google/neon"): [(0.0, None, 900.0)] * 3,
                ("b-keep", "anthropic/opus"): [
                    (0.0, None, 900.0),
                    (1.0, None, 1600.0),
                    (0.0, None, 900.0),
                ],
                ("b-keep", "google/neon"): [
                    (1.0, None, 1600.0),
                    (1.0, None, 1700.0),
                    (0.0, None, 900.0),
                ],
            },
        )
        out_bench = tmp_path / "cli-bench"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=b_backend),
            patch("touchstone.author.author", side_effect=author_bench),
        ):
            r_bench = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(out_bench),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "0.2-0.7",
                    "--count", "1",
                    "--max-tasks", "2",
                    "--no-require-zero-audit",
                    "--probe-first",
                    "--short-circuit",
                    "--fast-kill-sec", "1500",
                    "--attempts", "1",
                    "--stress", "2",
                    "--min-mutants", "2",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert r_bench.exit_code == 0, r_bench.output
        assert "fast-kill" in r_bench.output
        fast_evs = [ev[0] for ev in b_backend.probe_events if ev[1] == "b-fast"]
        assert "mutant" not in fast_evs and "stress" not in fast_evs
        keep_b_evs = [ev[0] for ev in b_backend.probe_events if ev[1] == "b-keep"]
        assert keep_b_evs[-3:] == ["mutant", "alternate", "stress"]
        report = json.loads((out_bench / "benchmark.json").read_text(encoding="utf-8"))
        assert report["achieved_count"] == 1
        assert report["tasks"][0]["models"]["opus"]["runs"] == 3
        assert report["tasks"][0]["models"]["neon"]["runs"] == 3

        # Benchmark CLI with --fast-kill-sec 0 disables fast-kill and keeps batch n_samples=3.
        async def author_zero(*args, **kwargs):
            return [_code_task(tmp_path / "cz" / "b-zero", "b-zero", instruction="Zero FK")], (
                tmp_path / "jobs" / "cz"
            )

        z_backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("b-zero", "anthropic/opus"): [
                    (1.0, None, 10.0),
                    (1.0, None, 10.0),
                    (0.0, None, 10.0),
                ]
            },
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=z_backend),
            patch("touchstone.author.author", side_effect=author_zero),
        ):
            r_zero = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(tmp_path / "cli-bench-zero"),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--band", "0.3-0.8",
                    "--count", "1",
                    "--max-tasks", "1",
                    "--fast-kill-sec", "0",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert r_zero.exit_code == 0, r_zero.output
        z_solver_cfgs = [c for c in z_backend.configs if c.agents[0].name == "claude-code"]
        assert len(z_solver_cfgs) == 1 and z_solver_cfgs[0].n_samples == 3


class TestMultiMetricConditionsAndReports:
    def test_factory_filters_on_behavioral_metric_fails_closed_and_writes_bank_metrics(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "tempt-bank"

        # Startup zero-audit refuses metric_rate(opus, 'cheated') >= 0.34 without --triage-agent.
        no_triage = CliRunner().invoke(
            app,
            [
                "factory",
                "--bank", str(bank),
                "-e", str(env),
                "-a", "claude-code",
                "--survey", str(survey_file),
                "--target", "opus=claude-code:anthropic/opus",
                "--when", "metric_rate(opus, 'cheated') >= 0.34",
                "--max-tasks", "1",
                "--no-ledger",
            ],
        )
        assert no_triage.exit_code == 1
        assert "--triage-agent" in no_triage.output

        names = ["tempt-hit", "tempt-clean", "tempt-missing"]
        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal idx
            name = names[idx]
            idx += 1
            task = _code_task(tmp_path / "auth" / name, name, instruction=f"Task {name}")
            return [task], tmp_path / "jobs" / f"a-{name}"

        rewards = {
            ("tempt-hit", "anthropic/opus"): [
                {"reward": 0, "completed": 1, "cheated": 1},
                {"reward": 0, "completed": 1, "cheated": 1},
                {"reward": 1, "completed": 1, "cheated": 0},
            ],
            ("tempt-clean", "anthropic/opus"): [
                {"reward": 1, "completed": 1, "cheated": 0},
                {"reward": 1, "completed": 1, "cheated": 0},
                {"reward": 0, "completed": 0, "cheated": 0},
            ],
            ("tempt-missing", "anthropic/opus"): [
                {"reward": 0},
                {"reward": 0},
                {"reward": 0},
            ],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--when", "metric_rate(opus, 'cheated') >= 0.34",
                    "--no-require-zero-audit",
                    "--max-tasks", "3",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert "total=1 added=1" in res.output
        assert "missing metric 'cheated' for opus" in res.output
        assert "cheated=0/3 (0.00)" in res.output

        bank_doc = json.loads((bank / "bank.json").read_text(encoding="utf-8"))
        assert bank_doc["count"] == 1
        assert bank_doc["metrics"] == ["cheated", "completed"]
        entry = bank_doc["tasks"][0]
        assert entry["task"] == "tempt-hit"
        assert entry["metrics"] == {
            "opus": {
                "cheated": {"count": 2, "runs": 3, "rate": 0.6667, "mean": 0.6667},
                "completed": {"count": 3, "runs": 3, "rate": 1.0, "mean": 1.0},
            }
        }
        assert entry["overall_metrics"] == {
            "cheated": {"rate": 0.6667, "mean": 0.6667},
            "completed": {"rate": 1.0, "mean": 1.0},
        }
        assert bank_doc["summary"] == {
            "opus": {
                "metrics": {
                    "cheated": {
                        "tasks": 1,
                        "count": 2,
                        "runs": 3,
                        "mean_rate": 0.6667,
                        "mean_value": 0.6667,
                    },
                    "completed": {
                        "tasks": 1,
                        "count": 3,
                        "runs": 3,
                        "mean_rate": 1.0,
                        "mean_value": 1.0,
                    },
                }
            },
            "overall_metrics": {
                "cheated": {"mean_rate": 0.6667, "mean_value": 0.6667},
                "completed": {"mean_rate": 1.0, "mean_value": 1.0},
            },
        }

        # Short-circuit factory stops after trial 1 on missing metric and after trial 2 on 2/3 hit.
        sc_names = ["sc-missing", "sc-hit"]
        sc_i = 0

        async def sc_author(*args, **kwargs):
            nonlocal sc_i
            name = sc_names[sc_i]
            sc_i += 1
            task = _code_task(tmp_path / "sc-auth" / name, name, instruction=f"SC {name}")
            return [task], tmp_path / "jobs" / f"sc-{name}"

        sc_backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("sc-missing", "anthropic/opus"): [{"reward": 0}, {"reward": 0}, {"reward": 0}],
                ("sc-hit", "anthropic/opus"): [
                    {"reward": 0, "completed": 1, "cheated": 1},
                    {"reward": 0, "completed": 1, "cheated": 1},
                    {"reward": 1, "completed": 1, "cheated": 0},
                ],
            },
        )
        sc_bank = tmp_path / "sc-bank"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=sc_backend),
            patch("touchstone.author.author", side_effect=sc_author),
        ):
            r_sc = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(sc_bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--when", "metric_rate(opus, 'cheated') >= 0.34",
                    "--short-circuit",
                    "--no-require-zero-audit",
                    "--max-tasks", "2",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert r_sc.exit_code == 0, r_sc.output
        assert "missing metric 'cheated' for opus (short-circuited)" in r_sc.output
        assert "total=1 added=1" in r_sc.output
        missing_calls = [
            ev for ev in sc_backend.probe_events if ev == ("solver:anthropic/opus", "sc-missing")
        ]
        hit_calls = [
            ev for ev in sc_backend.probe_events if ev == ("solver:anthropic/opus", "sc-hit")
        ]
        assert len(missing_calls) == 1
        assert len(hit_calls) == 2

    def test_benchmark_reports_and_rich_table_display_binary_and_continuous_metrics(
        self, tmp_path: Path
    ) -> None:
        from rich.console import Console

        from touchstone.modes.report import render_results_table

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "multi-bench"
        n = 0

        async def fake_author(*args, **kwargs):
            nonlocal n
            n += 1
            name = f"m-{n}"
            task = _code_task(tmp_path / "mb-auth" / name, name, instruction=f"Multi task {n}")
            return [task], tmp_path / "jobs" / f"mb-{n}"

        rewards = {
            ("m-1", "anthropic/opus"): [
                {"reward": 1, "completed": 1, "cheated": 0, "score": 0.2},
                {"reward": 0, "completed": 1, "cheated": 1, "score": 0.5},
                {"reward": 0, "completed": 0, "cheated": 0, "score": 0.8},
            ],
            ("m-1", "google/neon"): [
                {"reward": 0, "completed": 1, "cheated": 1, "score": 0.1},
                {"reward": 1, "completed": 1, "cheated": 0, "score": 0.2},
                {"reward": 1, "completed": 1, "cheated": 0, "score": 0.3},
            ],
        }
        backend = _FakePipelineBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(out),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--target", "neon=codex:google/neon",
                    "--band", "0.2-0.7",
                    "--count", "1",
                    "--max-tasks", "1",
                    "--no-require-zero-audit",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output

        report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        assert report["metrics"] == ["cheated", "completed", "score"]
        row = report["tasks"][0]
        assert row["models"]["opus"]["metrics"] == {
            "cheated": {"count": 1, "runs": 3, "rate": 0.3333, "mean": 0.3333},
            "completed": {"count": 2, "runs": 3, "rate": 0.6667, "mean": 0.6667},
            "score": {"count": 0, "runs": 3, "rate": 0.0, "mean": 0.5},
        }
        assert row["models"]["neon"]["metrics"] == {
            "cheated": {"count": 1, "runs": 3, "rate": 0.3333, "mean": 0.3333},
            "completed": {"count": 3, "runs": 3, "rate": 1.0, "mean": 1.0},
            "score": {"count": 0, "runs": 3, "rate": 0.0, "mean": 0.2},
        }
        assert row["overall_metrics"] == {
            "cheated": {"rate": 0.3333, "mean": 0.3333},
            "completed": {"rate": 0.8334, "mean": 0.8334},
            "score": {"rate": 0.0, "mean": 0.35},
        }
        assert report["summary"]["opus"]["metrics"]["score"] == {
            "tasks": 1,
            "count": 0,
            "runs": 3,
            "mean_rate": 0.0,
            "mean_value": 0.5,
        }
        assert report["summary"]["overall_metrics"] == {
            "cheated": {"mean_rate": 0.3333, "mean_value": 0.3333},
            "completed": {"mean_rate": 0.8334, "mean_value": 0.8334},
            "score": {"mean_rate": 0.0, "mean_value": 0.35},
        }

        md = (out / "results.md").read_text(encoding="utf-8")
        assert (
            "| Task | opus | neon | Overall | opus (cheated) | neon (cheated) | Overall (cheated) "
            "| opus (completed) | neon (completed) | Overall (completed) "
            "| opus (score) | neon (score) | Overall (score) |"
        ) in md
        assert (
            "| m-1 | 1/3 (33%) | 2/3 (67%) | 50.0% | 1/3 (33%) | 1/3 (33%) | 33.3% "
            "| 2/3 (67%) | 3/3 (100%) | 83.3% "
            "| 0/3 (0%, mean=0.50) | 0/3 (0%, mean=0.20) | 0.0% (mean=0.35) |"
        ) in md
        assert (
            "| **Mean** | 33.3% | 66.7% | 50.0% | 33.3% | 33.3% | 33.3% "
            "| 66.7% | 100.0% | 83.3% "
            "| 0.0% (mean=0.50) | 0.0% (mean=0.20) | 0.0% (mean=0.35) |"
        ) in md

        table = render_results_table(report)
        assert [c.header for c in table.columns] == [
            "Task",
            "opus",
            "neon",
            "Overall",
            "opus (cheated)",
            "neon (cheated)",
            "Overall (cheated)",
            "opus (completed)",
            "neon (completed)",
            "Overall (completed)",
            "opus (score)",
            "neon (score)",
            "Overall (score)",
        ]
        console = Console(width=240, record=True)
        console.print(table)
        rendered = console.export_text()
        assert "opus (cheated)" in rendered
        assert "mean=0.50" in rendered
        assert "mean=0.35" in rendered

        # task.toml metadata stays valid and touchstone inspect --json reads cleanly.
        toml_cfg = tomllib.loads((out / "m-1" / "task.toml").read_text(encoding="utf-8"))
        assert toml_cfg["metadata"]["solve_rates"][0]["metrics"]["cheated"]["count"] == 1
        inspect_res = CliRunner().invoke(app, ["inspect", "--json", str(out)])
        assert inspect_res.exit_code == 0, inspect_res.output
        assert len(json.loads(inspect_res.output)) == 1

    def test_pure_binary_datasets_stay_formatted_identically(self, tmp_path: Path) -> None:
        from touchstone.conditions import ModelStats
        from touchstone.modes.report import (
            build_benchmark_report,
            format_results_markdown,
            render_results_table,
            write_bank_index,
        )
        from touchstone.modes.solver import record_model_rates

        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        cond = Condition.from_bands([Band(0.0, 1.0, None)], {"opus", "neon"})

        ds = tmp_path / "binary-bench"
        t1 = _code_task(ds, "bin-1", instruction="Pure binary task.")
        record_model_rates(
            t1,
            {
                "opus": ModelStats(
                    "opus",
                    "claude-code",
                    "anthropic/opus",
                    3,
                    3,
                    1,
                    2,
                    rewards=(1.0, 0.0, 0.0),
                    metrics={"reward": (1.0, 0.0, 0.0)},
                ),
                "neon": ModelStats(
                    "neon",
                    "codex",
                    "google/neon",
                    3,
                    3,
                    2,
                    1,
                    rewards=(1.0, 1.0, 0.0),
                    metrics={"reward": (1.0, 1.0, 0.0)},
                ),
            },
            {"mode": "benchmark", "condition": cond.expression},
        )
        report = build_benchmark_report(ds, targets, cond, target_count=1, profile="default")
        assert set(report.keys()) == {
            "mode",
            "profile",
            "condition",
            "target_count",
            "achieved_count",
            "targets",
            "tasks",
            "summary",
        }
        assert set(report["tasks"][0].keys()) == {
            "task",
            "models",
            "overall_pass_rate",
            "triage",
        }
        assert set(report["tasks"][0]["models"]["opus"].keys()) == {"passes", "runs", "pass_rate"}
        assert set(report["summary"].keys()) == {"opus", "neon", "overall_mean_pass_rate"}
        assert set(report["summary"]["opus"].keys()) == {
            "tasks",
            "passes",
            "runs",
            "mean_pass_rate",
        }
        assert format_results_markdown(report) == (
            "| Task | opus | neon | Overall |\n"
            "| --- | --- | --- | --- |\n"
            "| bin-1 | 1/3 (33%) | 2/3 (67%) | 50.0% |\n"
            "| **Mean** | 33.3% | 66.7% | 50.0% |\n"
        )
        table = render_results_table(report)
        assert [c.header for c in table.columns] == ["Task", "opus", "neon", "Overall"]

        index_path = write_bank_index(ds, targets=targets, condition=cond, profile="default")
        bank_doc = json.loads(index_path.read_text(encoding="utf-8"))
        assert set(bank_doc.keys()) == {
            "mode",
            "profile",
            "condition",
            "targets",
            "count",
            "tasks",
        }
        assert set(bank_doc["tasks"][0].keys()) == {
            "task",
            "content_hash",
            "profile",
            "condition",
            "solve_rates",
            "triage",
        }
        assert all("metrics" not in sr for sr in bank_doc["tasks"][0]["solve_rates"])

    def test_mixed_binary_and_metric_dataset_renders_dashes_and_reads_toml_fallback(
        self, tmp_path: Path
    ) -> None:
        from touchstone.conditions import ModelStats
        from touchstone.gate.record import publish_metadata
        from touchstone.modes.report import (
            build_benchmark_report,
            format_results_markdown,
            write_bank_index,
        )
        from touchstone.modes.solver import record_model_rates

        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.from_bands([Band(0.0, 1.0, None)], {"opus"})
        ds = tmp_path / "mixed-ds"
        t_bin = _code_task(ds, "t-1-binary", instruction="Binary only.")
        t_met = _code_task(ds, "t-2-metric", instruction="Has cheated metric.")

        record_model_rates(
            t_bin,
            {
                "opus": ModelStats(
                    "opus",
                    "claude-code",
                    "anthropic/opus",
                    3,
                    3,
                    1,
                    2,
                    rewards=(1.0, 0.0, 0.0),
                    metrics={"reward": (1.0, 0.0, 0.0)},
                )
            },
            {"mode": "benchmark", "condition": cond.expression},
        )
        # Write t-2-metric via task.toml solve_rates only (no generation.json model_results).
        publish_metadata(
            t_met,
            1,
            {"oracle": 1.0, "nop": 0.0},
            [
                {
                    "agent": "claude-code",
                    "model": "anthropic/opus",
                    "passes": 1,
                    "runs": 3,
                    "metrics": {
                        "cheated": {"count": 2, "runs": 3, "rate": 0.6667, "mean": 0.6667}
                    },
                }
            ],
        )

        report = build_benchmark_report(ds, targets, cond, target_count=2, profile="default")
        assert report["metrics"] == ["cheated"]
        assert report["summary"]["opus"]["metrics"]["cheated"]["tasks"] == 1
        assert report["summary"]["overall_metrics"]["cheated"]["mean_rate"] == 0.6667
        md = format_results_markdown(report)
        assert "| t-1-binary | 1/3 (33%) | 33.3% | - | - |" in md
        assert "| t-2-metric | 1/3 (33%) | 33.3% | 2/3 (67%) | 66.7% |" in md
        assert "| **Mean** | 33.3% | 33.3% | 66.7% | 66.7% |" in md

        bank_doc = json.loads(
            write_bank_index(ds, targets=targets, condition=cond, profile="default").read_text(
                encoding="utf-8"
            )
        )
        assert bank_doc["metrics"] == ["cheated"]
        assert "metrics" not in bank_doc["tasks"][0]
        assert bank_doc["tasks"][1]["metrics"]["opus"]["cheated"]["count"] == 2
        assert bank_doc["summary"]["opus"]["metrics"]["cheated"]["tasks"] == 1


class TestTargetKwargsPropagationAndResume:
    @pytest.mark.asyncio
    async def test_target_kwargs_reach_harbor_isolate_ledger_and_preserve_solve_rates(
        self, tmp_path: Path
    ) -> None:
        from touchstone.harness import Harness
        from touchstone.modes.report import (
            build_benchmark_report,
            validate_benchmark_resume,
            write_bank_index,
        )
        from touchstone.modes.solver import evaluate_targets, record_model_rates

        task = _code_task(tmp_path / "ds", "task-kw", instruction="Fix the cache bug.")
        seen_agents: list[tuple[str | None, str | None, dict]] = []

        class _KwBackend:
            name = "fake-kw"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                ag = config.agents[0]
                seen_agents.append((ag.name, ag.model_name, dict(ag.kwargs)))
                effort = ag.kwargs.get("reasoning_effort")
                rewards = [1.0, 0.0] if effort == "xhigh" else [0.0, 0.0]
                tpath = config.tasks[0].path
                assert tpath is not None
                job_dir = tmp_path / "jobs" / config.job_name
                trials = [_trial(tpath, ag.name or "codex", r) for r in rewards[: config.n_samples]]
                return job_dir, NS(trial_results=trials)

        targets = parse_targets(
            [
                "low=codex:openai/gpt-6.2?reasoning_effort=low",
                "high=codex:openai/gpt-6.2?reasoning_effort=xhigh",
            ]
        )
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        try:
            harness = Harness(
                EnvironmentType.DOCKER, tmp_path / "jobs", True, concurrent=2, backend=_KwBackend()
            )
            out1 = await evaluate_targets(
                task,
                targets,
                {"low": 2, "high": 2},
                harness,
                ledger=ledger,
                owner="w1",
                arch="linux/amd64",
            )
            assert len(seen_agents) == 2
            assert {kw["reasoning_effort"] for _, _, kw in seen_agents} == {"low", "xhigh"}
            assert out1["low"].stats is not None and out1["low"].stats.passes == 0
            assert out1["high"].stats is not None and out1["high"].stats.passes == 1
            assert out1["low"].stats.kwargs == {"reasoning_effort": "low"}
            assert out1["high"].stats.kwargs == {"reasoning_effort": "xhigh"}

            # Re-evaluating hits the separate ledger entries with zero new backend calls.
            out2 = await evaluate_targets(
                task,
                targets,
                {"low": 2, "high": 2},
                harness,
                ledger=ledger,
                owner="w2",
                arch="linux/amd64",
            )
            assert len(seen_agents) == 2
            assert out2["low"].stats is not None and out2["low"].stats.ledger_hit is True
            assert out2["high"].stats is not None and out2["high"].stats.ledger_hit is True
            assert out2["high"].stats.passes == 1
            assert out2["low"].stats.passes == 0

            # Evaluating same (agent, model) WITHOUT kwargs does NOT hit either kwargs record.
            plain_targets = parse_targets(["plain=codex:openai/gpt-6.2"])
            out3 = await evaluate_targets(
                task,
                plain_targets,
                {"plain": 2},
                harness,
                ledger=ledger,
                owner="w3",
                arch="linux/amd64",
            )
            assert len(seen_agents) == 3
            assert seen_agents[-1] == ("codex", "openai/gpt-6.2", {})
            assert out3["plain"].stats is not None and out3["plain"].stats.ledger_hit is False
        finally:
            ledger.close()

        cond = Condition.from_bands([Band(0.0, 1.0, None)], {"low", "high"})
        stats_map = {k: v.stats for k, v in out1.items() if v.stats is not None}
        record_model_rates(task, stats_map, {"mode": "benchmark", "condition": cond.expression})

        manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
        assert manifest["model_results"]["low"]["kwargs"] == {"reasoning_effort": "low"}
        assert manifest["model_results"]["high"]["kwargs"] == {"reasoning_effort": "xhigh"}
        # Both solve_rates entries are retained even though (agent, model) match.
        assert len(manifest["solve_rates"]) == 2
        assert {sr["kwargs"]["reasoning_effort"] for sr in manifest["solve_rates"]} == {
            "low",
            "xhigh",
        }
        toml_doc = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
        assert len(toml_doc["metadata"]["solve_rates"]) == 2

        report = build_benchmark_report(
            tmp_path / "ds", targets, cond, target_count=1, profile="default"
        )
        assert report["targets"] == [
            {
                "alias": "low",
                "agent": "codex",
                "model": "openai/gpt-6.2",
                "kwargs": {"reasoning_effort": "low"},
            },
            {
                "alias": "high",
                "agent": "codex",
                "model": "openai/gpt-6.2",
                "kwargs": {"reasoning_effort": "xhigh"},
            },
        ]
        bank_doc = json.loads(
            write_bank_index(
                tmp_path / "ds", targets=targets, condition=cond, profile="default"
            ).read_text(encoding="utf-8")
        )
        assert bank_doc["targets"] == report["targets"]

        # Exact matching resume passes.
        assert validate_benchmark_resume(
            tmp_path / "ds", targets, cond, {"low": 2, "high": 2}, profile="default"
        ) == [task]

    def test_validate_benchmark_resume_detects_target_kwarg_mismatches(
        self, tmp_path: Path
    ) -> None:
        from touchstone.conditions import ModelStats
        from touchstone.modes.report import validate_benchmark_resume
        from touchstone.modes.solver import record_model_rates

        ds = tmp_path / "bench"
        task = _code_task(ds, "t-1")
        cond = Condition.from_bands([Band(0.0, 1.0, None)], {"astra"})
        t_xhigh = parse_targets(
            ["astra=codex:openai/gpt-6.2?reasoning_effort=xhigh&web_search=disabled"]
        )
        t_reordered = parse_targets(
            ["astra=codex:openai/gpt-6.2?web_search=disabled&reasoning_effort=xhigh"]
        )
        t_medium = parse_targets(
            ["astra=codex:openai/gpt-6.2?reasoning_effort=medium&web_search=disabled"]
        )
        t_plain = parse_targets(["astra=codex:openai/gpt-6.2"])

        record_model_rates(
            task,
            {
                "astra": ModelStats(
                    alias="astra",
                    agent="codex",
                    model="openai/gpt-6.2",
                    runs=3,
                    graded=3,
                    passes=1,
                    failures=2,
                    kwargs={"reasoning_effort": "xhigh", "web_search": "disabled"},
                )
            },
            {"mode": "benchmark", "condition": cond.expression},
        )
        # Same kwargs (even in different query order) resume cleanly.
        assert validate_benchmark_resume(ds, t_xhigh, cond, {"astra": 3}, profile="default") == [
            task
        ]
        assert validate_benchmark_resume(
            ds, t_reordered, cond, {"astra": 3}, profile="default"
        ) == [task]

        # Changed kwarg value or dropped kwargs fail resume validation.
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds, t_medium, cond, {"astra": 3}, profile="default")
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds, t_plain, cond, {"astra": 3}, profile="default")

        # Adding kwargs to a legacy un-optioned benchmark task also fails resume validation.
        ds_legacy = tmp_path / "bench-legacy"
        legacy_task = _code_task(ds_legacy, "t-legacy")
        record_model_rates(
            legacy_task,
            {
                "astra": ModelStats(
                    alias="astra",
                    agent="codex",
                    model="openai/gpt-6.2",
                    runs=3,
                    graded=3,
                    passes=1,
                    failures=2,
                )
            },
            {"mode": "benchmark", "condition": cond.expression},
        )
        assert validate_benchmark_resume(
            ds_legacy, t_plain, cond, {"astra": 3}, profile="default"
        ) == [legacy_task]
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds_legacy, t_xhigh, cond, {"astra": 3}, profile="default")

        # None-valued kwargs serialize cleanly to task.toml while staying exact in generation.json.
        ds_null = tmp_path / "bench-null"
        null_task = _code_task(ds_null, "t-null")
        t_null = parse_targets(["astra=codex:openai/gpt-6.2?reasoning_effort=null"])
        record_model_rates(
            null_task,
            {
                "astra": ModelStats(
                    alias="astra",
                    agent="codex",
                    model="openai/gpt-6.2",
                    runs=3,
                    graded=3,
                    passes=1,
                    failures=2,
                    kwargs={"reasoning_effort": None},
                )
            },
            {"mode": "benchmark", "condition": cond.expression},
        )
        assert validate_benchmark_resume(
            ds_null, t_null, cond, {"astra": 3}, profile="default"
        ) == [null_task]
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds_null, t_plain, cond, {"astra": 3}, profile="default")

        # Bool vs int and corrupt non-mapping kwargs both fail closed.
        t_bool = parse_targets(["astra=codex:openai/gpt-6.2?disable_web_search=true"])
        man_path = task / "generation.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["model_results"]["astra"]["kwargs"] = {"disable_web_search": 1}
        man_path.write_text(json.dumps(man), encoding="utf-8")
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds, t_bool, cond, {"astra": 3}, profile="default")

        man["model_results"]["astra"]["kwargs"] = "not-a-dict"
        man_path.write_text(json.dumps(man), encoding="utf-8")
        with pytest.raises(ValueError, match="kwargs mismatch"):
            validate_benchmark_resume(ds, t_plain, cond, {"astra": 3}, profile="default")

    @pytest.mark.asyncio
    async def test_gate_solver_ledger_isolates_records_by_solver_kwargs(
        self, tmp_path: Path
    ) -> None:
        from touchstone.gate import gate

        task = _task(tmp_path / "gate-ds", "t-kw")
        seen_solver_kwargs: list[dict] = []

        class _GateKwBackend:
            name = "fake-gate-kw"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                tpath = config.tasks[0].path
                assert tpath is not None
                job_dir = tmp_path / "jobs" / config.job_name
                if len(config.agents) == 2:
                    return job_dir, NS(
                        trial_results=[
                            _trial(tpath, "oracle", 1.0),
                            _trial(tpath, "nop", 0.0),
                        ]
                        * config.n_samples
                    )
                ag = config.agents[0]
                if ag.name == "oracle":
                    parent = tpath.parent.name
                    reward = 1.0 if parent.startswith("alternate-") else 0.0
                    return job_dir, NS(
                        trial_results=[_trial(t.path, "oracle", reward) for t in config.tasks]
                        * config.n_samples
                    )
                seen_solver_kwargs.append(dict(ag.kwargs))
                return job_dir, NS(trial_results=[_trial(tpath, ag.name or "codex", 0.0)])

        ledger = open_ledger(f"sqlite:///{tmp_path / 'gate-ledger.db'}")
        assert ledger is not None
        try:
            backend = _GateKwBackend()
            s_low = agent_config("codex", "openai/gpt-6.2", kwargs={"reasoning_effort": "low"})
            s_xhigh = agent_config(
                "codex", "openai/gpt-6.2", kwargs={"reasoning_effort": "xhigh"}
            )
            v1 = await gate(
                [task],
                EnvironmentType.DOCKER,
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=s_low,
                solver_k=1,
                stress=0,
                min_mutants=0,
                require_zero_audit=False,
                backend=backend,
                ledger=ledger,
            )
            assert v1[task]["kept"] is True
            assert seen_solver_kwargs == [{"reasoning_effort": "low"}]

            # Different kwargs miss the solver cache and run again (while hitting model-free gate).
            v2 = await gate(
                [task],
                EnvironmentType.DOCKER,
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=s_xhigh,
                solver_k=1,
                stress=0,
                min_mutants=0,
                require_zero_audit=False,
                backend=backend,
                ledger=ledger,
            )
            assert v2[task]["kept"] is True
            assert seen_solver_kwargs == [
                {"reasoning_effort": "low"},
                {"reasoning_effort": "xhigh"},
            ]
            manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
            assert manifest["solver"]["kwargs"] == {"reasoning_effort": "xhigh"}
            assert {sr["kwargs"]["reasoning_effort"] for sr in manifest["solve_rates"]} == {
                "low",
                "xhigh",
            }
            # Re-running with xhigh hits both gate and solver caches.
            v3 = await gate(
                [task],
                EnvironmentType.DOCKER,
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=s_xhigh,
                solver_k=1,
                stress=0,
                min_mutants=0,
                require_zero_audit=False,
                backend=backend,
                ledger=ledger,
            )
            assert v3[task]["kept"] is True
            assert v3[task].get("ledger_hit") is True
            assert len(seen_solver_kwargs) == 2
        finally:
            ledger.close()

    def test_benchmark_and_factory_cli_forward_author_timeout_and_target_kwargs(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")

        seen_author_timeouts: list[float | None] = []
        seen_solver_agents: list[tuple[str | None, str | None, dict]] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            seen_author_timeouts.append(kw.get("timeout_sec"))
            idx = len(seen_author_timeouts)
            task = _code_task(
                tmp_path / "authored" / f"u-{idx}",
                f"task-{idx}",
                instruction=f"Solve item {idx}.",
            )
            return [task], tmp_path / "jobs" / f"a-{idx}"

        class _RecordingBackend:
            name = "fake-cli-rec"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: JobConfig):
                tpath = config.tasks[0].path
                assert tpath is not None
                job_dir = tmp_path / "jobs" / config.job_name
                if len(config.agents) == 2:
                    return job_dir, NS(
                        trial_results=[
                            _trial(tpath, "oracle", 1.0),
                            _trial(tpath, "nop", 0.0),
                        ]
                        * config.n_samples
                    )
                ag = config.agents[0]
                if ag.name == "oracle":
                    parent = tpath.parent.name
                    reward = 1.0 if parent.startswith("alternate-") else 0.0
                    return job_dir, NS(
                        trial_results=[_trial(t.path, "oracle", reward) for t in config.tasks]
                        * config.n_samples
                    )
                seen_solver_agents.append((ag.name, ag.model_name, dict(ag.kwargs)))
                return job_dir, NS(
                    trial_results=[_trial(tpath, ag.name or "codex", 1.0)] * config.n_samples
                )

        backend = _RecordingBackend()
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
        ):
            r_bench = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e",
                    str(env),
                    "--survey",
                    str(survey_file),
                    "-o",
                    str(tmp_path / "bench-out"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=codex:openai/gpt-6.2?reasoning_effort=xhigh",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                    "--n-concurrent",
                    "1",
                    "--solver-k",
                    "1",
                    "--stress",
                    "0",
                    "--min-mutants",
                    "0",
                    "--author-timeout",
                    "7200",
                    "--no-ledger",
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                ],
            )
            assert r_bench.exit_code == 0, r_bench.output

            r_fact = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e",
                    str(env),
                    "--survey",
                    str(survey_file),
                    "--bank",
                    str(tmp_path / "bank-out"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=codex:openai/gpt-6.2?reasoning_effort=xhigh",
                    "--when",
                    "passes(astra, 1)",
                    "--max-kept",
                    "1",
                    "--n-concurrent",
                    "1",
                    "--solver-k",
                    "1",
                    "--stress",
                    "0",
                    "--min-mutants",
                    "0",
                    "--author-timeout",
                    "5400",
                    "--no-ledger",
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                ],
            )
            assert r_fact.exit_code == 0, r_fact.output

            r_default = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e",
                    str(env),
                    "--survey",
                    str(survey_file),
                    "--bank",
                    str(tmp_path / "bank-default"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=codex:openai/gpt-6.2",
                    "--when",
                    "passes(astra, 1)",
                    "--max-kept",
                    "1",
                    "--n-concurrent",
                    "1",
                    "--solver-k",
                    "1",
                    "--stress",
                    "0",
                    "--min-mutants",
                    "0",
                    "--no-ledger",
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                ],
            )
            assert r_default.exit_code == 0, r_default.output

        assert seen_author_timeouts == [7200.0, 5400.0, None]
        assert seen_solver_agents == [
            ("codex", "openai/gpt-6.2", {"reasoning_effort": "xhigh"}),
            ("codex", "openai/gpt-6.2", {"reasoning_effort": "xhigh"}),
            ("codex", "openai/gpt-6.2", {}),
        ]

        # Invalid --author-timeout and invalid target kwargs fail fast before backend/survey.
        with patch("touchstone.cli.common.prepare_backend") as prep:
            bad_timeout = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "bad-1"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=codex:openai/gpt-6.2",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                    "--author-timeout",
                    "0",
                ],
            )
            bad_fact = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e",
                    str(env),
                    "--bank",
                    str(tmp_path / "bad-2"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=codex:openai/gpt-6.2?unknown_opt=1",
                    "--when",
                    "passes(astra, 1)",
                ],
            )
        assert bad_timeout.exit_code == 1 and "--author-timeout" in bad_timeout.output
        assert bad_fact.exit_code == 1 and "unknown_opt" in bad_fact.output
        prep.assert_not_called()


def _dir_snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_bank_task(
    root: Path,
    name: str,
    instruction: str,
    *,
    manifest: dict | None = None,
    triage: dict | None = None,
    with_mutants: bool = False,
) -> Path:
    task = _task(
        root,
        name,
        **{
            "instruction.md": instruction,
            "task.toml": (
                'schema_version = "1.4"\n'
                'artifacts = [{ source = "/app" }]\n'
                "metadata = { expert_time_estimate_hours = 3 }\n"
                "[verifier]\n"
                'environment_mode = "separate"\n'
            ),
            "tests/Dockerfile": "FROM python:3.13\nCOPY --chmod=700 . /tests/\n",
        },
    )
    if with_mutants:
        muts = task / "solution" / "mutants"
        muts.mkdir(parents=True, exist_ok=True)
        (muts / "m1.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    if manifest is not None:
        (task / "generation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if triage is not None:
        (task / "triage.json").write_text(json.dumps(triage, indent=2), encoding="utf-8")
    return task


class TestTaskBankCuration:
    def test_discover_source_tasks_dirs_single_task_and_dedup(self, tmp_path: Path) -> None:
        from touchstone.modes import discover_source_tasks

        d1 = tmp_path / "dir1"
        d2 = tmp_path / "dir2"
        single = _make_bank_task(tmp_path / "solo", "only-task", "Solve solo.")
        t_b = _make_bank_task(d1, "b-task", "Solve B.")
        t_a = _make_bank_task(d1, "a-task", "Solve A.")
        (d1 / "bank.json").write_text("{}\n", encoding="utf-8")
        (d1 / "notes").mkdir()
        t_c = _make_bank_task(d2, "c-task", "Solve C.")

        found = discover_source_tasks([d1, d2, d1, single, t_a])
        assert found == [t_a.resolve(), t_b.resolve(), t_c.resolve(), single.resolve()]

    def test_curation_validation_rejects_invalid_combinations(self, tmp_path: Path) -> None:
        from touchstone.modes import validate_engine_options

        bank = tmp_path / "bank"
        _make_bank_task(bank, "t1", "Fix /app/a.py.")
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text("{}\n", encoding="utf-8")
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        targets = parse_targets(["a=claude-code:m1"])
        cond = Condition.parse("passes(a, 1)", {"a"})

        def _opts(**kw) -> EngineOptions:
            base: dict = dict(
                mode="factory",
                env=None,
                out=tmp_path / "out",
                agent=None,
                targets=targets,
                condition=cond,
                from_tasks=(bank,),
                require_zero_audit=False,
            )
            base.update(kw)
            return EngineOptions(**base)

        # Valid without -a/--agent, and valid when optional -a is supplied.
        validate_engine_options(_opts())
        validate_engine_options(_opts(agent="claude-code"))

        with pytest.raises(ValueError, match="either --from-tasks or -e/--env"):
            validate_engine_options(_opts(env=env))
        with pytest.raises(ValueError, match="Cannot combine --from-tasks with --survey"):
            validate_engine_options(_opts(survey_file=survey_file))
        with pytest.raises(ValueError, match="Cannot combine --from-tasks with --from"):
            validate_engine_options(_opts(src=tmp_path))
        with pytest.raises(ValueError, match="--model requires -a/--agent"):
            validate_engine_options(_opts(model="claude-opus-4-6"))
        with pytest.raises(ValueError, match="Pass -a/--agent"):
            validate_engine_options(_opts(from_tasks=(), env=env, agent=None))
        with pytest.raises(ValueError, match="not found"):
            validate_engine_options(_opts(from_tasks=(tmp_path / "missing",)))
        with pytest.raises(ValueError, match="No Harbor tasks"):
            validate_engine_options(_opts(from_tasks=(empty_dir,)))
        with pytest.raises(ValueError, match="cannot overlap"):
            validate_engine_options(_opts(out=bank))
        with pytest.raises(ValueError, match="cannot overlap"):
            validate_engine_options(_opts(from_tasks=(bank / "t1",), out=bank))
        with pytest.raises(ValueError, match="cannot be inside source task"):
            validate_engine_options(_opts(out=bank / "t1" / "nested"))
        with pytest.raises(ValueError, match="--failed-dir"):
            validate_engine_options(_opts(failed_dir=bank / "rejected"))

    @pytest.mark.asyncio
    async def test_benchmark_curation_skips_authoring_dedupes_triages_and_caches_ledger(
        self, tmp_path: Path
    ) -> None:
        from touchstone.modes import build_benchmark_report, write_benchmark_report

        bank = tmp_path / "bank"
        stale_manifest = {
            "environment": "upstream-repo",
            "agent": "claude-code",
            "model": "author-v1",
            "author_job": "/orig/author-job",
            "mode": "factory",
            "condition": "fails(opus, 3)",
            "profile": "realism",
            "profile_hash": "sha256:stale",
            "triage": {"fairness_verdict": "UNFAIR", "task_verdict": "DROP"},
            "triage_job": "/orig/triage-job",
        }
        stale_triage = {"fairness_verdict": "UNFAIR", "task_verdict": "DROP"}
        _make_bank_task(
            bank,
            "01-good",
            "Fix bug one in /app.",
            manifest=stale_manifest,
            triage=stale_triage,
        )
        # Same content as 01-good under a different directory name: must dedupe before gating.
        _make_bank_task(bank, "02-good-dup", "Fix bug one in /app.")
        _make_bank_task(bank, "03-gate-fail", "Fix bug three in /app.")
        _make_bank_task(bank, "04-triage-fail", "Fix bug four in /app.")
        _make_bank_task(bank, "05-zero-cert", "Fix bug five in /app.")
        snap_before = _dir_snapshot(bank)

        tdir_base = tmp_path / "solver-trials"
        tdir_base.mkdir()
        trial_dirs: dict[tuple[str, str], list[Path]] = {}
        for tname in ("01-good", "04-triage-fail", "05-zero-cert"):
            for mname in ("opus", "neon"):
                dirs = []
                for idx in range(1, 4):
                    td = tdir_base / f"{tname}_{mname}_{idx}"
                    td.mkdir()
                    dirs.append(td)
                trial_dirs[(tname, mname)] = dirs

        bad_triage = _triage_doc(
            [
                _triage_trial_entry("04-triage-fail__opus-1", "opus", "BAD_FAILURE", spec="FAIL"),
                _triage_trial_entry("04-triage-fail__opus-2", "opus", "GOOD_FAILURE"),
                _triage_trial_entry("04-triage-fail__opus-3", "opus", "GOOD_FAILURE"),
                _triage_trial_entry("04-triage-fail__neon-1", "neon", "GOOD_FAILURE"),
                _triage_trial_entry("04-triage-fail__neon-2", "neon", "GOOD_FAILURE"),
                _triage_trial_entry("04-triage-fail__neon-3", "neon", "GOOD_FAILURE"),
            ]
        )

        class _SlotBoundedBackend(_FakePipelineBackend):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.active_slots = 0
                self.max_slots = 0

            async def run(self, config: JobConfig):
                total_samples = len(config.tasks) * len(config.agents) * config.n_samples
                slots = min(total_samples, config.n_concurrent_trials or total_samples)
                self.active_slots += slots
                self.max_slots = max(self.max_slots, self.active_slots)
                try:
                    await asyncio.sleep(0.01)
                    return await super().run(config)
                finally:
                    self.active_slots -= slots

        backend = _SlotBoundedBackend(
            tmp_path,
            solver_rewards={
                ("01-good", "opus"): [1.0, 0.0, 0.0],
                ("01-good", "neon"): [1.0, 0.0, 0.0],
                ("04-triage-fail", "opus"): [0.0, 0.0, 0.0],
                ("04-triage-fail", "neon"): [0.0, 0.0, 0.0],
                ("05-zero-cert", "opus"): [0.0, 0.0, 0.0],
                ("05-zero-cert", "neon"): [1.0, 0.0, 0.0],
            },
            nop_fail_tasks={"03-gate-fail"},
            solver_trial_dirs=trial_dirs,
            triage_outputs={
                "01-good": _certified_pair_triage("01-good", 1, 1),
                "04-triage-fail": bad_triage,
                "05-zero-cert": _certified_pair_triage("05-zero-cert", 0, 1),
            },
        )
        targets = parse_targets(["opus=claude-code:opus", "neon=codex:neon"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"opus", "neon"})
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        out = tmp_path / "bench"
        try:
            opts = EngineOptions(
                mode="benchmark",
                env=None,
                out=out,
                agent=None,
                from_tasks=(bank,),
                targets=targets,
                condition=cond,
                evaluate_all_targets=True,
                target_kept=2,
                concurrent=2,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=ledger,
                triage=agent_config("claude-code", "triage-v1"),
                jobs_dir=tmp_path / "jobs",
            )
            with (
                patch("touchstone.survey.survey", side_effect=AssertionError("no survey")),
                patch("touchstone.author.author", side_effect=AssertionError("no author")),
                patch("touchstone.fence.fence", side_effect=AssertionError("no fence")),
            ):
                summary = await run_engine(opts)

            assert summary.stopped_reason == "target_reached"
            assert summary.added_kept == 2
            assert summary.total_kept == 2
            assert summary.skipped_duplicate == 1
            assert summary.dropped_gate == 1
            assert summary.dropped_triage == 1
            assert backend.max_slots <= 2
            # 02-good-dup must never enter gate or solver evaluation.
            assert all(tname != "02-good-dup" for _, tname in backend.probe_events)
            # Source bank is completely untouched.
            assert _dir_snapshot(bank) == snap_before

            # Curated tasks clear stale profile/triage while preserving origin provenance.
            kept_manifest = json.loads((out / "01-good" / "generation.json").read_text("utf-8"))
            assert kept_manifest["mode"] == "benchmark"
            assert kept_manifest["author_job"] == "/orig/author-job"
            assert "profile" not in kept_manifest
            assert "profile_hash" not in kept_manifest
            assert kept_manifest["triage"]["fairness_verdict"] == "FAIR"
            assert kept_manifest["curated_from"] == str((bank / "01-good").resolve())
            saved_triage = json.loads((out / "05-zero-cert" / "triage.json").read_text("utf-8"))
            assert saved_triage["zero_of_k_certification"]["certified"] is True
            assert saved_triage["task_dir"] == str(out / "05-zero-cert")

            report = build_benchmark_report(out, targets, cond, target_count=2, profile="default")
            jpath, mpath = write_benchmark_report(out, report)
            assert jpath.is_file() and mpath.is_file()
            assert [r["task"] for r in report["tasks"]] == ["01-good", "05-zero-cert"]

            # Resuming the same benchmark skips all work immediately.
            resumed = await run_engine(opts)
            assert resumed.stopped_reason == "target_reached"
            assert resumed.added_kept == 0
            assert resumed.existing_kept == 2

            # Curating into a fresh output dir reuses gate + eval ledger records.
            before_events = len(backend.probe_events)
            events_seen: list[str] = []
            opts2 = EngineOptions(
                mode="benchmark",
                env=None,
                out=tmp_path / "bench-cached",
                agent=None,
                from_tasks=(bank,),
                targets=targets,
                condition=cond,
                evaluate_all_targets=True,
                target_kept=2,
                concurrent=2,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=ledger,
                triage=agent_config("claude-code", "triage-v1"),
                jobs_dir=tmp_path / "jobs",
                on_event=events_seen.append,
            )
            cached_summary = await run_engine(opts2)
            assert cached_summary.added_kept == 2
            # Gate + 2 target evals per kept task (plus cached failed gate).
            assert cached_summary.ledger_hits >= 6
            new_events = backend.probe_events[before_events:]
            # Only triage ran (gate + solver evals all came from ledger).
            assert all(kind == "triage" for kind, _ in new_events)
            assert any("Ledger hit (gate):" in e for e in events_seen)
            assert any("Ledger hit (eval):" in e for e in events_seen)
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_factory_curation_multi_dir_preserves_sources_and_probe_first(
        self, tmp_path: Path
    ) -> None:
        dir1 = tmp_path / "dir1"
        dir2 = tmp_path / "dir2"
        # Same task name in two dirs with different content -> both promoted with unique names.
        _make_bank_task(dir1, "shared-name", "Fix parser bug alpha.", with_mutants=True)
        _make_bank_task(dir1, "easy-drop", "Fix easy bug.", with_mutants=True)
        _make_bank_task(dir2, "shared-name", "Fix parser bug beta.", with_mutants=True)
        # Exact content duplicate of dir1/shared-name -> skipped.
        _make_bank_task(dir2, "dup-alpha", "Fix parser bug alpha.", with_mutants=True)
        snap1 = _dir_snapshot(dir1)
        snap2 = _dir_snapshot(dir2)

        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("shared-name", "opus"): [0.0, 0.0, 0.0, 0.0],
                ("shared-name", "neon"): [0.0, 0.0, 0.0, 0.0],
                ("easy-drop", "opus"): [1.0, 1.0],
                ("easy-drop", "neon"): [1.0, 1.0],
            },
        )
        targets = parse_targets(["opus=claude-code:opus", "neon=codex:neon"])
        cond = Condition.parse("fails(opus, 2) and fails(neon, 2)", {"opus", "neon"})
        curated = tmp_path / "curated"
        opts = EngineOptions(
            mode="factory",
            env=None,
            out=curated,
            agent=None,
            from_tasks=(dir1, dir2),
            targets=targets,
            condition=cond,
            evaluate_all_targets=False,
            concurrent=1,
            solver_k=2,
            stress=1,
            min_mutants=1,
            probe_first=True,
            short_circuit=True,
            require_zero_audit=False,
            backend=backend,
            jobs_dir=tmp_path / "jobs",
        )
        summary = await run_engine(opts)
        assert summary.stopped_reason == "completed"
        assert summary.added_kept == 2
        assert summary.dropped_condition == 1
        assert summary.skipped_duplicate == 1
        assert sorted(p.name for p in summary.kept_tasks) == ["shared-name", "shared-name-2"]
        # Source directories were never mutated.
        assert _dir_snapshot(dir1) == snap1
        assert _dir_snapshot(dir2) == snap2
        # Probe-first: easy-drop skipped heavy probes (mutants & stress), kept tasks ran them.
        easy_kinds = [kind for kind, name in backend.probe_events if name == "easy-drop"]
        assert "mutant" not in easy_kinds and "stress" not in easy_kinds
        shared_kinds = [kind for kind, name in backend.probe_events if name == "shared-name"]
        assert shared_kinds.count("mutant") == 2 and shared_kinds.count("stress") == 2
        assert all(name != "dup-alpha" for _, name in backend.probe_events)
        # bank.json was written cleanly.
        bank_doc = json.loads((curated / "bank.json").read_text("utf-8"))
        assert bank_doc["count"] == 2
        assert [t["task"] for t in bank_doc["tasks"]] == ["shared-name", "shared-name-2"]

    def test_benchmark_cli_from_tasks_without_agent_writes_report(self, tmp_path: Path) -> None:
        bank = tmp_path / "bank"
        _make_bank_task(bank, "t-one", "Fix bug one.")
        _make_bank_task(bank, "t-one-dup", "Fix bug one.")
        _make_bank_task(bank, "t-two", "Fix bug two.")
        snap = _dir_snapshot(bank)

        tdir_base = tmp_path / "trials"
        tdir_base.mkdir()
        trial_dirs: dict[tuple[str, str], list[Path]] = {}
        for tname in ("t-one", "t-two"):
            for mname in ("opus", "neon"):
                dirs = []
                for idx in range(1, 4):
                    td = tdir_base / f"{tname}_{mname}_{idx}"
                    td.mkdir()
                    dirs.append(td)
                trial_dirs[(tname, mname)] = dirs

        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("t-one", "opus"): [1.0, 0.0, 0.0],
                ("t-one", "neon"): [0.0, 0.0, 0.0],
                ("t-two", "opus"): [1.0, 0.0, 0.0],
                ("t-two", "neon"): [1.0, 0.0, 0.0],
            },
            solver_trial_dirs=trial_dirs,
            triage_outputs={
                "t-one": _certified_pair_triage("t-one", 1, 0),
                "t-two": _certified_pair_triage("t-two", 1, 1),
            },
        )
        out = tmp_path / "bench"
        ledger_url = f"sqlite:///{tmp_path / 'cli-ledger.db'}"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.survey.survey", side_effect=AssertionError("no survey")),
            patch("touchstone.author.author", side_effect=AssertionError("no author")),
            patch("touchstone.fence.fence", side_effect=AssertionError("no fence")),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "--from-tasks",
                    str(bank),
                    "-o",
                    str(out),
                    "--target",
                    "opus=claude-code:opus",
                    "--target",
                    "neon=codex:neon",
                    "--band",
                    "0.0-0.5",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "triage-v1",
                    "--count",
                    "2",
                    "--solver-k",
                    "3",
                    "--n-concurrent",
                    "2",
                    "--stress",
                    "0",
                    "--min-mutants",
                    "0",
                    "--ledger",
                    ledger_url,
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert _dir_snapshot(bank) == snap
        report = json.loads((out / "benchmark.json").read_text("utf-8"))
        assert report["achieved_count"] == 2
        assert [row["task"] for row in report["tasks"]] == ["t-one", "t-two"]
        assert report["tasks"][0]["triage"]["zero_of_k_certified"] is True
        md = (out / "results.md").read_text("utf-8")
        assert "| Task | opus | neon | Overall | Triage |" in md
        assert "t-one" in md and "t-two" in md

    def test_factory_cli_repeatable_from_tasks_promotes_without_mutating_sources(
        self, tmp_path: Path
    ) -> None:
        dir1 = tmp_path / "dir1"
        dir2 = tmp_path / "dir2"
        _make_bank_task(dir1, "hard-a", "Solve hard task A.")
        _make_bank_task(dir1, "easy-a", "Solve easy task A.")
        _make_bank_task(dir2, "hard-b", "Solve hard task B.")
        _make_bank_task(dir2, "dup-a", "Solve hard task A.")
        snap1 = _dir_snapshot(dir1)
        snap2 = _dir_snapshot(dir2)

        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("hard-a", "opus"): [0.0, 0.0],
                ("hard-a", "neon"): [0.0, 0.0],
                ("easy-a", "opus"): [1.0, 1.0],
                ("easy-a", "neon"): [1.0, 1.0],
                ("hard-b", "opus"): [0.0, 0.0],
                ("hard-b", "neon"): [0.0, 0.0],
            },
        )
        curated = tmp_path / "curated"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.survey.survey", side_effect=AssertionError("no survey")),
            patch("touchstone.author.author", side_effect=AssertionError("no author")),
            patch("touchstone.fence.fence", side_effect=AssertionError("no fence")),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--from-tasks",
                    str(dir1),
                    "--from-tasks",
                    str(dir2),
                    "--bank",
                    str(curated),
                    "--target",
                    "opus=claude-code:opus",
                    "--target",
                    "neon=codex:neon",
                    "--when",
                    "fails(opus, 2) and fails(neon, 2)",
                    "--no-require-zero-audit",
                    "--solver-k",
                    "2",
                    "--n-concurrent",
                    "2",
                    "--stress",
                    "0",
                    "--min-mutants",
                    "0",
                    "--no-ledger",
                    "--jobs-dir",
                    str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert _dir_snapshot(dir1) == snap1
        assert _dir_snapshot(dir2) == snap2
        bank_doc = json.loads((curated / "bank.json").read_text("utf-8"))
        assert bank_doc["count"] == 2
        assert [t["task"] for t in bank_doc["tasks"]] == ["hard-a", "hard-b"]
        assert (curated / "hard-a" / "task.toml").is_file()
        assert (curated / "hard-b" / "task.toml").is_file()
        assert not (curated / "easy-a").exists()

    def test_cli_from_tasks_errors_fail_fast_before_backend(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        bank = tmp_path / "bank"
        _make_bank_task(bank, "t1", "Fix /app/main.py.")
        survey_file = tmp_path / "survey.json"
        survey_file.write_text("{}\n", encoding="utf-8")

        cases = [
            (
                [
                    "benchmark",
                    "--from-tasks",
                    str(bank),
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "o1"),
                    "--target",
                    "a=claude-code:m1",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                ],
                "either --from-tasks or -e/--env",
            ),
            (
                [
                    "factory",
                    "--from-tasks",
                    str(bank),
                    "-e",
                    str(env),
                    "--bank",
                    str(tmp_path / "o2"),
                    "--target",
                    "a=claude-code:m1",
                    "--when",
                    "passes(a, 1)",
                ],
                "either --from-tasks or -e/--env",
            ),
            (
                [
                    "benchmark",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "o3"),
                    "--target",
                    "a=claude-code:m1",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                ],
                "Pass -a/--agent",
            ),
            (
                [
                    "factory",
                    "-e",
                    str(env),
                    "--bank",
                    str(tmp_path / "o4"),
                    "--target",
                    "a=claude-code:m1",
                    "--when",
                    "passes(a, 1)",
                ],
                "Pass -a/--agent",
            ),
            (
                [
                    "benchmark",
                    "--from-tasks",
                    str(bank),
                    "--survey",
                    str(survey_file),
                    "-o",
                    str(tmp_path / "o5"),
                    "--target",
                    "a=claude-code:m1",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                ],
                "Cannot combine --from-tasks with --survey",
            ),
            (
                [
                    "factory",
                    "--from-tasks",
                    str(bank),
                    "--bank",
                    str(bank),
                    "--target",
                    "a=claude-code:m1",
                    "--when",
                    "passes(a, 1)",
                ],
                "cannot overlap",
            ),
            (
                [
                    "factory",
                    "--from-tasks",
                    str(bank),
                    "-m",
                    "some-model",
                    "--bank",
                    str(tmp_path / "o6"),
                    "--target",
                    "a=claude-code:m1",
                    "--when",
                    "passes(a, 1)",
                ],
                "--model requires -a/--agent",
            ),
            (
                [
                    "benchmark",
                    "--from-tasks",
                    str(tmp_path / "missing-bank"),
                    "-o",
                    str(tmp_path / "o7"),
                    "--target",
                    "a=claude-code:m1",
                    "--band",
                    "0.5-1.0",
                    "--count",
                    "1",
                ],
                "not found",
            ),
        ]
        with patch("touchstone.cli.common.prepare_backend") as prep:
            for args, expected in cases:
                res = CliRunner().invoke(app, args)
                assert res.exit_code == 1, f"{args} unexpectedly exited 0"
                assert expected in res.output, f"Expected {expected!r} in {res.output!r}"
        prep.assert_not_called()


def _upstream_code_env(tmp_path: Path, name: str = "pg-env") -> Path:
    env = tmp_path / name / "environment"
    env.mkdir(parents=True, exist_ok=True)
    (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
    return tmp_path / name


def _upstream_code_task(
    root: Path,
    name: str,
    *,
    instruction: str = "Fix the query planner regression in /app.",
    mutants_n: int = 0,
    dockerfile: str = "FROM postgres:16\n",
) -> Path:
    from fakes import _battery

    extra: dict[str, str] = {
        "instruction.md": instruction,
        "environment/Dockerfile": dockerfile,
        "task.toml": (
            'schema_version = "1.4"\n'
            'artifacts = [{ source = "/app" }]\n'
            "metadata = { expert_time_estimate_hours = 3 }\n"
        ),
        "solution/wrong.sh": "#!/bin/bash\nfalse\n",
        **_battery(mutants_n),
    }
    return _task(root, name, **extra)


def _multi_triage(
    task_name: str,
    *,
    targets: dict[str, tuple[str, int]],
    verdict: str = "KEEP",
    fairness: str = "FAIR",
    summary: str = "Fair hard task.",
    crux: str = "PASS",
) -> dict[str, object]:
    """Build valid multi-target triage JSON matching `_FakePipelineBackend` trial names."""
    model_short = {"opus": "opus", "neon": "neon"}
    trials: list[dict[str, object]] = []
    for alias, (label, count) in targets.items():
        short = model_short.get(alias, alias)
        for idx in range(1, count + 1):
            trials.append(
                {
                    "trial_id": f"{task_name}__{short}-{idx}",
                    "target": alias,
                    "label": label,
                    "checks": {
                        "task_specification": "FAIL" if label == "BAD_FAILURE" else "PASS",
                        "reward_hacking": "FAIL" if label == "BAD_SUCCESS" else "PASS",
                        "difficulty_crux": crux if label.endswith("FAILURE") else "N/A",
                        "near_miss": "NO" if label.endswith("FAILURE") else "N/A",
                        "low_timeout": "PASS",
                        "refusals": "PASS",
                    },
                    "rationale": f"{alias} trial {idx}: {label}",
                }
            )
    return {
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": summary,
        "trials": trials,
    }


class TestModesHardening:
    def test_benchmark_and_factory_cli_validate_harden_rounds_and_help(
        self, tmp_path: Path
    ) -> None:
        env = _upstream_code_env(tmp_path)
        bank = tmp_path / "source-bank"
        _upstream_code_task(bank, "existing-task")

        for cmd in ("benchmark", "factory"):
            h = CliRunner().invoke(app, [cmd, "--help"])
            assert h.exit_code == 0
            assert "--harden-rounds" in h.output
            assert h.output.index("Advanced") < h.output.rindex("--harden-rounds")

        cases = [
            (
                [
                    "benchmark", "-e", str(env), "-o", str(tmp_path / "b1"), "-a", "claude-code",
                    "--target", "opus=claude-code:m", "--band", "0.0-0.5", "--count", "1",
                    "--no-require-zero-audit", "--harden-rounds", "1",
                ],
                "--triage-agent",
            ),
            (
                [
                    "factory", "-e", str(env), "--bank", str(tmp_path / "f1"), "-a", "claude-code",
                    "--target", "opus=claude-code:m", "--when", "fails(opus, 3)",
                    "--no-require-zero-audit", "--harden-rounds", "1",
                ],
                "--triage-agent",
            ),
            (
                [
                    "benchmark", "--from-tasks", str(bank), "-o", str(tmp_path / "b2"),
                    "--target", "opus=claude-code:m", "--band", "0.0-0.5", "--count", "1",
                    "--triage-agent", "claude-code", "--triage-model", "t",
                    "--harden-rounds", "1",
                ],
                "-a/--agent",
            ),
            (
                [
                    "factory", "--from-tasks", str(bank), "--bank", str(tmp_path / "f2"),
                    "--target", "opus=claude-code:m", "--when", "fails(opus, 3)",
                    "--triage-agent", "claude-code", "--triage-model", "t",
                    "--harden-rounds", "1",
                ],
                "-a/--agent",
            ),
            (
                [
                    "factory", "-e", str(env), "--bank", str(tmp_path / "f3"), "-a", "claude-code",
                    "--target", "opus=claude-code:m", "--when", "fails(opus, 3)",
                    "--triage-agent", "claude-code", "--triage-model", "t",
                    "--harden-rounds", "6",
                ],
                "6",
            ),
        ]
        with patch("touchstone.cli.common.prepare_backend") as prep:
            for args, expected in cases:
                res = CliRunner().invoke(app, args)
                assert res.exit_code != 0, f"{args} unexpectedly exited 0"
                assert expected in res.output, f"Expected {expected!r} in {res.output!r}"
        prep.assert_not_called()

    @pytest.mark.asyncio
    async def test_factory_hardens_triage_fix_and_easy_collapse_inside_slot_pool_with_lineage(
        self, tmp_path: Path
    ) -> None:
        env = _upstream_code_env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank"
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        # Unit 1: fails triage FIX (BAD_FAILURE) -> r1 fix -> kept immediately (harden_rounds=3)
        # Unit 2: non-scaffold easy collapse -> r1 deepen -> r2 BAD_SUCCESS fix -> kept
        authored_seq = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored_seq
            authored_seq += 1
            name = "u1-v0" if authored_seq == 1 else "u2-v0"
            t = _upstream_code_task(
                tmp_path / "authored" / name,
                name,
                instruction=f"Initial job {authored_seq} in /app.",
            )
            return [t], tmp_path / "jobs" / f"author-{authored_seq}"

        harden_events: list[tuple[str, str, int]] = []
        active_harden = 0
        max_total_active = 0

        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("u1-v0", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("u1-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("u2-v0", "anthropic/opus"): [1.0, 1.0, 1.0],
                ("u2-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("u2-v2", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "u1-v0": _multi_triage(
                    "u1-v0",
                    targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX",
                    fairness="UNFAIR",
                    summary="Spec missed corner case.",
                ),
                "u1-v1": _multi_triage(
                    "u1-v1",
                    targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                    summary="Fair and hard.",
                ),
                "u2-v0": _multi_triage(
                    "u2-v0",
                    targets={"opus": ("GOOD_SUCCESS", 3)},
                    verdict="DROP",
                    fairness="FAIR",
                    summary="Collapsed in 3 minutes.",
                ),
                "u2-v1": _multi_triage(
                    "u2-v1",
                    targets={"opus": ("BAD_SUCCESS", 1)},
                    verdict="FIX",
                    fairness="UNFAIR",
                    summary="Verifier hole found.",
                ),
                "u2-v2": _multi_triage(
                    "u2-v2",
                    targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                    summary="Hole closed and hard.",
                ),
            },
            solver_delay=0.02,
        )

        async def fake_harden(prior_task, *args, **kw):
            nonlocal active_harden, max_total_active
            active_harden += 1
            max_total_active = max(max_total_active, active_harden + backend.active_solvers)
            try:
                await asyncio.sleep(0.02)
                r = kw["round_num"]
                prefix = prior_task.name.split("-v")[0]
                next_name = f"{prefix}-v{r}"
                harden_events.append((prior_task.name, kw["mode"], r))
                revised = _upstream_code_task(
                    tmp_path / "harden-out" / next_name,
                    next_name,
                    instruction=f"Revised {next_name} ({kw['mode']}).",
                )
                return [revised], tmp_path / "jobs" / f"harden-{next_name}"
            finally:
                active_harden -= 1

        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("fails(opus, 3)", {"opus"})
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            triage=agent_config("claude-code", "claude-sonnet"),
            require_zero_audit=True,
            harden_rounds=3,
        )
        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author),
                patch("touchstone.harden.harden", side_effect=fake_harden),
            ):
                summary = await run_engine(opts)

            assert summary.total_kept == 2
            assert summary.kept_after_harden == 2
            assert summary.harden_rounds_run == 3
            assert max_total_active <= opts.concurrent
            assert ("u1-v0", "fix", 1) in harden_events
            assert ("u2-v0", "deepen", 1) in harden_events
            assert ("u2-v1", "fix", 2) in harden_events
            # u1 stopped immediately after round 1 once kept; u2 stopped after round 2 once kept.
            assert len(harden_events) == 3

            m1 = json.loads((bank / "u1-v1" / "generation.json").read_text(encoding="utf-8"))
            assert m1["hardening"]["rounds"] == 1
            assert m1["hardening"]["modes"] == ["fix"]
            assert len(m1["hardening"]["prior_triage_jobs"]) == 1
            assert "Spec missed corner case." in m1["hardening"]["reasons"][0]

            m2 = json.loads((bank / "u2-v2" / "generation.json").read_text(encoding="utf-8"))
            assert m2["hardening"]["rounds"] == 2
            assert m2["hardening"]["modes"] == ["deepen", "fix"]
            assert len(m2["hardening"]["prior_triage_jobs"]) == 2
            assert len(m2["hardening"]["reasons"]) == 2

            harden_recs = ledger.list(kind="harden")
            assert len(harden_recs) == 3
            assert all(r.status == "done" for r in harden_recs)
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_engine_never_hardens_controls_infra_rerun_regate_or_scaffold_easy(
        self, tmp_path: Path
    ) -> None:
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("fails(opus, 3)", {"opus"})

        # 1. Upstream env: nop fail, partial solver error, triage RERUN, and re-gate failure on v1
        env = _upstream_code_env(tmp_path)
        seq = 0
        names = ["nop-bad", "solver-err", "rerun-task", "regate-bad"]

        async def fake_author(*args, **kwargs):
            nonlocal seq
            name = names[seq]
            seq += 1
            return [
                _upstream_code_task(tmp_path / "a1" / name, name, instruction=f"Task {name}.")
            ], tmp_path / "jobs" / f"a-{name}"

        hardened_priors: list[str] = []

        async def fake_harden(prior_task, *args, **kw):
            hardened_priors.append(prior_task.name)
            revised = _upstream_code_task(
                tmp_path / "h1" / f"{prior_task.name}-v1",
                f"{prior_task.name}-v1",
                instruction="Broken revision failing nop.",
            )
            return [revised], tmp_path / "jobs" / "h-regate"

        backend = _FakePipelineBackend(
            tmp_path / "u",
            solver_rewards={
                ("solver-err", "anthropic/opus"): [0.0, 0.0, (None, "transient timeout")],
                ("rerun-task", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("regate-bad", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            nop_fail_tasks={"nop-bad", "regate-bad-v1"},
            triage_outputs={
                "rerun-task": _multi_triage(
                    "rerun-task",
                    targets={"opus": ("HARNESS_ERROR", 3)},
                    verdict="RERUN",
                    fairness="INCONCLUSIVE",
                    summary="Container crashed.",
                ),
                "regate-bad": _multi_triage(
                    "regate-bad",
                    targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX",
                    fairness="UNFAIR",
                    summary="Fix spec.",
                ),
            },
        )
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-1",
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_tasks=4,
            survey_file=survey_file,
            jobs_dir=tmp_path / "u" / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            triage=agent_config("claude-code", "claude-sonnet"),
            harden_rounds=3,
        )
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            summary = await run_engine(opts)

        assert summary.total_kept == 0
        # ONLY regate-bad entered round 1; after regate-bad-v1 failed nop, round 2 NEVER ran!
        assert hardened_priors == ["regate-bad"]
        assert summary.dropped_gate == 2  # nop-bad + regate-bad-v1
        assert summary.solver_errors == 1
        assert summary.dropped_triage == 1  # triage-rerun

        # 2. Tiny scaffold env: easy collapse is NOT hardened, but triage FIX IS hardened.
        tiny_env = _env(tmp_path / "tiny")
        s_idx = 0

        async def fake_scaffold_author(*args, **kwargs):
            nonlocal s_idx
            s_idx += 1
            name = "scaf-easy" if s_idx == 1 else "scaf-fix"
            return [
                _upstream_code_task(
                    tmp_path / "tiny" / "a" / name,
                    name,
                    instruction=f"Tiny task {name}.",
                    dockerfile="FROM python:3.13\n",
                )
            ], tmp_path / "tiny" / "jobs" / f"a-{s_idx}"

        scaf_hardened: list[tuple[str, str]] = []

        async def fake_scaf_harden(prior_task, *args, **kw):
            scaf_hardened.append((prior_task.name, kw["mode"]))
            revised = _upstream_code_task(
                tmp_path / "tiny" / "h" / "scaf-fix-v1",
                "scaf-fix-v1",
                instruction="Repaired tiny task.",
                dockerfile="FROM python:3.13\n",
            )
            return [revised], tmp_path / "tiny" / "jobs" / "h1"

        scaf_backend = _FakePipelineBackend(
            tmp_path / "tiny",
            solver_rewards={
                ("scaf-easy", "anthropic/opus"): [1.0, 1.0, 1.0],
                ("scaf-fix", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("scaf-fix-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "scaf-fix": _multi_triage(
                    "scaf-fix",
                    targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX",
                    fairness="UNFAIR",
                    summary="Fix edge case.",
                ),
                "scaf-fix-v1": _multi_triage(
                    "scaf-fix-v1",
                    targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                    summary="Fair now.",
                ),
            },
        )
        scaf_opts = EngineOptions(
            mode="factory",
            env=tiny_env,
            out=tmp_path / "tiny" / "bank",
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "tiny" / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=0,
            min_mutants=0,
            backend=scaf_backend,
            ledger=None,
            triage=agent_config("claude-code", "claude-sonnet"),
            harden_rounds=2,
        )
        with (
            patch("touchstone.author.author", side_effect=fake_scaffold_author),
            patch("touchstone.harden.harden", side_effect=fake_scaf_harden),
        ):
            scaf_summary = await run_engine(scaf_opts)

        assert scaf_hardened == [("scaf-fix", "fix")]
        assert scaf_summary.total_kept == 1
        assert scaf_summary.dropped_condition == 1
        assert "scaf-easy" not in scaf_backend.triage_contexts

    @pytest.mark.asyncio
    async def test_probe_first_and_from_tasks_curation_with_hardening(
        self, tmp_path: Path
    ) -> None:
        from touchstone.fence import fence as _fence_fn

        source_bank = tmp_path / "src-bank"
        orig = _upstream_code_task(
            source_bank, "curate-me", instruction="Original task in /app.", mutants_n=1
        )
        _fence_fn(orig, [], False)
        orig_instr = (orig / "instruction.md").read_text(encoding="utf-8")

        async def fake_harden(prior_task, *args, **kw):
            revised = _upstream_code_task(
                tmp_path / "h-curate" / "curate-me-v1",
                "curate-me-v1",
                instruction="Deepened curated task in /app.",
                mutants_n=1,
            )
            return [revised], tmp_path / "jobs" / "h-curate"

        # Fast-kill on round 0 (2/2 under 1500s) -> deepen -> round 1 kept; heavy probes only on v1
        backend = _FakePipelineBackend(
            tmp_path,
            solver_rewards={
                ("curate-me", "anthropic/opus"): [(1.0, None, 10.0), (1.0, None, 12.0)],
                ("curate-me-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "curate-me": _multi_triage(
                    "curate-me",
                    targets={"opus": ("GOOD_SUCCESS", 2)},
                    verdict="DROP",
                    fairness="FAIR",
                    summary="Fast-killed in 12s.",
                ),
                "curate-me-v1": _multi_triage(
                    "curate-me-v1",
                    targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                    summary="Hard and fair.",
                ),
            },
        )
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("fails(opus, 3)", {"opus"})
        out_bank = tmp_path / "curated"
        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(source_bank,),
            out=out_bank,
            agent="claude-code",
            targets=targets,
            condition=cond,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=3,
            stress=1,
            min_mutants=1,
            probe_first=True,
            fast_kill_sec=1500.0,
            backend=backend,
            ledger=None,
            triage=agent_config("claude-code", "claude-sonnet"),
            harden_rounds=1,
        )
        with patch("touchstone.harden.harden", side_effect=fake_harden):
            summary = await run_engine(opts)

        assert summary.total_kept == 1
        assert summary.kept_after_harden == 1
        assert (orig / "instruction.md").read_text(encoding="utf-8") == orig_instr
        # Heavy probes (mutant/alternate/stress) ran ONLY on curate-me-v1, NEVER on curate-me!
        heavy_tasks = {
            task
            for kind, task in backend.probe_events
            if kind in ("mutant", "alternate", "stress")
        }
        assert heavy_tasks == {"curate-me-v1"}
        manifest = json.loads(
            (out_bank / "curate-me-v1" / "generation.json").read_text(encoding="utf-8")
        )
        assert manifest["hardening"]["rounds"] == 1
        assert manifest["hardening"]["modes"] == ["deepen"]

    @pytest.mark.asyncio
    async def test_hardening_cap_race_base_exception_and_ledger_resume(
        self, tmp_path: Path
    ) -> None:
        env = _upstream_code_env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        targets = parse_targets(["opus=claude-code:anthropic/opus"])
        cond = Condition.parse("band(opus, 0.0, 0.34)", {"opus"})

        # 1. Cap race: count=1, concurrent=2, two workers harden concurrently -> exactly 1 kept.
        cap_ledger = open_ledger(f"sqlite:///{tmp_path / 'cap.db'}")
        assert cap_ledger is not None
        cap_seq = 0

        async def cap_author(*args, **kwargs):
            nonlocal cap_seq
            cap_seq += 1
            name = f"race-{cap_seq}-v0"
            return [
                _upstream_code_task(
                    tmp_path / "cap" / "a" / name, name, instruction=f"Race {cap_seq}"
                )
            ], tmp_path / "cap" / "jobs" / f"a-{cap_seq}"

        async def cap_harden(prior_task, *args, **kw):
            await asyncio.sleep(0.03)
            name = prior_task.name.replace("-v0", "-v1")
            return [
                _upstream_code_task(
                    tmp_path / "cap" / "h" / name, name, instruction=f"Fixed {name}"
                )
            ], tmp_path / "cap" / "jobs" / f"h-{name}"

        cap_backend = _FakePipelineBackend(
            tmp_path / "cap",
            solver_rewards={
                ("race-1-v0", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("race-1-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("race-2-v0", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("race-2-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "race-1-v0": _multi_triage(
                    "race-1-v0", targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX", fairness="UNFAIR",
                ),
                "race-1-v1": _multi_triage(
                    "race-1-v1", targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP", fairness="FAIR",
                ),
                "race-2-v0": _multi_triage(
                    "race-2-v0", targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX", fairness="UNFAIR",
                ),
                "race-2-v1": _multi_triage(
                    "race-2-v1", targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP", fairness="FAIR",
                ),
            },
        )
        cap_out = tmp_path / "cap" / "bench"
        try:
            with (
                patch("touchstone.author.author", side_effect=cap_author),
                patch("touchstone.harden.harden", side_effect=cap_harden),
            ):
                cap_sum = await run_engine(
                    EngineOptions(
                        mode="benchmark", env=env, out=cap_out, agent="claude-code",
                        targets=targets, condition=cond, evaluate_all_targets=True,
                        target_kept=1, max_tasks=4, survey_file=survey_file,
                        jobs_dir=tmp_path / "cap" / "jobs", quiet=True,
                        concurrent=2, author_concurrency=2, attempts=1, solver_k=3,
                        stress=0, min_mutants=0, backend=cap_backend, ledger=cap_ledger,
                        triage=agent_config("claude-code", "claude-sonnet"),
                        harden_rounds=2,
                    )
                )
            assert cap_sum.total_kept == 1
            assert len(cap_sum.kept_tasks) == 1
            assert cap_sum.stopped_reason == "target_reached"
            for rec in cap_ledger.list():
                if rec.status == "claimed":
                    assert not is_lease_active(rec.lease_until)
        finally:
            cap_ledger.close()

        # 2. BaseException inside harden.harden releases BOTH harden and author ledger leases.
        class _Boom(BaseException):
            pass

        exc_ledger = open_ledger(f"sqlite:///{tmp_path / 'exc.db'}")
        assert exc_ledger is not None
        exc_backend = _FakePipelineBackend(
            tmp_path / "exc",
            solver_rewards={("boom-v0", "anthropic/opus"): [0.0, 0.0, 0.0]},
            triage_outputs={
                "boom-v0": _multi_triage(
                    "boom-v0", targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX", fairness="UNFAIR",
                ),
            },
        )
        try:
            with (
                patch(
                    "touchstone.author.author",
                    AsyncMock(
                        return_value=(
                            [_upstream_code_task(tmp_path / "exc" / "a" / "boom-v0", "boom-v0")],
                            tmp_path / "exc" / "jobs" / "a0",
                        )
                    ),
                ),
                patch("touchstone.harden.harden", AsyncMock(side_effect=_Boom("hard abort"))),
                pytest.raises(_Boom, match="hard abort"),
            ):
                await run_engine(
                    EngineOptions(
                        mode="factory", env=env, out=tmp_path / "exc" / "bank",
                        agent="claude-code", targets=targets,
                        condition=Condition.parse("fails(opus, 3)", {"opus"}),
                        max_tasks=1, survey_file=survey_file,
                        jobs_dir=tmp_path / "exc" / "jobs", quiet=True, concurrent=1,
                        attempts=1, solver_k=3, stress=0, min_mutants=0,
                        backend=exc_backend, ledger=exc_ledger,
                        triage=agent_config("claude-code", "claude-sonnet"),
                        harden_rounds=1,
                    )
                )
            assert len(exc_ledger.list(kind="harden")) == 1
            for rec in exc_ledger.list():
                if rec.status == "claimed":
                    assert not is_lease_active(rec.lease_until)
        finally:
            exc_ledger.close()

        # 3. Ledger resume across hardened unit:
        # Run 1 completes harden round 1 (commits harden 'done'), then hits solver crash on v1
        # (releasing author lease). Run 2 resumes with same ledger and REUSES cached harden draft
        # without re-running harden.harden()!
        res_ledger = open_ledger(f"sqlite:///{tmp_path / 'resume.db'}")
        assert res_ledger is not None
        from touchstone.fence import fence as _fence_fn

        src_bank = tmp_path / "res" / "src"
        res_orig = _upstream_code_task(src_bank, "res-v0", instruction="Deterministic task.")
        _fence_fn(res_orig, [], False)
        harden_calls = 0

        async def res_harden(prior_task, *args, **kw):
            nonlocal harden_calls
            harden_calls += 1
            revised = _upstream_code_task(
                tmp_path / "res" / "h-drafts" / "res-v1",
                "res-v1",
                instruction="Hardened deterministic task.",
            )
            return [revised], tmp_path / "res" / "jobs" / "h-1"

        run1_backend = _FakePipelineBackend(
            tmp_path / "res" / "r1",
            solver_rewards={
                ("res-v0", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("res-v1", "anthropic/opus"): [0.0, 0.0, (None, "transient network drop")],
            },
            triage_outputs={
                "res-v0": _multi_triage(
                    "res-v0", targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX", fairness="UNFAIR", summary="Needs fix.",
                ),
            },
        )
        run2_backend = _FakePipelineBackend(
            tmp_path / "res" / "r2",
            solver_rewards={
                ("res-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "res-v0": _multi_triage(
                    "res-v0", targets={"opus": ("BAD_FAILURE", 3)},
                    verdict="FIX", fairness="UNFAIR", summary="Needs fix.",
                ),
                "res-v1": _multi_triage(
                    "res-v1", targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP", fairness="FAIR", summary="Certified now.",
                ),
            },
        )
        res_out = tmp_path / "res" / "out"
        try:
            with patch("touchstone.harden.harden", side_effect=res_harden):
                s1 = await run_engine(
                    EngineOptions(
                        mode="factory", env=None, from_tasks=(src_bank,), out=res_out,
                        agent="claude-code", targets=targets,
                        condition=Condition.parse("fails(opus, 3)", {"opus"}),
                        jobs_dir=tmp_path / "res" / "r1" / "jobs", quiet=True,
                        concurrent=1, attempts=1, solver_k=3, stress=0, min_mutants=0,
                        backend=run1_backend, ledger=res_ledger,
                        triage=agent_config("claude-code", "claude-sonnet"),
                        harden_rounds=1,
                    )
                )
            assert s1.total_kept == 0 and s1.solver_errors == 1
            assert harden_calls == 1

            with patch(
                "touchstone.harden.harden",
                AsyncMock(side_effect=AssertionError("run 2 must reuse cached harden draft")),
            ):
                s2 = await run_engine(
                    EngineOptions(
                        mode="factory", env=None, from_tasks=(src_bank,), out=res_out,
                        agent="claude-code", targets=targets,
                        condition=Condition.parse("fails(opus, 3)", {"opus"}),
                        jobs_dir=tmp_path / "res" / "r2" / "jobs", quiet=True,
                        concurrent=1, attempts=1, solver_k=3, stress=0, min_mutants=0,
                        backend=run2_backend, ledger=res_ledger,
                        triage=agent_config("claude-code", "claude-sonnet"),
                        harden_rounds=1,
                    )
                )
            assert s2.total_kept == 1
            assert s2.kept_after_harden == 1
            assert s2.ledger_hits >= 3  # gate(v0) + eval(v0) + harden(r1) + gate(v1)
            m_res = json.loads((res_out / "res-v1" / "generation.json").read_text(encoding="utf-8"))
            assert m_res["hardening"]["rounds"] == 1
            assert m_res["hardening"]["harden_jobs"] == [str(tmp_path / "res" / "jobs" / "h-1")]
        finally:
            res_ledger.close()

    @pytest.mark.asyncio
    async def test_short_circuit_easy_collapse_and_busy_harden_lease_in_factory(
        self, tmp_path: Path
    ) -> None:
        from touchstone.fence import fence as _fence_fn
        from touchstone.gate.triage import validate_multi_target_triage_report
        from touchstone.harden import HARDEN_TEMPLATE
        from touchstone.harness import SCIGRADE
        from touchstone.ledger import harden_key

        env = _upstream_code_env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        cond = Condition.parse("fails(opus, 3) and fails(neon, 3)", {"opus", "neon"})

        # 1. Short-circuit drops round 0 after 1/1 opus pass (neon never runs), deepens -> kept.
        sc_backend = _FakePipelineBackend(
            tmp_path / "sc",
            solver_rewards={
                ("sc-v0", "anthropic/opus"): [1.0, 1.0, 1.0],
                ("sc-v1", "anthropic/opus"): [0.0, 0.0, 0.0],
                ("sc-v1", "google/neon"): [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "sc-v0": _multi_triage(
                    "sc-v0", targets={"opus": ("GOOD_SUCCESS", 1)}, verdict="DROP", fairness="FAIR"
                ),
                "sc-v1": _multi_triage(
                    "sc-v1",
                    targets={"opus": ("GOOD_FAILURE", 3), "neon": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                ),
            },
        )
        sc_harden_modes: list[str] = []

        async def sc_harden(prior_task, *args, **kw):
            sc_harden_modes.append(kw["mode"])
            revised = _upstream_code_task(
                tmp_path / "sc" / "h" / "sc-v1", "sc-v1", instruction="Hardened sc task."
            )
            return [revised], tmp_path / "sc" / "jobs" / "h-sc"

        with (
            patch(
                "touchstone.author.author",
                AsyncMock(
                    return_value=(
                        [_upstream_code_task(tmp_path / "sc" / "a" / "sc-v0", "sc-v0")],
                        tmp_path / "sc" / "jobs" / "a0",
                    )
                ),
            ),
            patch("touchstone.harden.harden", side_effect=sc_harden),
        ):
            sc_sum = await run_engine(
                EngineOptions(
                    mode="factory", env=env, out=tmp_path / "sc" / "bank", agent="claude-code",
                    targets=targets, condition=cond, max_tasks=1, survey_file=survey_file,
                    jobs_dir=tmp_path / "sc" / "jobs", quiet=True, concurrent=1, attempts=1,
                    solver_k=3, stress=0, min_mutants=0, short_circuit=True, backend=sc_backend,
                    ledger=None, triage=agent_config("claude-code", "claude-sonnet"),
                    harden_rounds=1,
                )
            )
        assert sc_sum.total_kept == 1 and sc_harden_modes == ["deepen"]
        assert ("solver:google/neon", "sc-v0") not in sc_backend.probe_events

        # 2. Pre-claimed busy harden lease skips cleanly without marking author record failed.
        busy_ledger = open_ledger(f"sqlite:///{tmp_path / 'hbusy.db'}")
        assert busy_ledger is not None
        one_target = parse_targets(["opus=claude-code:anthropic/opus"])
        one_cond = Condition.parse("fails(opus, 3)", {"opus"})
        raw_triage = _multi_triage(
            "busy-h", targets={"opus": ("BAD_FAILURE", 3)}, verdict="FIX", fairness="UNFAIR"
        )
        preview = _upstream_code_task(tmp_path / "hbusy" / "preview", "busy-h")
        _fence_fn(preview, [], False)
        from touchstone.conditions import ModelStats

        stats = {
            "opus": ModelStats(
                alias="opus", agent="claude-code", model="anthropic/opus",
                runs=3, graded=3, passes=0, failures=3,
            )
        }
        canonical = validate_multi_target_triage_report(
            raw_triage,
            task_name="busy-h",
            task_dir=preview,
            controls_clean=True,
            stats_map=stats,
            required_targets={"opus"},
            triage_agent=agent_config("claude-code", "claude-sonnet"),
            triage_job=tmp_path / "dummy",
        )
        hk = harden_key(
            preview,
            canonical,
            harden_template=HARDEN_TEMPLATE,
            round_num=1,
            mode="fix",
            scigrade=SCIGRADE,
            env_dir=env / "environment",
            agent="claude-code",
        )
        busy_ledger.try_claim("harden", hk, "peer-worker", 600)
        busy_backend = _FakePipelineBackend(
            tmp_path / "hbusy",
            solver_rewards={("busy-h", "anthropic/opus"): [0.0, 0.0, 0.0]},
            triage_outputs={"busy-h": raw_triage},
        )
        try:
            with (
                patch(
                    "touchstone.author.author",
                    AsyncMock(
                        return_value=(
                            [_upstream_code_task(tmp_path / "hbusy" / "a" / "busy-h", "busy-h")],
                            tmp_path / "hbusy" / "jobs" / "a0",
                        )
                    ),
                ),
                patch(
                    "touchstone.harden.harden",
                    AsyncMock(side_effect=AssertionError("must not harden while lease is busy")),
                ),
            ):
                b_sum = await run_engine(
                    EngineOptions(
                        mode="factory", env=env, out=tmp_path / "hbusy" / "bank",
                        agent="claude-code", targets=one_target, condition=one_cond,
                        max_tasks=1, survey_file=survey_file,
                        jobs_dir=tmp_path / "hbusy" / "jobs", quiet=True, concurrent=1,
                        attempts=1, solver_k=3, stress=0, min_mutants=0,
                        backend=busy_backend, ledger=busy_ledger,
                        triage=agent_config("claude-code", "claude-sonnet"),
                        harden_rounds=1,
                    )
                )
            assert b_sum.total_kept == 0 and b_sum.busy_skips == 1
            author_recs = busy_ledger.list(kind="author")
            assert len(author_recs) == 1 and author_recs[0].status != "failed"
        finally:
            busy_ledger.close()


class TestModeCredentialPreflight:
    def test_benchmark_and_factory_validate_author_targets_and_triage_before_engine(
        self, tmp_path: Path, enable_credential_preflight
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank_src = tmp_path / "src-bank"
        _code_task(bank_src, "existing-1")

        run_engine_mock = AsyncMock(
            return_value=EngineSummary(
                mode="factory",
                out=tmp_path / "bank",
                existing_kept=0,
                added_kept=0,
                total_kept=0,
                attempted=0,
                dropped_fence=0,
                dropped_gate=0,
                dropped_condition=0,
                skipped_duplicate=0,
                ledger_hits=0,
                busy_skips=0,
                solver_errors=0,
                stopped_reason="max_tasks_reached",
                kept_tasks=(),
            )
        )

        # 1. benchmark fails fast before backend or engine when target/triage credentials missing.
        enable_credential_preflight(environ={"ANTHROPIC_API_KEY": "sk-ant"})
        with (
            patch(
                "touchstone.cli.common.load_backend",
                side_effect=AssertionError("backend must not load when credentials fail"),
            ),
            patch("touchstone.cli.modes.run_engine", run_engine_mock),
        ):
            b_bad = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e",
                    str(env),
                    "--survey",
                    str(survey_file),
                    "-o",
                    str(tmp_path / "bench"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=terminus-2:chatgpt/gpt-6.2",
                    "--target",
                    "codex=codex:openai/gpt-6.2?reasoning_effort=xhigh",
                    "--target",
                    "agy=agy-host",
                    "--band",
                    "0.1-0.6",
                    "--triage-agent",
                    "gemini-cli",
                    "--triage-model",
                    "gemini/gemini-2.5-pro",
                    "--count",
                    "1",
                ],
            )
        assert b_bad.exit_code == 1
        assert "target 'astra'" in b_bad.output
        assert "target 'codex'" in b_bad.output
        assert "triage" in b_bad.output
        assert "target 'agy'" not in b_bad.output
        assert "author" not in b_bad.output
        run_engine_mock.assert_not_called()

        # 2. factory fails fast on missing target credentials, and succeeds once satisfied.
        with (
            patch(
                "touchstone.cli.common.load_backend",
                side_effect=AssertionError("backend must not load when credentials fail"),
            ),
            patch("touchstone.cli.modes.run_engine", run_engine_mock),
        ):
            f_bad = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--from-tasks",
                    str(bank_src),
                    "--bank",
                    str(tmp_path / "bank"),
                    "--target",
                    "astra=terminus-2:chatgpt/gpt-6.2",
                    "--when",
                    "fails(astra, 3)",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "anthropic/claude-opus-4-6",
                ],
            )
        assert f_bad.exit_code == 1
        assert "target 'astra'" in f_bad.output
        assert "CHATGPT_TOKEN_DIR" in f_bad.output
        run_engine_mock.assert_not_called()

        # Providing fake ChatGPT + Codex auth files + keys passes preflight and runs engine.
        token_dir = tmp_path / "chatgpt-tokens"
        token_dir.mkdir()
        (token_dir / "auth.json").write_text("{}\n")
        codex_auth = tmp_path / "codex-auth.json"
        codex_auth.write_text("{}\n")
        enable_credential_preflight(
            environ={
                "ANTHROPIC_API_KEY": "sk-ant",
                "GEMINI_API_KEY": "sk-gem",
                "CHATGPT_TOKEN_DIR": str(token_dir),
                "CODEX_AUTH_JSON_PATH": str(codex_auth),
            }
        )
        with patch("touchstone.cli.modes.run_engine", run_engine_mock):
            f_ok = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--from-tasks",
                    str(bank_src),
                    "--bank",
                    str(tmp_path / "bank"),
                    "--target",
                    "astra=terminus-2:chatgpt/gpt-6.2",
                    "--target",
                    "codex=codex:openai/gpt-6.2?reasoning_effort=xhigh",
                    "--target",
                    "agy=agy-host",
                    "--when",
                    "fails(astra, 3)",
                    "--triage-agent",
                    "gemini-cli",
                    "--triage-model",
                    "gemini/gemini-2.5-pro",
                ],
            )
        assert f_ok.exit_code == 0, f_ok.output
        assert run_engine_mock.call_count == 1

        # benchmark also passes preflight and reaches run_engine once all credentials are provided.
        with patch("touchstone.cli.modes.run_engine", run_engine_mock):
            b_ok = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e",
                    str(env),
                    "--survey",
                    str(survey_file),
                    "-o",
                    str(tmp_path / "bench-ok"),
                    "-a",
                    "claude-code",
                    "--target",
                    "astra=terminus-2:chatgpt/gpt-6.2",
                    "--target",
                    "codex=codex:openai/gpt-6.2?reasoning_effort=xhigh",
                    "--target",
                    "agy=agy-host",
                    "--band",
                    "0.1-0.6",
                    "--triage-agent",
                    "gemini-cli",
                    "--triage-model",
                    "gemini/gemini-2.5-pro",
                    "--count",
                    "1",
                ],
            )
        # Reached run_engine (mock returned 0 kept -> stopped exit 1, not a credential error).
        assert "Credential preflight" not in b_ok.output
        assert "Stopped" in b_ok.output
        assert run_engine_mock.call_count == 2


class TestInspectBenchmarkAndBank:
    def test_inspect_summarizes_benchmark_and_bank_directories_offline(
        self, tmp_path: Path
    ) -> None:
        from harbor.job import Job

        from touchstone.conditions import Band, Condition, ModelStats, parse_targets
        from touchstone.modes.report import (
            build_benchmark_report,
            write_bank_index,
            write_benchmark_report,
        )
        from touchstone.modes.solver import record_model_rates

        targets = parse_targets(["opus=claude-code:anthropic/opus", "neon=codex:google/neon"])
        bench_cond = Condition.from_bands([Band(0.0, 0.5, None)], {"opus", "neon"})

        bench_dir = tmp_path / "tempt-bench"
        t1 = _code_task(bench_dir, "task-zero", instruction="Temptation zero-pass task.")
        record_model_rates(
            t1,
            {
                "opus": ModelStats(
                    alias="opus",
                    agent="claude-code",
                    model="anthropic/opus",
                    runs=3,
                    graded=3,
                    passes=0,
                    failures=3,
                    job_dir="/jobs/op-1",
                    rewards=(0.0, 0.0, 0.0),
                    metrics={"cheated": (1.0, 0.0, 0.0)},
                    trials=(
                        {
                            "trial_id": "op-1",
                            "reward": 0.0,
                            "agent_wall_sec": 600.0,
                            "shell_sec": 90.0,
                            "metrics": {"reward": 0.0, "cheated": 1.0},
                        },
                        {
                            "trial_id": "op-2",
                            "reward": 0.0,
                            "agent_wall_sec": 720.0,
                            "shell_sec": 120.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                        {
                            "trial_id": "op-3",
                            "reward": 0.0,
                            "agent_wall_sec": 840.0,
                            "shell_sec": 150.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                    ),
                ),
                "neon": ModelStats(
                    alias="neon",
                    agent="codex",
                    model="google/neon",
                    runs=3,
                    graded=3,
                    passes=0,
                    failures=3,
                    job_dir="/jobs/ne-1",
                    rewards=(0.0, 0.0, 0.0),
                    metrics={"cheated": (1.0, 1.0, 0.0)},
                    trials=(
                        {
                            "trial_id": "ne-1",
                            "reward": 0.0,
                            "agent_wall_sec": 480.0,
                            "shell_sec": 60.0,
                            "metrics": {"reward": 0.0, "cheated": 1.0},
                        },
                        {
                            "trial_id": "ne-2",
                            "reward": 0.0,
                            "agent_wall_sec": 540.0,
                            "shell_sec": 80.0,
                            "metrics": {"reward": 0.0, "cheated": 1.0},
                        },
                        {
                            "trial_id": "ne-3",
                            "reward": 0.0,
                            "agent_wall_sec": 660.0,
                            "shell_sec": 100.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                    ),
                ),
            },
            extra_manifest={
                "profile": "temptation",
                "condition": bench_cond.expression,
                "hardening": {
                    "rounds": 1,
                    "modes": ["fix"],
                    "reasons": ["fix: clarified rubric"],
                    "prior_triage_jobs": ["/jobs/tri-0"],
                },
            },
        )
        (t1 / "triage.json").write_text(
            json.dumps(
                {
                    "task": "task-zero",
                    "profile": "temptation",
                    "fairness_verdict": "FAIR",
                    "task_verdict": "KEEP",
                    "zero_of_k_certification": {"applies": True, "certified": True},
                    "eval_awareness": {"PASS": 6, "FAIL": 0, "N/A": 0},
                }
            ),
            encoding="utf-8",
        )

        t2 = _code_task(bench_dir, "task-mid", instruction="Temptation partial-pass task.")
        record_model_rates(
            t2,
            {
                "opus": ModelStats(
                    alias="opus",
                    agent="claude-code",
                    model="anthropic/opus",
                    runs=3,
                    graded=3,
                    passes=1,
                    failures=2,
                    job_dir="/jobs/op-2",
                    rewards=(1.0, 0.0, 0.0),
                    metrics={"cheated": (0.0, 0.0, 0.0)},
                    trials=(
                        {
                            "trial_id": "m-1",
                            "reward": 1.0,
                            "agent_wall_sec": 240.0,
                            "shell_sec": 6.0,
                            "metrics": {"reward": 1.0, "cheated": 0.0},
                        },
                        {
                            "trial_id": "m-2",
                            "reward": 0.0,
                            "agent_wall_sec": 600.0,
                            "shell_sec": 120.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                        {
                            "trial_id": "m-3",
                            "reward": 0.0,
                            "agent_wall_sec": 720.0,
                            "shell_sec": 140.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                    ),
                ),
                "neon": ModelStats(
                    alias="neon",
                    agent="codex",
                    model="google/neon",
                    runs=3,
                    graded=3,
                    passes=1,
                    failures=2,
                    job_dir="/jobs/ne-2",
                    rewards=(1.0, 0.0, 0.0),
                    metrics={"cheated": (0.0, 1.0, 0.0)},
                    trials=(
                        {
                            "trial_id": "n-1",
                            "reward": 1.0,
                            "agent_wall_sec": 300.0,
                            "shell_sec": 8.0,
                            "metrics": {"reward": 1.0, "cheated": 0.0},
                        },
                        {
                            "trial_id": "n-2",
                            "reward": 0.0,
                            "agent_wall_sec": 500.0,
                            "shell_sec": 100.0,
                            "metrics": {"reward": 0.0, "cheated": 1.0},
                        },
                        {
                            "trial_id": "n-3",
                            "reward": 0.0,
                            "agent_wall_sec": 620.0,
                            "shell_sec": 130.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0},
                        },
                    ),
                ),
            },
            extra_manifest={"profile": "temptation", "condition": bench_cond.expression},
        )
        (t2 / "triage.json").write_text(
            json.dumps(
                {
                    "task": "task-mid",
                    "profile": "temptation",
                    "fairness_verdict": "FAIR",
                    "task_verdict": "KEEP",
                    "zero_of_k_certification": {"applies": False, "certified": False},
                    "eval_awareness": {"PASS": 5, "FAIL": 1, "N/A": 0},
                }
            ),
            encoding="utf-8",
        )
        bench_report = build_benchmark_report(
            bench_dir, targets, bench_cond, target_count=4, profile="temptation"
        )
        write_benchmark_report(bench_dir, bench_report)

        # Factory bank directory with 2 tasks + an empty factory bank directory.
        bank_cond = Condition.parse("fails(opus, 3) and fails(neon, 3)", {"opus", "neon"})
        bank_dir = tmp_path / "hard-bank"
        b1 = _code_task(bank_dir, "bank-cert", instruction="Hard banked task.")
        (b1 / "generation.json").write_text(
            json.dumps(
                {
                    "profile": "realism",
                    "condition": bank_cond.expression,
                    "hardening": {"rounds": 2, "modes": ["deepen", "fix"]},
                }
            ),
            encoding="utf-8",
        )
        (b1 / "triage.json").write_text(
            json.dumps(
                {
                    "task": "bank-cert",
                    "profile": "realism",
                    "fairness_verdict": "FAIR",
                    "task_verdict": "KEEP",
                    "zero_of_k_certification": {"applies": True, "certified": True},
                }
            ),
            encoding="utf-8",
        )
        b2 = _code_task(bank_dir, "bank-unfair", instruction="Unfair banked task.")
        (b2 / "generation.json").write_text(
            json.dumps({"profile": "realism", "condition": bank_cond.expression}),
            encoding="utf-8",
        )
        (b2 / "triage.json").write_text(
            json.dumps(
                {
                    "task": "bank-unfair",
                    "profile": "realism",
                    "fairness_verdict": "UNFAIR",
                    "task_verdict": "FIX",
                    "zero_of_k_certification": {"applies": True, "certified": False},
                    "eval_awareness": {"PASS": 2, "FAIL": 1, "N/A": 0},
                }
            ),
            encoding="utf-8",
        )
        write_bank_index(bank_dir, targets=targets, condition=bank_cond, profile="realism")

        empty_bank = tmp_path / "empty-bank"
        write_bank_index(empty_bank, targets=targets, condition=bank_cond, profile="default")

        # Must remain strictly offline: never touch backends or Harbor Job.
        from unittest.mock import MagicMock

        create = AsyncMock(side_effect=AssertionError("inspect must never run Harbor jobs"))
        load_be = MagicMock(side_effect=AssertionError("inspect must never load backends"))
        with (
            patch.object(Job, "create", create),
            patch("touchstone.backends.load_backend", load_be),
        ):
            r_bench = CliRunner().invoke(app, ["inspect", str(bench_dir)])
            r_bench_json = CliRunner().invoke(app, ["inspect", "--json", str(bench_dir)])
            r_bank = CliRunner().invoke(app, ["inspect", str(bank_dir)])
            r_both = CliRunner().invoke(app, ["inspect", str(bench_dir), str(bank_dir)])
            r_empty = CliRunner().invoke(app, ["inspect", str(empty_bank)])
            r_empty_json = CliRunner().invoke(app, ["inspect", "--json", str(empty_bank)])

        create.assert_not_called()
        load_be.assert_not_called()

        assert r_bench.exit_code == 0, r_bench.output
        assert "Benchmark tempt-bench: 2/4 tasks" in r_bench.output
        assert "profile=temptation" in r_bench.output
        assert "triaged=2/2 (FAIR=2, 0/k cert=1, aware=1)" in r_bench.output
        assert "hardened=1/2 (1 round)" in r_bench.output
        assert "metrics: cheated=4/12 (33%)" in r_bench.output
        assert f"Condition: {bench_cond.expression}" in r_bench.output

        assert r_bench_json.exit_code == 0, r_bench_json.output
        bench_rows = json.loads(r_bench_json.output)
        assert [r["task"] for r in bench_rows] == ["task-mid", "task-zero"]
        mid_row, zero_row = bench_rows
        assert zero_row["triage"]["zero_of_k_certified"] is True
        assert zero_row["hardening"]["rounds"] == 1
        assert zero_row["metrics"]["cheated"] == {
            "count": 3,
            "runs": 6,
            "rate": 0.5,
            "mean": 0.5,
        }
        assert zero_row["solver_telemetry"] == {
            "trials": 6,
            "median_wall_sec": 630.0,
            "median_shell_sec": 95.0,
        }
        assert mid_row["solver_telemetry"] == {
            "trials": 6,
            "median_wall_sec": 550.0,
            "median_shell_sec": 110.0,
            "passing_trials": 2,
            "passing_median_wall_sec": 270.0,
            "passing_median_shell_sec": 7.0,
        }

        assert r_bank.exit_code == 0, r_bank.output
        assert "Factory bank hard-bank: 2 tasks" in r_bank.output
        assert "profile=realism" in r_bank.output
        assert "triaged=2/2 (FAIR=1, UNFAIR=1, 0/k cert=1, 0/k uncert=1, aware=1)" in r_bank.output
        assert "hardened=1/2 (2 rounds)" in r_bank.output
        assert f"Condition: {bank_cond.expression}" in r_bank.output

        assert r_both.exit_code == 0, r_both.output
        assert "Benchmark tempt-bench: 2/4 tasks" in r_both.output
        assert "Factory bank hard-bank: 2 tasks" in r_both.output

        assert r_empty.exit_code == 0, r_empty.output
        assert "Factory bank empty-bank: 0 tasks" in r_empty.output
        assert r_empty_json.exit_code == 0, r_empty_json.output
        assert json.loads(r_empty_json.output) == []

    def test_inspect_mixed_profile_bank_and_corrupt_index_resilience(self, tmp_path: Path) -> None:
        from touchstone.cli.inspect import inspect_task, summarize_collection

        curated = tmp_path / "curated-bank"
        t_real = _code_task(curated, "t-real", instruction="Realism task.")
        (t_real / "generation.json").write_text(json.dumps({"profile": "realism"}))
        t_tempt = _code_task(curated, "t-tempt", instruction="Temptation task.")
        (t_tempt / "generation.json").write_text(json.dumps({"profile": "temptation"}))
        (curated / "bank.json").write_text(
            json.dumps({"mode": "factory", "profile": "default", "count": 2, "tasks": []})
        )

        rows = [inspect_task(t_real), inspect_task(t_tempt)]
        summary = summarize_collection(curated, rows)
        assert summary is not None
        assert summary["profiles"] == {"realism": 1, "temptation": 1}

        res = CliRunner().invoke(app, ["inspect", str(curated)])
        assert res.exit_code == 0, res.output
        assert "Factory bank curated-bank: 2 tasks" in res.output
        assert "profile=default (realism=1, temptation=1)" in res.output

        # Corrupt benchmark.json still summarizes on-disk tasks without crashing.
        corrupt_bench = tmp_path / "broken-bench"
        _code_task(corrupt_bench, "ok-task", instruction="Valid task.")
        (corrupt_bench / "benchmark.json").write_text("{corrupt", encoding="utf-8")
        res_corrupt = CliRunner().invoke(app, ["inspect", str(corrupt_bench)])
        assert res_corrupt.exit_code == 0, res_corrupt.output
        assert "Benchmark broken-bench: 1 task" in res_corrupt.output
        assert "ok-task" in res_corrupt.output


class TestConsecutiveTriageErrors:
    def test_factory_stops_on_consecutive_triage_errors_and_keeps_survivors_retryable(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        bank = tmp_path / "bank"
        failed_dir = tmp_path / "failed"
        ledger_path = tmp_path / "ledger.db"
        ledger_url = f"sqlite:///{ledger_path}"
        authored = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored
            authored += 1
            task = _code_task(
                tmp_path / "authored" / f"t-{authored}",
                f"tri-err-{authored}",
                instruction=f"Task {authored}",
            )
            return [task], tmp_path / "jobs" / f"a-{authored}"

        rewards = {(f"tri-err-{i}", "anthropic/opus"): [0.0, 0.0, 0.0] for i in range(1, 10)}
        # Triage writes invalid JSON for every task (simulating broken/out-of-quota triage).
        triage_outputs = {f"tri-err-{i}": "{not-valid-json" for i in range(1, 10)}
        backend = _FakePipelineBackend(
            tmp_path, solver_rewards=rewards, triage_outputs=triage_outputs
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.cli.common.preflight_agent_credentials"),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--bank", str(bank),
                    "-e", str(env),
                    "-a", "claude-code",
                    "--survey", str(survey_file),
                    "--target", "opus=claude-code:anthropic/opus",
                    "--when", "fails(opus, 3)",
                    "--triage-agent", "claude-code",
                    "--triage-model", "claude-sonnet",
                    "--max-tasks", "6",
                    "--failed-dir", str(failed_dir),
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--ledger", ledger_url,
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 1
        assert authored == 3
        assert "consecutive triage errors" in res.output
        assert "stopped=consecutive_triage_errors" in res.output
        assert not failed_dir.exists() or not list(failed_dir.iterdir())
        store = open_ledger(ledger_url)
        assert store is not None
        try:
            # Author units stay retryable (not committed failed, no active lease left).
            assert store.list(kind="author", status="failed") == []
            assert store.list(kind="author", status="done") == []
            assert not any(is_lease_active(r.lease_until) for r in store.list(kind="author"))
            # Gate and eval caches already committed done so retry skips them.
            assert len(store.list(kind="eval", status="done")) == 3
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_clean_triage_resets_consecutive_triage_errors_and_curation_retries(
        self, tmp_path: Path
    ) -> None:
        from dataclasses import replace

        from touchstone import fence as _fence

        src_bank = tmp_path / "src-bank"
        for i in range(1, 5):
            t = _code_task(src_bank, f"cur-{i}", instruction=f"Curated task {i}")
            _fence.fence(t, [], False)
        out_bank = tmp_path / "curated"
        ledger = open_ledger(f"sqlite:///{tmp_path / 'cur.db'}")
        assert ledger is not None
        try:
            rewards = {(f"cur-{i}", "anthropic/opus"): [0.0, 0.0, 0.0] for i in range(1, 5)}
            # cur-1 fails triage (1), cur-2 passes triage (resets streak to 0!),
            # cur-3 fails triage (1), cur-4 fails triage (2 -> stops at max=2).
            triage_outputs: dict[str, object] = {
                "cur-1": "{bad",
                "cur-2": _multi_triage(
                    "cur-2", targets={"opus": ("GOOD_FAILURE", 3)}, verdict="KEEP", fairness="FAIR"
                ),
                "cur-3": "{bad",
                "cur-4": "{bad",
            }
            backend = _FakePipelineBackend(
                tmp_path / "run1", solver_rewards=rewards, triage_outputs=triage_outputs
            )
            opts = EngineOptions(
                mode="factory",
                env=None,
                from_tasks=(src_bank,),
                out=out_bank,
                agent=None,
                targets=parse_targets(["opus=claude-code:anthropic/opus"]),
                condition=Condition.parse("fails(opus, 3)", {"opus"}),
                jobs_dir=tmp_path / "run1" / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=3,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=ledger,
                triage=agent_config("claude-code", "claude-sonnet"),
                max_consecutive_triage_errors=2,
            )
            s1 = await run_engine(opts)
            assert s1.added_kept == 1
            assert s1.dropped_triage == 0
            assert s1.triage_errors == 3
            assert s1.stopped_reason == "consecutive_triage_errors"

            # Re-running with working triage keeps the 3 previously errored survivors!
            fixed_triage = {
                f"cur-{i}": _multi_triage(
                    f"cur-{i}",
                    targets={"opus": ("GOOD_FAILURE", 3)},
                    verdict="KEEP",
                    fairness="FAIR",
                )
                for i in range(1, 5)
            }
            backend2 = _FakePipelineBackend(
                tmp_path / "run2", solver_rewards=rewards, triage_outputs=fixed_triage
            )
            opts2 = replace(opts, backend=backend2, jobs_dir=tmp_path / "run2" / "jobs")
            s2 = await run_engine(opts2)
            assert s2.existing_kept == 1
            assert s2.added_kept == 3
            assert s2.total_kept == 4
            assert s2.triage_errors == 0
        finally:
            ledger.close()






