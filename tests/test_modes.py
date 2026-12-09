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

from touchstone.backends import HarborBackend
from touchstone.cli import app
from touchstone.conditions import Band, Condition, parse_targets
from touchstone.ledger import is_lease_active, open_ledger
from touchstone.modes import EngineOptions, run_engine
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
    """In-memory backend handling controls, probes, and multi-model solver attempts."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        solver_rewards: dict[tuple[str, str], list[float | tuple[float | None, str | None]]],
        nop_fail_tasks: set[str] | None = None,
        solver_delay: float = 0.0,
        name: str = "fake-ec2",
    ) -> None:
        self.name = name
        self._tmp = tmp_path
        self._solver_rewards = solver_rewards
        self._nop_fail = nop_fail_tasks or set()
        self._solver_delay = solver_delay
        self.configs: list[JobConfig] = []
        self.active_solvers = 0
        self.max_active_solvers = 0

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config: JobConfig):
        self.configs.append(config)
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        task_name = task_path.name

        if len(config.agents) == 2:
            nop_r = 1.0 if task_name in self._nop_fail else 0.0
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", nop_r),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)

        agent = config.agents[0]
        if agent.name == "oracle":
            is_twin = task_path.parent.name.startswith(("wrong-", "cheat-", "mutant-"))
            reward = 0.0 if is_twin else 1.0
            trials = [_trial(task_path, "oracle", reward)] * config.n_samples
            return job_dir, NS(trial_results=trials)

        self.active_solvers += 1
        self.max_active_solvers = max(self.max_active_solvers, self.active_solvers)
        try:
            if self._solver_delay > 0:
                await asyncio.sleep(self._solver_delay)
            model_key = agent.model_name or ""
            entries = self._solver_rewards.get((task_name, model_key))
            if entries is None:
                entries = [0.0] * config.n_samples
            trials = []
            for item in entries[: config.n_samples]:
                if isinstance(item, tuple):
                    trials.append(_trial(task_path, agent.name or "solver", item[0], item[1]))
                else:
                    trials.append(_trial(task_path, agent.name or "solver", item))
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
            "--solver-k", "3",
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
            assert "--n-concurrent" in h.output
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
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger2,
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
