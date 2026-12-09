# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""The solver filter."""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _solver_create, _task, _trial
from harbor.job import Job

from touchstone.gate import gate
from touchstone.policy import SOLVER, SOLVER_K


class TestSolverFilter:
    @pytest.mark.asyncio
    async def test_drops_a_task_the_solver_passes_every_run(self, tmp_path):
        easy, hard, broken = (_task(tmp_path, n) for n in ("easy", "hard", "broken"))
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ] + [_trial(broken, "oracle", 0.0), _trial(broken, "nop", 0.0)]
        seen = []
        create = _solver_create(
            tmp_path, controls, {"easy": [1.0] * 3, "hard": [1.0, 0.0, None]}, seen
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [easy, hard, broken], "docker", tmp_path / "jobs", True, solver=SOLVER
            )
        solver_job = seen[-1]
        assert solver_job.n_samples == SOLVER_K == 3
        assert solver_job.agents[0].model_name == "deepseek/deepseek-v4-pro"
        assert [t.path.name for t in solver_job.tasks] == ["easy", "hard"]
        assert verdicts[easy]["reason"].startswith(
            "too easy: terminus-2 deepseek/deepseek-v4-pro passed 3 of 3 runs"
        )
        assert not easy.exists()
        assert verdicts[hard]["rewards"]["solver_passes"] == 1
        record = json.loads((hard / "generation.json").read_text())
        assert record["rewards"]["solver_passes"] == 1
        assert record["solver"] == {
            "agent": "terminus-2",
            "model": "deepseek/deepseek-v4-pro",
            "k": 3,
        }
        assert record["solver_job"] == str(tmp_path / "jobs" / "terminus-2")

    @pytest.mark.asyncio
    async def test_solver_k_sets_the_runs_and_the_bar(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _solver_create(tmp_path, controls, {"t": [1.0] * 4 + [0.0]}, seen)
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", None, True, solver=SOLVER, solver_k=5
            )
        assert seen[-1].n_samples == 5
        assert verdicts[task]["kept"] and verdicts[task]["rewards"]["solver_passes"] == 4

    @pytest.mark.asyncio
    async def test_no_solver_job_without_a_solver_or_survivors(self, tmp_path):
        task = _task(tmp_path, "t")
        seen = []
        bad = [_trial(task, "oracle", 0.0), _trial(task, "nop", 0.0)]
        with patch.object(Job, "create", _solver_create(tmp_path, bad, {}, seen)):
            await gate([task], "docker", None, True, solver=SOLVER)
        good = [_trial(task2 := _task(tmp_path, "u"), "oracle", 1.0), _trial(task2, "nop", 0.0)]
        with patch.object(Job, "create", _solver_create(tmp_path, good, {}, seen)):
            verdicts = await gate([task2], "docker", None, True)
        # One controls job for the failing task; controls plus the cheat probe for the other.
        assert [c.agents[0].name for c in seen] == ["oracle", "oracle", "oracle"]
        assert "solver" not in json.loads((task2 / "generation.json").read_text())
        assert "solver_passes" not in verdicts[task2]["rewards"]

    @pytest.mark.asyncio
    async def test_raises_when_the_solver_never_reaches_grading(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            if config.agents[0].name == "oracle":
                trials = controls * config.n_samples
            else:
                trials = [_trial(task, "terminus-2", None, "no API key")] * 3
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*no API key"),
        ):
            await gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_rejects_zero_solver_runs(self, tmp_path):
        with pytest.raises(ValueError, match="solver_k"):
            await gate([_task(tmp_path, "t")], "docker", None, True, solver_k=0)

    @pytest.mark.asyncio
    async def test_raises_when_installed_solver_errors_before_grading(
        self, tmp_path
    ):
        from harbor.agents.installed.base import (
            AgentAuthenticationError,
            BaseInstalledAgent,
        )
        from harbor.environments.base import BaseEnvironment, ExecResult
        from harbor.environments.capabilities import EnvironmentCapabilities
        from harbor.models.task.task import Task
        from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
        from harbor.tasks.client import TaskDownloadResult
        from harbor.trial.single_step import SingleStepTrial

        task = _task(
            tmp_path,
            "easy",
            **{
                "task.toml": 'schema_version = "1.4"\n',
                "tests/test.sh": "echo 0 > /logs/verifier/reward.txt\n",
            },
        )

        class FakeEnv(BaseEnvironment):
            @staticmethod
            def type():
                return "docker"

            @property
            def capabilities(self):
                return EnvironmentCapabilities(mounted=True)

            def _validate_definition(self):
                pass

            async def start(self, force_build):
                pass

            async def stop(self, delete):
                pass

            async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
                if "/tests/test.sh" in command and "chmod" not in command:
                    self.trial_paths.reward_text_path.write_text("0\n")
                return ExecResult(return_code=0, stdout="", stderr="")

            async def upload_file(self, source_path, target_path):
                pass

            async def upload_dir(self, source_dir, target_dir):
                pass

            async def download_file(self, source_path, target_path):
                pass

            async def download_dir(self, source_dir, target_dir):
                pass

            async def is_dir(self, path):
                return False

            async def is_file(self, path):
                return False

        class FailingInstalledAgent(BaseInstalledAgent):
            @staticmethod
            def name():
                return "claude-code"

            async def install(self, environment):
                pass

            async def run(self, instruction, environment, context):
                raise AgentAuthenticationError("Invalid API key")

            def populate_context_post_run(self, context):
                pass

        tc = TrialConfig(
            task=TaskConfig(path=task),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="claude-code", model_name="claude-haiku"),
        )
        dl = TaskDownloadResult(
            id=tc.task.get_task_id(), path=task, download_time_sec=0.0, cached=True
        )
        with (
            patch(
                "harbor.trial.trial.EnvironmentFactory.create_environment_from_config",
                side_effect=lambda **kw: FakeEnv(
                    environment_dir=kw["environment_dir"],
                    environment_name=kw["environment_name"],
                    session_id=kw["session_id"],
                    trial_paths=kw["trial_paths"],
                    task_env_config=kw["task_env_config"],
                ),
            ),
            patch(
                "harbor.trial.trial.AgentFactory.create_agent_from_config",
                side_effect=lambda cfg, logs_dir, **kw: FailingInstalledAgent(
                    logs_dir=logs_dir, model_name=cfg.model_name
                ),
            ),
        ):
            failed_trial = await SingleStepTrial(
                tc, _task=Task(task), _task_download_result=dl
            ).run()
        assert failed_trial.exception_info is not None
        # Harbor 0.28 skips the verifier after an agent error (0.23 still ran
        # it and scored 0); either way the gate must not count it as graded.
        assert failed_trial.verifier_result is None

        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [failed_trial] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        solver = AgentConfig(name="claude-code", model_name="claude-haiku")
        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*Invalid API key"),
        ):
            await gate([task], "docker", None, True, solver=solver)

    @pytest.mark.asyncio
    async def test_raises_when_solver_verifier_result_has_no_reward_key(self, tmp_path):
        from harbor.models.verifier.result import VerifierResult

        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        empty_reward = _trial(task, "terminus-2", 0.0)
        empty_reward.verifier_result = VerifierResult(rewards={})

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [empty_reward] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading"),
        ):
            await gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_treats_solver_timeout_as_a_valid_graded_failure(self, tmp_path):
        task = _task(tmp_path, "hard")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        timed_out = _trial(task, "terminus-2", 0.0)
        timed_out.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="timed out"
        )

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [timed_out] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True, solver=SOLVER)
        assert verdicts[task]["kept"]
        assert verdicts[task]["rewards"]["solver_passes"] == 0

    @pytest.mark.asyncio
    async def test_raises_when_solver_returns_no_trials(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else []
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading"),
        ):
            await gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_drops_tasks_without_a_clean_solver_failure_on_errors_or_missing_runs(
        self, tmp_path
    ):
        partial, errored, short = (
            _task(tmp_path, n) for n in ("partial", "errored", "short")
        )
        controls = [
            _trial(t, a, r)
            for t in (partial, errored, short)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        solver_trials = [
            _trial(partial, "terminus-2", 1.0),
            _trial(partial, "terminus-2", 1.0),
            _trial(partial, "terminus-2", None, "429 rate limited"),
            _trial(errored, "terminus-2", None, "tmux failed"),
            _trial(errored, "terminus-2", None, "tmux failed"),
            _trial(errored, "terminus-2", None, "tmux failed"),
            _trial(short, "terminus-2", 1.0),
            _trial(short, "terminus-2", 1.0),
        ]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else solver_trials
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [partial, errored, short], "docker", None, True, solver=SOLVER
            )
        assert verdicts[partial]["reason"].startswith("solver raised: 429 rate limited")
        assert verdicts[errored]["reason"].startswith("solver raised: tmux failed")
        assert verdicts[short]["reason"].startswith("solver graded only 2 of 3 runs")
        assert not partial.exists() and not errored.exists() and not short.exists()

    @pytest.mark.asyncio
    async def test_uses_import_path_when_solver_name_is_unset(self, tmp_path):
        from harbor.models.trial.config import AgentConfig

        easy, hard = _task(tmp_path, "easy"), _task(tmp_path, "hard")
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        solver = AgentConfig(import_path="pkg.mod:CustomSolver", model_name="m")

        async def create(config):
            if config.agents[0].name == "oracle":
                trials = controls * config.n_samples
            else:
                trials = [
                    NS(
                        task_name=t.path.name,
                        trial_name=f"{t.path.name}__custom",
                        trial_uri="file:///nonexistent",
                        config=NS(task=NS(path=t.path), agent=NS(name=None)),
                        verifier_result=NS(rewards={"reward": r}),
                        exception_info=None,
                    )
                    for t, rewards in (
                        (config.tasks[0], [1.0] * 3),
                        (config.tasks[1], [0.0] * 3),
                    )
                    for r in rewards
                ]
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate([easy, hard], "docker", None, True, solver=solver)
        assert verdicts[easy]["reason"].startswith(
            "too easy: pkg.mod:CustomSolver m passed 3 of 3 runs"
        )
        record = json.loads((hard / "generation.json").read_text())
        assert record["solver"]["agent"] == "pkg.mod:CustomSolver"
