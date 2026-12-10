# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""The solver filter."""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _solver_create, _task, _trial
from harbor.job import Job

from touchstone.agents import agent_config
from touchstone.gate import gate
from touchstone.policy import MAX_PASS_RATE, SOLVER_K

SOLVER = agent_config("terminus-2", "test-model")


class TestSolverFilter:
    @pytest.mark.asyncio
    async def test_drops_2_of_3_early_and_keeps_1_of_3(self, tmp_path):
        easy, hard, broken = (_task(tmp_path, n) for n in ("easy", "hard", "broken"))
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ] + [_trial(broken, "oracle", 0.0), _trial(broken, "nop", 0.0)]
        seen = []
        create = _solver_create(
            tmp_path,
            controls,
            {"easy": [1.0, 1.0, 0.0], "hard": [1.0, 0.0, 0.0]},
            seen,
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [easy, hard, broken], "docker", tmp_path / "jobs", True, solver=SOLVER
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == SOLVER_K == 3
        assert all(j.n_samples == 1 for j in solver_jobs)
        assert solver_jobs[0].agents[0].model_name == "test-model"
        # easy hit 2 passes on round 2 (> floor(3 * 0.34) = 1), so round 3 runs only hard.
        assert [[t.path.name for t in j.tasks] for j in solver_jobs] == [
            ["easy", "hard"],
            ["easy", "hard"],
            ["hard"],
        ]
        assert verdicts[easy]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 2 runs (max 1 of 3;"
        )
        assert not easy.exists()
        assert verdicts[hard]["kept"]
        assert verdicts[hard]["rewards"]["solver_passes"] == 1
        record = json.loads((hard / "generation.json").read_text())
        assert record["rewards"]["solver_passes"] == 1
        assert record["solver"] == {
            "agent": "terminus-2",
            "model": "test-model",
            "k": 3,
            "max_pass_rate": MAX_PASS_RATE,
        }
        assert record["solver_job"] == str(tmp_path / "jobs" / "terminus-2")
        assert len(record["solver_jobs"]) == 3

    @pytest.mark.asyncio
    async def test_drops_2_of_3_on_final_round(self, tmp_path):
        task = _task(tmp_path, "two-of-three")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _solver_create(
            tmp_path, controls, {"two-of-three": [1.0, 0.0, 1.0]}, seen
        )
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True, solver=SOLVER)
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 3
        assert not verdicts[task]["kept"]
        assert verdicts[task]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 3 runs (max 1 of 3;"
        )
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_solver_k_and_max_pass_rate_set_the_runs_and_early_stop_bar(
        self, tmp_path
    ):
        drop_task, keep_task = _task(tmp_path, "drop"), _task(tmp_path, "keep")
        controls = [
            _trial(t, a, r)
            for t in (drop_task, keep_task)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=5, max_pass_rate=0.4 -> floor(5 * 0.4) = 2 allowed passes; 3rd pass stops early.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "drop": [1.0, 0.0, 1.0, 1.0, 0.0],
                "keep": [0.0, 1.0, 0.0, 1.0, 0.0],
            },
            seen,
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [drop_task, keep_task],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=5,
                max_pass_rate=0.4,
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 5
        assert [[t.path.name for t in j.tasks] for j in solver_jobs] == [
            ["drop", "keep"],
            ["drop", "keep"],
            ["drop", "keep"],
            ["drop", "keep"],
            ["keep"],
        ]
        assert not verdicts[drop_task]["kept"]
        assert "passed 3 of 4 runs (max 2 of 5;" in verdicts[drop_task]["reason"]
        assert verdicts[keep_task]["kept"]
        assert verdicts[keep_task]["rewards"]["solver_passes"] == 2

    @pytest.mark.asyncio
    async def test_fast_kill_drops_2_of_2_clean_passes_under_threshold(self, tmp_path):
        fast, slow, mixed = (_task(tmp_path, n) for n in ("fast", "slow", "mixed"))
        controls = [
            _trial(t, a, r)
            for t in (fast, slow, mixed)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=6, max_pass_rate=0.34 -> max_passes=2. fast passes 2/2 in <1500s -> killed on
        # round 2; slow passes 2/2 with one >=1500s -> continues and keeps at 2/6;
        # mixed fails round 1 then passes 2 fast runs -> not 2/2, keeps at 2/6.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "fast": [(1.0, None, 600.0), (1.0, None, 1499.0), 0.0, 0.0, 0.0, 0.0],
                "slow": [
                    (1.0, None, 600.0),
                    (1.0, None, 1500.0),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                "mixed": [
                    (0.0, None, 300.0),
                    (1.0, None, 200.0),
                    (1.0, None, 200.0),
                    0.0,
                    0.0,
                    0.0,
                ],
            },
            seen,
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [fast, slow, mixed],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=6,
                max_pass_rate=0.34,
                fast_kill_sec=1500.0,
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 6
        assert [t.path.name for t in solver_jobs[1].tasks] == ["fast", "slow", "mixed"]
        assert [t.path.name for t in solver_jobs[2].tasks] == ["slow", "mixed"]
        assert not verdicts[fast]["kept"]
        assert verdicts[fast]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 2 runs under 1500s (fast-kill;"
        )
        assert verdicts[slow]["kept"] and verdicts[slow]["rewards"]["solver_passes"] == 2
        assert verdicts[mixed]["kept"] and verdicts[mixed]["rewards"]["solver_passes"] == 2

    @pytest.mark.asyncio
    async def test_fast_kill_falls_back_to_trial_timestamps_and_can_be_disabled(
        self, tmp_path
    ):
        task1, task2 = _task(tmp_path, "fallback"), _task(tmp_path, "disabled")
        c1 = [_trial(task1, "oracle", 1.0), _trial(task1, "nop", 0.0)]
        seen1 = []
        trials1 = [
            _trial(task1, "terminus-2", 1.0, duration_sec=500.0, timing_field="trial"),
            _trial(task1, "terminus-2", 1.0, duration_sec=400.0, timing_field="trial"),
        ]
        with patch.object(
            Job, "create", _solver_create(tmp_path, c1, {"fallback": trials1}, seen1)
        ):
            v1 = await gate([task1], "docker", None, True, solver=SOLVER, solver_k=6)
        assert not v1[task1]["kept"] and "fast-kill" in v1[task1]["reason"]
        assert len([c for c in seen1 if c.agents[0].name == "terminus-2"]) == 2

        c2 = [_trial(task2, "oracle", 1.0), _trial(task2, "nop", 0.0)]
        seen2 = []
        runs2 = [(1.0, None, 10.0), (1.0, None, 10.0), 0.0, 0.0, 0.0, 0.0]
        with patch.object(
            Job, "create", _solver_create(tmp_path, c2, {"disabled": runs2}, seen2)
        ):
            v2 = await gate(
                [task2],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=6,
                fast_kill_sec=0,
            )
        assert v2[task2]["kept"]
        assert len([c for c in seen2 if c.agents[0].name == "terminus-2"]) == 6

    @pytest.mark.asyncio
    async def test_rejects_invalid_max_pass_rate_and_fast_kill_sec(self, tmp_path):
        task = _task(tmp_path, "t")
        with pytest.raises(ValueError, match="max_pass_rate"):
            await gate([task], "docker", None, True, max_pass_rate=1.5)
        with pytest.raises(ValueError, match="max_pass_rate"):
            await gate([task], "docker", None, True, max_pass_rate=-0.1)
        with pytest.raises(ValueError, match="fast_kill_sec"):
            await gate([task], "docker", None, True, fast_kill_sec=-1)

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
                "task.toml": 'schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"\n',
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
            verdicts = await gate(
                [task], "docker", None, True, solver=SOLVER, require_zero_audit=False
            )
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
    async def test_drops_tasks_without_enough_clean_solver_failures_on_errors_or_missing_runs(
        self, tmp_path
    ):
        partial, errored, short, ok = (
            _task(tmp_path, n) for n in ("partial", "errored", "short", "ok")
        )
        controls = [
            _trial(t, a, r)
            for t in (partial, errored, short, ok)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=3, max_pass_rate=0.34 -> max_passes=1 -> need at least 2 clean failures.
        # partial has 1 pass, 1 failure, 1 error -> cannot guarantee <=1/3 -> drops with error.
        # errored has 3 errors -> drops with error.
        # short has 1 pass, 1 failure, 1 missing -> drops with graded count.
        # ok has 2 clean failures and 1 error -> guaranteed <=1/3 -> kept.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "partial": [1.0, 0.0, (None, "429 rate limited")],
                "errored": [(None, "tmux failed")] * 3,
                "short": [1.0, 0.0, "missing"],
                "ok": [0.0, 0.0, (None, "transient")],
            },
            seen,
        )

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [partial, errored, short, ok],
                "docker",
                None,
                True,
                solver=SOLVER,
                require_zero_audit=False,
            )
        assert verdicts[partial]["reason"].startswith("solver raised: 429 rate limited")
        assert verdicts[errored]["reason"].startswith("solver raised: tmux failed")
        assert verdicts[short]["reason"].startswith("solver graded only 2 of 3 runs")
        assert not partial.exists() and not errored.exists() and not short.exists()
        assert verdicts[ok]["kept"] and verdicts[ok]["rewards"]["solver_passes"] == 0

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
        queues = {"easy": [1.0, 1.0, 1.0], "hard": [0.0, 0.0, 0.0]}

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
                        verifier_result=NS(rewards={"reward": queues[t.path.name].pop(0)}),
                        exception_info=None,
                    )
                    for t in config.tasks
                ]
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [easy, hard], "docker", None, True, solver=solver, require_zero_audit=False
            )
        assert verdicts[easy]["reason"].startswith(
            "too easy: pkg.mod:CustomSolver m passed 2 of 2 runs (max 1 of 3;"
        )
        record = json.loads((hard / "generation.json").read_text())
        assert record["solver"]["agent"] == "pkg.mod:CustomSolver"


class TestSolverTrialMetrics:
    @pytest.mark.asyncio
    async def test_records_wall_time_shell_time_and_tokens_from_agy_log(self, tmp_path):
        task = _task(tmp_path, "one-pass")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        # Round 1: clean pass with agy.txt showing 1136s wall, 42.5s shell (ignoring update_steps),
        # and full token usage in result event -> one-pass solve immediately visible.
        td1 = tmp_path / "trial-r1"
        (td1 / "agent").mkdir(parents=True)
        (td1 / "agent" / "agy.txt").write_text(
            "\n".join(
                [
                    json.dumps({"event": "init", "init": {"model": "gemini-4-neon-xhigh"}}),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 2,
                                "state": "DONE",
                                "step_type": "tool",
                                "tool_name": "run_command",
                                "duration_seconds": 12.25,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 4,
                                "state": "DONE",
                                "step_type": "tool",
                                "tool_name": "update_steps",
                                "duration_seconds": 18.0,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 5,
                                "state": "DONE",
                                "step_type": "tool",
                                "tool_name": "run_command",
                                "duration_seconds": 30.25,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "result",
                            "result": {
                                "status": "SUCCESS",
                                "duration_seconds": 1130.0,
                                "usage": {
                                    "input_tokens": 354916,
                                    "output_tokens": 106359,
                                    "thinking_tokens": 67934,
                                    "cache_read_tokens": 4770640,
                                    "total_tokens": 461275,
                                },
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Round 2: timed-out failure before final result event -> sums step usage and shell_sec.
        td2 = tmp_path / "trial-r2"
        (td2 / "agent").mkdir(parents=True)
        (td2 / "agent" / "agy.txt").write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 1,
                                "state": "DONE",
                                "step_type": "agent_response",
                                "usage": {
                                    "input_tokens": 1000,
                                    "output_tokens": 500,
                                    "thinking_tokens": 400,
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 2,
                                "state": "DONE",
                                "step_type": "tool",
                                "tool_name": "run_command",
                                "duration_seconds": 15.5,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 3,
                                "state": "DONE",
                                "step_type": "agent_response",
                                "usage": {
                                    "input_tokens": 2000,
                                    "output_tokens": 700,
                                    "thinking_tokens": 600,
                                },
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Round 3: plain non-log trial -> records wall time only, omits shell_sec and tokens.
        t1 = _trial(task, "terminus-2", 1.0, trial_dir=td1, duration_sec=1136.4)
        t2 = _trial(task, "terminus-2", 0.0, trial_dir=td2, duration_sec=1800.0)
        t2.exception_info = NS(exception_type="AgentTimeoutError", exception_message="timeout")
        t3 = _trial(task, "terminus-2", 0.0, duration_sec=950.25)

        seen: list = []
        create = _solver_create(tmp_path, controls, {"one-pass": [t1, t2, t3]}, seen)
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, solver=SOLVER, solver_k=3
            )

        assert verdicts[task]["kept"]
        manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
        trials = manifest["solver_trials"]
        assert len(trials) == 3
        assert verdicts[task]["solver_trials"] == trials

        assert trials[0]["round"] == 1
        assert trials[0]["reward"] == 1.0
        assert trials[0]["agent_wall_sec"] == 1136.4
        assert trials[0]["shell_sec"] == 42.5
        assert trials[0]["tokens"] == {
            "input": 354916,
            "output": 106359,
            "thinking": 67934,
            "cache_read": 4770640,
            "total": 461275,
        }

        assert trials[1]["round"] == 2
        assert trials[1]["exception_type"] == "AgentTimeoutError"
        assert trials[1]["agent_wall_sec"] == 1800.0
        assert trials[1]["shell_sec"] == 15.5
        assert trials[1]["tokens"] == {"input": 3000, "output": 1200, "thinking": 1000}

        assert trials[2]["round"] == 3
        assert trials[2]["agent_wall_sec"] == 950.25
        assert "shell_sec" not in trials[2]
        assert "tokens" not in trials[2]

    @pytest.mark.asyncio
    async def test_extracts_tokens_from_agent_result_trajectory_and_claude_log(self, tmp_path):
        task = _task(tmp_path, "multi-src")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        # Round 1: Harbor agent_result provides tokens directly.
        t1 = _trial(task, "terminus-2", 1.0, duration_sec=400.0)
        t1.agent_result = NS(n_input_tokens=12000, n_output_tokens=3400, n_cache_tokens=5000)

        # Round 2: ATIF trajectory.json provides final_metrics tokens.
        td2 = tmp_path / "traj-r2"
        (td2 / "agent").mkdir(parents=True)
        (td2 / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "final_metrics": {
                        "total_prompt_tokens": 8000,
                        "total_completion_tokens": 2100,
                        "total_cached_tokens": 1500,
                    }
                }
            ),
            encoding="utf-8",
        )
        t2 = _trial(task, "terminus-2", 0.0, trial_dir=td2, duration_sec=700.0)

        # Round 3: claude-code.txt result JSON line provides usage tokens.
        td3 = tmp_path / "claude-r3"
        (td3 / "agent").mkdir(parents=True)
        (td3 / "agent" / "claude-code.txt").write_text(
            "non-json banner\n"
            + json.dumps(
                {
                    "type": "result",
                    "usage": {
                        "input_tokens": 9000,
                        "output_tokens": 2500,
                        "cache_read_input_tokens": 4000,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        t3 = _trial(task, "terminus-2", 0.0, trial_dir=td3, duration_sec=800.0)

        create = _solver_create(tmp_path, controls, {"multi-src": [t1, t2, t3]}, [])
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, solver=SOLVER, solver_k=3
            )
        assert verdicts[task]["kept"]
        trials = json.loads((task / "generation.json").read_text())["solver_trials"]
        assert trials[0]["tokens"] == {"input": 12000, "output": 3400, "cache_read": 5000}
        assert trials[1]["tokens"] == {"input": 8000, "output": 2100, "cache_read": 1500}
        assert trials[2]["tokens"] == {"input": 9000, "output": 2500, "cache_read": 4000}

    @pytest.mark.asyncio
    async def test_fast_kill_drop_verdict_and_ledger_preserve_solver_trials(self, tmp_path):
        from touchstone.ledger import open_ledger

        dud = _task(tmp_path, "fast-dud")
        hard = _task(tmp_path, "kept-hard", **{"instruction.md": "different task"})
        controls = [
            _trial(t, a, r)
            for t in (dud, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        td = tmp_path / "dud-r1"
        (td / "agent").mkdir(parents=True)
        (td / "agent" / "agy.txt").write_text(
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_name": "run_command",
                        "duration_seconds": 19.0,
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "event": "result",
                    "result": {
                        "duration_seconds": 600.0,
                        "usage": {"output_tokens": 50000, "thinking_tokens": 45000},
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dud_r1 = _trial(dud, "terminus-2", 1.0, trial_dir=td, duration_sec=600.0)
        dud_r2 = _trial(dud, "terminus-2", 1.0, duration_sec=500.0)
        hard_runs = [
            _trial(hard, "terminus-2", 1.0, trial_dir=td, duration_sec=1600.0),
            _trial(hard, "terminus-2", 0.0, duration_sec=1700.0),
            _trial(hard, "terminus-2", 0.0, duration_sec=1800.0),
        ]

        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        try:
            create = _solver_create(
                tmp_path, controls, {"fast-dud": [dud_r1, dud_r2], "kept-hard": hard_runs}, []
            )
            with patch.object(Job, "create", create):
                v1 = await gate(
                    [dud, hard],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    solver=SOLVER,
                    solver_k=3,
                    keep_on_drop=True,
                    ledger=ledger,
                )
            assert not v1[dud]["kept"]
            assert v1[dud]["solver_trials"][0]["agent_wall_sec"] == 600.0
            assert v1[dud]["solver_trials"][0]["shell_sec"] == 19.0
            assert v1[dud]["solver_trials"][0]["tokens"]["thinking"] == 45000

            # Second gate hits ledger and restores solver_trials into generation.json.
            no_harbor = AsyncMock(side_effect=AssertionError("must hit ledger"))
            with patch.object(Job, "create", no_harbor):
                v2 = await gate(
                    [hard],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    solver=SOLVER,
                    solver_k=3,
                    ledger=ledger,
                )
            assert v2[hard]["kept"] and v2[hard]["ledger_hit"]
            assert v2[hard]["solver_trials"][0]["shell_sec"] == 19.0
            manifest = json.loads((hard / "generation.json").read_text())
            assert manifest["solver_trials"][0]["agent_wall_sec"] == 1600.0
            assert manifest["solver_trials"][0]["tokens"]["output"] == 50000
        finally:
            ledger.close()

    def test_harness_trial_rewards_exposes_all_numeric_keys_and_fails_closed_on_errors(
        self, tmp_path
    ):
        from touchstone.gate.solver import solver_graded_metrics, solver_graded_reward
        from touchstone.harness import Runs, _trial_reward, trial_key, trial_rewards

        task = _task(tmp_path, "multi-metric")
        clean = _trial(
            task,
            "claude-code",
            None,
            rewards={
                "reward": 0,
                "completed": 1,
                "cheated": 1,
                "score": 0.75,
                "flag": True,
                "note": "ignored",
                "bad_nan": float("nan"),
                "bad_inf": float("inf"),
            },
        )
        assert trial_rewards(clean) == {
            "reward": 0.0,
            "completed": 1.0,
            "cheated": 1.0,
            "score": 0.75,
        }
        assert _trial_reward(clean) == 0.0
        assert solver_graded_reward(clean) == 0.0
        assert solver_graded_metrics(clean) == {
            "reward": 0.0,
            "completed": 1.0,
            "cheated": 1.0,
            "score": 0.75,
        }
        runs = Runs.of(NS(trial_results=[clean]))
        key = trial_key(clean)
        assert runs.rewards[key] == [0.0]
        assert runs.metrics[key] == [
            {"reward": 0.0, "completed": 1.0, "cheated": 1.0, "score": 0.75}
        ]

        # Missing "reward" key: trial_rewards keeps numeric keys, solver_graded_* is empty.
        no_reward_key = _trial(task, "claude-code", None, rewards={"completed": 1, "cheated": 0})
        assert trial_rewards(no_reward_key) == {"completed": 1.0, "cheated": 0.0}
        assert _trial_reward(no_reward_key) is None
        assert solver_graded_reward(no_reward_key) is None
        assert solver_graded_metrics(no_reward_key) == {}

        # Missing verifier_result -> empty.
        unverified = _trial(task, "claude-code", None)
        assert trial_rewards(unverified) == {}
        assert _trial_reward(unverified) is None

        # Broken artifact capture fails closed for metrics too.
        td_bad = tmp_path / "broken-cap"
        (td_bad / "artifacts").mkdir(parents=True)
        (td_bad / "artifacts" / "manifest.json").write_text(
            json.dumps([{"source": "/app", "type": "directory", "status": "failed"}]),
            encoding="utf-8",
        )
        broken = _trial(
            task,
            "claude-code",
            None,
            trial_dir=td_bad,
            rewards={"reward": 0.0, "completed": 1.0, "cheated": 1.0},
        )
        assert solver_graded_reward(broken) is None
        assert solver_graded_metrics(broken) == {}

        # Valid AgentTimeoutError still exposes graded metrics.
        timed_out = _trial(
            task,
            "claude-code",
            None,
            rewards={"reward": 0.0, "completed": 0.0, "cheated": 1.0},
        )
        timed_out.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="timeout"
        )
        assert solver_graded_reward(timed_out) == 0.0
        assert solver_graded_metrics(timed_out) == {
            "reward": 0.0,
            "completed": 0.0,
            "cheated": 1.0,
        }

    def test_extracts_shell_duration_and_step_counts_from_atif_trajectories(self, tmp_path):
        from touchstone.gate.solver import trial_record

        task = _task(tmp_path, "atif")
        job_dir = tmp_path / "jobs" / "j1"

        # 1. Claude Code ATIF trajectory: Bash + Read in observation.results[].extra,
        #    with agent_result already supplying tokens (trajectory must still be parsed!).
        td_claude = tmp_path / "claude-trial"
        (td_claude / "agent").mkdir(parents=True)
        (td_claude / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.7",
                    "steps": [
                        {"step_id": 1, "source": "user", "message": "solve it"},
                        {
                            "step_id": 2,
                            "source": "agent",
                            "message": "running tests",
                            "tool_calls": [
                                {
                                    "tool_call_id": "toolu_1",
                                    "function_name": "Bash",
                                    "arguments": {"command": "pytest"},
                                },
                                {
                                    "tool_call_id": "toolu_2",
                                    "function_name": "Read",
                                    "arguments": {"file_path": "/app/main.py"},
                                },
                            ],
                            "observation": {
                                "results": [
                                    {
                                        "source_call_id": "toolu_1",
                                        "content": "ok",
                                        "extra": {
                                            "tool_result_metadata": {
                                                "tool_use_result": {"durationMs": 2350}
                                            }
                                        },
                                    },
                                    {
                                        "source_call_id": "toolu_2",
                                        "content": "code",
                                        "extra": {
                                            "tool_result_metadata": {
                                                "tool_use_result": {"durationMs": 500}
                                            }
                                        },
                                    },
                                ]
                            },
                        },
                        {"step_id": 3, "source": "agent", "message": "done"},
                    ],
                    "final_metrics": {
                        "total_prompt_tokens": 999,
                        "total_completion_tokens": 111,
                        "total_steps": 3,
                    },
                }
            ),
            encoding="utf-8",
        )
        t_claude = _trial(
            task,
            "claude-code",
            None,
            trial_dir=td_claude,
            duration_sec=180.0,
            rewards={"reward": 1.0, "completed": 1.0, "cheated": 0.0},
        )
        t_claude.agent_result = NS(n_input_tokens=15000, n_output_tokens=3000, n_cache_tokens=4000)
        rec_c, ref_c = trial_record(t_claude, 1, job_dir)
        assert rec_c["shell_sec"] == 2.35
        assert rec_c["steps"] == 3
        assert rec_c["shell_calls"] == 1
        assert rec_c["build_test_cycles"] == 1
        assert rec_c["tokens"] == {"input": 15000, "output": 3000, "cache_read": 4000}
        assert rec_c["metrics"] == {"reward": 1.0, "completed": 1.0, "cheated": 0.0}
        assert ref_c["trial_uri"] == td_claude.as_uri()
        assert ref_c["trial_dir"] == str(td_claude)

        # 2. Codex ATIF trajectory: bundled tool_call_details + single-call tool_metadata +
        #    copied context skipped + per-step metrics summed when final_metrics absent.
        td_codex = tmp_path / "codex-trial"
        (td_codex / "agent").mkdir(parents=True)
        (td_codex / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.6",
                    "steps": [
                        {"step_id": 1, "source": "user", "message": "fix"},
                        {
                            "step_id": 2,
                            "source": "agent",
                            "message": "",
                            "is_copied_context": True,
                            "tool_calls": [
                                {
                                    "tool_call_id": "copied_1",
                                    "function_name": "shell_command",
                                    "arguments": {"command": "echo old"},
                                }
                            ],
                            "extra": {"tool_metadata": {"duration_seconds": 99.0}},
                            "metrics": {"prompt_tokens": 5000, "completion_tokens": 500},
                        },
                        {
                            "step_id": 3,
                            "source": "agent",
                            "message": "",
                            "tool_calls": [
                                {
                                    "tool_call_id": "call_1",
                                    "function_name": "shell_command",
                                    "arguments": {"command": "cargo test"},
                                },
                                {
                                    "tool_call_id": "call_2",
                                    "function_name": "apply_patch",
                                    "arguments": {},
                                },
                                {
                                    "tool_call_id": "call_3",
                                    "function_name": "exec_command",
                                    "arguments": {"cmd": "ls"},
                                },
                            ],
                            "extra": {
                                "tool_call_details": {
                                    "call_1": {
                                        "metadata": {"exit_code": 0, "duration_seconds": 4.2}
                                    },
                                    "call_2": {"metadata": {"duration_seconds": 0.5}},
                                    "call_3": {
                                        "metadata": {"exit_code": 0, "duration_seconds": 0.8}
                                    },
                                }
                            },
                            "metrics": {
                                "prompt_tokens": 2000,
                                "completion_tokens": 400,
                                "cached_tokens": 100,
                            },
                        },
                        {
                            "step_id": 4,
                            "source": "agent",
                            "message": "",
                            "tool_calls": [
                                {
                                    "tool_call_id": "call_4",
                                    "function_name": "shell",
                                    "arguments": {"command": ["ls"]},
                                }
                            ],
                            "extra": {"tool_metadata": {"exit_code": 0, "duration_seconds": 1.25}},
                            "metrics": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 300,
                                "cached_tokens": 50,
                            },
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        t_codex = _trial(task, "codex", 0.0, trial_dir=td_codex, duration_sec=240.0)
        rec_x, _ = trial_record(t_codex, 2, job_dir)
        assert rec_x["shell_sec"] == 6.25
        assert rec_x["steps"] == 4
        assert rec_x["shell_calls"] == 3
        assert rec_x["build_test_cycles"] == 1
        assert rec_x["tokens"] == {"input": 3000, "output": 700, "cache_read": 150}

        # 3. Terminus-2 ATIF trajectory: bash_command arguments.duration, mark_task_complete
        #    excluded, no final_metrics.total_steps, wall_sec derived from step timestamps.
        td_t2 = tmp_path / "terminus-trial"
        (td_t2 / "agent").mkdir(parents=True)
        (td_t2 / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.6",
                    "steps": [
                        {
                            "step_id": 1,
                            "timestamp": "2026-12-08T12:00:00Z",
                            "source": "user",
                            "message": "begin",
                        },
                        {
                            "step_id": 2,
                            "timestamp": "2026-12-08T12:03:00Z",
                            "source": "agent",
                            "message": "run commands",
                            "tool_calls": [
                                {
                                    "tool_call_id": "call_1_1",
                                    "function_name": "bash_command",
                                    "arguments": {"keystrokes": "ls\n", "duration": 1.0},
                                },
                                {
                                    "tool_call_id": "call_1_2",
                                    "function_name": "bash_command",
                                    "arguments": {"keystrokes": "pytest\n", "duration": 4.5},
                                },
                            ],
                        },
                        {
                            "step_id": 3,
                            "timestamp": "2026-12-08T12:05:30Z",
                            "source": "agent",
                            "message": "finish",
                            "tool_calls": [
                                {
                                    "tool_call_id": "call_2_task_complete",
                                    "function_name": "mark_task_complete",
                                    "arguments": {},
                                }
                            ],
                        },
                    ],
                    "final_metrics": {
                        "total_prompt_tokens": 5000,
                        "total_completion_tokens": 900,
                        "total_cached_tokens": 0,
                    },
                }
            ),
            encoding="utf-8",
        )
        t_t2 = _trial(task, "terminus-2", 1.0, trial_dir=td_t2)
        rec_t2, _ = trial_record(t_t2, 3, job_dir)
        assert rec_t2["agent_wall_sec"] == 330.0
        assert rec_t2["shell_sec"] == 5.5
        assert rec_t2["steps"] == 3
        assert rec_t2["shell_calls"] == 2
        assert rec_t2["tokens"] == {"input": 5000, "output": 900, "cache_read": 0}

    def test_atif_zero_shell_vs_unmeasured_shell_and_agy_step_counts(self, tmp_path):
        from touchstone.gate.solver import trial_record

        task = _task(tmp_path, "edge-tel")
        job_dir = tmp_path / "jobs" / "j2"

        # Zero shell calls in non-empty trajectory -> shell_sec == 0.0, shell_calls == 0.
        td_zero = tmp_path / "zero-shell"
        (td_zero / "agent").mkdir(parents=True)
        (td_zero / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {"step_id": 1, "source": "user", "message": "hi"},
                        {"step_id": 2, "source": "agent", "message": "done"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        rec_zero, _ = trial_record(_trial(task, "claude-code", 0.0, trial_dir=td_zero), 1, job_dir)
        assert rec_zero["steps"] == 2
        assert rec_zero["shell_calls"] == 0
        assert rec_zero["build_test_cycles"] == 0
        assert rec_zero["shell_sec"] == 0.0

        # Shell calls present without duration metadata -> shell_sec omitted (never falsely 0.0).
        td_nodur = tmp_path / "unmeasured-shell"
        (td_nodur / "agent").mkdir(parents=True)
        (td_nodur / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {"step_id": 1, "source": "user", "message": "hi"},
                        {
                            "step_id": 2,
                            "source": "agent",
                            "message": "run",
                            "tool_calls": [
                                {
                                    "tool_call_id": "c1",
                                    "function_name": "Bash",
                                    "arguments": {"command": "make", "timeout": 120},
                                }
                            ],
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        rec_nd, _ = trial_record(_trial(task, "claude-code", 0.0, trial_dir=td_nodur), 2, job_dir)
        assert rec_nd["steps"] == 2
        assert rec_nd["shell_calls"] == 1
        assert rec_nd["build_test_cycles"] == 1
        assert "shell_sec" not in rec_nd

        # final_metrics.extra.shell_sec fallback when per-tool durations are absent.
        td_extra = tmp_path / "extra-shell"
        (td_extra / "agent").mkdir(parents=True)
        (td_extra / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {"step_id": 1, "source": "agent", "message": "run", "tool_calls": [
                            {"tool_call_id": "c1", "function_name": "Bash", "arguments": {}}
                        ]}
                    ],
                    "final_metrics": {"extra": {"shell_sec": 12.75}},
                }
            ),
            encoding="utf-8",
        )
        rec_ex, _ = trial_record(_trial(task, "claude-code", 0.0, trial_dir=td_extra), 3, job_dir)
        assert rec_ex["shell_sec"] == 12.75

        # agy.txt records steps and shell_calls and takes priority over trajectory.json.
        td_agy = tmp_path / "agy-and-traj"
        (td_agy / "agent").mkdir(parents=True)
        (td_agy / "agent" / "agy.txt").write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 1,
                                "state": "DONE",
                                "step_type": "tool",
                                "tool_name": "run_command",
                                "duration_seconds": 7.5,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "event": "step_update",
                            "step_update": {
                                "step_index": 2,
                                "state": "DONE",
                                "step_type": "agent_response",
                            },
                        }
                    ),
                    json.dumps({"event": "result", "result": {"duration_seconds": 90.0}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (td_agy / "agent" / "trajectory.json").write_text("{corrupt", encoding="utf-8")
        rec_agy, ref_agy = trial_record(_trial(task, "agy-host", 1.0, trial_dir=td_agy), 4, job_dir)
        assert rec_agy["steps"] == 2
        assert rec_agy["shell_calls"] == 1
        assert "build_test_cycles" not in rec_agy
        assert rec_agy["shell_sec"] == 7.5
        assert rec_agy["agent_wall_sec"] == 90.0
        assert ref_agy["trial_dir"] == str(td_agy)

        # Nonexistent trial_dir preserves trial_uri on ref without setting trial_dir.
        _, ref_missing = trial_record(_trial(task, "terminus-2", 0.0), 5, job_dir)
        assert ref_missing["trial_uri"].startswith("file://")
        assert "trial_dir" not in ref_missing


class TestArtifactCaptureIntegrity:
    def _write_manifest(self, trial_dir, payload):
        art_dir = trial_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        text = payload if isinstance(payload, str) else json.dumps(payload)
        (art_dir / "manifest.json").write_text(text, encoding="utf-8")

    @pytest.mark.parametrize(
        "manifest,expected_substr",
        [
            (
                [
                    {
                        "source": "/logs/artifacts",
                        "destination": "artifacts/logs/artifacts",
                        "type": "directory",
                        "status": "empty",
                        "service": None,
                    },
                    {
                        "source": "/tmp/state.json",
                        "destination": "artifacts/tmp/state.json",
                        "type": "file",
                        "status": "failed",
                        "service": "svc",
                    },
                ],
                "/tmp/state.json (service=svc): status='failed'",
            ),
            (
                [{"source": "/app", "type": "directory", "status": "skipped", "service": None}],
                "/app: status='skipped'",
            ),
            (
                [{"source": "/app", "type": "directory", "status": "empty", "service": None}],
                "/app: status='empty'",
            ),
            (
                {"entries": [{"source": "/app", "status": "failed"}]},
                "/app: status='failed'",
            ),
            (
                {"source": "/app", "status": "failed"},
                "/app: status='failed'",
            ),
            ("{not valid json", "unreadable artifacts/manifest.json"),
            ({"unexpected": True}, "invalid artifacts/manifest.json"),
            (["not-an-object"], "invalid artifacts/manifest.json"),
        ],
    )
    def test_broken_manifest_returns_error_and_ungraded_none_even_with_reward_zero(
        self, tmp_path, manifest, expected_substr
    ):
        from touchstone.gate.solver import solver_graded_reward, solver_trial_error

        task = _task(tmp_path, "cap-fail")
        td = tmp_path / "trial-broken"
        self._write_manifest(td, manifest)
        trial = _trial(task, "terminus-2", 0.0, trial_dir=td)
        err = solver_trial_error(trial)
        assert err is not None and expected_substr in err
        assert solver_graded_reward(trial) is None

        # Even a valid timeout cannot launder a broken artifact capture into reward 0.
        timed_out = _trial(task, "terminus-2", 0.0, trial_dir=td)
        timed_out.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="timed out"
        )
        assert solver_trial_error(timed_out) is not None
        assert solver_graded_reward(timed_out) is None

    @pytest.mark.parametrize("conv_status", ["ok", "empty", "failed"])
    def test_clean_declared_artifacts_pass_despite_implicit_convention_dir_status(
        self, tmp_path, conv_status
    ):
        from touchstone.gate.solver import solver_graded_reward, solver_trial_error

        task = _task(tmp_path, "cap-ok")
        td = tmp_path / f"trial-{conv_status}"
        # Harbor's implicit /logs/artifacts is "empty" on default Docker and "failed" when
        # --profile realism hides /logs/artifacts; real declared artifacts are "ok".
        self._write_manifest(
            td,
            [
                {
                    "source": "/logs/artifacts",
                    "destination": "artifacts/logs/artifacts",
                    "type": "directory",
                    "status": conv_status,
                    "service": None,
                },
                {
                    "source": "/app",
                    "destination": "artifacts/app",
                    "type": "directory",
                    "status": "ok",
                    "service": None,
                },
            ],
        )
        trial = _trial(task, "terminus-2", 0.0, trial_dir=td)
        assert solver_trial_error(trial) is None
        assert solver_graded_reward(trial) == 0.0

    @pytest.mark.asyncio
    async def test_gate_fails_closed_when_round1_capture_fails_with_reward_zero(self, tmp_path):
        task = _task(tmp_path, "laundered-zero")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        td = tmp_path / "broken-r1"
        self._write_manifest(
            td,
            [{"source": "/tmp/state.json", "service": "svc", "type": "file", "status": "failed"}],
        )
        broken = _trial(task, "terminus-2", 0.0, trial_dir=td, duration_sec=600.0)
        create = _solver_create(tmp_path, controls, {"laundered-zero": [broken]}, [])
        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*artifact capture failed"),
        ):
            await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                require_zero_audit=False,
            )

    @pytest.mark.asyncio
    async def test_gate_drops_partial_broken_capture_and_records_capture_error(self, tmp_path):
        task = _task(tmp_path, "partial-cap")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        td_ok = tmp_path / "ok-r2"
        self._write_manifest(td_ok, [{"source": "/app", "type": "directory", "status": "ok"}])
        td_bad = tmp_path / "bad-r3"
        self._write_manifest(
            td_bad, [{"source": "/app", "type": "directory", "status": "failed"}]
        )
        t1 = _trial(task, "terminus-2", 1.0, trial_dir=td_ok, duration_sec=600.0)
        t2 = _trial(task, "terminus-2", 0.0, trial_dir=td_ok, duration_sec=700.0)
        t3 = _trial(task, "terminus-2", 0.0, trial_dir=td_bad, duration_sec=800.0)
        create = _solver_create(tmp_path, controls, {"partial-cap": [t1, t2, t3]}, [])
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                keep_on_drop=True,
                require_zero_audit=False,
            )
        assert not verdicts[task]["kept"]
        assert (
            "solver raised: artifact capture failed: /app: status='failed'"
            in verdicts[task]["reason"]
        )
        assert verdicts[task]["solver_trials"][2]["reward"] is None
        assert "artifact capture failed" in verdicts[task]["solver_trials"][2]["capture_error"]

    @pytest.mark.asyncio
    async def test_safety_refusal_is_void_and_never_counts_as_failure(self, tmp_path):
        from touchstone.conditions import TargetSpec
        from touchstone.gate.solver import solver_graded_reward, solver_trial_error
        from touchstone.harness import Harness
        from touchstone.modes.solver import evaluate_targets

        task = _task(tmp_path, "refused-task")
        refusal = _trial(task, "terminus-2", 0.0, duration_sec=120.0)
        refusal.exception_info = NS(
            exception_type="AgentSafetyRefusalError",
            exception_message="model refused safety policy",
        )
        assert solver_trial_error(refusal) == "model refused safety policy"
        assert solver_graded_reward(refusal) is None

        # Single-solver gate: 1 pass + 2 refusals must fail closed instead of keeping as 1/3 hard.
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        t_pass = _trial(task, "terminus-2", 1.0, duration_sec=600.0)
        r2 = _trial(task, "terminus-2", 0.0, duration_sec=100.0)
        r2.exception_info = NS(
            exception_type="AgentSafetyRefusalError",
            exception_message="policy refusal",
        )
        r3 = _trial(task, "terminus-2", 0.0, duration_sec=100.0)
        r3.exception_info = NS(
            exception_type="AgentSafetyRefusalError",
            exception_message="policy refusal",
        )
        create = _solver_create(tmp_path, controls, {"refused-task": [t_pass, r2, r3]}, [])
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                keep_on_drop=True,
                require_zero_audit=False,
            )
        assert not verdicts[task]["kept"]
        assert "solver raised: policy refusal" in verdicts[task]["reason"]

        # Multi-model evaluate_targets (without triage): 1 pass + 2 refusals must error, not 1/3!
        async def create_multi(config):
            return NS(
                job_dir=tmp_path / "jobs" / "multi-refuse",
                run=AsyncMock(return_value=NS(trial_results=[t_pass, r2, r3])),
            )

        spec = TargetSpec("a", "terminus-2", "test-model")
        harness = Harness("docker", tmp_path / "jobs", True, concurrent=1)
        with patch.object(Job, "create", create_multi):
            outcomes = await evaluate_targets(task, (spec,), {"a": 3}, harness)
        assert outcomes["a"].error
        assert "policy refusal" in outcomes["a"].error
        assert outcomes["a"].stats is not None
        assert outcomes["a"].stats.graded == 1
        assert outcomes["a"].stats.failures == 0
