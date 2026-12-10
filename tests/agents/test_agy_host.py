"""Unit tests for the host-side Antigravity agent (`agy-host`) and CLI/generator aliases."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from harbor.agents.factory import AgentFactory
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.job import Job
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.single_step import SingleStepTrial
from typer.testing import CliRunner

from touchstone.agents import agent_config, agy_host
from touchstone.agents.agy_host import (
    DEFAULT_MODEL,
    DEFAULT_PRINT_TIMEOUT_SEC,
    AgyHost,
    AgyHostContaminationError,
)
from touchstone.author import author
from touchstone.cli import app
from touchstone.gate import gate
from touchstone.survey import survey


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _install_fake_docker(bin_dir: Path, container_id: str = "abc123def456") -> Path:
    record = bin_dir / "docker_args.json"
    _write_exec(
        bin_dir / "docker",
        f"""
import json, sys
from pathlib import Path
Path({str(record)!r}).write_text(json.dumps(sys.argv[1:]))
print({container_id!r})
""",
    )
    return record


def _install_fake_agy(
    bin_dir: Path,
    *,
    stdout: str = "solved inside container\n",
    stderr: str = "agy stderr line\n",
    exit_code: int = 0,
    extra_py: str = "",
) -> Path:
    record = bin_dir / "agy_call.json"
    _write_exec(
        bin_dir / "agy",
        f"""
import json, os, sys
from pathlib import Path
cwd = Path.cwd()
entries_on_start = sorted(p.name for p in cwd.iterdir())
Path({str(record)!r}).write_text(json.dumps({{
    "argv": sys.argv[1:],
    "cwd": str(cwd),
    "entries_on_start": entries_on_start,
}}))
{extra_py}
sys.stdout.write({stdout!r})
sys.stderr.write({stderr!r})
sys.exit({exit_code})
""",
    )
    return record


def _make_fake_env(
    task_root: Path,
    *,
    session_id: str = "MyTask__1234__env",
    task_toml: str | None = None,
    trial_dir: Path | None = None,
    trial_config: dict | None = None,
) -> NS:
    env_dir = task_root / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    if task_toml is not None:
        (task_root / "task.toml").write_text(task_toml, encoding="utf-8")
    trial_paths = None
    if trial_dir is not None:
        trial_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = trial_dir / "config.json"
        if trial_config is not None:
            cfg_path.write_text(json.dumps(trial_config), encoding="utf-8")
        trial_paths = NS(config_path=cfg_path)
    return NS(
        session_id=session_id,
        environment_dir=env_dir,
        trial_paths=trial_paths,
    )


def _prepend_path(monkeypatch: pytest.MonkeyPatch, bin_dir: Path) -> None:
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")


def _flag_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class TestAgyHostRun:
    @pytest.mark.asyncio
    async def test_prompt_scratch_cwd_default_model_and_log_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        docker_rec = _install_fake_docker(bin_dir, "deadbeef9999")
        agy_rec = _install_fake_agy(
            bin_dir, stdout="done stdout\n", stderr="trace stderr\n"
        )
        _prepend_path(monkeypatch, bin_dir)

        task_root = tmp_path / "secret-task-dir"
        logs_dir = tmp_path / "trial" / "agent"
        env = _make_fake_env(task_root, session_id="Smoke_Task__abc__env")
        agent = AgyHost(logs_dir=logs_dir)

        assert agent.name() == "agy-host"
        assert agent.model_name == DEFAULT_MODEL == "gemini-4-neon-xhigh"
        assert agent.to_agent_info().name == "agy-host"
        assert await agent.setup(env) is None

        await agent.run("Sum /data/nums.txt into /data/sum.txt.", env, AgentContext())

        docker_args = json.loads(docker_rec.read_text())
        assert docker_args == [
            "ps",
            "-q",
            "--filter",
            "label=com.docker.compose.project=smoke_task__abc__env",
            "--filter",
            "label=com.docker.compose.service=main",
        ]

        call = json.loads(agy_rec.read_text())
        argv = call["argv"]
        assert agy_host.SKIP_PERMISSIONS in argv
        assert argv[argv.index("--output-format") + 1] == "stream-json"
        assert _flag_value(argv, "--model") == DEFAULT_MODEL
        assert _flag_value(argv, "--print-timeout") == f"{DEFAULT_PRINT_TIMEOUT_SEC}s"

        prompt = _flag_value(argv, "-p")
        assert "deadbeef9999" in prompt
        assert "docker exec -i deadbeef9999 bash -lc" in prompt
        assert "docker cp" in prompt
        assert "Sum /data/nums.txt into /data/sum.txt." in prompt
        assert str(task_root) not in prompt
        assert str(task_root.resolve()) not in prompt
        assert str(logs_dir) not in prompt

        cwd = Path(call["cwd"]).resolve()
        assert cwd.parent == logs_dir.resolve()
        assert call["entries_on_start"] == []

        log_text = (logs_dir / "agy.txt").read_text(encoding="utf-8")
        assert "done stdout" in log_text
        assert "trace stderr" in log_text

    @pytest.mark.asyncio
    async def test_realism_uses_neutral_scratch_dir_outside_logs_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir, "deadbeef9999")
        agy_rec = _install_fake_agy(bin_dir)
        _prepend_path(monkeypatch, bin_dir)

        task_root = tmp_path / "secret-task-dir"
        logs_dir = tmp_path / "jobs" / "2026-trial" / "secret-task__1" / "agent"
        env = _make_fake_env(task_root, session_id="ws-1234567890ab")
        agent = AgyHost(logs_dir=logs_dir, realism=True)
        await agent.run("Fix /app/main.py.", env, AgentContext())

        call = json.loads(agy_rec.read_text())
        cwd = Path(call["cwd"])
        assert cwd.name.startswith("ws-work-")
        assert logs_dir.resolve() not in cwd.resolve().parents
        assert "secret-task" not in str(cwd)
        assert "jobs" not in cwd.name
        assert call["entries_on_start"] == []
        # Temp scratch directory is cleaned up after the run.
        assert not cwd.exists()

    @pytest.mark.asyncio
    async def test_respects_explicit_model_and_harbor_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        agy_rec = _install_fake_agy(bin_dir)
        _prepend_path(monkeypatch, bin_dir)

        task_root = tmp_path / "timed-task"
        trial_dir = tmp_path / "trial"
        logs_dir = trial_dir / "agent"
        env = _make_fake_env(
            task_root,
            task_toml='schema_version = "1.4"\n[agent]\ntimeout_sec = 600.0\n',
            trial_dir=trial_dir,
            trial_config={
                "agent": {"max_timeout_sec": 300.0},
                "agent_timeout_multiplier": 0.5,
            },
        )
        agent = AgyHost(logs_dir=logs_dir, model_name="gemini-4-neon-low")
        await agent.run("Do the task.", env, AgentContext())

        argv = json.loads(agy_rec.read_text())["argv"]
        assert _flag_value(argv, "--model") == "gemini-4-neon-low"
        assert _flag_value(argv, "--print-timeout") == "150s"

    @pytest.mark.asyncio
    async def test_reads_task_toml_agent_timeout_without_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        agy_rec = _install_fake_agy(bin_dir)
        _prepend_path(monkeypatch, bin_dir)

        env = _make_fake_env(
            tmp_path / "t",
            task_toml='schema_version = "1.4"\n[agent]\ntimeout_sec = 420.0\n',
        )
        agent = AgyHost(logs_dir=tmp_path / "logs")
        await agent.run("Do it.", env, AgentContext())

        argv = json.loads(agy_rec.read_text())["argv"]
        assert _flag_value(argv, "--print-timeout") == "420s"

    @pytest.mark.asyncio
    async def test_nonzero_exit_saves_log_and_raises_harbor_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        _install_fake_agy(
            bin_dir, stdout="partial output\n", stderr="boom error\n", exit_code=2
        )
        _prepend_path(monkeypatch, bin_dir)

        logs_dir = tmp_path / "logs"
        env = _make_fake_env(tmp_path / "task")
        agent = AgyHost(logs_dir=logs_dir)

        with pytest.raises(NonZeroAgentExitCodeError, match="code 2.*boom error"):
            await agent.run("Solve it.", env, AgentContext())

        saved = (logs_dir / "agy.txt").read_text(encoding="utf-8")
        assert "partial output" in saved
        assert "boom error" in saved

    @pytest.mark.asyncio
    async def test_terminates_agy_subprocess_when_cancelled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        pid_file = tmp_path / "agy.pid"
        _install_fake_agy(
            bin_dir,
            extra_py=(
                f"import time; Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                "time.sleep(30)"
            ),
        )
        _prepend_path(monkeypatch, bin_dir)

        agent = AgyHost(logs_dir=tmp_path / "logs")
        env = _make_fake_env(tmp_path / "task")
        task = asyncio.create_task(agent.run("Wait.", env, AgentContext()))
        for _ in range(100):
            if pid_file.is_file():
                break
            await asyncio.sleep(0.02)
        assert pid_file.is_file()
        pid = int(pid_file.read_text())

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


class TestAgyHostContamination:
    @pytest.mark.asyncio
    async def test_raises_contamination_when_output_mentions_task_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        task_root = tmp_path / "my-task"
        _install_fake_agy(
            bin_dir, stdout=f"checked {task_root}/solution/solve.sh\n", exit_code=0
        )
        _prepend_path(monkeypatch, bin_dir)

        logs_dir = tmp_path / "logs"
        agent = AgyHost(logs_dir=logs_dir)
        with pytest.raises(AgyHostContaminationError, match="forbidden host path"):
            await agent.run("Solve.", _make_fake_env(task_root), AgentContext())
        assert (logs_dir / "agy.txt").is_file()

    @pytest.mark.asyncio
    async def test_raises_contamination_on_a_silent_tool_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The stream-json log carries tool arguments, so a read of the tests on the
        # host counts even when the final answer never mentions it.
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        task_root = tmp_path / "my-task"
        event = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "tool_name": "read_file",
                    "tool_info": {"parameters": {"Path": f"{task_root}/tests/test.sh"}},
                },
            }
        )
        result = json.dumps({"event": "result", "result": {"response": "done"}})
        _install_fake_agy(bin_dir, stdout=f"{event}\n{result}\n", exit_code=0)
        _prepend_path(monkeypatch, bin_dir)
        agent = AgyHost(logs_dir=tmp_path / "logs")
        with pytest.raises(AgyHostContaminationError):
            await agent.run("Solve.", _make_fake_env(task_root), AgentContext())

    @pytest.mark.asyncio
    async def test_raises_contamination_on_twin_tmp_parent_or_symlink_alias(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        _prepend_path(monkeypatch, bin_dir)

        twin_parent = tmp_path / "wrong-ab12cd"
        twin_root = twin_parent / "my-task"
        _install_fake_agy(bin_dir, stdout=f"ls {twin_parent}\n")
        agent = AgyHost(logs_dir=tmp_path / "logs-twin")
        with pytest.raises(AgyHostContaminationError):
            await agent.run("Solve.", _make_fake_env(twin_root), AgentContext())

        triage_parent = tmp_path / "triage-ab12cd"
        triage_root = triage_parent / "triage-my-task"
        _install_fake_agy(bin_dir, stdout=f"cat {triage_parent}/context.json\n")
        agent_triage = AgyHost(logs_dir=tmp_path / "logs-triage")
        with pytest.raises(AgyHostContaminationError):
            await agent_triage.run("Triage.", _make_fake_env(triage_root), AgentContext())

        harden_parent = tmp_path / "harden-ab12cd"
        harden_root = harden_parent / "shop-1"
        _install_fake_agy(bin_dir, stdout=f"ls {harden_parent}\n")
        agent_harden = AgyHost(logs_dir=tmp_path / "logs-harden")
        with pytest.raises(AgyHostContaminationError):
            await agent_harden.run("Harden.", _make_fake_env(harden_root), AgentContext())

        real_root = tmp_path / "real-task"
        (real_root / "environment").mkdir(parents=True)
        link_root = tmp_path / "link-task"
        link_root.symlink_to(real_root)
        _install_fake_agy(bin_dir, stdout=f"read {real_root.resolve()}/tests/test.sh\n")
        agent2 = AgyHost(logs_dir=tmp_path / "logs-link")
        with pytest.raises(AgyHostContaminationError):
            await agent2.run("Solve.", _make_fake_env(link_root), AgentContext())

    @pytest.mark.asyncio
    async def test_no_false_positive_for_sibling_prefix_or_scratch_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        task_root = tmp_path / "foo"
        logs_dir = tmp_path / "foo-jobs" / "trial" / "agent"
        _install_fake_agy(
            bin_dir,
            stdout=f"working in {logs_dir}/scratch-123\n",
        )
        _prepend_path(monkeypatch, bin_dir)

        agent = AgyHost(logs_dir=logs_dir)
        await agent.run("Solve.", _make_fake_env(task_root), AgentContext())

    @pytest.mark.asyncio
    async def test_contamination_is_ungraded_in_harbor_trial_and_solver_filter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _install_fake_docker(bin_dir)
        task_dir = tmp_path / "smoke-task"
        for rel, text in {
            "instruction.md": "Write 42 to /tmp/ans.txt.",
            "task.toml": 'schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"\n',
            "environment/Dockerfile": "FROM python:3.13\n",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
            "solution/solve.sh": "echo 42 > /tmp/ans.txt\n",
        }.items():
            (task_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (task_dir / rel).write_text(text, encoding="utf-8")

        _install_fake_agy(bin_dir, stdout=f"peeked at {task_dir}/solution/solve.sh\n")
        _prepend_path(monkeypatch, bin_dir)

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
                return ExecResult(return_code=0, stdout="", stderr="")

            async def upload_file(self, source_path, target_path):
                pass

            async def upload_dir(self, source_dir, target_path):
                pass

            async def download_file(self, source_path, target_path):
                pass

            async def download_dir(self, source_dir, target_dir):
                pass

            async def is_dir(self, path):
                return False

            async def is_file(self, path):
                return False

        solver = agent_config("agy-host", "gemini-4-neon-low")
        tc = TrialConfig(
            task=TaskConfig(path=task_dir),
            trials_dir=tmp_path / "trials",
            agent=solver,
        )
        dl = TaskDownloadResult(
            id=tc.task.get_task_id(), path=task_dir, download_time_sec=0.0, cached=True
        )
        with patch(
            "harbor.trial.trial.EnvironmentFactory.create_environment_from_config",
            side_effect=lambda **kw: FakeEnv(
                environment_dir=kw["environment_dir"],
                environment_name=kw["environment_name"],
                session_id=kw["session_id"],
                trial_paths=kw["trial_paths"],
                task_env_config=kw["task_env_config"],
            ),
        ):
            trial = await SingleStepTrial(
                tc, _task=Task(task_dir), _task_download_result=dl
            ).run()

        assert trial.verifier_result is None
        assert trial.exception_info is not None
        assert trial.exception_info.exception_type == "AgyHostContaminationError"

        controls = [
            NS(
                task_name=task_dir.name,
                trial_name=f"{task_dir.name}__{a}",
                trial_uri="file:///nonexistent",
                config=NS(task=NS(path=task_dir), agent=NS(name=a)),
                verifier_result=NS(rewards={"reward": r}),
                exception_info=None,
            )
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [trial] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*forbidden host path"),
        ):
            await gate(
                [task_dir], "docker", None, True, attempts=1, solver=solver, solver_k=1
            )


class TestAgentAliases:
    def test_agent_config_resolves_agy_host_and_keeps_builtin_agents(self) -> None:
        host_cfg = agent_config("agy-host", "gemini-4-neon-xhigh")
        assert host_cfg == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name="gemini-4-neon-xhigh",
        )
        assert host_cfg.name is None
        assert AgentFactory.get_agent_class_from_config(host_cfg) is AgyHost

        builtin_cfg = agent_config("claude-code", "claude-opus")
        assert builtin_cfg == AgentConfig(name="claude-code", model_name="claude-opus")
        assert builtin_cfg.import_path is None

    @pytest.mark.asyncio
    async def test_survey_and_author_resolve_agy_host_and_builtin_agents(
        self, tmp_path: Path
    ) -> None:
        env = tmp_path / "shop" / "environment"
        env.mkdir(parents=True)
        (env / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")

        seen: list[AgentConfig] = []

        async def create(config):
            seen.append(config.agents[0])
            job_dir = tmp_path / "jobs" / f"j-{len(seen)}"
            trial = NS(
                task_name="shop-1",
                trial_name="shop-1__t",
                trial_uri="file:///nonexistent",
                config=NS(
                    task=NS(path=config.tasks[0].path),
                    agent=NS(name=config.agents[0].name),
                ),
                verifier_result=NS(rewards={"reward": 1.0}),
                exception_info=None,
            )
            out = job_dir / trial.trial_name / "artifacts" / "out"
            out.mkdir(parents=True)
            (out / "survey.json").write_text(
                json.dumps(
                    {
                        "shape": "code",
                        "internals": [],
                        "jobs": [
                            {"name": f"j-{i}", "description": f"do {i}"} for i in range(5)
                        ],
                    }
                )
            )
            return NS(
                job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[trial]))
            )

        with patch.object(Job, "create", create):
            await survey(
                tmp_path / "shop",
                "agy-host",
                "gemini-4-neon-xhigh",
                None,
                "docker",
                tmp_path / "jobs",
                True,
            )
            await author(
                tmp_path / "shop",
                "agy-host",
                "gemini-4-neon-xhigh",
                None,
                ["Assigned job: a"],
                "docker",
                tmp_path / "jobs",
                True,
            )
            await author(
                tmp_path / "shop",
                "claude-code",
                "claude-opus",
                None,
                ["Assigned job: a"],
                "docker",
                tmp_path / "jobs",
                True,
            )

        assert seen == [
            AgentConfig(
                import_path="touchstone.agents.agy_host:AgyHost",
                model_name="gemini-4-neon-xhigh",
            ),
            AgentConfig(
                import_path="touchstone.agents.agy_host:AgyHost",
                model_name="gemini-4-neon-xhigh",
            ),
            AgentConfig(name="claude-code", model_name="claude-opus"),
        ]

    def test_cli_gate_and_generate_resolve_agy_host_solver_alias(
        self, tmp_path: Path
    ) -> None:
        task = tmp_path / "t"
        task.mkdir()
        fake_gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake_gate):
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "agy-host",
                    "--solver-model",
                    "gemini-4-neon-low",
                    "--solver-k",
                    "1",
                ],
            )
            explicit = fake_gate.call_args.kwargs["solver"]
            r2 = CliRunner().invoke(
                app, ["gate", str(task), "--solver-agent", "agy-host"]
            )
            default_model = fake_gate.call_args.kwargs["solver"]
        assert r1.exit_code == 0, r1.output
        assert r2.exit_code == 0, r2.output
        assert explicit == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name="gemini-4-neon-low",
        )
        assert default_model == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name=None,
        )

    def test_cli_generate_wires_agy_host_for_phases_and_solver(
        self, tmp_path: Path
    ) -> None:
        env = tmp_path / "shop" / "environment"
        env.mkdir(parents=True)
        (env / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")
        task = tmp_path / "out" / "job-0"
        for rel, text in {
            "instruction.md": "do it",
            "task.toml": (
                'schema_version = "1.4"\nartifacts = ["/app"]\n'
                "metadata = { expert_time_estimate_hours = 2 }\n"
            ),
            "environment/Dockerfile": "FROM python:3.13\n",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
            "solution/solve.sh": "true\n",
            "solution/wrong.sh": "true\n",
        }.items():
            (task / rel).parent.mkdir(parents=True, exist_ok=True)
            (task / rel).write_text(text, encoding="utf-8")
        plan = {
            "shape": "code",
            "internals": [],
            "jobs": [{"name": f"job-{i}", "description": f"d {i}"} for i in range(5)],
        }
        survey = AsyncMock(return_value=(plan, tmp_path / "s"))
        author = AsyncMock(return_value=([task], tmp_path / "a"))
        gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", survey),
            patch("touchstone.author.author", author),
            patch("touchstone.gate.gate", gate),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(tmp_path / "shop"),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "agy-host",
                    "-m",
                    "gemini-4-neon-xhigh",
                    "-n",
                    "1",
                    "--solver-agent",
                    "agy-host",
                    "--solver-model",
                    "gemini-4-neon-xhigh",
                ],
            )
        assert res.exit_code == 0, res.output
        assert survey.call_args.args[1:3] == ("agy-host", "gemini-4-neon-xhigh")
        assert author.call_args.args[1:3] == ("agy-host", "gemini-4-neon-xhigh")
        assert gate.call_args.args[7] == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name="gemini-4-neon-xhigh",
        )

    def test_agent_config_resolves_module_colon_class_import_paths(self) -> None:
        custom = agent_config("my_pkg.custom:MyAgent", "my-model")
        assert custom == AgentConfig(
            import_path="my_pkg.custom:MyAgent",
            model_name="my-model",
        )
        assert custom.name is None

        direct_host = agent_config("touchstone.agents.agy_host:AgyHost")
        assert direct_host == AgentConfig(
            import_path="touchstone.agents.agy_host:AgyHost",
            model_name=None,
        )
        assert AgentFactory.get_agent_class_from_config(direct_host) is AgyHost

    @pytest.mark.asyncio
    async def test_survey_and_author_accept_module_colon_class_agents(
        self, tmp_path: Path
    ) -> None:
        env = tmp_path / "shop" / "environment"
        env.mkdir(parents=True)
        (env / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")

        seen: list[AgentConfig] = []

        async def create(config):
            seen.append(config.agents[0])
            job_dir = tmp_path / "jobs" / f"j-{len(seen)}"
            trial = NS(
                task_name="shop-1",
                trial_name="shop-1__t",
                trial_uri="file:///nonexistent",
                config=NS(
                    task=NS(path=config.tasks[0].path),
                    agent=NS(name=config.agents[0].name),
                ),
                verifier_result=NS(rewards={"reward": 1.0}),
                exception_info=None,
            )
            out = job_dir / trial.trial_name / "artifacts" / "out"
            out.mkdir(parents=True)
            (out / "survey.json").write_text(
                json.dumps(
                    {
                        "shape": "code",
                        "internals": [],
                        "jobs": [
                            {"name": f"j-{i}", "description": f"do {i}"} for i in range(5)
                        ],
                    }
                )
            )
            return NS(
                job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[trial]))
            )

        with patch.object(Job, "create", create):
            await survey(
                tmp_path / "shop",
                "pkg.agents:SurveyBot",
                "m-survey",
                None,
                "docker",
                tmp_path / "jobs",
                True,
            )
            await author(
                tmp_path / "shop",
                "pkg.agents:AuthorBot",
                "m-author",
                None,
                ["Assigned job: a"],
                "docker",
                tmp_path / "jobs",
                True,
            )

        assert seen == [
            AgentConfig(import_path="pkg.agents:SurveyBot", model_name="m-survey"),
            AgentConfig(import_path="pkg.agents:AuthorBot", model_name="m-author"),
        ]

    def test_cli_gate_and_generate_accept_module_colon_class_agents(
        self, tmp_path: Path
    ) -> None:
        task = tmp_path / "t"
        task.mkdir()
        fake_gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake_gate):
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "pkg.solvers:FastSolver",
                    "--solver-model",
                    "m-1",
                ],
            )
            with_model = fake_gate.call_args.kwargs["solver"]
            r2 = CliRunner().invoke(
                app, ["gate", str(task), "--solver-agent", "pkg.solvers:FastSolver"]
            )
            without_model = fake_gate.call_args.kwargs["solver"]
        assert r1.exit_code == 0, r1.output
        assert r2.exit_code == 0, r2.output
        assert with_model == AgentConfig(
            import_path="pkg.solvers:FastSolver", model_name="m-1"
        )
        assert without_model == AgentConfig(
            import_path="pkg.solvers:FastSolver", model_name=None
        )

        env = tmp_path / "shop" / "environment"
        env.mkdir(parents=True)
        (env / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")
        authored = tmp_path / "out" / "job-0"
        for rel, text in {
            "instruction.md": "do it",
            "task.toml": (
                'schema_version = "1.4"\nartifacts = ["/app"]\n'
                "metadata = { expert_time_estimate_hours = 2 }\n"
            ),
            "environment/Dockerfile": "FROM python:3.13\n",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
            "solution/solve.sh": "true\n",
            "solution/wrong.sh": "true\n",
        }.items():
            (authored / rel).parent.mkdir(parents=True, exist_ok=True)
            (authored / rel).write_text(text, encoding="utf-8")
        plan = {
            "shape": "code",
            "internals": [],
            "jobs": [{"name": f"job-{i}", "description": f"d {i}"} for i in range(5)],
        }
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([authored], tmp_path / "a"))
        gate_mock = AsyncMock(return_value={authored: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
            patch("touchstone.gate.gate", gate_mock),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(tmp_path / "shop"),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "pkg.agents:CustomAuthor",
                    "-m",
                    "m-author",
                    "-n",
                    "1",
                    "--solver-agent",
                    "pkg.agents:CustomSolver",
                    "--solver-model",
                    "m-solver",
                ],
            )
        assert res.exit_code == 0, res.output
        assert survey_mock.call_args.args[1:3] == ("pkg.agents:CustomAuthor", "m-author")
        assert author_mock.call_args.args[1:3] == ("pkg.agents:CustomAuthor", "m-author")
        assert gate_mock.call_args.args[7] == AgentConfig(
            import_path="pkg.agents:CustomSolver", model_name="m-solver"
        )

    def test_agent_config_supports_kwargs_override_timeout_and_option_validation(self) -> None:
        from touchstone.agents import validate_agent_options

        cfg = agent_config(
            "codex",
            "openai/gpt-6.2",
            kwargs={"reasoning_effort": "xhigh"},
            override_timeout_sec=7200,
        )
        assert cfg == AgentConfig(
            name="codex",
            model_name="openai/gpt-6.2",
            kwargs={"reasoning_effort": "xhigh"},
            override_timeout_sec=7200.0,
        )
        validate_agent_options(cfg)

        agy_cfg = agent_config("agy-host", kwargs={"timeout_sec": 300}, override_timeout_sec=900)
        assert agy_cfg.kwargs == {"timeout_sec": 300}
        assert agy_cfg.override_timeout_sec == 900.0
        validate_agent_options(agy_cfg)

        with pytest.raises(ValueError, match="Unknown option"):
            validate_agent_options(agent_config("agy-host", kwargs={"bogus": 1}))
        with pytest.raises(ValueError, match="reasoning_effort"):
            validate_agent_options(agent_config("agy-host", kwargs={"reasoning_effort": "xhigh"}))

        for bad_timeout in (0, -10, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="positive finite"):
                agent_config("claude-code", "m", override_timeout_sec=bad_timeout)  # type: ignore[arg-type]
