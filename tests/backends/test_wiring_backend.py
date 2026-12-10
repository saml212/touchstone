"""Tests for backend wiring into Harness, stages, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _survey_json, _task, _trial
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from typer.testing import CliRunner

from touchstone.author import author
from touchstone.backends import HarborBackend, LocalBackend
from touchstone.backends.base import CommandResult
from touchstone.cli import app
from touchstone.gate import gate
from touchstone.harness import Harness
from touchstone.survey import check_survey, survey


class _RecordingBackend:
    """In-memory Backend that records every JobConfig without touching Job.create."""

    def __init__(
        self,
        name: str = "fake",
        *,
        arch_str: str = "linux/amd64",
        preflight_exc: BaseException | None = None,
        handler=None,
    ) -> None:
        self.name = name
        self._arch = arch_str
        self._preflight_exc = preflight_exc
        self._handler = handler
        self.preflight_calls = 0
        self.configs: list[JobConfig] = []

    def arch(self) -> str:
        return self._arch

    def preflight(self) -> None:
        self.preflight_calls += 1
        if self._preflight_exc is not None:
            raise self._preflight_exc

    async def run(self, config: JobConfig):
        self.configs.append(config)
        if self._handler is not None:
            return self._handler(config)
        return Path(config.jobs_dir) / config.job_name, NS(trial_results=[])


class TestHarnessBackend:
    @pytest.mark.asyncio
    async def test_harness_routes_survey_author_and_gate_through_active_backend(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        task = _task(tmp_path, "demo")
        seen_phases: list[str] = []

        def handle(config: JobConfig):
            job_dir = Path(config.jobs_dir) / config.job_name
            agent = config.agents[0].name
            task_path = config.tasks[0].path
            assert task_path is not None
            if len(config.agents) == 2:
                seen_phases.append("gate-controls")
                trials = [
                    _trial(task_path, "oracle", 1.0),
                    _trial(task_path, "nop", 0.0),
                ] * config.n_samples
                return job_dir, NS(trial_results=trials)
            if agent == "oracle":
                seen_phases.append("gate-probe")
                return job_dir, NS(
                    trial_results=[_trial(task_path, "oracle", 0.0)] * config.n_samples
                )
            trial = _trial(task_path, agent or "a", 1.0)
            out = job_dir / trial.trial_name / "artifacts" / "out"
            out.mkdir(parents=True, exist_ok=True)
            if task_path.parent.name.startswith("survey-"):
                seen_phases.append("survey")
                (out / "survey.json").write_text(_survey_json(shape="code"))
            else:
                seen_phases.append("author")
            return job_dir, NS(trial_results=[trial])

        backend = _RecordingBackend(name="ssh:worker-1", handler=handle)
        with patch(
            "harbor.job.Job.create",
            AsyncMock(side_effect=AssertionError("Job.create must not be called directly")),
        ):
            plan, _ = await survey(
                env, "claude-code", None, None, "docker", tmp_path / "jobs", True, backend=backend
            )
            assert plan["shape"] == "code"
            await author(
                env,
                "claude-code",
                None,
                None,
                ["Assigned job: a"],
                "docker",
                tmp_path / "jobs",
                True,
                backend=backend,
            )
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, attempts=1, backend=backend
            )
        assert verdicts[task]["kept"] is True
        assert seen_phases == ["survey", "author", "gate-controls", "gate-probe"]
        assert len(backend.configs) == 4

    def test_harness_resolves_backend_from_env_type_when_backend_omitted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        assert isinstance(Harness("docker", None, True).active_backend(), LocalBackend)
        podman = Harness(EnvironmentType.PODMAN, None, True).active_backend()
        assert isinstance(podman, HarborBackend)
        assert podman.env_type == EnvironmentType.PODMAN


class TestCliBackendSelectionAndPreflight:
    def test_backend_flag_overrides_env_and_toml_on_gate_survey_generate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "touchstone.toml").write_text('[backend]\nactive = "ssh"\n')
        monkeypatch.setenv("TOUCHSTONE_BACKEND", "ec2")

        chosen: list[str | None] = []
        fake_backend = _RecordingBackend(name="custom")

        def spy_load(name=None, **kwargs):
            chosen.append(name)
            return fake_backend

        task = _task(tmp_path, "t")
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        authored = _task(
            tmp_path / "authored",
            "job-0",
            **{
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                ),
            },
        )
        gate_mock = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([authored], tmp_path / "a"))

        with (
            patch("touchstone.cli.common.load_backend", side_effect=spy_load),
            patch("touchstone.gate.gate", gate_mock),
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
        ):
            r_gate = CliRunner().invoke(
                app, ["gate", str(task), "--backend", "local", "--no-solver"]
            )
            r_survey = CliRunner().invoke(
                app,
                [
                    "survey",
                    "-e",
                    str(env),
                    "-a",
                    "claude-code",
                    "-o",
                    str(tmp_path / "s.json"),
                    "--backend",
                    "local",
                ],
            )
            r_gen = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "-n",
                    "1",
                    "--backend",
                    "local",
                    "--no-solver",
                ],
            )
        assert r_gate.exit_code == 0, r_gate.output
        assert r_survey.exit_code == 0, r_survey.output
        assert r_gen.exit_code == 0, r_gen.output
        assert chosen == ["local", "local", "local"]
        # Preflight ran exactly once per CLI invocation (3 commands total).
        assert fake_backend.preflight_calls == 3
        assert gate_mock.call_args.kwargs["backend"] is fake_backend
        assert survey_mock.call_args.kwargs["backend"] is fake_backend
        assert author_mock.call_args.kwargs["backend"] is fake_backend

    def test_env_type_maps_onto_backend_and_rejects_simultaneous_backend_flag(
        self, tmp_path: Path
    ) -> None:
        task = _task(tmp_path, "t")
        seen: list[str | None] = []
        fake_backend = _RecordingBackend(name="podman")

        def spy_load(name=None, **kwargs):
            seen.append(name)
            return fake_backend

        gate_mock = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.cli.common.load_backend", side_effect=spy_load),
            patch("touchstone.gate.gate", gate_mock),
        ):
            r_docker = CliRunner().invoke(
                app, ["gate", str(task), "--env-type", "docker", "--no-solver"]
            )
            r_podman = CliRunner().invoke(
                app, ["gate", str(task), "--env-type", "podman", "--no-solver"]
            )
            r_both = CliRunner().invoke(
                app,
                ["gate", str(task), "--backend", "local", "--env-type", "docker", "--no-solver"],
            )
        assert r_docker.exit_code == 0, r_docker.output
        assert r_podman.exit_code == 0, r_podman.output
        assert seen == ["local", "podman"]
        assert r_both.exit_code == 1
        assert "not both" in r_both.output

    @pytest.mark.parametrize(
        "exc",
        [
            RuntimeError("Docker daemon unreachable"),
            SystemExit("Harbor preflight aborted"),
        ],
    )
    def test_preflight_failure_is_clean_exit_1_across_generate_gate_survey(
        self, tmp_path: Path, exc: BaseException
    ) -> None:
        task = _task(tmp_path, "t")
        env = _env(tmp_path)
        broken = _RecordingBackend(name="broken", preflight_exc=exc)

        with patch("touchstone.cli.common.load_backend", return_value=broken):
            for argv in (
                ["gate", str(task), "--no-solver"],
                ["survey", "-e", str(env), "-a", "claude-code"],
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "--no-solver",
                ],
            ):
                res = CliRunner().invoke(app, argv)
                assert res.exit_code == 1, (argv, res.output)
                assert "Error:" in res.output, (argv, res.output)
                assert str(exc) in res.output, (argv, res.output)
                assert "Traceback" not in res.output, (argv, res.output)
                assert res.exception is None or isinstance(res.exception, SystemExit)

    def test_local_docker_daemon_error_surfaces_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = _task(tmp_path, "t")
        monkeypatch.setattr(
            "touchstone.backends.local.run_subprocess",
            lambda *a, **kw: CommandResult(1, stderr="Cannot connect to the Docker daemon"),
        )
        res = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
        assert res.exit_code == 1
        assert "Local Docker daemon is not usable" in res.output
        assert "Traceback" not in res.output

    def test_inspect_never_loads_backend_or_runs_preflight(self, tmp_path: Path) -> None:
        task = _task(tmp_path, "offline")
        with patch(
            "touchstone.cli.common.load_backend",
            side_effect=AssertionError("inspect must never touch backends"),
        ):
            res = CliRunner().invoke(app, ["inspect", str(task)])
        assert res.exit_code == 0, res.output

    @pytest.mark.parametrize("cmd", ["generate", "gate", "survey"])
    def test_help_documents_backend_and_env_type_relationship(self, cmd: str) -> None:
        res = CliRunner().invoke(app, [cmd, "--help"])
        assert res.exit_code == 0
        assert "--backend" in res.output
        assert "--env-type" in res.output
        assert "alias" in res.output.lower()
