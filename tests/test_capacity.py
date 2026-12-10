"""Unit tests for touchstone.capacity: sizing, disk floor, limits, and live control file."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
from fakes import _env, _survey_json, _task, _trial
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig

from touchstone import capacity
from touchstone.backends import CommandResult, HarborBackend, LocalBackend, RemoteSSHBackend
from touchstone.conditions import Condition, parse_targets
from touchstone.harness import Harness
from touchstone.modes import EngineOptions, run_engine
from touchstone.modes.pool import SlotPool
from touchstone.survey import check_survey


def _runner(stdout: str = "", returncode: int = 0) -> Any:
    calls: list[list[str]] = []

    def _run(
        cmd: list[str],
        *,
        stdin: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        calls.append(list(cmd))
        return CommandResult(returncode=returncode, stdout=stdout)

    _run.calls = calls  # type: ignore[attr-defined]
    return _run


class _CustomUnknownBackend:
    name = "custom-unknown"

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config: Any) -> Any:
        raise NotImplementedError


class TestConcurrencyParsingAndLimits:
    def test_parse_concurrent(self) -> None:
        assert capacity.parse_concurrent(None) == (4, False)
        assert capacity.parse_concurrent("auto") == ("auto", False)
        assert capacity.parse_concurrent("AUTO") == ("auto", False)
        assert capacity.parse_concurrent("8") == (8, True)
        assert capacity.parse_concurrent("4") == (4, True)
        assert capacity.parse_concurrent(6) == (6, True)
        for bad in ("0", "-2", "abc", "1.5", "", 0, -1, True):
            with pytest.raises(ValueError):
                capacity.parse_concurrent(bad)  # type: ignore[arg-type]

    def test_parse_agent_limits_and_aliases(self) -> None:
        limits = capacity.parse_agent_limits([
            "claude-code=2",
            "codex:openai/gpt-5=1",
            "terminus-2:ollama/llama3:8b=3",
            "touchstone.agents.agy_host:AgyHost=1",
            "my.pkg:CustomAgent:m1=2",
        ])
        assert [(x.agent, x.model, x.limit) for x in limits] == [
            ("claude-code", None, 2),
            ("codex", "openai/gpt-5", 1),
            ("terminus-2", "ollama/llama3:8b", 3),
            ("agy-host", None, 1),
            ("my.pkg:CustomAgent", "m1", 2),
        ]

    def test_parse_agent_limits_rejects_bad_and_duplicates(self) -> None:
        for bad in ("claude-code", "=2", "claude-code=", "claude-code=0", "claude-code=-1",
                    "claude-code=abc", "claude-code:=2", ":model=2"):
            with pytest.raises(ValueError):
                capacity.parse_agent_limit(bad)
        with pytest.raises(ValueError, match="Duplicate"):
            capacity.parse_agent_limits(["agy-host=1", "touchstone.agents.agy_host:AgyHost=2"])


class TestDefaultAndAutoSizing:
    def test_default_stays_4_on_large_local_docker_without_raising(self, tmp_path: Path) -> None:
        # 16 CPUs, 64 GiB RAM -> holds 16, but default NEVER exceeds 4 unasked.
        mem_bytes = 64 * 1024 * 1024 * 1024
        backend = LocalBackend(runner=_runner(f"16 {mem_bytes}\n"))
        decision = capacity.resolve_concurrency(4, backend=backend, jobs_dir=tmp_path)
        assert decision.concurrent == 4
        assert decision.mode == "default"
        assert decision.message is None

    def test_default_lowers_on_small_local_docker_with_one_line_message(
        self, tmp_path: Path
    ) -> None:
        # 2 CPUs, 8 GiB RAM -> only holds 2.
        mem_bytes = 8 * 1024 * 1024 * 1024
        backend = LocalBackend(runner=_runner(f"2 {mem_bytes}\n"))
        decision = capacity.resolve_concurrency(4, backend=backend, jobs_dir=tmp_path)
        assert decision.concurrent == 2
        assert decision.mode == "default"
        assert decision.message is not None
        assert "\n" not in decision.message
        assert "lowered from default 4" in decision.message
        assert "2 CPUs" in decision.message

        # 8 CPUs, 4 GiB RAM -> memory limits to 2.
        small_mem = 4 * 1024 * 1024 * 1024
        mem_backend = LocalBackend(runner=_runner(f"8 {small_mem}\n"))
        mem_decision = capacity.resolve_concurrency(4, backend=mem_backend, jobs_dir=tmp_path)
        assert mem_decision.concurrent == 2
        assert mem_decision.message is not None and "4.0 GiB RAM" in mem_decision.message

    def test_default_keeps_4_on_undetectable_remote_and_cloud(self, tmp_path: Path) -> None:
        # Undetectable local Docker (command failed or non-numeric output).
        fail_local = LocalBackend(runner=_runner("", returncode=1))
        assert capacity.resolve_concurrency(4, backend=fail_local).concurrent == 4
        assert capacity.resolve_concurrency(4, backend=fail_local).message is None

        # Remote SSH backend keeps 4 without even probing SSH.
        ssh_spy = _runner("DOCKER=2 4294967296\n")
        ssh_backend = RemoteSSHBackend({"host": "dev-box"}, runner=ssh_spy)
        ssh_dec = capacity.resolve_concurrency(4, backend=ssh_backend)
        assert ssh_dec.concurrent == 4 and ssh_dec.message is None
        assert ssh_spy.calls == []

        # Cloud HarborBackend keeps 4.
        ec2 = HarborBackend(
            EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-123"}
        )
        ec2_dec = capacity.resolve_concurrency(4, backend=ec2)
        assert ec2_dec.concurrent == 4 and ec2_dec.message is None

        # Unknown backend keeps 4.
        unk_dec = capacity.resolve_concurrency(4, backend=_CustomUnknownBackend())
        assert unk_dec.concurrent == 4 and unk_dec.message is None

    def test_explicit_number_always_wins_even_on_small_local_docker(self) -> None:
        small_mem = 2 * 1024 * 1024 * 1024
        backend = LocalBackend(runner=_runner(f"1 {small_mem}\n"))
        dec4 = capacity.resolve_concurrency(4, backend=backend, explicit=True)
        assert dec4.concurrent == 4 and dec4.mode == "explicit" and dec4.message is None
        dec8 = capacity.resolve_concurrency(8, backend=backend, explicit=False)
        assert dec8.concurrent == 8 and dec8.mode == "explicit" and dec8.message is None

    def test_auto_sizes_from_local_docker_daemon_limits(self, tmp_path: Path) -> None:
        # Large daemon: 16 CPUs, 24 GiB RAM -> min(16, 12) = 12.
        mem_24g = 24 * 1024 * 1024 * 1024
        large = LocalBackend(runner=_runner(f"16 {mem_24g}\n"))
        dec_large = capacity.resolve_concurrency("auto", backend=large, jobs_dir=tmp_path)
        assert dec_large.concurrent == 12
        assert dec_large.mode == "auto"
        assert dec_large.message is not None
        assert "Concurrency: 12" in dec_large.message
        assert "16 CPUs" in dec_large.message and "24.0 GiB RAM" in dec_large.message

        # Small daemon: 2 CPUs, 2 GiB RAM -> min(2, 1) = 1.
        mem_2g = 2 * 1024 * 1024 * 1024
        small = LocalBackend(runner=_runner(f"2 {mem_2g}\n"))
        dec_small = capacity.resolve_concurrency("auto", backend=small, jobs_dir=tmp_path)
        assert dec_small.concurrent == 1
        assert dec_small.message is not None and "Concurrency: 1" in dec_small.message

    def test_auto_sizes_from_ssh_remote_docker_daemon(self) -> None:
        mem_32g = 32 * 1024 * 1024 * 1024
        ssh_spy = _runner(f"DOCKER=10 {mem_32g}\nDISK=104857600\n")
        ssh_backend = RemoteSSHBackend(
            {"host": "worker-1", "docker_host": "unix:///run/docker.sock"}, runner=ssh_spy
        )
        dec = capacity.resolve_concurrency("auto", backend=ssh_backend)
        assert dec.concurrent == 10
        assert dec.mode == "auto"
        assert dec.message is not None
        assert "ssh:worker-1 Docker" in dec.message
        assert "10 CPUs" in dec.message
        assert any("DOCKER_HOST=" in arg for arg in ssh_spy.calls[0])

    def test_auto_uses_fixed_values_for_cloud_types_and_falls_back_on_unknown(self) -> None:
        ec2_eph = HarborBackend(
            EnvironmentType.EC2, {"region": "us-west-2", "ami_id": "ami-123"}
        )
        dec_ec2 = capacity.resolve_concurrency("auto", backend=ec2_eph)
        assert dec_ec2.concurrent == capacity.CLOUD_AUTO_CONCURRENT["ec2"]
        assert dec_ec2.message is not None and "ec2" in dec_ec2.message

        ec2_attach = HarborBackend(
            EnvironmentType.EC2,
            {"region": "us-west-2", "launch_mode": "attach", "instance_id": "i-123"},
        )
        dec_attach = capacity.resolve_concurrency("auto", backend=ec2_attach)
        assert dec_attach.concurrent == 1
        assert dec_attach.message is not None and "attach" in dec_attach.message

        modal = HarborBackend(EnvironmentType.MODAL)
        dec_modal = capacity.resolve_concurrency("auto", backend=modal)
        assert dec_modal.concurrent == capacity.CLOUD_AUTO_CONCURRENT["modal"]

        podman = HarborBackend(
            EnvironmentType.PODMAN,
            runner=_runner(f"6 {16 * 1024 * 1024 * 1024}\n"),
        )
        dec_podman = capacity.resolve_concurrency("auto", backend=podman)
        assert dec_podman.concurrent == 6

        unk = _CustomUnknownBackend()
        dec_unk = capacity.resolve_concurrency("auto", backend=unk)
        assert dec_unk.concurrent == 4
        assert dec_unk.message is not None and "default 4" in dec_unk.message

    def test_declared_task_resources_reduce_auto_and_default_sizing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task_dir = tmp_path / "heavy-task"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text(
            "[environment]\ncpus = 4\nmemory_mb = 8192\nstorage_mb = 10240\n",
            encoding="utf-8",
        )
        # 16 CPUs, 64 GiB RAM, 30 GiB free disk (25 GiB above 5 GiB floor -> 2 x 10 GiB).
        monkeypatch.setattr(capacity, "free_disk_mb", lambda _: 30 * 1024)
        mem_64g = 64 * 1024 * 1024 * 1024
        backend = LocalBackend(runner=_runner(f"16 {mem_64g}\n"))

        dec_auto = capacity.resolve_concurrency(
            "auto", backend=backend, jobs_dir=tmp_path, task_paths=[task_dir]
        )
        assert dec_auto.concurrent == 2
        assert dec_auto.message is not None and "4 CPU / 8.0 GiB per trial" in dec_auto.message

        # With plenty of disk, 16 CPUs / 4 = 4, 64 GiB / 8 = 8 -> auto = 4.
        monkeypatch.setattr(capacity, "free_disk_mb", lambda _: 200 * 1024)
        dec_auto2 = capacity.resolve_concurrency(
            "auto", backend=backend, jobs_dir=tmp_path, task_paths=[task_dir]
        )
        assert dec_auto2.concurrent == 4

        # On an 8-CPU machine, 8 / 4 = 2 < default 4 -> default lowers to 2.
        small = LocalBackend(runner=_runner(f"8 {mem_64g}\n"))
        dec_def = capacity.resolve_concurrency(
            4, backend=small, jobs_dir=tmp_path, task_paths=[task_dir]
        )
        assert dec_def.concurrent == 2 and dec_def.message is not None


class TestControlFileAndWatcher:
    def test_parse_set_assignments(self) -> None:
        assert capacity.parse_set_assignments(["n_concurrent=8"]) == {"n_concurrent": 8}
        for bad in ([], ["n_concurrent"], ["unknown=2"], ["n_concurrent=0"], ["n_concurrent=auto"]):
            with pytest.raises(ValueError):
                capacity.parse_set_assignments(bad)
        with pytest.raises(ValueError, match="Duplicate"):
            capacity.parse_set_assignments(["n_concurrent=2", "n_concurrent=4"])

    def test_write_and_read_control_atomic_and_ignores_corrupt(self, tmp_path: Path) -> None:
        run_dir = tmp_path / ".touchstone"
        path = capacity.write_control(run_dir, n_concurrent=6)
        assert path == run_dir / capacity.CONTROL_FILENAME
        data = capacity.read_control(run_dir)
        assert data is not None and data["n_concurrent"] == 6 and data["version"] == 1

        path.write_text("{bad json", encoding="utf-8")
        assert capacity.read_control(run_dir) is None
        path.write_text('{"n_concurrent": 0}', encoding="utf-8")
        assert capacity.read_control(run_dir) is None

    @pytest.mark.asyncio
    async def test_watch_run_control_ignores_stale_and_applies_live_updates(
        self, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "bench"
        run_dir = out_dir / ".touchstone"
        # Pre-existing stale control file from an earlier run must not override startup capacity.
        capacity.write_control(run_dir, n_concurrent=9)

        pool = SlotPool(4)
        events: list[str] = []
        async with capacity.watch_run_control(
            out_dir, pool, poll_sec=0.01, on_event=events.append
        ):
            await asyncio.sleep(0.04)
            assert pool.capacity == 4
            assert events == []

            capacity.write_control(run_dir, n_concurrent=7)
            await asyncio.sleep(0.05)
            assert pool.capacity == 7
            assert events == ["Concurrency resized: 4 -> 7"]

            capacity.write_control(run_dir, n_concurrent=2)
            await asyncio.sleep(0.05)
            assert pool.capacity == 2
            assert events == ["Concurrency resized: 4 -> 7", "Concurrency resized: 7 -> 2"]

            # Corrupt control file does not crash watcher or change capacity.
            (run_dir / capacity.CONTROL_FILENAME).write_text("not-json", encoding="utf-8")
            await asyncio.sleep(0.04)
            assert pool.capacity == 2


class TestDiskFloorEdgeCases:
    @pytest.mark.asyncio
    async def test_disk_gate_continues_when_disk_usage_unavailable(self, tmp_path: Path) -> None:
        messages: list[str] = []
        gate = capacity.DiskGate(
            tmp_path,
            floor_mb=5120,
            poll_sec=0.01,
            on_wait=messages.append,
            free_mb_fn=lambda _: None,
        )
        await gate.wait_if_low()
        assert messages == []
        assert gate.is_waiting is False

    @pytest.mark.asyncio
    async def test_check_disk_floor_reuses_active_gate_and_warns_stderr_standalone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Active gate from SlotPool takes precedence and deduplicates messages.
        free_vals = iter([1000, 1000, 6000])
        messages: list[str] = []
        gate = capacity.DiskGate(
            tmp_path,
            floor_mb=5120,
            poll_sec=0.01,
            on_wait=messages.append,
            free_mb_fn=lambda _: next(free_vals, 6000),
        )
        with capacity.active_disk_gate(gate):
            await capacity.check_disk_floor(tmp_path)
        assert len(messages) == 1

        # Standalone check_disk_floor warns once to stderr when free disk is low.
        capacity._DEFAULT_DISK_GATES.clear()
        standalone_vals = iter([512, 512, 8192])
        monkeypatch.setattr(capacity, "DEFAULT_DISK_POLL_SEC", 0.01)
        monkeypatch.setattr(capacity, "free_disk_mb", lambda _: next(standalone_vals, 8192))
        await capacity.check_disk_floor(tmp_path, floor_mb=2048)
        err = capsys.readouterr().err
        assert err.count("Waiting for free disk") == 1
        capacity._DEFAULT_DISK_GATES.clear()

    def test_ssh_probe_failure_in_auto_falls_back_to_default_with_reason(self) -> None:
        ssh_backend = RemoteSSHBackend({"host": "down-box"}, runner=_runner("", returncode=255))
        dec = capacity.resolve_concurrency("auto", backend=ssh_backend)
        assert dec.concurrent == 4
        assert dec.message is not None and "default 4" in dec.message


def _make_code_task(root: Path, name: str, idx: int) -> Path:
    return _task(
        root,
        name,
        **{
            "instruction.md": f"Solve task {idx} in /app/service.py.",
            "task.toml": (
                'schema_version = "1.4"\n'
                'artifacts = [{ source = "/app" }]\n'
                "metadata = { expert_time_estimate_hours = 2 }\n"
                '[verifier]\nenvironment_mode = "separate"\n'
            ),
        },
    )


class _IntegrationBackend:
    """In-memory backend tracking per-model concurrency and job n_concurrent_trials."""

    def __init__(self, tmp_path: Path, *, solver_delay: float = 0.03, name: str = "fake") -> None:
        self.name = name
        self._tmp = tmp_path
        self._solver_delay = solver_delay
        self.active_by_model: dict[str, int] = {}
        self.max_by_model: dict[str, int] = {}
        self.solver_jobs: list[tuple[str, int]] = []
        self.solver_started = asyncio.Event()
        self.release_first_solver: asyncio.Event | None = None
        self._held_once = False

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config: Any) -> tuple[Path, Any]:
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        if len(config.agents) == 2:
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", 0.0),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)
        agent = config.agents[0]
        if agent.name == "oracle":
            parent = task_path.parent.name
            reward = 1.0 if parent.startswith("alternate-") else 0.0
            trials = [_trial(task_path, "oracle", reward)] * config.n_samples
            return job_dir, NS(trial_results=trials)
        key = f"{agent.name}:{agent.model_name or ''}"
        self.solver_jobs.append((key, config.n_concurrent_trials))
        self.active_by_model[key] = self.active_by_model.get(key, 0) + config.n_concurrent_trials
        self.max_by_model[key] = max(self.max_by_model.get(key, 0), self.active_by_model[key])
        self.solver_started.set()
        try:
            if self.release_first_solver is not None and not self._held_once:
                self._held_once = True
                await self.release_first_solver.wait()
            elif self._solver_delay > 0:
                await asyncio.sleep(self._solver_delay)
            trials = [
                _trial(task_path, agent.name or "solver", 0.0) for _ in range(config.n_samples)
            ]
            return job_dir, NS(trial_results=trials)
        finally:
            self.active_by_model[key] -= config.n_concurrent_trials


class TestEngineAndHarnessCapacityIntegration:
    @pytest.mark.asyncio
    async def test_harness_run_waits_for_disk_floor_and_resumes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        task_dir = _make_code_task(tmp_path / "src", "disk-task", 1)
        free_state = {"mb": 1024}
        capacity._DEFAULT_DISK_GATES.clear()
        monkeypatch.setattr(capacity, "DEFAULT_DISK_POLL_SEC", 0.01)
        monkeypatch.setattr(capacity, "free_disk_mb", lambda _: free_state["mb"])

        ran = asyncio.Event()

        class _FakeBackend:
            name = "fake"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: Any) -> tuple[Path, Any]:
                ran.set()
                return tmp_path / "jobs" / config.job_name, NS(
                    trial_results=[_trial(task_dir, "oracle", 1.0)]
                )

        harness = Harness(
            EnvironmentType.DOCKER, tmp_path / "jobs", quiet=True, backend=_FakeBackend()
        )
        run_task = asyncio.create_task(harness.run([task_dir], [AgentConfig(name="oracle")]))
        await asyncio.sleep(0.05)
        assert not ran.is_set()
        assert capsys.readouterr().err.count("Waiting for free disk") == 1

        free_state["mb"] = 10240
        await asyncio.wait_for(run_task, timeout=1.0)
        assert ran.is_set()
        capacity._DEFAULT_DISK_GATES.clear()

    @pytest.mark.asyncio
    async def test_engine_lowers_default_on_small_local_docker_and_supports_auto(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(
            json.dumps(check_survey(json.loads(_survey_json(shape="code")))), encoding="utf-8"
        )
        targets = parse_targets(["a=codex:openai/gpt-5"])
        cond = Condition.parse("fails(a, 1)", {"a"})
        mem_4g = 4 * 1024 * 1024 * 1024
        small_local = LocalBackend(runner=_runner(f"2 {mem_4g}\n"))
        fake_pipe = _IntegrationBackend(tmp_path, solver_delay=0.0)

        async def _fake_local_run(config: Any) -> tuple[Path, Any]:
            return await fake_pipe.run(config)

        small_local.run = _fake_local_run  # type: ignore[method-assign]
        counter = 0

        async def _fake_author(*args: Any, **kwargs: Any) -> tuple[list[Path], Path]:
            nonlocal counter
            counter += 1
            return [_make_code_task(tmp_path / "authored", f"t-{counter}", counter)], tmp_path / "j"

        events_default: list[str] = []
        opts_default = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-default",
            agent="claude-code",
            targets=targets,
            condition=cond,
            max_kept=1,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=small_local,
            on_event=events_default.append,
        )
        with patch("touchstone.author.author", side_effect=_fake_author):
            summary = await run_engine(opts_default)
        assert summary.added_kept == 1
        assert any("Concurrency: 2 (lowered from default 4" in e for e in events_default)

        events_auto: list[str] = []
        large_local = LocalBackend(runner=_runner(f"12 {32 * 1024 * 1024 * 1024}\n"))
        large_local.run = _fake_local_run  # type: ignore[method-assign]
        opts_auto = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank-auto",
            agent="claude-code",
            targets=targets,
            condition=cond,
            concurrent="auto",
            max_kept=1,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=large_local,
            on_event=events_auto.append,
        )
        with patch("touchstone.author.author", side_effect=_fake_author):
            summary_auto = await run_engine(opts_auto)
        assert summary_auto.added_kept == 1
        assert any("Concurrency: 12 (auto:" in e for e in events_auto)

    @pytest.mark.asyncio
    async def test_engine_enforces_agent_limit_without_stalling_other_model(
        self, tmp_path: Path
    ) -> None:
        src_root = tmp_path / "source-bank"
        for i in range(1, 3):
            _make_code_task(src_root, f"curate-{i}", i)
        targets = parse_targets([
            "opus=claude-code:anthropic/opus",
            "gpt=codex:openai/gpt-5",
        ])
        cond = Condition.parse("fails(opus, 2) and fails(gpt, 2)", {"opus", "gpt"})
        backend = _IntegrationBackend(tmp_path, solver_delay=0.04)
        limits = capacity.parse_agent_limits(["claude-code:anthropic/opus=1"])
        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src_root,),
            out=tmp_path / "curated",
            agent=None,
            targets=targets,
            condition=cond,
            concurrent=4,
            concurrent_explicit=True,
            agent_limits=limits,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=backend,
        )
        summary = await asyncio.wait_for(run_engine(opts), timeout=5.0)
        assert summary.added_kept == 2
        assert backend.max_by_model["claude-code:anthropic/opus"] == 1
        assert backend.max_by_model["codex:openai/gpt-5"] >= 2

    @pytest.mark.asyncio
    async def test_engine_live_control_file_resizes_pool_mid_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(capacity, "DEFAULT_CONTROL_POLL_SEC", 0.01)
        src_root = tmp_path / "live-src"
        for i in range(1, 3):
            _make_code_task(src_root, f"live-{i}", i)
        out_dir = tmp_path / "live-out"
        targets = parse_targets(["gpt=codex:openai/gpt-5"])
        cond = Condition.parse("fails(gpt, 2)", {"gpt"})
        backend = _IntegrationBackend(tmp_path, solver_delay=0.02)
        backend.release_first_solver = asyncio.Event()
        events: list[str] = []
        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src_root,),
            out=out_dir,
            agent=None,
            targets=targets,
            condition=cond,
            concurrent=2,
            concurrent_explicit=True,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=backend,
            on_event=events.append,
        )
        run_task = asyncio.create_task(run_engine(opts))
        await asyncio.wait_for(backend.solver_started.wait(), timeout=2.0)
        capacity.write_control(out_dir / ".touchstone", n_concurrent=6)
        await asyncio.sleep(0.06)
        backend.release_first_solver.set()
        summary = await asyncio.wait_for(run_task, timeout=5.0)
        assert summary.added_kept == 2
        assert "Concurrency resized: 2 -> 6" in events

    @pytest.mark.asyncio
    async def test_engine_waits_for_disk_floor_emits_once_and_finishes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(capacity, "DEFAULT_DISK_POLL_SEC", 0.01)
        free_state = {"mb": 512}
        monkeypatch.setattr(capacity, "free_disk_mb", lambda _: free_state["mb"])

        src_root = tmp_path / "disk-src"
        _make_code_task(src_root, "disk-1", 1)
        targets = parse_targets(["gpt=codex:openai/gpt-5"])
        cond = Condition.parse("fails(gpt, 1)", {"gpt"})
        backend = _IntegrationBackend(tmp_path, solver_delay=0.0)
        events: list[str] = []
        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src_root,),
            out=tmp_path / "disk-out",
            agent=None,
            targets=targets,
            condition=cond,
            concurrent=2,
            concurrent_explicit=True,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=backend,
            on_event=events.append,
        )
        run_task = asyncio.create_task(run_engine(opts))
        await asyncio.sleep(0.06)
        assert backend.solver_jobs == []
        disk_msgs = [e for e in events if e.startswith("Waiting for free disk")]
        assert len(disk_msgs) == 1

        free_state["mb"] = 10240
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.added_kept == 1
        assert len([e for e in events if e.startswith("Waiting for free disk")]) == 1


