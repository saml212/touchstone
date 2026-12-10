"""Tests for detached run lifecycle, atomic progress tracking, status, wait, and stop."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from fakes import _env, _survey_json, _task, _trial
from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig

from touchstone.backends import LocalBackend
from touchstone.backends.base import CommandResult
from touchstone.conditions import Band, Condition, TargetSpec, parse_targets
from touchstone.ledger import open_ledger
from touchstone.modes import EngineOptions, run_engine
from touchstone.runfile import RunPlan, write_run_file
from touchstone.runs import (
    COMPOSE_LABEL_FILE,
    EXIT_ERROR,
    EXIT_LIMIT_REACHED,
    EXIT_OK,
    EXIT_STOPPED,
    PROGRESS_FILE,
    RESULT_FILE,
    RUN_CONTAINER_LABEL,
    RUN_DIR_NAME,
    RUN_META_FILE,
    STATUS_MAX_BYTES,
    ProgressTracker,
    RunAmbiguousError,
    _is_pid_alive,
    read_status,
    resolve_run_dir,
    start_detached,
    stop,
    wait_for_change,
)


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


def _write_progress(run_dir: Path, payload: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / PROGRESS_FILE
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class _SimpleBackend:
    """Minimal in-memory backend for engine progress tracking tests."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        solver_reward: float = 0.0,
        delay: float = 0.0,
        rate_limit_once: bool = False,
        fail_solver_exc: Exception | None = None,
        on_run_start: list[dict] | None = None,
    ) -> None:
        self.name = "fake"
        self._tmp = tmp_path
        self._solver_reward = solver_reward
        self._delay = delay
        self._rate_limit_once = rate_limit_once
        self._rate_limited = False
        self._fail_solver_exc = fail_solver_exc
        self._on_run_start = on_run_start
        self.solver_calls = 0

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config):
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._on_run_start is not None:
            self._on_run_start.append({"job": config.job_name, "task": task_path.name})
        if len(config.agents) == 2:
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", 0.0),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)
        agent = config.agents[0]
        if agent.name == "oracle":
            parent = task_path.parent.name
            reward = 0.0 if parent.startswith(("wrong-", "cheat-", "mutant-")) else 1.0
            trials = [_trial(t.path, "oracle", reward) for t in config.tasks] * config.n_samples
            return job_dir, NS(trial_results=trials)
        self.solver_calls += 1
        if self._rate_limit_once and not self._rate_limited:
            self._rate_limited = True
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")
        if self._fail_solver_exc is not None:
            raise self._fail_solver_exc
        trials = [_trial(task_path, agent.name or "s", self._solver_reward)] * config.n_samples
        return job_dir, NS(trial_results=trials)


class TestStatusFixtures:
    def test_running_state_shows_stages_rounds_waiting_and_stalled(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        now = 1_700_000_000.0
        _write_progress(
            run_dir,
            {
                "run_id": "run-live",
                "state": "running",
                "mode": "benchmark",
                "out": str(out),
                "pid": os.getpid(),
                "started_at": now - 3600,
                "updated_at": now - 10,
                "goal": 10,
                "kept": 3,
                "attempted": 7,
                "dropped": {
                    "gate": 2,
                    "condition": 1,
                    "triage": 1,
                    "reasons": {"nop scored 1.0": 2, "condition not met": 1, "BAD_FAILURE": 1},
                },
                "models": {
                    "a": {"passes": 1, "runs": 9},
                    "b": {"passes": 2, "runs": 9},
                },
                "active_jobs": [
                    {
                        "id": "j1",
                        "stage": "author",
                        "round": 0,
                        "started_at": now - 2500,
                        "updated_at": now - 2400,
                    },
                    {
                        "id": "j2",
                        "stage": "eval",
                        "round": 1,
                        "started_at": now - 60,
                        "updated_at": now - 20,
                    },
                    {
                        "id": "j3",
                        "stage": "eval",
                        "round": 1,
                        "started_at": now - 30,
                        "updated_at": now - 10,
                    },
                ],
                "waiting": {"slot": 2, "rate_limit": 1},
                "kept_tasks": [str(out / "t1"), str(out / "t2"), str(out / "t3")],
                "stopped_reason": "",
            },
        )
        status = read_status(run_dir, stall_after_sec=1800, now=now)
        assert status["state"] == "running"
        assert status["kept"] == 3
        assert status["goal"] == 10
        assert status["dropped"]["total"] == 4
        assert status["dropped"]["reasons"]["nop scored 1.0"] == 2
        assert status["in_progress"] == {"author": 1, "eval:r1": 2}
        assert status["models"]["a"] == {"passes": 1, "runs": 9, "rate": 0.111}
        assert status["models"]["b"] == {"passes": 2, "runs": 9, "rate": 0.222}
        assert status["waiting"] == {"slot": 2, "rate_limit": 1}
        assert status["stalled"] == [{"stage": "author", "round": 0, "idle_sec": 2400}]
        assert "quiet" in status["next"]
        assert "touchstone wait" in status["next"]
        assert "touchstone stop" not in status["next"]
        assert "exit_code" not in status

    def test_job_still_writing_its_transcript_is_not_stalled(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "bench" / RUN_DIR_NAME
        transcript = tmp_path / "jobs" / "j1" / "trial__a" / "agent" / "agy.txt"
        transcript.parent.mkdir(parents=True)
        transcript.write_text("working", encoding="utf-8")
        now = 1_700_000_000.0
        job = {
            "id": "j1",
            "stage": "harden",
            "round": 1,
            "job_dir": str(tmp_path / "jobs" / "j1"),
            "started_at": now - 4000,
            "updated_at": now - 4000,
        }
        _write_progress(
            run_dir,
            {"run_id": "r", "state": "running", "pid": os.getpid(), "active_jobs": [job]},
        )

        os.utime(transcript, (now - 60, now - 60))
        assert read_status(run_dir, stall_after_sec=1800, now=now)["stalled"] == []

        os.utime(transcript, (now - 2000, now - 2000))
        stalled = read_status(run_dir, stall_after_sec=1800, now=now)["stalled"]
        assert stalled == [{"stage": "harden", "round": 1, "idle_sec": 2000}]

    def test_wait_keeps_waiting_while_a_job_stays_stalled(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "bench" / RUN_DIR_NAME
        job = {"id": "j1", "stage": "author", "round": 0, "updated_at": time.time() - 4000}
        _write_progress(
            run_dir,
            {"run_id": "r", "state": "running", "pid": os.getpid(), "active_jobs": [job]},
        )
        status = wait_for_change(run_dir, timeout=2.2, poll_interval=0.05)
        assert status["stalled"] and status["timed_out"] is True

    @pytest.mark.parametrize(
        "state, stopped_reason, expected_exit, next_substr",
        [
            ("goal_met", "target_reached", EXIT_OK, "touchstone inspect"),
            ("limit_reached", "max_tasks_reached", EXIT_LIMIT_REACHED, "Limit reached"),
            ("stopped", "interrupted", EXIT_STOPPED, "Stopped"),
            ("crashed", "error", EXIT_ERROR, "Crashed"),
        ],
    )
    def test_terminal_states_on_recorded_fixtures(
        self,
        tmp_path: Path,
        state: str,
        stopped_reason: str,
        expected_exit: int,
        next_substr: str,
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": f"run-{state}",
                "state": state,
                "mode": "benchmark",
                "out": str(out),
                "pid": 99999999,
                "started_at": 1_700_000_000.0,
                "updated_at": 1_700_000_120.0,
                "goal": 5,
                "kept": 5 if state == "goal_met" else 2,
                "attempted": 8,
                "dropped": {"condition": 3, "reasons": {"condition not met": 3}},
                "models": {"a": {"passes": 1, "runs": 6}},
                "active_jobs": [{"id": "stale", "stage": "author", "round": 0, "started_at": 1.0}],
                "waiting": {"slot": 1},
                "kept_tasks": [str(out / "t1"), str(out / "t2")],
                "stopped_reason": stopped_reason,
                "error": "boom" if state == "crashed" else "",
            },
        )
        # Accepting either run_dir or parent out directory works.
        status = read_status(out)
        assert status["state"] == state
        assert status["exit_code"] == expected_exit
        assert status["in_progress"] == {}
        assert status["waiting"] == {}
        assert status["stalled"] == []
        assert next_substr in status["next"]

    def test_dead_pid_flips_running_fixture_to_crashed(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": "run-dead",
                "state": "running",
                "mode": "factory",
                "out": str(out),
                "pid": 999_999_999,
                "started_at": 1_700_000_000.0,
                "updated_at": 1_700_000_050.0,
                "goal": None,
                "kept": 1,
                "attempted": 2,
                "dropped": {"total": 1, "reasons": {}},
                "models": {},
                "active_jobs": [{"id": "j1", "stage": "eval", "round": 0, "started_at": 1.0}],
                "waiting": {"disk": 1},
                "kept_tasks": [str(out / "t1")],
                "stopped_reason": "",
            },
        )
        status = read_status(run_dir)
        assert status["state"] == "crashed"
        assert status["stopped_reason"] == "process_exited"
        assert status["exit_code"] == EXIT_ERROR
        assert status["in_progress"] == {}
        assert status["waiting"] == {}
        assert "Crashed" in status["next"]

    def test_waiting_sign_in_and_disk_next_messages(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        base = {
            "run_id": "run-wait",
            "state": "running",
            "mode": "benchmark",
            "out": str(out),
            "pid": os.getpid(),
            "started_at": time.time(),
            "updated_at": time.time(),
            "goal": 5,
            "kept": 0,
            "attempted": 1,
            "dropped": {},
            "models": {},
            "active_jobs": [],
            "kept_tasks": [],
            "stopped_reason": "",
        }
        _write_progress(run_dir, {**base, "waiting": {"sign_in": 1}})
        assert "touchstone check" in read_status(run_dir)["next"]
        _write_progress(run_dir, {**base, "waiting": {"disk": 1}})
        assert "disk" in read_status(run_dir)["next"].lower()

    def test_status_json_under_2kb_for_10_task_run(self, tmp_path: Path) -> None:
        out = tmp_path / "very-long-benchmark-output-directory-name-for-size-check" / "bench"
        run_dir = out / RUN_DIR_NAME
        kept = [str(out / f"task-realistic-name-{i:02d}") for i in range(1, 11)]
        reasons = {
            f"very long detailed failure message number {i} " + ("x" * 90): 10 - i
            for i in range(1, 12)
        }
        _write_progress(
            run_dir,
            {
                "run_id": "20261209-192015-abc123",
                "state": "goal_met",
                "mode": "benchmark",
                "out": str(out),
                "pid": 99999,
                "started_at": 1_700_000_000.0,
                "updated_at": 1_700_003_600.0,
                "goal": 10,
                "kept": 10,
                "attempted": 28,
                "dropped": {
                    "fence": 2,
                    "gate": 6,
                    "condition": 8,
                    "triage": 2,
                    "reasons": reasons,
                },
                "models": {
                    "opus": {"passes": 4, "runs": 30},
                    "sonnet": {"passes": 9, "runs": 30},
                    "codex": {"passes": 6, "runs": 30},
                },
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": kept,
                "stopped_reason": "target_reached",
                "exit_code": EXIT_OK,
            },
        )
        status = read_status(run_dir)
        encoded = json.dumps({"version": 1, **status}, separators=(",", ":")).encode("utf-8")
        assert len(encoded) < STATUS_MAX_BYTES, f"status was {len(encoded)} bytes >= 2048"
        assert status["kept"] == 10
        assert status["goal"] == 10
        assert len(status["kept_tasks"]) == 10
        assert len(status["dropped"]["reasons"]) <= 6  # top 5 + "other"
        assert "other" in status["dropped"]["reasons"]


class TestEngineProgressHook:
    @pytest.mark.asyncio
    async def test_engine_writes_atomic_progress_and_final_result_for_goal_met(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        targets = parse_targets(["a=claude-code:m-a"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"a"})
        backend = _SimpleBackend(tmp_path, solver_reward=0.0)
        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal idx
            idx += 1
            t = _code_task(tmp_path / f"au-{idx}", f"task-{idx}", f"Solve #{idx}.")
            return [t], tmp_path / "jobs" / f"a-{idx}"

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=0,
            backend=backend,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await run_engine(opts)

        assert summary.stopped_reason == "target_reached"
        assert progress_file.is_file()
        assert (run_dir / RESULT_FILE).is_file()
        status = read_status(run_dir)
        assert status["state"] == "goal_met"
        assert status["exit_code"] == EXIT_OK
        assert status["kept"] == 2
        assert status["goal"] == 2
        assert len(status["kept_tasks"]) == 2
        assert status["models"]["a"] == {"passes": 0, "runs": 4, "rate": 0.0}
        result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
        assert result["state"] == "goal_met"
        assert result["remaining"] == 0
        assert len(result["kept_tasks"]) == 2

    @pytest.mark.asyncio
    async def test_unmet_goal_hits_limit_without_lowering_bar(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        targets = parse_targets(["a=claude-code:m-a"])
        # Impossible bar when solver always passes (reward=1.0).
        cond = Condition.from_bands([Band(0.0, 0.0)], {"a"})
        backend = _SimpleBackend(tmp_path, solver_reward=1.0)
        idx = 0

        async def fake_author(*args, **kwargs):
            nonlocal idx
            idx += 1
            t = _code_task(tmp_path / f"au-{idx}", f"easy-{idx}", f"Easy #{idx}.")
            return [t], tmp_path / "jobs" / f"a-{idx}"

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=3,
            max_tasks=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await run_engine(opts)

        assert summary.total_kept == 0
        assert summary.stopped_reason == "max_tasks_reached"
        status = read_status(run_dir)
        assert status["state"] == "limit_reached"
        assert status["exit_code"] == EXIT_LIMIT_REACHED
        assert status["kept"] == 0
        assert status["goal"] == 3
        assert status["dropped"]["total"] == 2
        assert status["dropped"]["condition"] == 2
        assert status["dropped"]["reasons"] == {"condition not met": 2}
        assert status["kept_tasks"] == []
        result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
        assert result["remaining"] == 3
        assert result["exit_code"] == EXIT_LIMIT_REACHED

    @pytest.mark.asyncio
    async def test_rate_limit_wait_retries_and_succeeds(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        targets = parse_targets(["a=claude-code:m-a"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"a"})
        backend = _SimpleBackend(tmp_path, solver_reward=0.0, rate_limit_once=True)

        async def fake_author(*args, **kwargs):
            t = _code_task(tmp_path / "au-rl", "rl-task", "Handle rate limit.")
            return [t], tmp_path / "jobs" / "a-rl"

        seen_waiting: list[dict[str, int]] = []
        real_sleep = asyncio.sleep

        async def fast_sleep(_delay: float) -> None:
            seen_waiting.append(dict(read_status(run_dir)["waiting"]))
            await real_sleep(0)

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.runs.asyncio.sleep", side_effect=fast_sleep),
        ):
            summary = await run_engine(opts)

        assert summary.total_kept == 1
        assert backend.solver_calls == 2
        assert any(w.get("rate_limit", 0) >= 1 for w in seen_waiting)
        assert read_status(run_dir)["state"] == "goal_met"

    @pytest.mark.asyncio
    async def test_resume_preserves_existing_kept_and_skips_ledger_work(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        ledger = open_ledger(f"sqlite:///{run_dir / 'ledger.db'}")
        assert ledger is not None
        targets = parse_targets(["a=claude-code:m-a"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"a"})
        backend = _SimpleBackend(tmp_path, solver_reward=0.0)
        authored_calls = 0

        async def fake_author(*args, **kwargs):
            nonlocal authored_calls
            authored_calls += 1
            t = _code_task(
                tmp_path / f"au-{authored_calls}",
                f"res-task-{authored_calls}",
                f"Solve resume #{authored_calls}.",
            )
            return [t], tmp_path / "jobs" / f"a-{authored_calls}"

        base = dict(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=ledger,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        try:
            with patch("touchstone.author.author", side_effect=fake_author):
                first = await run_engine(EngineOptions(**{**base, "max_tasks": 1}))
            assert first.total_kept == 1
            assert read_status(run_dir)["state"] == "limit_reached"
            assert authored_calls == 1

            with patch("touchstone.author.author", side_effect=fake_author):
                second = await run_engine(EngineOptions(**base))
            assert second.existing_kept == 1
            assert second.added_kept == 1
            assert second.total_kept == 2
            assert authored_calls == 2  # first unit skipped via ledger hit
            status = read_status(run_dir)
            assert status["state"] == "goal_met"
            assert status["kept"] == 2
            assert len(status["kept_tasks"]) == 2
            assert status["models"]["a"] == {"passes": 0, "runs": 2, "rate": 0.0}
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_engine_crash_writes_crashed_status_and_result(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        targets = parse_targets(["a=claude-code:m-a"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"a"})
        backend = _SimpleBackend(tmp_path, fail_solver_exc=RuntimeError("backend exploded"))

        async def fake_author(*args, **kwargs):
            t = _code_task(tmp_path / "au-boom", "boom-task", "Explode.")
            return [t], tmp_path / "jobs" / "a-boom"

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            pytest.raises(RuntimeError, match="backend exploded"),
        ):
            await run_engine(opts)

        status = read_status(run_dir)
        assert status["state"] == "crashed"
        assert status["exit_code"] == EXIT_ERROR
        assert "backend exploded" in status["error"]
        result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
        assert result["state"] == "crashed"
        assert result["exit_code"] == EXIT_ERROR

    @pytest.mark.asyncio
    async def test_slot_contention_reports_waiting_on_slot(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        progress_file = run_dir / PROGRESS_FILE
        targets = parse_targets(["a=claude-code:m-a"])
        cond = Condition.from_bands([Band(0.0, 0.5)], {"a"})
        backend = _SimpleBackend(tmp_path, solver_reward=0.0)
        seen_slot_wait = False
        idx = 0

        async def slow_author(*args, **kwargs):
            nonlocal idx, seen_slot_wait
            idx += 1
            cur = idx
            await asyncio.sleep(0.05)
            if read_status(run_dir)["waiting"].get("slot", 0) >= 1:
                seen_slot_wait = True
            t = _code_task(tmp_path / f"au-s-{cur}", f"slot-{cur}", f"Slot #{cur}.")
            return [t], tmp_path / "jobs" / f"a-s-{cur}"

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="m-author",
            targets=targets,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=2,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            author_concurrency=2,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            require_zero_audit=False,
            progress_file=progress_file,
        )
        with patch("touchstone.author.author", side_effect=slow_author):
            summary = await run_engine(opts)

        assert summary.total_kept == 2
        assert seen_slot_wait
        assert read_status(run_dir)["waiting"] == {}


_STUB_SITECUSTOMIZE = '''
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

_cfg_path = os.environ.get("TOUCHSTONE_TEST_STUB_CONFIG")
if _cfg_path:
    _DATA = json.loads(Path(_cfg_path).read_text(encoding="utf-8"))
    import touchstone.author
    import touchstone.cli.common

    def _make_trial(task_path: Path, agent: str, reward: float):
        return NS(
            task_name=task_path.name,
            trial_name=f"{task_path.name}__{agent}",
            trial_uri=task_path.as_uri(),
            config=NS(task=NS(path=task_path), agent=NS(name=agent, model_name=None)),
            verifier_result=NS(rewards={"reward": reward}),
            exception_info=None,
            agent_result=None,
            started_at=None,
            finished_at=None,
        )

    def _write_task(root: Path, name: str, text: str) -> Path:
        task = root / name
        (task / "environment").mkdir(parents=True, exist_ok=True)
        (task / "solution").mkdir(parents=True, exist_ok=True)
        (task / "tests").mkdir(parents=True, exist_ok=True)
        (task / "environment" / "Dockerfile").write_text("FROM alpine:3.20\\n", encoding="utf-8")
        (task / "instruction.md").write_text(text + "\\n", encoding="utf-8")
        (task / "task.toml").write_text(
            'schema_version = "1.4"\\nartifacts = [{ source = "/app" }]\\n'
            "metadata = { expert_time_estimate_hours = 3 }\\n",
            encoding="utf-8",
        )
        (task / "solution" / "solve.sh").write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
        (task / "solution" / "wrong.sh").write_text("#!/bin/sh\\nexit 1\\n", encoding="utf-8")
        (task / "tests" / "test.sh").write_text(
            "#!/bin/sh\\necho 1 > /logs/verifier/reward.txt\\n", encoding="utf-8"
        )
        return task

    class _StubBackend:
        name = "fake"

        def __init__(self, jobs_dir: Path, delay: float, child_pid_file: str) -> None:
            self._jobs = jobs_dir
            self._delay = delay
            self._child_pid_file = child_pid_file
            self._spawned = False

        def arch(self) -> str:
            return "linux/amd64"

        def preflight(self) -> None:
            return None

        async def run(self, config):
            if self._child_pid_file and not self._spawned:
                self._spawned = True
                code = (
                    "import signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "time.sleep(60)"
                )
                proc = subprocess.Popen([sys.executable, "-c", code])
                Path(self._child_pid_file).write_text(str(proc.pid), encoding="utf-8")
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            job_dir = self._jobs / config.job_name
            task_path = config.tasks[0].path
            if len(config.agents) == 2:
                trials = [
                    _make_trial(task_path, "oracle", 1.0),
                    _make_trial(task_path, "nop", 0.0),
                ] * config.n_samples
                return job_dir, NS(trial_results=trials)
            agent = config.agents[0]
            if agent.name == "oracle":
                parent = task_path.parent.name
                reward = 0.0 if parent.startswith(("wrong-", "cheat-", "mutant-")) else 1.0
                trials = [
                    _make_trial(t.path, "oracle", reward) for t in config.tasks
                ] * config.n_samples
                return job_dir, NS(trial_results=trials)
            trials = [_make_trial(task_path, agent.name or "s", 0.0)] * config.n_samples
            return job_dir, NS(trial_results=trials)

    _root = Path(_DATA["root"])
    _author_log = Path(_DATA["author_log"]) if _DATA.get("author_log") else None
    _delay_after = int(_DATA.get("delay_after", 0))
    _author_delay = float(_DATA.get("author_delay", 0.0))
    _counter = [int(_author_log.read_text().strip()) if _author_log and _author_log.exists() else 0]

    async def _fake_author(*args, **kwargs):
        _counter[0] += 1
        idx = _counter[0]
        if _author_log is not None:
            _author_log.write_text(str(idx), encoding="utf-8")
        if _author_delay > 0 and idx > _delay_after:
            await asyncio.sleep(_author_delay)
        task = _write_task(_root / f"au-{idx}", f"stub-task-{idx}", f"Solve stub #{idx}.")
        return [task], _root / "jobs" / f"author-{idx}"

    _stub_backend = _StubBackend(
        _root / "jobs",
        float(_DATA.get("backend_delay", 0.0)),
        str(_DATA.get("child_pid_file", "")),
    )
    touchstone.author.author = _fake_author
    touchstone.cli.common.prepare_backend = lambda *a, **kw: _stub_backend
    touchstone.cli.common.check_agents_credentials = lambda agents: None
'''


def _setup_stub_runfile(
    tmp_path: Path,
    *,
    target_kept: int = 2,
    backend_delay: float = 0.0,
    author_delay: float = 0.0,
    delay_after: int = 0,
    child_pid_file: Path | None = None,
    author_log: Path | None = None,
) -> tuple[Path, Path, dict[str, str], Path]:
    env_dir = _env(tmp_path)
    survey_file = tmp_path / "survey.json"
    survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
    out = tmp_path / "bench"
    run_file = tmp_path / "touchstone-run.toml"
    plan = RunPlan(
        mode="benchmark",
        env=env_dir,
        survey_file=survey_file,
        out=out,
        targets=(TargetSpec(alias="a", agent="claude-code", model="anthropic/claude-opus-4-6"),),
        count=target_kept,
        bands=("0.0-0.5",),
        author_agent="claude-code",
        author_model="anthropic/claude-opus-4-6",
        require_zero_audit=False,
        concurrent=1,
        attempts=1,
        solver_k=1,
        stress=0,
        min_mutants=0,
        jobs_dir=tmp_path / "jobs",
        quiet=True,
    )
    write_run_file(plan, run_file)

    stub_cfg = tmp_path / "stub_config.json"
    stub_cfg.write_text(
        json.dumps(
            {
                "root": tmp_path.as_posix(),
                "backend_delay": backend_delay,
                "author_delay": author_delay,
                "delay_after": delay_after,
                "child_pid_file": child_pid_file.as_posix() if child_pid_file else "",
                "author_log": author_log.as_posix() if author_log else "",
            }
        ),
        encoding="utf-8",
    )
    stub_dir = tmp_path / "stub_site"
    stub_dir.mkdir(exist_ok=True)
    (stub_dir / "sitecustomize.py").write_text(_STUB_SITECUSTOMIZE, encoding="utf-8")
    child_env = dict(os.environ)
    child_env["TOUCHSTONE_TEST_STUB_CONFIG"] = str(stub_cfg)
    child_env.pop("TOUCHSTONE_LEDGER", None)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{stub_dir}{os.pathsep}{existing_pp}" if existing_pp else str(stub_dir)
    )
    return run_file, out, child_env, stub_cfg


class TestDetachedLifecycle:
    def test_detach_survives_parent_exit_and_completes(self, tmp_path: Path) -> None:
        run_file, out, child_env, _ = _setup_stub_runfile(
            tmp_path, target_kept=1, author_delay=0.35
        )
        run_dir = out / RUN_DIR_NAME
        parent_script = (
            "import json, sys; from touchstone.runs import start_detached; "
            "print(json.dumps(start_detached(sys.argv[1])))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", parent_script, str(run_file)],
            env=child_env,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        started = json.loads(proc.stdout)
        assert started["attached"] is False
        assert started["state"] == "running"
        assert started["pid"] > 0
        # Parent exited immediately while detached child is still alive and finishing.
        assert _is_pid_alive(started["pid"])
        deadline = time.monotonic() + 15.0
        status = read_status(run_dir)
        assert status["goal"] == 1
        while status["state"] == "running" and time.monotonic() < deadline:
            status = wait_for_change(run_dir, 2.0, poll_interval=0.05)
        assert status["state"] == "goal_met"
        assert status["kept"] == 1
        assert (out / "benchmark.json").is_file()
        assert (out / "results.md").is_file()
        assert (run_dir / RESULT_FILE).is_file()

    def test_double_start_attaches_instead_of_duplicating(self, tmp_path: Path) -> None:
        run_file, out, child_env, _ = _setup_stub_runfile(
            tmp_path, target_kept=2, author_delay=10.0
        )
        run_dir = out / RUN_DIR_NAME
        first = start_detached(run_file, env=child_env)
        try:
            assert first["attached"] is False
            assert first["resumed"] is False
            second = start_detached(run_file, env=child_env)
            assert second["attached"] is True
            assert second["resumed"] is False
            assert second["pid"] == first["pid"]
            assert second["run_id"] == first["run_id"]
        finally:
            stop(run_dir, grace_sec=0.5)

    def test_killed_run_shows_crashed_and_resumes_from_ledger(self, tmp_path: Path) -> None:
        author_log = tmp_path / "author_count.txt"
        run_file, out, child_env, stub_cfg = _setup_stub_runfile(
            tmp_path,
            target_kept=2,
            author_delay=10.0,
            delay_after=1,
            author_log=author_log,
        )
        run_dir = out / RUN_DIR_NAME
        first = start_detached(run_file, env=child_env)
        try:
            deadline = time.monotonic() + 15.0
            st = read_status(run_dir)
            while st["kept"] < 1 and time.monotonic() < deadline:
                st = wait_for_change(run_dir, 2.0, poll_interval=0.05)
            assert st["kept"] == 1
            assert st["state"] == "running"

            os.kill(first["pid"], signal.SIGKILL)
            crash_deadline = time.monotonic() + 5.0
            while _is_pid_alive(first["pid"]) and time.monotonic() < crash_deadline:
                time.sleep(0.05)

            crashed = read_status(run_dir)
            assert crashed["state"] == "crashed"
            assert crashed["kept"] == 1

            # Speed up second run so it finishes immediately after resuming.
            cfg_data = json.loads(stub_cfg.read_text(encoding="utf-8"))
            cfg_data["author_delay"] = 0.0
            stub_cfg.write_text(json.dumps(cfg_data), encoding="utf-8")

            resumed = start_detached(run_file, env=child_env)
            assert resumed["attached"] is False
            assert resumed["resumed"] is True
            assert resumed["run_id"] == first["run_id"]
            assert resumed["pid"] != first["pid"]

            done_deadline = time.monotonic() + 15.0
            final = read_status(run_dir)
            while final["state"] == "running" and time.monotonic() < done_deadline:
                final = wait_for_change(run_dir, 2.0, poll_interval=0.05)
            assert final["state"] == "goal_met"
            assert final["kept"] == 2
            # First author unit hit the ledger; task 1 was not re-authored on resume.
            assert int(author_log.read_text(encoding="utf-8").strip()) <= 3
        finally:
            stop(run_dir, grace_sec=0.5)

    def test_stop_kills_stubborn_child_processes_and_reaps_containers(
        self, tmp_path: Path
    ) -> None:
        child_pid_file = tmp_path / "child.pid"
        run_file, out, child_env, _ = _setup_stub_runfile(
            tmp_path,
            target_kept=2,
            backend_delay=20.0,
            child_pid_file=child_pid_file,
        )
        run_dir = out / RUN_DIR_NAME
        started = start_detached(run_file, env=child_env)
        child_pid: int | None = None
        try:
            deadline = time.monotonic() + 15.0
            while not child_pid_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert child_pid_file.is_file()
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            assert _is_pid_alive(started["pid"])
            assert _is_pid_alive(child_pid)

            docker_calls: list[list[str]] = []

            def fake_runner(cmd, *, stdin=None, env=None, timeout=None):
                docker_calls.append(list(cmd))
                if cmd[:2] == ["docker", "ps"]:
                    return CommandResult(0, stdout="cid-main\ncid-verifier\n")
                return CommandResult(0)

            stopped = stop(run_dir, grace_sec=0.3, runner=fake_runner)
            assert stopped["was_running"] is True
            assert stopped["state"] == "stopped"
            assert stopped["exit_code"] == EXIT_STOPPED
            assert stopped["containers_removed"] == ["cid-main", "cid-verifier"]
            assert not _is_pid_alive(started["pid"])
            assert not _is_pid_alive(child_pid)
            assert any(
                f"label={RUN_CONTAINER_LABEL}={started['run_id']}" in call for call in docker_calls
            )
            assert ["docker", "rm", "-f", "cid-main", "cid-verifier"] in docker_calls

            again = stop(run_dir, grace_sec=0.2)
            assert again["was_running"] is False
            assert again["state"] == "stopped"
        finally:
            if child_pid is not None and _is_pid_alive(child_pid):
                os.kill(child_pid, signal.SIGKILL)

    def test_stop_does_not_overwrite_goal_met_or_signal_recycled_pid(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": "done-1",
                "state": "goal_met",
                "mode": "benchmark",
                "out": str(out),
                "pid": os.getpid(),  # Simulate an OS-reused live PID after completion.
                "goal": 2,
                "kept": 2,
                "attempted": 2,
                "dropped": {},
                "models": {},
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": [str(out / "t1"), str(out / "t2")],
                "stopped_reason": "target_reached",
                "exit_code": EXIT_OK,
            },
        )
        res = stop(run_dir)
        assert res["was_running"] is False
        assert res["state"] == "goal_met"


class TestWaitAndDiscovery:
    def test_wait_returns_on_change_and_ignores_heartbeat_only_writes(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        base = {
            "run_id": "wait-1",
            "state": "running",
            "mode": "benchmark",
            "out": str(out),
            "pid": os.getpid(),
            "started_at": time.time(),
            "updated_at": time.time(),
            "goal": 5,
            "kept": 1,
            "attempted": 2,
            "dropped": {},
            "models": {},
            "active_jobs": [{"id": "j1", "stage": "author", "round": 0, "started_at": time.time()}],
            "waiting": {},
            "kept_tasks": [str(out / "t1")],
            "stopped_reason": "",
        }
        _write_progress(run_dir, base)

        # Heartbeat-only bump does not wake wait_for_change -> times out.
        def bump_heartbeat() -> None:
            time.sleep(0.05)
            _write_progress(run_dir, {**base, "updated_at": time.time() + 1.0})

        t = threading.Thread(target=bump_heartbeat)
        t.start()
        timed = wait_for_change(run_dir, 0.2, poll_interval=0.03)
        t.join()
        assert timed["timed_out"] is True
        assert timed["changed"] is False

        # Meaningful change wakes wait_for_change right away.
        def keep_another() -> None:
            time.sleep(0.06)
            _write_progress(
                run_dir,
                {
                    **base,
                    "kept": 2,
                    "kept_tasks": [str(out / "t1"), str(out / "t2")],
                },
            )

        t2 = threading.Thread(target=keep_another)
        t2.start()
        start = time.monotonic()
        changed = wait_for_change(run_dir, 5.0, poll_interval=0.03)
        elapsed = time.monotonic() - start
        t2.join()
        assert changed["changed"] is True
        assert changed["timed_out"] is False
        assert changed["kept"] == 2
        assert elapsed < 2.0

    def test_wait_wakes_on_process_crash(self, tmp_path: Path) -> None:
        run_file, out, child_env, _ = _setup_stub_runfile(
            tmp_path, target_kept=2, author_delay=20.0
        )
        run_dir = out / RUN_DIR_NAME
        started = start_detached(run_file, env=child_env)
        try:
            lock_deadline = time.monotonic() + 10.0
            while not (run_dir / "worker.lock").is_file() and time.monotonic() < lock_deadline:
                time.sleep(0.03)
            assert read_status(run_dir)["state"] == "running"

            def kill_soon() -> None:
                time.sleep(0.25)
                os.kill(started["pid"], signal.SIGKILL)

            killer = threading.Thread(target=kill_soon)
            killer.start()
            woke = wait_for_change(run_dir, 5.0, poll_interval=0.05)
            killer.join()
            assert woke["changed"] is True
            assert woke["timed_out"] is False
            assert woke["state"] == "crashed"
        finally:
            stop(run_dir, grace_sec=0.3)

    def test_wait_returns_immediately_on_terminal_and_validates_timeout(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": "term-1",
                "state": "goal_met",
                "mode": "benchmark",
                "out": str(out),
                "goal": 1,
                "kept": 1,
                "kept_tasks": [str(out / "t1")],
                "stopped_reason": "target_reached",
            },
        )
        res = wait_for_change(run_dir, 30.0)
        assert res["changed"] is False
        assert res["timed_out"] is False
        with pytest.raises(ValueError, match="non-negative"):
            wait_for_change(run_dir, -1.0)

    def test_resolve_run_dir_handles_all_forms_and_ambiguity(self, tmp_path: Path) -> None:
        out_a = tmp_path / "bench-a"
        out_b = tmp_path / "bench-b"
        _write_progress(
            out_a / RUN_DIR_NAME,
            {"run_id": "a", "state": "stopped", "out": str(out_a), "kept": 0},
        )
        assert resolve_run_dir(out_a) == out_a / RUN_DIR_NAME
        assert resolve_run_dir(out_a / RUN_DIR_NAME) == out_a / RUN_DIR_NAME
        assert resolve_run_dir(None, cwd=tmp_path) == out_a / RUN_DIR_NAME

        run_file = write_run_file(
            RunPlan(
                mode="benchmark",
                env=_env(tmp_path),
                out=out_a,
                targets=(
                    TargetSpec(alias="a", agent="claude-code", model="anthropic/claude-opus-4-6"),
                ),
                count=2,
                bands=("0.0-0.5",),
                author_agent="claude-code",
                require_zero_audit=False,
            ),
            tmp_path / "touchstone-run.toml",
        )
        assert resolve_run_dir(run_file) == out_a / RUN_DIR_NAME

        # Second stopped run makes auto-detect ambiguous; making one running resolves it.
        run_file.unlink()
        _write_progress(
            out_b / RUN_DIR_NAME,
            {"run_id": "b", "state": "stopped", "out": str(out_b), "kept": 0},
        )
        with pytest.raises(RunAmbiguousError):
            resolve_run_dir(None, cwd=tmp_path)

        _write_progress(
            out_b / RUN_DIR_NAME,
            {"run_id": "b", "state": "running", "pid": os.getpid(), "out": str(out_b), "kept": 0},
        )
        assert resolve_run_dir(None, cwd=tmp_path) == out_b / RUN_DIR_NAME

    @pytest.mark.asyncio
    async def test_local_backend_gets_compose_run_label_overlay(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        captured: list[JobConfig] = []

        class _RecordingLocal(LocalBackend):
            async def run(self, config: JobConfig):
                captured.append(config)
                return tmp_path / "job", NS(trial_results=[])

        local = _RecordingLocal({"docker_host": "unix:///tmp/test.sock"})
        targets = parse_targets(["a=claude-code:m-a"])
        opts = EngineOptions(
            mode="benchmark",
            env=tmp_path,
            out=out,
            agent="claude-code",
            targets=targets,
            condition=Condition.from_bands([Band(0.0, 0.5)], {"a"}),
            target_kept=1,
            backend=local,
            progress_file=run_dir / PROGRESS_FILE,
        )
        dummy_state = NS(
            total_kept=0,
            existing_kept=0,
            added_kept=0,
            attempted=0,
            dropped_fence=0,
            dropped_gate=0,
            dropped_condition=0,
            dropped_triage=0,
            kept_tasks=[],
        )
        tracker = ProgressTracker(opts, dummy_state, [])
        bound = tracker.bind_options(opts)
        tracker.bind_runtime(NS(slot_pool=None, backend=bound.backend))
        cfg = JobConfig(
            job_name="j-label",
            jobs_dir=tmp_path / "jobs",
            agents=[AgentConfig(name="oracle")],
            environment=EnvironmentConfig(type=EnvironmentType.DOCKER),
            tasks=[TaskConfig(path=_code_task(tmp_path, "t-label"))],
        )
        assert bound.backend is not None
        await bound.backend.run(cfg)
        assert len(captured) == 1
        overlays = captured[0].environment.extra_docker_compose
        assert overlays and Path(overlays[0]).name == COMPOSE_LABEL_FILE
        overlay_doc = json.loads(Path(overlays[0]).read_text(encoding="utf-8"))
        assert overlay_doc["services"]["main"]["labels"][RUN_CONTAINER_LABEL] == tracker.run_id
        meta = json.loads((run_dir / RUN_META_FILE).read_text(encoding="utf-8"))
        assert meta["container_runtime"] == "docker"
        assert meta["docker_host"] == "unix:///tmp/test.sock"


class TestSkepticRunSafety:
    def test_bind_options_records_container_runtime_before_survey(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        local = LocalBackend({"docker_host": "unix:///tmp/survey.sock"})
        targets = parse_targets(["a=claude-code:m-a"])
        opts = EngineOptions(
            mode="benchmark",
            env=tmp_path,
            out=out,
            agent="claude-code",
            targets=targets,
            condition=Condition.from_bands([Band(0.0, 0.5)], {"a"}),
            target_kept=1,
            backend=local,
            progress_file=run_dir / PROGRESS_FILE,
        )
        dummy_state = NS(
            total_kept=0, existing_kept=0, added_kept=0, attempted=0,
            dropped_fence=0, dropped_gate=0, dropped_condition=0, dropped_triage=0, kept_tasks=[],
        )
        tracker = ProgressTracker(opts, dummy_state, [])
        tracker.bind_options(opts)
        meta = json.loads((run_dir / RUN_META_FILE).read_text(encoding="utf-8"))
        assert meta["container_runtime"] == "docker"
        assert meta["docker_host"] == "unix:///tmp/survey.sock"

    def test_stop_fails_when_containers_remain_and_succeeds_if_already_gone(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {"run_id": "reap-1", "state": "stopped", "out": str(out), "kept": 0},
        )
        (run_dir / RUN_META_FILE).write_text(
            json.dumps({"run_id": "reap-1", "container_runtime": "docker"}),
            encoding="utf-8",
        )

        # rm fails AND ps still reports leftover container -> must fail closed.
        def _stubborn_docker(cmd: list[str], **kw: object) -> CommandResult:
            if cmd[1] == "ps":
                return CommandResult(returncode=0, stdout="cid-stuck\n")
            return CommandResult(returncode=1, stderr="permission denied")

        with pytest.raises(RuntimeError, match="cid-stuck"):
            stop(run_dir, runner=_stubborn_docker)

        # rm fails because container already vanished before rm -> re-check ps is empty -> ok.
        ps_calls = 0

        def _vanished_docker(cmd: list[str], **kw: object) -> CommandResult:
            nonlocal ps_calls
            if cmd[1] == "ps":
                ps_calls += 1
                return CommandResult(returncode=0, stdout="cid-gone\n" if ps_calls == 1 else "")
            return CommandResult(returncode=1, stderr="No such container")

        res = stop(run_dir, runner=_vanished_docker)
        assert res["containers_removed"] == ["cid-gone"]

    def test_read_status_reports_crashed_when_detached_pid_reused_in_other_pgid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        cur_pid = os.getpid()
        other_pgid = cur_pid + 1
        _write_progress(
            run_dir,
            {
                "run_id": "reused-1",
                "state": "running",
                "mode": "benchmark",
                "out": str(out),
                "pid": cur_pid,
                "pgid": cur_pid,
                "kept": 0,
            },
        )
        # Simulate a reused live PID belonging to a different process group than pgid == pid.
        monkeypatch.setattr("touchstone.runs.os.getpgid", lambda _p: other_pgid)
        st = read_status(run_dir)
        assert st["state"] == "crashed"
        assert st["stopped_reason"] == "process_exited"

    def test_execute_run_startup_crash_overwrites_prior_terminal_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from touchstone.runs import execute_run

        env_dir = _env(tmp_path / "env")
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        run_file = write_run_file(
            RunPlan(
                mode="benchmark",
                env=env_dir,
                out=out,
                targets=(
                    TargetSpec(alias="a", agent="claude-code", model="anthropic/claude-opus-4-6"),
                ),
                count=2,
                bands=("0.0-0.5",),
                author_agent="claude-code",
                require_zero_audit=False,
            ),
            tmp_path / "touchstone-run.toml",
        )
        _write_progress(
            run_dir,
            {
                "run_id": "resume-crash",
                "state": "stopped",
                "mode": "benchmark",
                "out": str(out),
                "seq": 5,
                "kept": 0,
            },
        )
        monkeypatch.setattr(
            "touchstone.runs._prepare_run_options",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("backend exploded sk-ant-secretvalue123456")
            ),
        )
        code = execute_run(run_file, run_id="resume-crash")
        assert code == EXIT_ERROR
        st = read_status(run_dir)
        assert st["state"] == "crashed"
        assert "sk-ant-secretvalue123456" not in st["error"]
        assert "[REDACTED]" in st["error"]
        result_doc = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
        assert result_doc["state"] == "crashed"
        assert "sk-ant-secretvalue123456" not in result_doc["error"]

    def test_record_exception_redacts_secret_env_vars_and_tokens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = "my-super-secret-env-token-xyz"
        monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        targets = parse_targets(["a=claude-code:m-a"])
        opts = EngineOptions(
            mode="benchmark",
            env=tmp_path,
            out=out,
            agent="claude-code",
            targets=targets,
            condition=Condition.from_bands([Band(0.0, 0.5)], {"a"}),
            target_kept=1,
            progress_file=run_dir / PROGRESS_FILE,
        )
        dummy_state = NS(
            total_kept=0, existing_kept=0, added_kept=0, attempted=0,
            dropped_fence=0, dropped_gate=0, dropped_condition=0, dropped_triage=0, kept_tasks=[],
        )
        tracker = ProgressTracker(opts, dummy_state, [])
        tracker.record_exception(RuntimeError(f"auth failed with {secret} and Bearer topsecret999"))
        st = read_status(run_dir)
        assert st["state"] == "crashed"
        assert secret not in st["error"]
        assert "topsecret999" not in st["error"]
        assert "[REDACTED]" in st["error"]

    @pytest.mark.asyncio
    async def test_deadline_stops_hardening_and_remaining_survivors(self, tmp_path: Path) -> None:
        from touchstone.modes.engine import (
            _can_continue_hardening,
            _EngineState,
            _evaluate_survivors,
        )
        from touchstone.modes.pool import SlotPool

        t1 = _code_task(tmp_path, "t1")
        targets = parse_targets(["a=claude-code:m-a"])
        opts = EngineOptions(
            mode="benchmark",
            env=tmp_path,
            out=tmp_path / "out",
            agent="claude-code",
            targets=targets,
            condition=Condition.from_bands([Band(0.0, 0.5)], {"a"}),
            target_kept=2,
            max_minutes=1.0,
        )
        state = _EngineState(opts=opts, seen_hashes=set(), existing_kept=0)
        expired_rt = NS(
            opts=opts,
            deadline=time.monotonic() - 1.0,
            slot_pool=SlotPool(2),
            active_targets=targets,
            eff_env_type=EnvironmentType.DOCKER,
            backend=LocalBackend(),
        )
        assert _can_continue_hardening(expired_rt, state, None) is False
        assert state.stopped_reason == "time_budget_reached"
        assert state.stop_event.is_set()

        # Also verify _evaluate_survivors stops before running eval when deadline passed.
        state2 = _EngineState(opts=opts, seen_hashes=set(), existing_kept=0)
        outcomes: list[dict[str, object]] = []
        await _evaluate_survivors(
            [(t1, False)], expired_rt, state2, None, tmp_path / "job", outcomes
        )
        assert state2.stopped_reason == "time_budget_reached"
        assert outcomes == [{"task": "t1", "status": "cap_skipped"}]
        assert not t1.exists()

    def test_consecutive_triage_errors_classified_as_crashed(self) -> None:
        from touchstone.runs import EXIT_ERROR, _classify_state

        assert _classify_state("consecutive_triage_errors", kept=0, goal=None) == (
            "crashed",
            EXIT_ERROR,
        )
        assert _classify_state("consecutive_triage_errors", kept=1, goal=5) == (
            "crashed",
            EXIT_ERROR,
        )
