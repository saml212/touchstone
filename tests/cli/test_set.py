"""CLI tests for `touchstone set` and `--n-concurrent` / `--limit` on benchmark and factory."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
from fakes import _env, _survey_json, _task, _trial
from typer.testing import CliRunner

from touchstone import capacity
from touchstone.backends import CommandResult, LocalBackend
from touchstone.cli import app
from touchstone.conditions import Condition, parse_targets
from touchstone.modes import EngineOptions, EngineSummary, run_engine
from touchstone.runs import PROGRESS_FILE, RUN_DIR_NAME
from touchstone.survey import check_survey


def _write_run_state(out_dir: Path, state: str, *, pid: int | None = None) -> Path:
    run_dir = out_dir / RUN_DIR_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "run_id": f"run-{state}",
        "state": state,
        "mode": "benchmark",
        "out": str(out_dir),
        "kept": 0,
        "attempted": 0,
    }
    if pid is not None:
        payload["pid"] = pid
    (run_dir / PROGRESS_FILE).write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


class TestTouchstoneSetCli:
    def test_help_lists_set_command(self) -> None:
        root = CliRunner().invoke(app, ["--help"])
        assert root.exit_code == 0
        assert "set" in root.output
        sub = CliRunner().invoke(app, ["set", "--help"])
        assert sub.exit_code == 0
        assert "n_concurrent" in sub.output
        assert "--json" in sub.output

    def test_set_writes_control_file_for_live_run(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "bench"
        run_dir = _write_run_state(out_dir, "running", pid=os.getpid())

        res = CliRunner().invoke(app, ["set", str(out_dir), "n_concurrent=8", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["version"] == 1
        assert data["ok"] is True
        assert data["n_concurrent"] == 8
        assert Path(data["run_dir"]) == run_dir
        assert Path(data["control_file"]) == run_dir / "control.json"
        written = capacity.read_control(run_dir)
        assert written is not None and written["n_concurrent"] == 8

        # Also accepts run folder directly in plain mode.
        plain = CliRunner().invoke(app, ["set", str(run_dir), "n_concurrent=3"])
        assert plain.exit_code == 0, plain.output
        assert "n_concurrent=3" in plain.stdout
        written2 = capacity.read_control(run_dir)
        assert written2 is not None and written2["n_concurrent"] == 3

    @pytest.mark.parametrize("state", ["stopped", "crashed", "goal_met", "limit_reached"])
    def test_set_rejects_non_running_states_without_writing_control(
        self, tmp_path: Path, state: str
    ) -> None:
        out_dir = tmp_path / f"run-{state}"
        run_dir = _write_run_state(out_dir, state)

        res = CliRunner().invoke(app, ["set", str(out_dir), "n_concurrent=6", "--json"])
        assert res.exit_code == 1
        parsed = json.loads(res.stdout)
        assert parsed["version"] == 1
        assert parsed["ok"] is False
        assert parsed["error"]["code"] == "run_not_running"
        assert state in parsed["error"]["message"]
        assert "touchstone status" in parsed["error"]["next_command"]
        assert not (run_dir / "control.json").exists()

    def test_set_handles_missing_run_and_invalid_settings_in_json_and_plain(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "no-such-run"

        r_miss = CliRunner().invoke(app, ["set", str(missing), "n_concurrent=4", "--json"])
        assert r_miss.exit_code == 1
        miss_doc = json.loads(r_miss.stdout)
        assert miss_doc["version"] == 1
        assert miss_doc["error"]["code"] == "run_not_found"

        # Empty .touchstone directory with no progress/run metadata is rejected as run_not_found.
        empty_run = tmp_path / "empty-run"
        (empty_run / RUN_DIR_NAME).mkdir(parents=True)
        r_empty = CliRunner().invoke(app, ["set", str(empty_run), "n_concurrent=4", "--json"])
        assert r_empty.exit_code == 1
        assert json.loads(r_empty.stdout)["error"]["code"] == "run_not_found"

        r_bad = CliRunner().invoke(app, ["set", str(missing), "n_concurrent=0", "--json"])
        assert r_bad.exit_code == 1
        assert json.loads(r_bad.stdout)["error"]["code"] == "invalid_setting"

        r_key = CliRunner().invoke(app, ["set", str(missing), "bogus=2", "--json"])
        assert r_key.exit_code == 1
        assert json.loads(r_key.stdout)["error"]["code"] == "invalid_setting"

        # Plain mode sends errors to stderr, not stdout.
        r_plain = CliRunner().invoke(app, ["set", str(missing), "n_concurrent=0"])
        assert r_plain.exit_code == 1
        assert r_plain.stdout == ""
        assert "Error" in r_plain.stderr

    @pytest.mark.asyncio
    async def test_set_command_resizes_live_engine_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(capacity, "DEFAULT_CONTROL_POLL_SEC", 0.01)
        out_dir = tmp_path / "live-cli"
        _write_run_state(out_dir, "running", pid=os.getpid())

        src = tmp_path / "src-bank"
        _task(
            src,
            "t1",
            **{
                "instruction.md": "Fix /app/a.py",
                "task.toml": (
                    'schema_version = "1.4"\n'
                    'artifacts = [{ source = "/app" }]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                    '[verifier]\nenvironment_mode = "separate"\n'
                ),
            },
        )
        started = asyncio.Event()
        release = asyncio.Event()

        class _SlowBackend:
            name = "fake"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                return None

            async def run(self, config: Any) -> tuple[Path, Any]:
                job_dir = tmp_path / "jobs" / config.job_name
                tp = config.tasks[0].path
                assert tp is not None
                if len(config.agents) == 2:
                    return job_dir, NS(
                        trial_results=[_trial(tp, "oracle", 1.0), _trial(tp, "nop", 0.0)]
                    )
                if config.agents[0].name == "oracle":
                    return job_dir, NS(trial_results=[_trial(tp, "oracle", 0.0)])
                started.set()
                await release.wait()
                return job_dir, NS(trial_results=[_trial(tp, "codex", 0.0)])

        events: list[str] = []
        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src,),
            out=out_dir,
            agent=None,
            targets=parse_targets(["g=codex:openai/gpt-5"]),
            condition=Condition.parse("fails(g, 1)", {"g"}),
            concurrent=2,
            concurrent_explicit=True,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            require_zero_audit=False,
            backend=_SlowBackend(),
            on_event=events.append,
        )
        engine_task = asyncio.create_task(run_engine(opts))
        await asyncio.wait_for(started.wait(), timeout=2.0)

        res = CliRunner().invoke(app, ["set", str(out_dir), "n_concurrent=5", "--json"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.stdout)["n_concurrent"] == 5

        await asyncio.sleep(0.06)
        release.set()
        summary = await asyncio.wait_for(engine_task, timeout=3.0)
        assert summary.added_kept == 1
        assert "Concurrency resized: 2 -> 5" in events


class TestModesCapacityCliFlags:
    def test_benchmark_and_factory_accept_n_concurrent_auto_and_repeatable_limit(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey = tmp_path / "survey.json"
        survey.write_text(
            json.dumps(check_survey(json.loads(_survey_json(shape="code")))), encoding="utf-8"
        )
        captured: list[EngineOptions] = []

        async def _fake_engine(opts: EngineOptions) -> EngineSummary:
            captured.append(opts)
            return EngineSummary(
                mode=opts.mode,
                out=opts.out,
                existing_kept=1,
                added_kept=0,
                total_kept=1,
                attempted=0,
                dropped_fence=0,
                dropped_gate=0,
                dropped_condition=0,
                skipped_duplicate=0,
                ledger_hits=0,
                busy_skips=0,
                solver_errors=0,
                stopped_reason="target_reached",
                kept_tasks=(),
            )

        with patch("touchstone.cli.modes.run_engine", side_effect=_fake_engine):
            r_auto = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e", str(env),
                    "--bank", str(tmp_path / "bank-auto"),
                    "-a", "claude-code",
                    "--survey", str(survey),
                    "--target", "a=claude-code:anthropic/opus",
                    "--target", "b=codex:openai/gpt-5",
                    "--when", "fails(a, 1) and fails(b, 1)",
                    "--no-require-zero-audit",
                    "--n-concurrent", "auto",
                    "--limit", "claude-code=1",
                    "--limit", "codex:openai/gpt-5=2",
                    "--no-ledger",
                ],
            )
            assert r_auto.exit_code == 0, r_auto.output
            assert captured[-1].concurrent == "auto"
            assert captured[-1].concurrent_explicit is False
            assert [(x.agent, x.model, x.limit) for x in captured[-1].agent_limits] == [
                ("claude-code", None, 1),
                ("codex", "openai/gpt-5", 2),
            ]

            # Explicit --n-concurrent 4 sets concurrent_explicit=True; omitted sets False.
            r_exp = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e", str(env),
                    "--bank", str(tmp_path / "bank-exp"),
                    "-a", "claude-code",
                    "--survey", str(survey),
                    "--target", "a=codex:openai/gpt-5",
                    "--when", "fails(a, 1)",
                    "--no-require-zero-audit",
                    "--n-concurrent", "4",
                    "--no-ledger",
                ],
            )
            assert r_exp.exit_code == 0, r_exp.output
            assert captured[-1].concurrent == 4
            assert captured[-1].concurrent_explicit is True

            r_def = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e", str(env),
                    "--bank", str(tmp_path / "bank-def"),
                    "-a", "claude-code",
                    "--survey", str(survey),
                    "--target", "a=codex:openai/gpt-5",
                    "--when", "fails(a, 1)",
                    "--no-require-zero-audit",
                    "--no-ledger",
                ],
            )
            assert r_def.exit_code == 0, r_def.output
            assert captured[-1].concurrent == 4
            assert captured[-1].concurrent_explicit is False

            bench_out = tmp_path / "bench-auto"
            bench_out.mkdir()
            with patch(
                "touchstone.cli.modes.build_benchmark_report",
                return_value={"achieved_count": 1},
            ), patch(
                "touchstone.cli.modes.write_benchmark_report",
                return_value=(bench_out / "benchmark.json", bench_out / "results.md"),
            ), patch("touchstone.cli.modes.render_results_table", return_value="ok"):
                r_bench = CliRunner().invoke(
                    app,
                    [
                        "benchmark",
                        "-e", str(env),
                        "-o", str(bench_out),
                        "-a", "claude-code",
                        "--survey", str(survey),
                        "--target", "a=claude-code:anthropic/opus",
                        "--band", "0.0-0.5",
                        "--count", "1",
                        "--no-require-zero-audit",
                        "--n-concurrent", "auto",
                        "--limit", "claude-code:anthropic/opus=1",
                        "--no-ledger",
                    ],
                )
            assert r_bench.exit_code == 0, r_bench.output
            assert captured[-1].mode == "benchmark"
            assert captured[-1].concurrent == "auto"
            assert [(x.agent, x.model, x.limit) for x in captured[-1].agent_limits] == [
                ("claude-code", "anthropic/opus", 1),
            ]

    def test_modes_cli_rejects_bad_concurrent_and_bad_limit(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        for extra in (["--n-concurrent", "0"], ["--n-concurrent", "bogus"], ["--limit", "bad"]):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e", str(env),
                    "--bank", str(tmp_path / "bank"),
                    "-a", "claude-code",
                    "--target", "a=codex:openai/gpt-5",
                    "--when", "fails(a, 1)",
                    "--no-require-zero-audit",
                    *extra,
                ],
            )
            assert res.exit_code == 1
            assert "Error:" in res.output

    def test_cli_prints_auto_sizing_reason_on_local_docker(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        _task(
            src,
            "t1",
            **{
                "instruction.md": "Fix /app/a.py",
                "task.toml": (
                    'schema_version = "1.4"\n'
                    'artifacts = [{ source = "/app" }]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                    '[verifier]\nenvironment_mode = "separate"\n'
                ),
            },
        )
        mem_16g = 16 * 1024 * 1024 * 1024

        def _fake_docker(cmd: list[str], **kw: Any) -> CommandResult:
            if any("NCPU" in part for part in cmd):
                return CommandResult(returncode=0, stdout=f"8 {mem_16g}\n")
            return CommandResult(returncode=0, stdout="linux/amd64\n")

        local = LocalBackend(runner=_fake_docker)

        async def _fake_run(config: Any) -> tuple[Path, Any]:
            job_dir = tmp_path / "jobs" / config.job_name
            tp = config.tasks[0].path
            if len(config.agents) == 2:
                return job_dir, NS(
                    trial_results=[_trial(tp, "oracle", 1.0), _trial(tp, "nop", 0.0)]
                )
            if config.agents[0].name == "oracle":
                return job_dir, NS(trial_results=[_trial(tp, "oracle", 0.0)])
            return job_dir, NS(trial_results=[_trial(tp, "codex", 0.0)])

        local.run = _fake_run  # type: ignore[method-assign]
        with patch("touchstone.cli.common.prepare_backend", return_value=local):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--from-tasks", str(src),
                    "--bank", str(tmp_path / "bank-local"),
                    "--target", "a=codex:openai/gpt-5",
                    "--when", "fails(a, 1)",
                    "--no-require-zero-audit",
                    "--n-concurrent", "auto",
                    "--attempts", "1",
                    "--solver-k", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert "Concurrency: 8 (auto: local Docker has 8 CPUs, 16.0 GiB RAM" in res.output
