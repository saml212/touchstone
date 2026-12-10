"""CLI tests for `touchstone status`, `touchstone wait`, and `touchstone stop`."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.runs import PROGRESS_FILE, RUN_DIR_NAME, STATUS_MAX_BYTES


def _write_progress(run_dir: Path, payload: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / PROGRESS_FILE
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestStatusWaitStopCli:
    def test_help_lists_status_wait_and_stop(self) -> None:
        runner = CliRunner()
        root = runner.invoke(app, ["--help"])
        assert root.exit_code == 0
        for cmd in ("status", "wait", "stop"):
            assert cmd in root.output
            sub = runner.invoke(app, [cmd, "--help"])
            assert sub.exit_code == 0

    def test_status_json_is_pure_versioned_json_under_2kb_for_10_tasks(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": "20261209-192015-abc123",
                "state": "goal_met",
                "mode": "benchmark",
                "out": str(out),
                "pid": 999_999_999,
                "started_at": 1_700_000_000.0,
                "updated_at": 1_700_003_600.0,
                "goal": 10,
                "kept": 10,
                "attempted": 18,
                "dropped": {
                    "gate": 3,
                    "condition": 4,
                    "triage": 1,
                    "reasons": {
                        "condition not met": 4,
                        "nop scored 1.0": 3,
                        "triage found 1 BAD_FAILURE trial(s)": 1,
                    },
                },
                "models": {
                    "a": {"passes": 4, "runs": 30},
                    "b": {"passes": 2, "runs": 30},
                },
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": [str(out / f"task-{i:02d}") for i in range(1, 11)],
                "stopped_reason": "target_reached",
                "exit_code": 0,
            },
        )
        res = CliRunner().invoke(app, ["status", str(out), "--json"])
        assert res.exit_code == 0, res.output
        raw = res.stdout.strip()
        assert "\x1b[" not in raw
        assert len(raw.encode("utf-8")) < STATUS_MAX_BYTES
        parsed = json.loads(raw)
        assert parsed["version"] == 1
        assert parsed["state"] == "goal_met"
        assert parsed["kept"] == 10
        assert parsed["goal"] == 10
        assert len(parsed["kept_tasks"]) == 10
        assert parsed["models"]["a"]["passes"] == 4
        assert parsed["models"]["a"]["runs"] == 30

    def test_status_human_output_shows_summary(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        now = time.time()
        _write_progress(
            run_dir,
            {
                "run_id": "run-human",
                "state": "running",
                "mode": "benchmark",
                "out": str(out),
                "pid": os.getpid(),
                "started_at": now - 100,
                "updated_at": now - 5,
                "goal": 5,
                "kept": 2,
                "attempted": 4,
                "dropped": {"gate": 1, "reasons": {"nop scored 1.0": 1}},
                "models": {"a": {"passes": 1, "runs": 6}},
                "active_jobs": [
                    {"id": "j1", "stage": "eval", "round": 1, "started_at": now - 30}
                ],
                "waiting": {"slot": 1},
                "kept_tasks": [str(out / "t1"), str(out / "t2")],
                "stopped_reason": "",
            },
        )
        res = CliRunner().invoke(app, ["status", str(out)])
        assert res.exit_code == 0, res.output
        assert "Run run-human" in res.output
        assert "kept=2/5" in res.output
        assert "eval:r1=1" in res.output
        assert "slot=1" in res.output
        assert "a=1/6" in res.output
        assert "nop scored 1.0" in res.output

    def test_status_errors_emit_structured_json_or_stderr(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope"
        json_res = CliRunner().invoke(app, ["status", str(missing), "--json"])
        assert json_res.exit_code == 1
        parsed = json.loads(json_res.stdout.strip())
        assert parsed["version"] == 1
        assert "run_not_found" in json_res.stdout

        human_res = CliRunner().invoke(app, ["status", str(missing)])
        assert human_res.exit_code == 1
        assert "Error:" in human_res.output

    def test_status_auto_detects_run_in_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out = tmp_path / "bench"
        _write_progress(
            out / RUN_DIR_NAME,
            {
                "run_id": "auto-1",
                "state": "stopped",
                "mode": "factory",
                "out": str(out),
                "kept": 3,
                "attempted": 5,
                "dropped": {},
                "models": {},
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": [],
                "stopped_reason": "interrupted",
            },
        )
        monkeypatch.chdir(tmp_path)
        res = CliRunner().invoke(app, ["status", "--json"])
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.stdout.strip())
        assert parsed["run_id"] == "auto-1"
        assert parsed["state"] == "stopped"

    def test_wait_cli_returns_on_change_and_on_timeout(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        base = {
            "run_id": "wait-cli",
            "state": "running",
            "mode": "benchmark",
            "out": str(out),
            "pid": os.getpid(),
            "started_at": time.time(),
            "updated_at": time.time(),
            "goal": 4,
            "kept": 1,
            "attempted": 1,
            "dropped": {},
            "models": {},
            "active_jobs": [],
            "waiting": {},
            "kept_tasks": [str(out / "t1")],
            "stopped_reason": "",
        }
        _write_progress(run_dir, base)

        timed = CliRunner().invoke(app, ["wait", str(out), "--timeout", "0.15", "--json"])
        assert timed.exit_code == 0, timed.output
        parsed_to = json.loads(timed.stdout.strip())
        assert parsed_to["version"] == 1
        assert parsed_to["timed_out"] is True
        assert parsed_to["changed"] is False

        def bump() -> None:
            time.sleep(0.08)
            _write_progress(
                run_dir,
                {**base, "kept": 2, "kept_tasks": [str(out / "t1"), str(out / "t2")]},
            )

        thread = threading.Thread(target=bump)
        thread.start()
        changed = CliRunner().invoke(app, ["wait", str(out), "--timeout", "5", "--json"])
        thread.join()
        assert changed.exit_code == 0, changed.output
        parsed_ch = json.loads(changed.stdout.strip())
        assert parsed_ch["changed"] is True
        assert parsed_ch["timed_out"] is False
        assert parsed_ch["kept"] == 2

    def test_stop_cli_stops_run_and_emits_json(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        run_dir = out / RUN_DIR_NAME
        _write_progress(
            run_dir,
            {
                "run_id": "stop-cli",
                "state": "running",
                "mode": "benchmark",
                "out": str(out),
                "pid": 999_999_999,
                "goal": 5,
                "kept": 1,
                "attempted": 2,
                "dropped": {},
                "models": {},
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": [str(out / "t1")],
                "stopped_reason": "",
            },
        )
        res = CliRunner().invoke(app, ["stop", str(out), "--json"])
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.stdout.strip())
        assert parsed["version"] == 1
        assert parsed["state"] == "stopped"
        assert parsed["was_running"] is False

        human = CliRunner().invoke(app, ["stop", str(out)])
        assert human.exit_code == 0, human.output
        assert "stopped" in human.output.lower()

        missing = CliRunner().invoke(app, ["stop", str(tmp_path / "missing"), "--json"])
        assert missing.exit_code == 1
        assert "run_not_found" in missing.stdout

    def test_status_ambiguous_run_emits_ambiguous_run_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("bench-1", "bench-2"):
            out = tmp_path / name
            _write_progress(
                out / RUN_DIR_NAME,
                {"run_id": name, "state": "stopped", "out": str(out), "kept": 0},
            )
        monkeypatch.chdir(tmp_path)
        res = CliRunner().invoke(app, ["status", "--json"])
        assert res.exit_code == 1
        parsed = json.loads(res.stdout.strip())
        assert parsed["version"] == 1
        assert "ambiguous_run" in res.stdout

    def test_wait_human_output_on_terminal_run(self, tmp_path: Path) -> None:
        out = tmp_path / "bench"
        _write_progress(
            out / RUN_DIR_NAME,
            {
                "run_id": "done-wait",
                "state": "goal_met",
                "mode": "benchmark",
                "out": str(out),
                "goal": 2,
                "kept": 2,
                "attempted": 3,
                "dropped": {},
                "models": {"a": {"passes": 1, "runs": 6}},
                "active_jobs": [],
                "waiting": {},
                "kept_tasks": [str(out / "t1"), str(out / "t2")],
                "stopped_reason": "target_reached",
                "exit_code": 0,
            },
        )
        res = CliRunner().invoke(app, ["wait", str(out), "--timeout", "10"])
        assert res.exit_code == 0, res.output
        assert "already finished" in res.output
        assert "Kept tasks:" in res.output
