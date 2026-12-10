"""Offline CLI tests for bare touchstone, init, run, and check --json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env
from typer.testing import CliRunner

from touchstone.agents.harnesses import detect_environment
from touchstone.backends.base import CommandResult
from touchstone.cli import app
from touchstone.cli.init import QUESTION_SPECS
from touchstone.modes import EngineSummary
from touchstone.runfile import load_run_file
from touchstone.settings import Settings


def _fake_detected(tmp_path: Path, environ: dict[str, str], clis: set[str]):
    return detect_environment(
        settings=Settings(backend="local"),
        environ=environ,
        home=tmp_path,
        which=lambda name: f"/bin/{name}" if name in clis else None,
        runner=lambda cmd, **kw: CommandResult(returncode=0, stdout="linux/amd64|8|17179869184\n"),
        cwd=tmp_path,
    )


def _summary(
    mode: str, out: Path, *, total_kept: int = 2, stopped: str = "completed"
) -> EngineSummary:
    return EngineSummary(
        mode=mode,
        out=out,
        existing_kept=0,
        added_kept=total_kept,
        total_kept=total_kept,
        attempted=total_kept,
        dropped_fence=0,
        dropped_gate=0,
        dropped_condition=0,
        skipped_duplicate=0,
        ledger_hits=0,
        busy_skips=0,
        solver_errors=0,
        stopped_reason=stopped,
        kept_tasks=tuple(out / f"task-{i}" for i in range(total_kept)),
    )


class TestBareTouchstone:
    def test_bare_command_prints_under_25_plain_lines_with_next_step(self) -> None:
        res = CliRunner().invoke(app, [])
        assert res.exit_code == 0
        lines = res.stdout.strip().splitlines()
        assert 5 <= len(lines) < 25
        assert "\x1b[" not in res.stdout
        assert "Touchstone" in res.stdout
        assert "touchstone init --questions --json" in res.stdout
        assert "touchstone run" in res.stdout

    def test_root_help_includes_init_and_run(self) -> None:
        res = CliRunner().invoke(app, ["--help"])
        assert res.exit_code == 0
        for cmd in ("init", "run", "check", "inspect", "benchmark", "factory"):
            assert cmd in res.output


class TestInitCli:
    def test_questions_json_schema_and_ask_person_classification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = {"ANTHROPIC_API_KEY": "sk-ant-secret-xyz"}
        det = _fake_detected(tmp_path, env, {"claude"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)

        res = CliRunner().invoke(app, ["init", "--questions", "--json"])
        assert res.exit_code == 0, res.stderr
        assert res.stderr == ""
        doc = json.loads(res.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is True
        assert "sk-ant-secret-xyz" not in res.stdout

        assert doc["detected"]["backend"]["name"] == "local"
        assert doc["detected"]["backend"]["cpus"] == 8
        harnesses = {h["name"]: h for h in doc["detected"]["harnesses"]}
        assert harnesses["claude-code"]["installed"] is True
        assert harnesses["claude-code"]["credentials_present"] is True

        by_id = {q["id"]: q for q in doc["questions"]}
        assert len(by_id) == len(QUESTION_SPECS)
        for q in doc["questions"]:
            assert {"id", "question", "allowed", "recommended", "ask_person"}.issubset(q)
        must_ask_ids = (
            "mode", "env", "targets", "count", "bands", "when", "max_tasks", "max_minutes",
        )
        for must_ask in must_ask_ids:
            assert by_id[must_ask]["ask_person"] is True
        for default_ok in ("concurrent", "out", "author", "triage", "profile", "harden_rounds"):
            assert by_id[default_ok]["ask_person"] is False
        assert by_id["concurrent"]["recommended"] == 4
        assert by_id["harden_rounds"]["recommended"] == 5
        assert "stops early" in by_id["harden_rounds"]["question"].lower()
        assert by_id["scouts"]["recommended"] == "auto"
        assert "target model" in by_id["scouts"]["question"].lower()

        # When no triage-capable harness is available, harden_rounds defaults to 0 and scouts to [].
        no_triage_det = _fake_detected(tmp_path, {}, set())
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: no_triage_det)
        res_empty = CliRunner().invoke(app, ["init", "--questions", "--json"])
        assert res_empty.exit_code == 0, res_empty.stderr
        empty_by_id = {q["id"]: q for q in json.loads(res_empty.stdout)["questions"]}
        assert empty_by_id["harden_rounds"]["recommended"] == 0
        assert empty_by_id["scouts"]["recommended"] == []

    def test_answers_from_file_and_stdin_writes_run_file_and_reports_all_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = _env(tmp_path)
        secret_ant = "sk-ant-secret-never-appear"
        secret_oai = "sk-oai-secret-never-appear"
        env_vars = {"ANTHROPIC_API_KEY": secret_ant, "OPENAI_API_KEY": secret_oai}
        monkeypatch.setenv("ANTHROPIC_API_KEY", secret_ant)
        monkeypatch.setenv("OPENAI_API_KEY", secret_oai)
        det = _fake_detected(tmp_path, env_vars, {"claude"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)

        answers = {
            "mode": "benchmark",
            "env": str(env_dir),
            "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
            "count": 8,
            "bands": ["0.0-0.34"],
            "max_tasks": 24,
            "max_minutes": 120,
            "out": str(tmp_path / "bench"),
            "harden_rounds": 2,
        }
        ans_file = tmp_path / "answers.json"
        ans_file.write_text(json.dumps(answers), encoding="utf-8")
        out_from_file = tmp_path / "from-file.toml"
        out_from_stdin = tmp_path / "from-stdin.toml"

        r_file = CliRunner().invoke(
            app, ["init", "--answers", str(ans_file), "-o", str(out_from_file), "--json"]
        )
        assert r_file.exit_code == 0, r_file.output
        doc_file = json.loads(r_file.stdout)
        assert doc_file["version"] == 1
        assert doc_file["ok"] is True
        assert doc_file["run_file"] == str(out_from_file)
        choices = {(c["role"], c["alias"]): c for c in doc_file["harness_choices"]}
        assert choices[("target", "a")]["harness"] == "claude-code"
        assert choices[("target", "b")]["harness"] == "terminus-2"

        r_stdin = CliRunner().invoke(
            app,
            ["init", "--answers", "-", "-o", str(out_from_stdin), "--json"],
            input=json.dumps(answers),
        )
        assert r_stdin.exit_code == 0, r_stdin.output
        assert (
            out_from_file.read_text(encoding="utf-8")
            == out_from_stdin.read_text(encoding="utf-8")
        )
        written_text = out_from_file.read_text(encoding="utf-8")
        assert secret_ant not in written_text and secret_oai not in written_text
        assert secret_ant not in r_file.stdout and secret_oai not in r_file.stdout

        # Invalid answers report ALL errors together as pure JSON on stdout.
        bad = {"mode": "nope", "count": -1, "concurrent": 0, "harden_rounds": 10, "targets": []}
        r_bad = CliRunner().invoke(
            app, ["init", "--answers", "-", "--json"], input=json.dumps(bad)
        )
        assert r_bad.exit_code == 1
        err_doc = json.loads(r_bad.stdout)
        assert err_doc["version"] == 1
        assert err_doc["ok"] is False
        assert err_doc["error"]["code"] == "invalid_answers"
        assert err_doc["error"]["next_command"]
        issue_ids = {item["id"] for item in err_doc["error"]["details"]}
        expected_ids = {"mode", "env", "targets", "count", "concurrent", "harden_rounds"}
        assert expected_ids.issubset(issue_ids)

    def test_never_prompts_without_terminal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        det = _fake_detected(tmp_path, {}, set())
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)
        monkeypatch.setattr("touchstone.cli.init._is_interactive_terminal", lambda: False)

        def _forbid_input(_prompt: str = "") -> str:
            raise AssertionError("Must never prompt without TTY")

        monkeypatch.setattr("builtins.input", _forbid_input)

        r_plain = CliRunner().invoke(app, ["init"])
        assert r_plain.exit_code == 2
        assert "no_tty" in r_plain.stderr
        assert "touchstone init --questions --json" in r_plain.stderr

        r_json = CliRunner().invoke(app, ["init", "--json"])
        assert r_json.exit_code == 2
        doc = json.loads(r_json.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is False
        assert doc["error"]["code"] == "no_tty"

    def test_terminal_and_json_flows_produce_identical_run_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = _env(tmp_path)
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-oai-test"}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
        det = _fake_detected(tmp_path, env_vars, {"claude", "codex"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)
        monkeypatch.setattr("touchstone.cli.init._is_interactive_terminal", lambda: True)

        # Core benchmark prompts in exact QUESTION_SPECS order:
        # mode, env, targets, count, bands, max_tasks, max_minutes, out, author, triage,
        # concurrent, profile, harden_rounds, then "Configure advanced options? [y/N]"
        terminal_lines = iter(
            [
                "",  # mode -> benchmark
                str(env_dir),  # env
                "a=claude-opus-4-6, b=gpt-5.2",  # targets
                "12",  # count
                "",  # bands -> ["0.0-0.34"]
                "30",  # max_tasks
                "180",  # max_minutes
                str(tmp_path / "bench"),  # out
                "",  # author -> auto
                "",  # triage -> auto
                "",  # concurrent -> 4
                "",  # profile -> default
                "2",  # harden_rounds
                "",  # advanced? N
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(terminal_lines))

        term_out = tmp_path / "term.toml"
        r_term = CliRunner().invoke(app, ["init", "-o", str(term_out)])
        assert r_term.exit_code == 0, r_term.output

        json_answers = {
            "mode": "benchmark",
            "env": str(env_dir),
            "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
            "count": 12,
            "bands": ["0.0-0.34"],
            "max_tasks": 30,
            "max_minutes": 180,
            "out": str(tmp_path / "bench"),
            "harden_rounds": 2,
        }
        json_out = tmp_path / "json.toml"
        r_json = CliRunner().invoke(
            app,
            ["init", "--answers", "-", "-o", str(json_out), "--json"],
            input=json.dumps(json_answers),
        )
        assert r_json.exit_code == 0, r_json.output
        assert term_out.read_text(encoding="utf-8") == json_out.read_text(encoding="utf-8")
        assert load_run_file(term_out) == load_run_file(json_out)

    def test_factory_terminal_with_advanced_options_matches_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = _env(tmp_path / "factory-env")
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-oai-test"}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
        det = _fake_detected(tmp_path, env_vars, {"claude", "codex"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)
        monkeypatch.setattr("touchstone.cli.init._is_interactive_terminal", lambda: True)

        # Factory core prompts: mode, env, targets, when, max_tasks, max_kept, max_minutes,
        # out, author, triage, concurrent, profile, harden_rounds, then advanced = y:
        # solver_k, probe_first, short_circuit, fast_kill_sec, require_zero_audit, from_tasks,
        # pack, survey_file, src, author_concurrency, author_timeout, harness_overrides,
        # failed_dir, keep_on_drop, backend, ledger, jobs_dir.
        terminal_lines = iter(
            [
                "factory",
                str(env_dir),
                "a=claude-opus-4-6, b=gpt-5.2",
                "fails(a, 3) and fails(b, 3)",
                "40",
                "10",
                "240",
                str(tmp_path / "bank"),
                "",
                "",
                "6",
                "realism",
                "1",
                "y",
                "4",  # solver_k
                "yes",  # probe_first
                "yes",  # short_circuit
                "600",  # fast_kill_sec
                "",  # require_zero_audit -> true
                "",  # from_tasks
                "",  # pack
                "",  # survey_file
                "",  # src
                "2",  # author_concurrency
                "5400",  # author_timeout
                "a=terminus-2",  # harness_overrides
                "",  # failed_dir
                "yes",  # keep_on_drop
                "",  # backend
                "off",  # ledger
                "",  # jobs_dir
                "",  # scouts
                "",  # agent_limits
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(terminal_lines))
        term_out = tmp_path / "fact-term.toml"
        r_term = CliRunner().invoke(app, ["init", "-o", str(term_out)])
        assert r_term.exit_code == 0, r_term.output

        json_answers = {
            "mode": "factory",
            "env": str(env_dir),
            "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
            "when": "fails(a, 3) and fails(b, 3)",
            "max_tasks": 40,
            "max_kept": 10,
            "max_minutes": 240,
            "out": str(tmp_path / "bank"),
            "concurrent": 6,
            "profile": "realism",
            "harden_rounds": 1,
            "solver_k": 4,
            "probe_first": True,
            "short_circuit": True,
            "fast_kill_sec": 600,
            "author_concurrency": 2,
            "author_timeout": 5400,
            "harness_overrides": {"a": "terminus-2"},
            "keep_on_drop": True,
            "ledger": "off",
        }
        json_out = tmp_path / "fact-json.toml"
        r_json = CliRunner().invoke(
            app,
            ["init", "--answers", "-", "-o", str(json_out), "--json"],
            input=json.dumps(json_answers),
        )
        assert r_json.exit_code == 0, r_json.output
        assert term_out.read_text(encoding="utf-8") == json_out.read_text(encoding="utf-8")
        loaded = load_run_file(term_out)
        assert loaded.targets[0].agent == "terminus-2"
        assert loaded.probe_first is True and loaded.short_circuit is True
        assert loaded.harden_rounds == 1 and loaded.profile == "realism"

    def test_questions_plain_and_toml_answers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = _env(tmp_path / "toml-env")
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        det = _fake_detected(tmp_path, env_vars, {"claude"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)

        r_q = CliRunner().invoke(app, ["init", "--questions"])
        assert r_q.exit_code == 0
        assert "Backend: local" in r_q.stdout
        assert "ask_person" in r_q.stdout

        toml_answers = tmp_path / "answers.toml"
        toml_answers.write_text(
            f'mode = "benchmark"\nenv = "{env_dir}"\ntargets = ["claude-opus-4-6"]\ncount = 5\n',
            encoding="utf-8",
        )
        out_path = tmp_path / "from-toml.toml"
        r_toml = CliRunner().invoke(
            app, ["init", "--answers", str(toml_answers), "-o", str(out_path)]
        )
        assert r_toml.exit_code == 0, r_toml.output
        assert f"Wrote {out_path}" in r_toml.stdout
        assert load_run_file(out_path).count == 5


class TestRunCli:
    def _write_sample_run_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str = "benchmark"
    ) -> Path:
        env_root = tmp_path / f"env-{mode}"
        env_dir = _env(env_root)
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-secret-run", "OPENAI_API_KEY": "sk-oai-secret-run"}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-run")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-secret-run")
        det = _fake_detected(tmp_path, env_vars, {"claude", "codex"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)
        answers: dict[str, Any] = {
            "mode": mode,
            "env": str(env_dir),
            "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
            "out": str(tmp_path / ("bench" if mode == "benchmark" else "bank")),
            "max_tasks": 20,
            "max_minutes": 90,
        }
        if mode == "benchmark":
            answers["count"] = 2
            answers["bands"] = ["0.0-0.34"]
        else:
            answers["when"] = "fails(a, 3) and fails(b, 3)"
            answers["max_kept"] = 5
        run_path = tmp_path / f"{mode}-run.toml"
        res = CliRunner().invoke(
            app,
            ["init", "--answers", "-", "-o", str(run_path), "--json"],
            input=json.dumps(answers),
        )
        assert res.exit_code == 0, res.output
        return run_path

    def test_dry_run_starts_nothing_and_returns_full_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_path = self._write_sample_run_file(tmp_path, monkeypatch)

        with (
            patch(
                "touchstone.cli.run.run_engine",
                side_effect=AssertionError("must not start engine"),
            ),
            patch(
                "touchstone.cli.common.prepare_backend",
                side_effect=AssertionError("must not prepare backend"),
            ),
            patch(
                "touchstone.cli.common.open_settings_ledger",
                side_effect=AssertionError("must not open ledger"),
            ),
            patch(
                "touchstone.backends.local.run_subprocess",
                side_effect=AssertionError("must not call docker"),
            ),
        ):
            r_json = CliRunner().invoke(app, ["run", str(run_path), "--dry-run", "--json"])
            r_plain = CliRunner().invoke(app, ["run", str(run_path), "--dry-run"])

        assert r_json.exit_code == 0, r_json.output
        assert r_json.stderr == ""
        doc = json.loads(r_json.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is True
        assert doc["dry_run"] is True
        assert doc["concurrent"] == 4
        assert doc["run_dir"] == str(tmp_path / "bench" / ".touchstone")
        assert len(doc["writers"]) == 1
        assert doc["writers"][0]["harness"] == "claude-code"
        assert "ANTHROPIC_API_KEY" in doc["writers"][0]["account"]
        assert len(doc["solvers"]) == 2
        assert doc["solvers"][0]["harness"] == "claude-code"
        assert doc["solvers"][1]["harness"] == "codex"
        assert "OPENAI_API_KEY" in doc["solvers"][1]["account"]
        assert doc["triage"]["harness"] == "claude-code"
        assert "0% to 34%" in doc["keep_rule"]["plain"]
        assert doc["limits"]["target_kept"] == 2
        assert doc["limits"]["max_tasks"] == 20
        assert doc["limits"]["max_minutes"] == 90.0
        assert "sk-ant-secret-run" not in r_json.stdout
        assert "sk-oai-secret-run" not in r_json.stdout

        assert r_plain.exit_code == 0, r_plain.output
        assert "Keep rule:" in r_plain.stdout and "Writers:" in r_plain.stdout

    def test_foreground_benchmark_and_factory_json_logs_go_to_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bench_file = self._write_sample_run_file(tmp_path, monkeypatch, mode="benchmark")
        bench_out = tmp_path / "bench"

        async def _fake_bench(opts):
            assert opts.quiet is True
            assert opts.on_event is not None
            opts.on_event("Kept: task-0")
            return _summary("benchmark", bench_out, total_kept=2)

        with (
            patch("touchstone.cli.run.run_engine", side_effect=_fake_bench),
            patch(
                "touchstone.cli.run.build_benchmark_report",
                return_value={"achieved_count": 2, "models": {}},
            ),
            patch(
                "touchstone.cli.run.write_benchmark_report",
                return_value=(bench_out / "benchmark.json", bench_out / "results.md"),
            ),
        ):
            r_ok = CliRunner().invoke(app, ["run", str(bench_file), "--json"])
        assert r_ok.exit_code == 0, r_ok.stderr
        assert "Kept: task-0" in r_ok.stderr
        assert "Kept: task-0" not in r_ok.stdout
        doc = json.loads(r_ok.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is True
        assert doc["achieved_count"] == 2
        assert doc["run_dir"] == str(bench_out / ".touchstone")

        # Goal not met exits 1 with pure JSON error on stdout.
        short_summary = _summary("benchmark", bench_out, total_kept=1, stopped="max_tasks_reached")
        with (
            patch("touchstone.cli.run.run_engine", AsyncMock(return_value=short_summary)),
            patch(
                "touchstone.cli.run.build_benchmark_report",
                return_value={"achieved_count": 1, "models": {}},
            ),
            patch(
                "touchstone.cli.run.write_benchmark_report",
                return_value=(bench_out / "benchmark.json", bench_out / "results.md"),
            ),
        ):
            r_short = CliRunner().invoke(app, ["run", str(bench_file), "--json"])
        assert r_short.exit_code == 1
        short_doc = json.loads(r_short.stdout)
        assert short_doc["version"] == 1
        assert short_doc["ok"] is False
        assert short_doc["error"]["code"] == "goal_not_met"

        # Factory foreground --json.
        fact_file = self._write_sample_run_file(tmp_path, monkeypatch, mode="factory")
        fact_out = tmp_path / "bank"
        fact_summary = _summary("factory", fact_out, total_kept=3)
        with (
            patch("touchstone.cli.run.run_engine", AsyncMock(return_value=fact_summary)),
            patch("touchstone.cli.run.write_bank_index", return_value=fact_out / "bank.json"),
        ):
            r_fact = CliRunner().invoke(app, ["run", str(fact_file), "--json"])
        assert r_fact.exit_code == 0, r_fact.output
        fdoc = json.loads(r_fact.stdout)
        assert fdoc["version"] == 1
        assert fdoc["ok"] is True
        assert fdoc["bank_json"] == str(fact_out / "bank.json")

    def test_detach_delegates_to_start_detached_and_handles_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_path = self._write_sample_run_file(tmp_path, monkeypatch)

        called: list[Path] = []

        def _fake_start_detached(rf: Path) -> dict[str, Any]:
            called.append(Path(rf))
            return {
                "run_id": "run-abc123",
                "run_dir": str(tmp_path / "bench" / ".touchstone"),
                "status_command": f"touchstone status {tmp_path / 'bench'} --json",
            }

        with patch("touchstone.cli.run.start_detached", side_effect=_fake_start_detached):
            r_det = CliRunner().invoke(app, ["run", str(run_path), "--detach", "--json"])
            r_plain = CliRunner().invoke(app, ["run", str(run_path), "--detach"])
        assert r_det.exit_code == 0, r_det.output
        assert called == [run_path, run_path]
        det_doc = json.loads(r_det.stdout)
        assert det_doc["version"] == 1
        assert det_doc["ok"] is True
        assert det_doc["run_id"] == "run-abc123"
        assert r_plain.exit_code == 0, r_plain.output
        assert "Started detached run run-abc123" in r_plain.stdout

        # Runtime errors from start_detached emit pure JSON error.
        with patch("touchstone.cli.run.start_detached", side_effect=RuntimeError("spawn failed")):
            r_err = CliRunner().invoke(app, ["run", str(run_path), "--detach", "--json"])
        assert r_err.exit_code == 1
        err_doc = json.loads(r_err.stdout)
        assert err_doc["version"] == 1
        assert err_doc["ok"] is False
        assert err_doc["error"]["code"] == "run_error"

        # --dry-run + --detach rejected cleanly.
        r_conflict = CliRunner().invoke(
            app, ["run", str(run_path), "--dry-run", "--detach", "--json"]
        )
        assert r_conflict.exit_code == 1
        assert json.loads(r_conflict.stdout)["error"]["code"] == "validation_error"

    def test_missing_run_file_and_missing_credentials_emit_pure_json_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enable_credential_preflight
    ) -> None:
        res = CliRunner().invoke(app, ["run", str(tmp_path / "nope.toml"), "--dry-run", "--json"])
        assert res.exit_code == 1
        doc = json.loads(res.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is False
        assert doc["error"]["code"] == "invalid_run_file"
        assert doc["error"]["next_command"]

        run_path = self._write_sample_run_file(tmp_path, monkeypatch)
        enable_credential_preflight(environ={})
        with patch(
            "touchstone.cli.common.prepare_backend",
            side_effect=AssertionError("backend must not load when credentials fail"),
        ):
            r_cred = CliRunner().invoke(app, ["run", str(run_path), "--json"])
        assert r_cred.exit_code == 1
        cdoc = json.loads(r_cred.stdout)
        assert cdoc["version"] == 1
        assert cdoc["ok"] is False
        assert cdoc["error"]["code"] == "missing_credentials"
        assert cdoc["error"]["next_command"] == "touchstone check --json"


class TestCheckJsonCli:
    def test_check_json_success_and_error_contract(
        self, tmp_path: Path, enable_credential_preflight
    ) -> None:
        secret = "sk-ant-check-secret-777"
        enable_credential_preflight(environ={"ANTHROPIC_API_KEY": secret})
        fake_backend = type("_Ok", (), {"name": "local"})()
        with (
            patch("touchstone.cli.check.select_backend", return_value=fake_backend),
            patch(
                "touchstone.cli.check.run_backend_check",
                AsyncMock(return_value=("linux/amd64", 1.0)),
            ),
        ):
            ok = CliRunner().invoke(
                app,
                [
                    "check", "--backend", "local",
                    "-a", "claude-code", "-m", "anthropic/claude-opus-4-6", "--json",
                ],
            )
        assert ok.exit_code == 0, ok.output
        assert ok.stderr == ""
        doc = json.loads(ok.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is True
        assert doc["credentials_ok"] is True
        assert doc["backend"] == {"name": "local", "arch": "linux/amd64", "oracle_reward": 1.0}
        assert secret not in ok.stdout

        # Credential failure emits pure JSON error.
        enable_credential_preflight(environ={})
        bad_cred = CliRunner().invoke(
            app,
            [
                "check", "--no-backend",
                "-a", "claude-code", "-m", "anthropic/claude-opus-4-6", "--json",
            ],
        )
        assert bad_cred.exit_code == 1
        cred_doc = json.loads(bad_cred.stdout)
        assert cred_doc["version"] == 1
        assert cred_doc["ok"] is False
        assert cred_doc["error"]["code"] == "missing_credentials"
        assert cred_doc["error"]["next_command"]

        # Backend failure emits pure JSON error.
        with (
            patch("touchstone.cli.check.select_backend", return_value=fake_backend),
            patch(
                "touchstone.cli.check.run_backend_check",
                AsyncMock(side_effect=RuntimeError("docker daemon not running")),
            ),
        ):
            bad_be = CliRunner().invoke(app, ["check", "--backend", "local", "--json"])
        assert bad_be.exit_code == 1
        be_doc = json.loads(bad_be.stdout)
        assert be_doc["version"] == 1
        assert be_doc["ok"] is False
        assert be_doc["error"]["code"] == "backend_error"
        assert "docker daemon not running" in be_doc["error"]["message"]
        assert be_doc["error"]["next_command"] == "touchstone init --questions --json"

    def test_json_errors_always_emit_one_json_object_even_on_config_or_usage_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Broken touchstone.toml -> config_error JSON on init --questions --json.
        bad_cfg = tmp_path / "touchstone.toml"
        bad_cfg.write_text("[backend\nbroken", encoding="utf-8")
        monkeypatch.setenv("TOUCHSTONE_CONFIG", str(bad_cfg))
        r_cfg = CliRunner().invoke(app, ["init", "--questions", "--json"])
        assert r_cfg.exit_code == 1
        cfg_doc = json.loads(r_cfg.stdout)
        assert cfg_doc["version"] == 1
        assert cfg_doc["ok"] is False
        assert cfg_doc["error"]["code"] == "config_error"

        # Usage error with --json emits one JSON object.
        r_bad = CliRunner().invoke(app, ["init", "--not-a-flag", "--json"])
        assert r_bad.exit_code == 2
        bad_doc = json.loads(r_bad.stdout)
        assert bad_doc["version"] == 1
        assert bad_doc["ok"] is False
        assert bad_doc["error"]["code"] == "usage_error"

        # Unexpected exception inside a --json command still emits one JSON object.
        monkeypatch.setattr(
            "touchstone.cli.init.detect_environment",
            lambda: (_ for _ in ()).throw(RuntimeError("unexpected boom")),
        )
        r_boom = CliRunner().invoke(app, ["init", "--questions", "--json"])
        assert r_boom.exit_code == 1
        boom_doc = json.loads(r_boom.stdout)
        assert boom_doc["version"] == 1
        assert boom_doc["ok"] is False
        assert boom_doc["error"]["code"] == "internal_error"
        assert "unexpected boom" in boom_doc["error"]["message"]


class TestSkepticSetupAndRunGuards:
    def test_answers_stdin_refuses_tty_without_hanging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        det = _fake_detected(tmp_path, {}, set())
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)

        monkeypatch.setattr("touchstone.cli.init._stdin_is_tty", lambda: True)
        res = CliRunner().invoke(app, ["init", "--answers", "-", "--json"])
        assert res.exit_code == 1
        doc = json.loads(res.stdout)
        assert doc["version"] == 1
        assert doc["ok"] is False
        assert doc["error"]["code"] == "invalid_answers"
        assert "piped input" in doc["error"]["message"]

    def test_answers_rejects_nested_secret_keys_in_target_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = _env(tmp_path)
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-env-1"}
        det = _fake_detected(tmp_path, env_vars, {"claude"})
        monkeypatch.setattr("touchstone.cli.init.detect_environment", lambda: det)
        leaked = "sk-ant-never-echo-nested-99999"
        answers = {
            "mode": "benchmark",
            "env": str(env_dir),
            "targets": [
                {
                    "alias": "a",
                    "model": "claude-opus-4-6",
                    "kwargs": {"api_key": leaked},
                }
            ],
            "count": 2,
        }
        res = CliRunner().invoke(
            app, ["init", "--answers", "-", "--json"], input=json.dumps(answers)
        )
        assert res.exit_code == 1
        assert leaked not in res.stdout
        assert leaked not in res.stderr
        doc = json.loads(res.stdout)
        assert doc["ok"] is False
        assert any(
            item["id"] == "targets" and "Credential key" in item["message"]
            for item in doc["error"]["details"]
        )

    def test_foreground_run_refuses_double_start_when_worker_lock_held(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from touchstone.runs import _acquire_worker_lock, _release_worker_lock

        run_path = TestRunCli()._write_sample_run_file(tmp_path, monkeypatch)
        run_dir = tmp_path / "bench" / ".touchstone"
        lock = _acquire_worker_lock(run_dir)
        assert lock is not None
        try:
            with patch(
                "touchstone.cli.run.run_engine",
                side_effect=AssertionError("must not start duplicate foreground engine"),
            ):
                res = CliRunner().invoke(app, ["run", str(run_path), "--json"])
            assert res.exit_code == 1
            doc = json.loads(res.stdout)
            assert doc["version"] == 1
            assert doc["ok"] is False
            assert doc["error"]["code"] == "run_already_running"
            assert "touchstone status" in doc["error"]["next_command"]
        finally:
            _release_worker_lock(lock)
