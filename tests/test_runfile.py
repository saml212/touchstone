"""Offline unit tests for touchstone-run.toml, EngineOptions parity, and answer resolution."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import pytest
from fakes import _env, _task
from typer.testing import CliRunner

from touchstone.agents.harnesses import detect_environment
from touchstone.backends.base import CommandResult
from touchstone.capacity import AgentLimit
from touchstone.cli import app
from touchstone.cli.init import resolve_answers
from touchstone.conditions import TargetSpec
from touchstone.modes import EngineOptions, EngineSummary
from touchstone.runfile import (
    RUNFILE_NAME,
    RunPlan,
    load_run_file,
    write_run_file,
)
from touchstone.settings import Settings


def _fake_detected(tmp_path: Path, env: dict[str, str], clis: set[str], backend: str = "local"):
    return detect_environment(
        settings=Settings(backend=backend),
        environ=env,
        home=tmp_path,
        which=lambda name: f"/bin/{name}" if name in clis else None,
        runner=lambda cmd, **kw: CommandResult(returncode=0, stdout="linux/amd64|8|17179869184\n"),
        cwd=tmp_path,
    )


def _assert_engine_options_equal(left: EngineOptions, right: EngineOptions) -> None:
    """Compare every EngineOptions field (checking Condition by value, not AST identity)."""
    skip = {"backend", "ledger", "on_event", "env_type", "condition"}
    for f in fields(EngineOptions):
        if f.name in skip:
            continue
        assert getattr(left, f.name) == getattr(right, f.name), f"Mismatch in {f.name}"
    assert left.condition.expression == right.condition.expression
    assert left.condition.required_models == right.condition.required_models
    assert left.condition.min_runs(left.solver_k) == right.condition.min_runs(right.solver_k)


def _empty_summary(mode: str, out: Path) -> EngineSummary:
    return EngineSummary(
        mode=mode,
        out=out,
        existing_kept=0,
        added_kept=0,
        total_kept=0,
        attempted=0,
        dropped_fence=0,
        dropped_gate=0,
        dropped_condition=0,
        skipped_duplicate=0,
        ledger_hits=0,
        busy_skips=0,
        solver_errors=0,
        stopped_reason="completed",
        kept_tasks=(),
    )


class TestRunFileRoundTrip:
    def test_benchmark_round_trip_with_kwargs_harden_and_scouts_room(self, tmp_path: Path) -> None:
        plan = RunPlan(
            mode="benchmark",
            out=tmp_path / "bench",
            env=tmp_path / "env",
            targets=(
                TargetSpec(alias="a", agent="claude-code", model="anthropic/claude-opus-4-6"),
                TargetSpec(
                    alias="b",
                    agent="codex",
                    model="openai/gpt-5.2",
                    kwargs={"reasoning_effort": "high"},
                ),
            ),
            scouts=(
                TargetSpec(alias="s", agent="terminus-2", model="anthropic/claude-sonnet-4-5"),
            ),
            count=12,
            bands=("0.0-0.34", "a=0.0-0.5"),
            author_agent="claude-code",
            author_model="anthropic/claude-opus-4-6",
            author_timeout=5400.0,
            author_concurrency=2,
            triage_agent="claude-code",
            triage_model="anthropic/claude-opus-4-6",
            require_zero_audit=True,
            max_tasks=40,
            max_minutes=180.0,
            concurrent=6,
            agent_limits=(
                AgentLimit("claude-code", None, 2),
                AgentLimit("codex", "openai/gpt-5.2", 1),
            ),
            profile="realism",
            solver_k=4,
            harden_rounds=2,
            probe_first=True,
            short_circuit=True,
            fast_kill_sec=600.0,
            failed_dir=tmp_path / "rejected",
            backend="local",
            ledger="off",
        )
        run_path = write_run_file(plan, tmp_path / RUNFILE_NAME)
        loaded = load_run_file(run_path)
        assert loaded == plan
        assert loaded.run_dir == (tmp_path / "bench" / ".touchstone")
        assert loaded.scouts == plan.scouts
        assert loaded.engine_options().scouts == plan.scouts
        assert loaded.engine_options().agent_limits == plan.agent_limits

    def test_factory_curation_round_trip(self, tmp_path: Path) -> None:
        bank_src = tmp_path / "src-bank"
        _task(bank_src, "t1")
        plan = RunPlan(
            mode="factory",
            out=tmp_path / "curated",
            from_tasks=(bank_src,),
            targets=(TargetSpec(alias="a", agent="terminus-2", model="openai/gpt-5.2"),),
            when="fails(a, 3)",
            triage_agent="terminus-2",
            triage_model="openai/gpt-5.2",
            max_kept=15,
            max_tasks=50,
            keep_on_drop=True,
        )
        run_path = write_run_file(plan, tmp_path / "factory-run.toml")
        loaded = load_run_file(run_path)
        assert loaded == plan
        opts = loaded.engine_options()
        assert opts.mode == "factory"
        assert opts.evaluate_all_targets is False
        assert opts.agent is None
        assert opts.from_tasks == (bank_src,)
        assert opts.max_kept == 15

    def test_rejects_secret_keys_and_invalid_schemas(self, tmp_path: Path) -> None:
        secret_file = tmp_path / "secret.toml"
        secret_file.write_text(
            'version = 1\nmode = "benchmark"\nout = "./b"\ncount = 5\nbands = ["0.0-0.5"]\n'
            'api_key = "sk-ant-nope"\n[[targets]]\nalias = "a"\nagent = "oracle"\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Credential key"):
            load_run_file(secret_file)

        bad_ver = tmp_path / "badver.toml"
        bad_ver.write_text('version = 99\nmode = "benchmark"\nout = "./b"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported run file version"):
            load_run_file(bad_ver)

        no_triage = tmp_path / "notriage.toml"
        no_triage.write_text(
            'version = 1\nmode = "factory"\nout = "./b"\nenv = "./e"\n'
            'condition = "fails(a, 3)"\n[author]\nagent = "claude-code"\n'
            '[[targets]]\nalias = "a"\nagent = "claude-code"\n'
            'model = "anthropic/claude-opus-4-6"\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="0/k"):
            load_run_file(no_triage)


class TestCliEngineOptionsParity:
    def test_benchmark_run_file_matches_cli_flags(self, tmp_path: Path) -> None:
        env_dir = _env(tmp_path)
        out_dir = tmp_path / "bench"
        captured: dict[str, EngineOptions] = {}

        async def _capture(opts: EngineOptions) -> EngineSummary:
            captured["cli"] = opts
            return _empty_summary("benchmark", out_dir)

        with (
            patch("touchstone.cli.modes.run_engine", side_effect=_capture),
            patch(
                "touchstone.cli.modes.build_benchmark_report",
                return_value={"achieved_count": 5, "models": {}},
            ),
            patch(
                "touchstone.cli.modes.write_benchmark_report",
                return_value=(out_dir / "benchmark.json", out_dir / "results.md"),
            ),
            patch("touchstone.cli.modes.render_results_table", return_value=""),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env_dir),
                    "-o", str(out_dir),
                    "-a", "claude-code",
                    "-m", "anthropic/claude-opus-4-6",
                    "--target", "a=claude-code:anthropic/claude-opus-4-6",
                    "--target", "b=codex:openai/gpt-5.2?reasoning_effort=high",
                    "--band", "0.0-0.34",
                    "--band", "a=0.0-0.5",
                    "--count", "5",
                    "--triage-agent", "claude-code",
                    "--triage-model", "anthropic/claude-opus-4-6",
                    "--scout", "s=terminus-2:anthropic/claude-sonnet-4-5",
                    "--n-concurrent", "6",
                    "--limit", "claude-code=2",
                    "--author-concurrency", "2",
                    "--author-timeout", "4200",
                    "--harden-rounds", "2",
                    "--solver-k", "4",
                    "--probe-first",
                    "--short-circuit",
                    "--fast-kill-sec", "900",
                    "--max-tasks", "25",
                    "--max-minutes", "120",
                    "--profile", "realism",
                ],
            )
        assert res.exit_code == 0, res.output

        plan = RunPlan(
            mode="benchmark",
            env=env_dir,
            out=out_dir,
            author_agent="claude-code",
            author_model="anthropic/claude-opus-4-6",
            targets=(
                TargetSpec(alias="a", agent="claude-code", model="anthropic/claude-opus-4-6"),
                TargetSpec(
                    alias="b",
                    agent="codex",
                    model="openai/gpt-5.2",
                    kwargs={"reasoning_effort": "high"},
                ),
            ),
            bands=("0.0-0.34", "a=0.0-0.5"),
            count=5,
            triage_agent="claude-code",
            triage_model="anthropic/claude-opus-4-6",
            scouts=(
                TargetSpec(alias="s", agent="terminus-2", model="anthropic/claude-sonnet-4-5"),
            ),
            concurrent=6,
            agent_limits=(AgentLimit("claude-code", None, 2),),
            author_concurrency=2,
            author_timeout=4200.0,
            harden_rounds=2,
            solver_k=4,
            probe_first=True,
            short_circuit=True,
            fast_kill_sec=900.0,
            max_tasks=25,
            max_minutes=120.0,
            profile="realism",
        )
        loaded = load_run_file(write_run_file(plan, tmp_path / RUNFILE_NAME))
        _assert_engine_options_equal(loaded.engine_options(), captured["cli"])

    def test_factory_run_file_matches_cli_flags(self, tmp_path: Path) -> None:
        src_bank = tmp_path / "src"
        _task(src_bank, "t1")
        out_dir = tmp_path / "bank"
        captured: dict[str, EngineOptions] = {}

        async def _capture(opts: EngineOptions) -> EngineSummary:
            captured["cli"] = opts
            return _empty_summary("factory", out_dir)

        with (
            patch("touchstone.cli.modes.run_engine", side_effect=_capture),
            patch("touchstone.cli.modes.write_bank_index", return_value=out_dir / "bank.json"),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "factory",
                    "--from-tasks", str(src_bank),
                    "--bank", str(out_dir),
                    "--target", "a=terminus-2:anthropic/claude-opus-4-6",
                    "--when", "fails(a, 3)",
                    "--triage-agent", "terminus-2",
                    "--triage-model", "anthropic/claude-opus-4-6",
                    "--max-kept", "10",
                    "--max-tasks", "30",
                    "--max-minutes", "90",
                    "--probe-first",
                    "--keep-on-drop",
                ],
            )
        assert res.exit_code == 0, res.output

        plan = RunPlan(
            mode="factory",
            from_tasks=(src_bank,),
            out=out_dir,
            targets=(TargetSpec(alias="a", agent="terminus-2", model="anthropic/claude-opus-4-6"),),
            when="fails(a, 3)",
            triage_agent="terminus-2",
            triage_model="anthropic/claude-opus-4-6",
            max_kept=10,
            max_tasks=30,
            max_minutes=90.0,
            probe_first=True,
            keep_on_drop=True,
        )
        loaded = load_run_file(write_run_file(plan, tmp_path / "factory.toml"))
        _assert_engine_options_equal(loaded.engine_options(), captured["cli"])


class TestResolveAnswers:
    def test_reports_all_missing_and_invalid_answers_together(self, tmp_path: Path) -> None:
        det = _fake_detected(tmp_path, {}, set())
        plan, _, issues = resolve_answers(
            {
                "mode": "bogus",
                "count": 0,
                "concurrent": -4,
                "harden_rounds": 9,
                "profile": "unknown-prof",
                "targets": [],
                "keep_on_drop": True,
                "failed_dir": str(tmp_path / "rej"),
                "max_minutes": -5,
                "unknown_flag": True,
                "anthropic_api_key": "sk-never-store",
            },
            detected=det,
            environ={},
            home=tmp_path,
            which=lambda _: None,
        )
        assert plan is None
        ids = {i.id for i in issues}
        assert {
            "mode",
            "env",
            "targets",
            "count",
            "concurrent",
            "harden_rounds",
            "profile",
            "failed_dir",
            "max_minutes",
            "unknown_flag",
            "anthropic_api_key",
        }.issubset(ids)
        for issue in issues:
            assert issue.message
            assert issue.fix
            assert "sk-never-store" not in issue.message

    def test_resolves_models_auto_triage_and_overrides(self, tmp_path: Path) -> None:
        env_dir = _env(tmp_path)
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-1", "OPENAI_API_KEY": "sk-oai-1"}
        det = _fake_detected(tmp_path, env_vars, {"claude", "codex"})
        plan, choices, issues = resolve_answers(
            {
                "mode": "benchmark",
                "env": str(env_dir),
                "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
                "harness_overrides": {"a": "terminus-2"},
                "count": 10,
                "bands": ["0.0-0.34"],
                "harden_rounds": 2,
                "scouts": ["s=claude-sonnet-4-5"],
                "concurrent": "auto",
                "agent_limits": ["claude-code=2"],
                "max_tasks": 30,
                "max_minutes": 180,
            },
            detected=det,
            environ=env_vars,
            home=tmp_path,
            which=lambda name: f"/bin/{name}" if name in {"claude", "codex"} else None,
        )
        assert issues == []
        assert plan is not None
        assert plan.targets[0].agent == "terminus-2"
        assert plan.targets[1].agent == "codex"
        assert plan.scouts[0].alias == "s"
        assert plan.scouts[0].agent == "claude-code"
        assert plan.author_agent == "terminus-2"
        assert plan.triage_agent == "terminus-2"
        assert plan.concurrent == "auto"
        assert plan.agent_limits == (AgentLimit("claude-code", None, 2),)
        assert plan.harden_rounds == 2
        assert any(
            c["role"] == "target" and c["alias"] == "a" and c["harness"] == "terminus-2"
            for c in choices
        )
        assert any(
            c["role"] == "target" and c["alias"] == "b" and c["harness"] == "codex"
            for c in choices
        )

    def test_init_recommends_study_and_harden_loop_and_target_scouts(
        self, tmp_path: Path
    ) -> None:
        env_dir = _env(tmp_path / "loop-env")
        env_vars = {"ANTHROPIC_API_KEY": "sk-ant-1", "OPENAI_API_KEY": "sk-oai-1"}
        det = _fake_detected(tmp_path, env_vars, {"claude", "codex"})
        which = lambda name: f"/bin/{name}" if name in {"claude", "codex"} else None  # noqa: E731

        # Omitting harden_rounds and scouts recommends 5 rounds and one scout per target model.
        plan, choices, issues = resolve_answers(
            {
                "mode": "benchmark",
                "env": str(env_dir),
                "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
                "count": 5,
            },
            detected=det,
            environ=env_vars,
            home=tmp_path,
            which=which,
        )
        assert issues == []
        assert plan is not None
        assert plan.harden_rounds == 5
        assert plan.scouts == plan.targets
        assert plan.triage_agent == "claude-code"
        assert {c["alias"] for c in choices if c["role"] == "scout"} == {"a", "b"}

        # Explicit harden_rounds=0 disables default scouts; direct RunPlan defaults stay 0/().
        plan_off, _, issues_off = resolve_answers(
            {
                "mode": "benchmark",
                "env": str(env_dir),
                "targets": ["a=claude-opus-4-6", "b=gpt-5.2"],
                "count": 5,
                "harden_rounds": 0,
            },
            detected=det,
            environ=env_vars,
            home=tmp_path,
            which=which,
        )
        assert issues_off == []
        assert plan_off is not None
        assert plan_off.harden_rounds == 0
        assert plan_off.scouts == ()

        # Explicit scouts="none" or [] disables scouts even when harden_rounds > 0.
        for opt_out in ("none", []):
            plan_no_scouts, _, issues_no_scouts = resolve_answers(
                {
                    "mode": "benchmark",
                    "env": str(env_dir),
                    "targets": ["a=claude-opus-4-6"],
                    "count": 5,
                    "harden_rounds": 3,
                    "scouts": opt_out,
                },
                detected=det,
                environ=env_vars,
                home=tmp_path,
                which=which,
            )
            assert issues_no_scouts == []
            assert plan_no_scouts is not None
            assert plan_no_scouts.harden_rounds == 3
            assert plan_no_scouts.scouts == ()

        # When triage is explicitly disabled (with non-zero band), harden_rounds defaults to 0.
        plan_no_triage, _, issues_no_triage = resolve_answers(
            {
                "mode": "benchmark",
                "env": str(env_dir),
                "targets": ["a=claude-opus-4-6"],
                "count": 5,
                "bands": ["0.34-0.67"],
                "triage": "none",
            },
            detected=det,
            environ=env_vars,
            home=tmp_path,
            which=which,
        )
        assert issues_no_triage == []
        assert plan_no_triage is not None
        assert plan_no_triage.harden_rounds == 0
        assert plan_no_triage.scouts == ()
        assert plan_no_triage.triage_agent is None

        # Curating from_tasks with author="none" keeps harden_rounds=0 and scouts=().
        src_bank = tmp_path / "curate-src"
        _task(src_bank, "t1")
        plan_curate, _, issues_curate = resolve_answers(
            {
                "mode": "factory",
                "from_tasks": [str(src_bank)],
                "targets": ["a=claude-opus-4-6"],
                "when": "fails(a, 3)",
                "author": "none",
            },
            detected=det,
            environ=env_vars,
            home=tmp_path,
            which=which,
        )
        assert issues_curate == []
        assert plan_curate is not None
        assert plan_curate.author_agent is None
        assert plan_curate.harden_rounds == 0
        assert plan_curate.scouts == ()

        # Direct RunPlan / CLI defaults stay unchanged (harden_rounds=0, scouts=()).
        direct = RunPlan(
            mode="benchmark",
            env=env_dir,
            out=tmp_path / "direct",
            targets=plan.targets,
            count=5,
            bands=("0.0-0.34",),
            author_agent="claude-code",
            triage_agent="claude-code",
            triage_model="anthropic/claude-opus-4-6",
        )
        assert direct.harden_rounds == 0
        assert direct.scouts == ()
        assert direct.engine_options().harden_rounds == 0
        assert direct.engine_options().scouts == ()
