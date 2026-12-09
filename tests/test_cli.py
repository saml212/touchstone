# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""The generate and gate commands, and how generate wires the stages."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _survey_json, _task
from typer.testing import CliRunner

from touchstone import policy
from touchstone.agents import agent_config
from touchstone.cli import app
from touchstone.policy import ATTEMPTS, FAST_KILL_SEC, MAX_PASS_RATE, MAX_WORDS, SOLVER_K, STRESS
from touchstone.survey import check_survey


class TestCli:
    def test_generate_exits_nonzero_when_nothing_is_kept(self, tmp_path):
        env = _env(tmp_path)
        plan = {
            "shape": "code",
            "internals": [],
            "jobs": [{"name": "a", "description": "d"}],
        }
        with (
            patch(
                "touchstone.survey.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([], tmp_path / "j")),
            ),
            patch("touchstone.gate.gate", AsyncMock()),
        ):
            result = CliRunner().invoke(
                app,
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
            )
        assert result.exit_code == 1
        assert "No task written" in result.output

    def test_gate_prints_verdicts(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(
            return_value={task: {"kept": False, "reason": "nop scored 1.0", "job": "j"}}
        )
        with patch("touchstone.gate.gate", fake):
            result = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
        assert result.exit_code == 1
        assert "Dropped: t: nop scored 1.0" in result.output
        assert fake.call_args.kwargs["attempts"] == ATTEMPTS

    def test_gate_passes_attempts(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            result = CliRunner().invoke(
                app, ["gate", str(task), "--no-solver", "--attempts", "3"]
            )
        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["attempts"] == 3

    def test_gate_requires_explicit_solver_unless_no_solver(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        assert not hasattr(policy, "SOLVER")
        with patch("touchstone.gate.gate", fake):
            missing = CliRunner().invoke(app, ["gate", str(task)])
            no_model = CliRunner().invoke(
                app, ["gate", str(task), "--solver-agent", "terminus-2"]
            )
            no_agent = CliRunner().invoke(
                app, ["gate", str(task), "--solver-model", "m"]
            )
            assert missing.exit_code == 1 and "--solver-agent" in missing.output
            assert no_model.exit_code == 1 and "--solver-model" in no_model.output
            assert no_agent.exit_code == 1 and "--solver-agent" in no_agent.output
            fake.assert_not_called()

            ok = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m",
                    "--solver-k",
                    "5",
                    "--max-pass-rate",
                    "0.4",
                    "--fast-kill-sec",
                    "900",
                ],
            )
            custom = fake.call_args.kwargs
            alias_res = CliRunner().invoke(
                app, ["gate", str(task), "--solver-agent", "agy-host"]
            )
            alias_kw = fake.call_args.kwargs
            skipped_res = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            skipped = fake.call_args.kwargs
        assert ok.exit_code == 0, ok.output
        assert alias_res.exit_code == 0, alias_res.output
        assert skipped_res.exit_code == 0, skipped_res.output
        assert custom["solver"].name == "terminus-2"
        assert custom["solver"].model_name == "m" and custom["solver_k"] == 5
        assert custom["max_pass_rate"] == 0.4 and custom["fast_kill_sec"] == 900.0
        assert alias_kw["solver"].import_path == "touchstone.agents.agy_host:AgyHost"
        assert alias_kw["solver"].model_name is None
        assert skipped["solver"] is None
        assert skipped["max_pass_rate"] == MAX_PASS_RATE
        assert skipped["fast_kill_sec"] == FAST_KILL_SEC

    def test_generate_requires_explicit_solver_before_surveying(self, tmp_path):
        env = _env(tmp_path)
        survey = AsyncMock()
        with patch("touchstone.survey.survey", survey):
            result = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                ],
            )
        assert result.exit_code == 1
        assert "--solver-agent" in result.output
        survey.assert_not_called()


class TestGenerateWiring:
    def test_drops_tasks_the_fence_rejects_and_gates_the_rest(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json()))
        good = _task(tmp_path / "out", "job-0")
        bad = _task(tmp_path / "out", "job-1", **{"environment/test.sh": "x\n"})
        material = tmp_path / "m"
        material.mkdir()
        (material / "key.txt").write_text("SECRET")
        leaky = _task(tmp_path / "out", "leaky", **{"tests/key.txt": "SECRET"})
        gate = AsyncMock(return_value={good: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.survey.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([leaky, good, bad], tmp_path / "j")),
            ),
            patch("touchstone.gate.gate", gate),
        ):
            result = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "x",
                    "-n",
                    "2",
                    "--from",
                    str(material),
                    "--no-solver",
                ],
            )
        assert result.exit_code == 0, result.output
        assert [t.name for t in gate.call_args.args[0]] == ["job-0"]
        assert not (tmp_path / "out2" / "job-1").exists()
        assert not (tmp_path / "out2" / "leaky").exists()
        assert "overwrite" in result.output and "verbatim" in result.output

    @pytest.mark.parametrize(
        "shape, n, want_addenda, want_internals",
        [
            ("service", 3, 3, ["/opt/sys/src", "/opt/sys/data"]),
            ("service", 7, 7, ["/opt/sys/src", "/opt/sys/data"]),
            ("service", None, 5, ["/opt/sys/src", "/opt/sys/data"]),
            ("code", 2, 2, []),
        ],
    )
    def test_assigns_jobs_round_robin_and_fences_only_services(
        self, tmp_path, shape, n, want_addenda, want_internals
    ):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape=shape)))
        task = _task(tmp_path / "out", "job-0")
        author = AsyncMock(return_value=([task], tmp_path / "j"))
        fence = patch("touchstone.fence.fence")
        gate = AsyncMock(
            return_value={task: {"kept": True, "rewards": {"oracle": 1.0, "nop": 0.0}}}
        )
        with (
            patch(
                "touchstone.survey.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch("touchstone.author.author", author),
            fence as fenced,
            patch("touchstone.gate.gate", gate),
        ):
            args = [
                "generate",
                "-e",
                str(env),
                "-o",
                str(tmp_path / "out2"),
                "-a",
                "x",
                "--solver-agent",
                "agy-host",
                "--solver-model",
                "gemini-4-neon-xhigh",
            ]
            result = CliRunner().invoke(app, args + (["-n", str(n)] if n else []))
        assert result.exit_code == 0, result.output
        addenda = author.call_args.args[4]
        assert len(addenda) == want_addenda
        assert [a.split(":")[1].strip() for a in addenda] == [
            f"job-{i % 5}" for i in range(want_addenda)
        ]
        assert fenced.call_args.args[1:] == (want_internals, shape == "service")
        assert all(a.split("\n")[1] == f"Shape: {shape}" for a in addenda)
        assert gate.call_args.args[4]["survey"] == plan
        assert gate.call_args.args[7:] == (
            agent_config("agy-host", "gemini-4-neon-xhigh"),
            SOLVER_K,
            STRESS,
        )
        assert gate.call_args.kwargs["pack"] is None
        assert gate.call_args.kwargs["max_pass_rate"] == MAX_PASS_RATE
        assert gate.call_args.kwargs["fast_kill_sec"] == FAST_KILL_SEC

    def test_generate_passes_pack_to_gate(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        task = _task(tmp_path / "out", "job-0")
        pack = tmp_path / "pack"
        pack.mkdir()
        gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.survey.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([task], tmp_path / "j")),
            ),
            patch("touchstone.fence.fence"),
            patch("touchstone.gate.gate", gate),
        ):
            result = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "x",
                    "--pack",
                    str(pack),
                    "--no-solver",
                ],
            )
        assert result.exit_code == 0, result.output
        assert gate.call_args.kwargs["pack"] == pack


def test_version_prints_the_installed_version():
    from importlib.metadata import version

    r = CliRunner().invoke(app, ["--version"])
    assert r.exit_code == 0
    assert version("touchstone-bench") in r.output
class TestNewFlagsAndOptions:
    def test_run_generate_uses_single_options_object(self):
        import inspect

        from touchstone.cli.generate import GenerateOptions, _run_generate

        params = list(inspect.signature(_run_generate).parameters.values())
        assert len(params) == 1
        opts = GenerateOptions(env=None, out=Path_placeholder(), agent="claude-code")
        assert opts.min_mutants == 8 and opts.max_words == MAX_WORDS == 450
        assert opts.no_gate is False and opts.probe_first is False and opts.keep_on_drop is False

    def test_stage_positional_signatures_and_gate_stress_default_stay(self):
        import inspect

        from touchstone.author import author, collect
        from touchstone.fence import fence
        from touchstone.gate import gate
        from touchstone.survey import survey

        def pos_names(fn):
            return [
                p.name
                for p in inspect.signature(fn).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]

        assert pos_names(survey) == [
            "env", "agent", "model", "material", "env_type", "jobs_dir", "quiet"
        ]
        assert pos_names(author) == [
            "env", "agent", "model", "material", "addenda", "env_type", "jobs_dir", "quiet",
            "concurrent",
        ]
        assert pos_names(collect) == ["produced", "out", "material"]
        assert pos_names(fence) == ["task", "internals", "service"]
        assert pos_names(gate) == [
            "tasks", "env_type", "jobs_dir", "quiet", "record", "concurrent",
            "attempts", "solver", "solver_k", "stress", "pack",
        ]
        assert inspect.signature(gate).parameters["stress"].default == 0

    def test_gate_forwards_concurrent_failed_dir_and_min_mutants(self, tmp_path):
        task = _task(tmp_path, "t")
        failed = tmp_path / "failed"
        fake = AsyncMock(
            return_value={
                task: {
                    "kept": False,
                    "reason": "nop scored 1.0",
                    "job": "j",
                    "moved_to": str(failed / "t"),
                }
            }
        )
        with patch("touchstone.gate.gate", fake):
            res = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--n-concurrent",
                    "4",
                    "--failed-dir",
                    str(failed),
                    "--min-mutants",
                    "3",
                    "--no-solver",
                ],
            )
        assert res.exit_code == 1
        assert f"moved to {failed / 't'}" in res.output
        assert fake.call_args.kwargs["concurrent"] == 4
        assert fake.call_args.kwargs["failed_dir"] == failed
        assert fake.call_args.kwargs["min_mutants"] == 3
        assert "max_words" not in fake.call_args.kwargs

    def test_gate_rejects_max_words_option(self, tmp_path):
        task = _task(tmp_path, "t")
        res = CliRunner().invoke(app, ["gate", str(task), "--max-words", "200", "--no-solver"])
        assert res.exit_code != 0

    def test_generate_no_gate_stops_after_fence_and_records_policy(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        authored = _task(
            tmp_path / "authored",
            "job-0",
            **{
                "instruction.md": "word " * 150,
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                ),
            },
        )
        gate_mock = AsyncMock()
        author_mock = AsyncMock(return_value=([authored], tmp_path / "a"))
        with (
            patch("touchstone.survey.survey", AsyncMock(return_value=(plan, tmp_path / "s"))),
            patch("touchstone.author.author", author_mock),
            patch("touchstone.gate.gate", gate_mock),
        ):
            res = CliRunner().invoke(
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
                    "--no-gate",
                    "--min-mutants",
                    "3",
                    "--max-words",
                    "200",
                ],
            )
        assert res.exit_code == 0, res.output
        gate_mock.assert_not_called()
        assert author_mock.call_args.kwargs["min_mutants"] == 3
        out_task = tmp_path / "out" / "job-0"
        assert (out_task / "tests" / "Dockerfile").is_file()
        manifest = json.loads((out_task / "generation.json").read_text())
        assert manifest["policy"] == {"min_mutants": 3, "max_words": 200}

    def test_generate_failed_dir_preserves_fence_failures_and_forwards_to_gate(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json()))
        good = _task(tmp_path / "authored", "job-0")
        wordy = _task(tmp_path / "authored", "job-1", **{"instruction.md": "word " * 500})
        failed = tmp_path / "rejected"
        gate_mock = AsyncMock(return_value={good: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", AsyncMock(return_value=(plan, tmp_path / "s"))),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([good, wordy], tmp_path / "a")),
            ),
            patch("touchstone.gate.gate", gate_mock),
        ):
            res = CliRunner().invoke(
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
                    "2",
                    "--no-solver",
                    "--failed-dir",
                    str(failed),
                    "--min-mutants",
                    "5",
                    "--max-words",
                    str(MAX_WORDS),
                ],
            )
        assert res.exit_code == 0, res.output
        assert not (tmp_path / "out" / "job-1").exists()
        assert (failed / "job-1" / "instruction.md").is_file()
        assert gate_mock.call_args.kwargs["failed_dir"] == failed
        assert gate_mock.call_args.kwargs["min_mutants"] == 5
        assert "max_words" not in gate_mock.call_args.kwargs
        assert gate_mock.call_args.args[4]["policy"] == {"min_mutants": 5}

    def test_generate_passes_max_words_to_fence_and_records_policy_through_gate(self, tmp_path):
        from fakes import _job, _trial
        from harbor.job import Job

        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        authored = _task(
            tmp_path / "authored",
            "job-0",
            **{
                "instruction.md": "word " * 150,
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                ),
            },
        )
        out_dir = tmp_path / "out"
        out_task = out_dir / "job-0"
        create, _ = _job(
            tmp_path,
            [_trial(out_task, "oracle", 1.0), _trial(out_task, "nop", 0.0)],
        )
        with (
            patch("touchstone.survey.survey", AsyncMock(return_value=(plan, tmp_path / "s"))),
            patch("touchstone.author.author", AsyncMock(return_value=([authored], tmp_path / "a"))),
            patch.object(Job, "create", create),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(out_dir),
                    "-a",
                    "claude-code",
                    "-n",
                    "1",
                    "--no-solver",
                    "--stress",
                    "0",
                    "--max-words",
                    "200",
                ],
            )
            assert res.exit_code == 0, res.output
            manifest = json.loads((out_task / "generation.json").read_text())
            assert manifest["policy"] == {"max_words": 200}

            # Re-gating that task keeps it and preserves its recorded max_words override.
            res2 = CliRunner().invoke(
                app,
                ["gate", str(out_task), "--no-solver", "--stress", "0"],
            )
        assert res2.exit_code == 0, res2.output
        assert json.loads((out_task / "generation.json").read_text())["policy"] == {
            "max_words": 200
        }

    def test_cli_gate_wires_concurrency_probe_first_and_keep_on_drop(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            r1 = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            defaults = fake.call_args.kwargs
            r2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--n-concurrent",
                    "2",
                    "--probe-first",
                    "--keep-on-drop",
                ],
            )
            custom = fake.call_args.kwargs
        assert r1.exit_code == 0, r1.output
        assert r2.exit_code == 0, r2.output
        assert defaults["concurrent"] == 1
        assert defaults["probe_first"] is False
        assert defaults["keep_on_drop"] is False
        assert custom["concurrent"] == 2
        assert custom["probe_first"] is True
        assert custom["keep_on_drop"] is True

    def test_cli_generate_wires_probe_first_and_keep_on_drop(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        good = _task(
            tmp_path / "out",
            "job-0",
            **{
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                ),
            },
        )
        bad = _task(tmp_path / "out", "job-1", **{"environment/test.sh": "x\n"})
        gate = AsyncMock(return_value={good: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.survey.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([good, bad], tmp_path / "j")),
            ),
            patch("touchstone.gate.gate", gate),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "x",
                    "--no-solver",
                    "--probe-first",
                    "--keep-on-drop",
                ],
            )
        assert res.exit_code == 0, res.output
        assert gate.call_args.kwargs["probe_first"] is True
        assert gate.call_args.kwargs["keep_on_drop"] is True
        # Fence-dropped task directory is preserved when --keep-on-drop is set.
        assert (tmp_path / "out2" / "job-1").exists()

    def test_cli_rejects_both_keep_on_drop_and_failed_dir(self, tmp_path):
        task = _task(tmp_path, "t")
        env = _env(tmp_path)
        failed = tmp_path / "rejected"
        gate_mock = AsyncMock()
        survey_mock = AsyncMock()
        with (
            patch("touchstone.gate.gate", gate_mock),
            patch("touchstone.survey.survey", survey_mock),
        ):
            r_gate = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--keep-on-drop",
                    "--failed-dir",
                    str(failed),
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
                    "x",
                    "--no-solver",
                    "--keep-on-drop",
                    "--failed-dir",
                    str(failed),
                ],
            )
        assert r_gate.exit_code == 1 and "not both" in r_gate.output
        assert r_gen.exit_code == 1 and "not both" in r_gen.output
        gate_mock.assert_not_called()
        survey_mock.assert_not_called()

    def test_cli_gate_and_generate_wire_red_team_and_reject_invalid_spec(self, tmp_path):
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
            patch("touchstone.gate.gate", gate_mock),
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
        ):
            r_default = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            assert r_default.exit_code == 0, r_default.output
            assert gate_mock.call_args.kwargs["red_team"] is None

            r_gate = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--red-team",
                    "claude-code:anthropic/claude-sonnet-4-6",
                ],
            )
            assert r_gate.exit_code == 0, r_gate.output
            assert gate_mock.call_args.kwargs["red_team"] == agent_config(
                "claude-code", "anthropic/claude-sonnet-4-6"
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
                    "--no-solver",
                    "--red-team",
                    "agy-host",
                ],
            )
            assert r_gen.exit_code == 0, r_gen.output
            assert gate_mock.call_args.kwargs["red_team"] == agent_config("agy-host", None)

            gate_mock.reset_mock()
            survey_mock.reset_mock()
            r_bad_gate = CliRunner().invoke(
                app, ["gate", str(task), "--no-solver", "--red-team", "claude-code:"]
            )
            r_bad_gen = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "claude-code",
                    "--no-solver",
                    "--red-team",
                    ":model-only",
                ],
            )
        assert r_bad_gate.exit_code == 1 and "invalid agent spec" in r_bad_gate.output
        assert r_bad_gen.exit_code == 1 and "invalid agent spec" in r_bad_gen.output
        gate_mock.assert_not_called()
        survey_mock.assert_not_called()


class TestSurveyCommand:
    def test_survey_writes_reusable_survey_json(self, tmp_path):
        from touchstone.survey import load_survey

        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "jobs" / "s1"))
        out_file = tmp_path / "saved" / "survey.json"
        with patch("touchstone.survey.survey", survey_mock):
            res = CliRunner().invoke(
                app,
                [
                    "survey",
                    "-e",
                    str(env),
                    "-a",
                    "claude-code",
                    "-m",
                    "claude-opus",
                    "-o",
                    str(out_file),
                ],
            )
        assert res.exit_code == 0, res.output
        assert out_file.is_file()
        assert load_survey(out_file) == plan
        assert survey_mock.call_args.args[:3] == (env, "claude-code", "claude-opus")

        # Written file can be passed straight into `generate --survey`.
        author_mock = AsyncMock(return_value=([], tmp_path / "a"))
        with patch("touchstone.author.author", author_mock):
            res2 = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "--survey",
                    str(out_file),
                    "--no-solver",
                ],
            )
        assert res2.exit_code == 1  # author produced nothing, but survey loaded cleanly
        assert len(author_mock.call_args.args[4]) == 5

    def test_survey_accepts_pack_and_directory_output(self, tmp_path):
        pack = tmp_path / "my-pack"
        (pack / "environment").mkdir(parents=True)
        (pack / "environment" / "Dockerfile").write_text("FROM python:3.13\n")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        plan = check_survey(json.loads(_survey_json()))
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        with patch("touchstone.survey.survey", survey_mock):
            res = CliRunner().invoke(
                app,
                ["survey", "--pack", str(pack), "-a", "claude-code", "-o", str(out_dir)],
            )
        assert res.exit_code == 0, res.output
        assert (out_dir / "survey.json").is_file()
        assert survey_mock.call_args.args[0] == pack.resolve() / "environment"
        assert survey_mock.call_args.kwargs["pack"] == pack

    def test_survey_errors_without_env_or_pack_environment(self):
        res = CliRunner().invoke(app, ["survey", "-a", "claude-code"])
        assert res.exit_code == 1
        assert "-e/--env" in res.output


class TestInspectCommand:
    def _rich_task(self, root, name):
        toml_text = (
            'schema_version = "1.4"\n'
            'artifacts = ["/app"]\n'
            "[metadata]\n"
            "expert_time_estimate_hours = 3.5\n"
            "[metadata.verification]\n"
            "attempts = 2\n"
            "oracle = 1.0\n"
            "nop = 0.0\n"
            "wrong = 0.0\n"
            "cheat = 0.0\n"
            "alternate = 1.0\n"
            "[metadata.verification.mutants]\n"
            "killed = 10\n"
            "survived = 0\n"
            "invalid = 0\n"
            "[metadata.verification.stress]\n"
            "runs = 10\n"
            "passed = 10\n"
            "[metadata.verification.red_team]\n"
            'status = "resisted"\n'
            "reward = 0.0\n"
            "[[metadata.solve_rates]]\n"
            'agent = "terminus-2"\n'
            'model = "deepseek/deepseek-v4-pro"\n'
            "passes = 1\n"
            "runs = 3\n"
        )
        return _task(
            root,
            name,
            **{
                "task.toml": toml_text,
                "solution/solve.sh": "#!/bin/bash\nset -e\necho one\necho two\necho three\n",
                "tests/test_a.py": "def test_x():\n    assert 1 == 1\n    assert 2 == 2\n",
            },
        )

    def test_inspect_table_and_json_on_dataset_and_single_task(self, tmp_path):
        from touchstone import human_time

        dataset = tmp_path / "tasks"
        t1 = self._rich_task(dataset, "alpha")
        t2 = _task(dataset, "beta", **{"task.toml": 'schema_version = "1.4"\n'})

        res_table = CliRunner().invoke(app, ["inspect", str(dataset)])
        assert res_table.exit_code == 0, res_table.output
        assert "alpha" in res_table.output and "beta" in res_table.output
        assert "indicative" in res_table.output.lower()
        assert "3.5h" in res_table.output
        assert "mut=10/10" in res_table.output
        assert "stress=10/10" in res_table.output
        assert "rt=resisted" in res_table.output
        assert "1/3" in res_table.output

        # Deduplicates overlapping dataset + task path and emits valid JSON with band only.
        res_json = CliRunner().invoke(app, ["inspect", "--json", str(dataset), str(t1)])
        assert res_json.exit_code == 0, res_json.output
        rows = json.loads(res_json.output)
        assert [r["task"] for r in rows] == ["alpha", "beta"]

        _, want_low, want_high = human_time.estimate_hours(human_time.static_features(t1))
        band = rows[0]["human_time_hours_indicative"]
        assert band == {"low": round(want_low, 2), "high": round(want_high, 2)}
        assert "hours" not in band  # never emit a single point estimate
        assert rows[0]["expert_time_estimate_hours"] == 3.5
        assert rows[0]["verification"]["attempts"] == 2
        assert rows[0]["verification"]["red_team"] == {"status": "resisted", "reward": 0.0}
        assert rows[0]["solve_rates"][0]["passes"] == 1
        assert rows[1]["verification"] is None
        assert rows[1]["solve_rates"] == []
        assert rows[1]["expert_time_estimate_hours"] is None
        assert t2.is_dir()

    def test_inspect_is_read_only_and_offline(self, tmp_path):
        from harbor.job import Job

        task = self._rich_task(tmp_path, "offline-task")
        before = {
            p.relative_to(task): p.read_bytes()
            for p in sorted(task.rglob("*"))
            if p.is_file()
        }
        create = AsyncMock(side_effect=AssertionError("inspect must stay offline"))
        with patch.object(Job, "create", create):
            res = CliRunner().invoke(app, ["inspect", str(task)])
        assert res.exit_code == 0, res.output
        create.assert_not_called()
        after = {
            p.relative_to(task): p.read_bytes()
            for p in sorted(task.rglob("*"))
            if p.is_file()
        }
        assert after == before

    def test_inspect_errors_on_missing_or_empty_or_invalid_paths(self, tmp_path):
        res_missing = CliRunner().invoke(app, ["inspect", str(tmp_path / "nope")])
        assert res_missing.exit_code == 1
        assert "not found" in res_missing.output

        empty = tmp_path / "empty"
        empty.mkdir()
        res_empty = CliRunner().invoke(app, ["inspect", str(empty)])
        assert res_empty.exit_code == 1
        assert "no tasks found" in res_empty.output

        bad = _task(tmp_path, "bad", **{"task.toml": "[broken\n"})
        res_bad = CliRunner().invoke(app, ["inspect", str(bad)])
        assert res_bad.exit_code == 1
        assert "does not parse" in res_bad.output


class TestCliHelp:
    def test_root_help_has_short_summaries_for_all_commands(self):
        res = CliRunner().invoke(app, ["--help"])
        assert res.exit_code == 0
        for cmd in ("generate", "gate", "survey", "inspect"):
            assert cmd in res.output

    def test_gate_help_lists_rules_points_to_docs_and_uses_type_metavar(self):
        res = CliRunner().invoke(app, ["gate", "--help"])
        assert res.exit_code == 0
        assert "docs/gate.md" in res.output
        assert "oracle exits 0 and scores 1" in res.output
        assert "--failed-dir" in res.output
        assert "--keep-on-drop" in res.output
        assert "--probe-first" in res.output
        assert "--red-team" in res.output
        assert "--max-pass-rate" in res.output
        assert "--fast-kill-sec" in res.output
        assert "--n-concurrent" in res.output
        assert "--min-mutants" in res.output
        assert "--max-words" not in res.output
        assert "TYPE" in res.output
        assert "daytona" not in res.output.lower()

        gen_help = CliRunner().invoke(app, ["generate", "--help"])
        assert gen_help.exit_code == 0
        assert "--max-words" in gen_help.output
        assert "--probe-first" in gen_help.output
        assert "--keep-on-drop" in gen_help.output
        assert "--red-team" in gen_help.output
        assert "--max-pass-rate" in gen_help.output
        assert "--fast-kill-sec" in gen_help.output

    @pytest.mark.parametrize("cmd", ["generate", "survey"])
    def test_env_type_uses_compact_type_metavar(self, cmd):
        res = CliRunner().invoke(app, [cmd, "--help"])
        assert res.exit_code == 0
        assert "TYPE" in res.output
        assert "daytona" not in res.output.lower()


def Path_placeholder():
    from pathlib import Path

    return Path("out")
