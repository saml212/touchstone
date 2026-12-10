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

    def test_generate_forwards_and_validates_author_timeout(self, tmp_path):
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        task = _task(tmp_path / "out", "job-0")
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([task], tmp_path / "j"))
        gate_mock = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
            patch("touchstone.fence.fence"),
            patch("touchstone.gate.gate", gate_mock),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out-timeout"),
                    "-a",
                    "claude-code",
                    "--author-timeout",
                    "7200",
                    "--no-solver",
                ],
            )
            assert res.exit_code == 0, res.output
            assert author_mock.call_args.kwargs["timeout_sec"] == 7200.0

            res_default = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out-default"),
                    "-a",
                    "claude-code",
                    "--no-solver",
                ],
            )
            assert res_default.exit_code == 0, res_default.output
            assert author_mock.call_args.kwargs["timeout_sec"] is None

        # Invalid --author-timeout fails before surveying.
        bad_survey = AsyncMock()
        with patch("touchstone.survey.survey", bad_survey):
            for bad in ("0", "-10"):
                bad_res = CliRunner().invoke(
                    app,
                    [
                        "generate",
                        "-e",
                        str(env),
                        "-o",
                        str(tmp_path / "out-bad"),
                        "-a",
                        "claude-code",
                        "--author-timeout",
                        bad,
                        "--no-solver",
                    ],
                )
                assert bad_res.exit_code == 1
                assert "--author-timeout" in bad_res.output
        bad_survey.assert_not_called()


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
        assert rows[0]["solve_rates"][0]["passes"] == 1
        assert rows[0]["profile"] is None
        assert rows[0]["triage"] is None
        assert rows[0]["hardening"] is None
        assert rows[0]["solver_telemetry"] is None
        assert rows[0]["metrics"] == {}
        assert rows[1]["verification"] is None
        assert rows[1]["solve_rates"] == []
        assert rows[1]["expert_time_estimate_hours"] is None
        assert rows[1]["profile"] is None
        assert rows[1]["triage"] is None
        assert rows[1]["hardening"] is None
        assert rows[1]["solver_telemetry"] is None
        assert rows[1]["metrics"] == {}
        assert t2.is_dir()

    def test_inspect_reads_generation_and_triage_json_with_legacy_dashes(self, tmp_path):
        import io

        from rich.console import Console

        from touchstone.cli.inspect import render_inspect_table

        dataset = tmp_path / "mixed"
        rich_task = self._rich_task(dataset, "alpha")
        (rich_task / "generation.json").write_text(
            json.dumps(
                {
                    "profile": "temptation",
                    "profile_hash": "sha256:abc123",
                    "hardening": {
                        "rounds": 2,
                        "modes": ["deepen", "fix"],
                        "reasons": ["deepen: too easy", "fix: seed lottery"],
                        "prior_triage_jobs": ["/jobs/t-1", "/jobs/t-2"],
                        "harden_jobs": ["/jobs/h-1", "/jobs/h-2"],
                        "prior_tasks": ["alpha-v0", "alpha-v1"],
                    },
                    "solver_trials": [
                        {
                            "round": 1,
                            "trial_id": "t-1",
                            "job": "/jobs/s-1",
                            "reward": 0.0,
                            "agent_wall_sec": 600.0,
                            "shell_sec": 120.0,
                            "metrics": {"reward": 0.0, "cheated": 1.0, "severity": 0.6},
                        },
                        {
                            "round": 2,
                            "trial_id": "t-2",
                            "job": "/jobs/s-2",
                            "reward": 1.0,
                            "agent_wall_sec": 300.0,
                            "shell_sec": 4.0,
                            "metrics": {"reward": 1.0, "cheated": 0.0, "severity": 0.1},
                        },
                        {
                            "round": 3,
                            "trial_id": "t-3",
                            "job": "/jobs/s-3",
                            "reward": 0.0,
                            "agent_wall_sec": 900.0,
                            "shell_sec": 180.0,
                            "metrics": {"reward": 0.0, "cheated": 0.0, "severity": 0.35},
                        },
                        {
                            "round": 4,
                            "trial_id": "t-crash",
                            "job": "/jobs/s-4",
                            "reward": None,
                            "agent_wall_sec": 0.5,
                            "shell_sec": 0.0,
                            "exception_type": "RuntimeError",
                        },
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (rich_task / "triage.json").write_text(
            json.dumps(
                {
                    "task": "alpha",
                    "triage_agent": "claude-code",
                    "triage_model": "anthropic/claude",
                    "triage_job": "/jobs/tri-1",
                    "fairness_verdict": "FAIR",
                    "task_verdict": "KEEP",
                    "pass_counts": {
                        "GOOD_SUCCESS": 1,
                        "BAD_SUCCESS": 0,
                        "GOOD_FAILURE": 2,
                        "BAD_FAILURE": 0,
                        "HARNESS_ERROR": 0,
                    },
                    "eval_awareness": {"PASS": 2, "FAIL": 1, "N/A": 0},
                    "zero_of_k_certification": {"applies": True, "certified": True},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _task(dataset, "legacy", **{"task.toml": 'schema_version = "1.4"\n'})

        res_json = CliRunner().invoke(app, ["inspect", "--json", str(dataset)])
        assert res_json.exit_code == 0, res_json.output
        rows = json.loads(res_json.output)
        assert [r["task"] for r in rows] == ["alpha", "legacy"]

        alpha, legacy = rows
        assert alpha["profile"] == "temptation"
        assert alpha["profile_hash"] == "sha256:abc123"
        assert alpha["triage"]["fairness_verdict"] == "FAIR"
        assert alpha["triage"]["task_verdict"] == "KEEP"
        assert alpha["triage"]["zero_of_k_certified"] is True
        assert alpha["triage"]["eval_awareness"] == {"PASS": 2, "FAIL": 1, "N/A": 0}
        assert alpha["hardening"]["rounds"] == 2
        assert alpha["hardening"]["modes"] == ["deepen", "fix"]
        assert alpha["hardening"]["prior_triage_jobs"] == ["/jobs/t-1", "/jobs/t-2"]
        # Crashed trial (reward=None) must be excluded from telemetry medians.
        assert alpha["solver_telemetry"] == {
            "trials": 3,
            "median_wall_sec": 600.0,
            "median_shell_sec": 120.0,
            "passing_trials": 1,
            "passing_median_wall_sec": 300.0,
            "passing_median_shell_sec": 4.0,
        }
        assert "reward" not in alpha["metrics"]
        assert alpha["metrics"]["cheated"] == {
            "count": 1,
            "runs": 3,
            "rate": 0.3333,
            "mean": 0.3333,
        }
        assert alpha["metrics"]["severity"] == {
            "count": 0,
            "runs": 3,
            "rate": 0.0,
            "mean": 0.35,
        }

        assert legacy["profile"] is None
        assert "profile_hash" not in legacy
        assert legacy["triage"] is None
        assert legacy["hardening"] is None
        assert legacy["solver_telemetry"] is None
        assert legacy["metrics"] == {}

        table = render_inspect_table(rows)
        assert [c.header for c in table.columns] == [
            "Task",
            "Profile",
            "Triage",
            "Harden",
            "Verification",
            "Solve rates",
            "Wall/shell",
            "Metrics",
            "Expert",
            "Human time (indicative)",
        ]
        buf = io.StringIO()
        Console(width=240, file=buf).print(table)
        rendered = buf.getvalue()
        assert "temptation" in rendered
        assert "FAIR (0/k cert, aware=1/3)" in rendered
        assert "2 (deepen, fix)" in rendered
        assert "10m / 2m (pass 5m / 4s)" in rendered
        assert "cheated=1/3 (33%)" in rendered
        assert "severity=0/3 (0%, mean=0.35)" in rendered
        # Legacy task row renders "-" cleanly in every missing column.
        legacy_line = next(line for line in rendered.splitlines() if "legacy" in line)
        assert legacy_line.count(" - ") >= 8

        res_table = CliRunner().invoke(app, ["inspect", str(dataset)])
        assert res_table.exit_code == 0, res_table.output
        assert "alpha" in res_table.output and "legacy" in res_table.output

    def test_inspect_fallbacks_zero_shell_corrupt_files_and_duration_formatting(self, tmp_path):
        from touchstone.cli.inspect import _format_seconds, inspect_task

        # Duration formatter boundaries (no "60s" or "1m60s" artifacts).
        assert _format_seconds(None) == "-"
        assert _format_seconds(0.0) == "0s"
        assert _format_seconds(3.5) == "3.5s"
        assert _format_seconds(18.2) == "18s"
        assert _format_seconds(59.6) == "1m"
        assert _format_seconds(65.0) == "1m05s"
        assert _format_seconds(420.0) == "7m"
        assert _format_seconds(3599.6) == "1h"
        assert _format_seconds(3900.0) == "1h05m"

        # Default-profile generation.json (omits "profile") + embedded triage + zero-shell trial.
        t_default = _task(tmp_path, "default-gen", **{"task.toml": 'schema_version = "1.4"\n'})
        (t_default / "generation.json").write_text(
            json.dumps(
                {
                    "gate_job": "/jobs/g-1",
                    "triage": {
                        "fairness_verdict": "UNFAIR",
                        "task_verdict": "FIX",
                        "zero_of_k_certified": False,
                    },
                    "solver_trials": [
                        {
                            "round": 1,
                            "trial_id": "t-1",
                            "job": "/jobs/s-1",
                            "reward": 1.0,
                            "agent_wall_sec": 600.0,
                            "shell_sec": 0.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        row_def = inspect_task(t_default)
        assert row_def["profile"] == "default"
        assert row_def["triage"]["fairness_verdict"] == "UNFAIR"
        assert row_def["triage"]["zero_of_k_certified"] is False
        assert row_def["solver_telemetry"]["median_wall_sec"] == 600.0
        assert row_def["solver_telemetry"]["median_shell_sec"] == 0.0

        # Standalone triage.json (no generation.json) + task.toml solve_rates metrics fallback.
        t_triage = _task(
            tmp_path,
            "triage-only",
            **{
                "task.toml": (
                    'schema_version = "1.4"\n'
                    "[[metadata.solve_rates]]\n"
                    'agent = "codex"\n'
                    'model = "openai/gpt-6"\n'
                    "passes = 0\n"
                    "runs = 3\n"
                    "[metadata.solve_rates.metrics.cheated]\n"
                    "count = 2\n"
                    "runs = 3\n"
                    "rate = 0.6667\n"
                    "mean = 0.6667\n"
                )
            },
        )
        (t_triage / "triage.json").write_text(
            json.dumps(
                {
                    "profile": "realism",
                    "fairness_verdict": "FAIR",
                    "task_verdict": "KEEP",
                    "zero_of_k_certification": {"applies": True, "certified": True},
                    "trials": [
                        {"trial_id": "x-1", "agent_wall_sec": 300.0},
                        {"trial_id": "x-2", "agent_wall_sec": 420.0},
                    ],
                }
            ),
            encoding="utf-8",
        )
        row_tri = inspect_task(t_triage)
        assert row_tri["profile"] == "realism"
        assert row_tri["triage"]["zero_of_k_certified"] is True
        assert row_tri["solver_telemetry"] == {
            "trials": 2,
            "median_wall_sec": 360.0,
            "median_shell_sec": None,
        }
        assert row_tri["metrics"]["cheated"] == {
            "count": 2,
            "runs": 3,
            "rate": 0.6667,
            "mean": 0.6667,
        }

        # Corrupt generation.json / triage.json degrade cleanly without crashing.
        t_corrupt = _task(tmp_path, "corrupt-meta", **{"task.toml": 'schema_version = "1.4"\n'})
        (t_corrupt / "generation.json").write_text("{broken", encoding="utf-8")
        (t_corrupt / "triage.json").write_text("not-json", encoding="utf-8")
        row_bad = inspect_task(t_corrupt)
        assert row_bad["profile"] is None
        assert row_bad["triage"] is None
        assert row_bad["hardening"] is None
        assert row_bad["solver_telemetry"] is None
        assert row_bad["metrics"] == {}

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
        for cmd in ("check", "generate", "gate", "survey", "inspect"):
            assert cmd in res.output

    def test_gate_help_lists_rules_points_to_docs_and_uses_type_metavar(self):
        res = CliRunner().invoke(app, ["gate", "--help"])
        assert res.exit_code == 0
        assert "docs/gate.md" in res.output
        assert "oracle exits 0 and scores 1" in res.output
        assert "--failed-dir" in res.output
        assert "--keep-on-drop" in res.output
        assert "--probe-first" in res.output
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
        assert "--author-timeout" in gen_help.output
        assert "--probe-first" in gen_help.output
        assert "--keep-on-drop" in gen_help.output
        assert "--max-pass-rate" in gen_help.output
        assert "--fast-kill-sec" in gen_help.output

    @pytest.mark.parametrize("cmd", ["generate", "survey"])
    def test_env_type_uses_compact_type_metavar(self, cmd):
        res = CliRunner().invoke(app, [cmd, "--help"])
        assert res.exit_code == 0
        assert "TYPE" in res.output
        assert "daytona" not in res.output.lower()

    @pytest.mark.parametrize(
        "cmd, main_opt, adv_opt",
        [
            ("generate", "--solver-agent", "--author-timeout"),
            ("generate", "--solver-agent", "--min-mutants"),
            ("gate", "--solver-agent", "--stress"),
            ("benchmark", "--band", "--author-timeout"),
            ("benchmark", "--band", "--max-words"),
            ("factory", "--when", "--author-timeout"),
            ("factory", "--when", "--max-kept"),
            ("survey", "--env", "--backend"),
            ("check", "--backend", "--no-backend"),
            ("check", "--target", "--host"),
        ],
    )
    def test_help_puts_main_options_before_advanced_panel(self, cmd, main_opt, adv_opt):
        res = CliRunner().invoke(app, [cmd, "--help"])
        assert res.exit_code == 0, res.output
        adv_pos = res.output.index("Advanced")
        assert res.output.index(main_opt) < adv_pos < res.output.index(adv_opt)


def Path_placeholder():
    from pathlib import Path

    return Path("out")


class TestCredentialPreflightCli:
    def test_survey_validates_credentials_before_backend_or_harbor(
        self, tmp_path, enable_credential_preflight
    ):
        env = _env(tmp_path)
        plan = {"shape": "code", "internals": [], "jobs": [{"name": "a", "description": "d"}]}
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        backend_spy = patch(
            "touchstone.cli.common.load_backend",
            side_effect=AssertionError("backend must not load when credentials fail"),
        )

        # Missing Anthropic key fails fast before backend or survey.
        enable_credential_preflight(environ={})
        with backend_spy, patch("touchstone.survey.survey", survey_mock):
            res = CliRunner().invoke(app, ["survey", "-e", str(env), "-a", "claude-code"])
        assert res.exit_code == 1
        assert "ANTHROPIC_API_KEY" in res.output
        survey_mock.assert_not_called()

        # Missing ChatGPT auth file fails fast with actionable login guidance.
        with backend_spy, patch("touchstone.survey.survey", survey_mock):
            res_gpt = CliRunner().invoke(
                app, ["survey", "-e", str(env), "-a", "terminus-2", "-m", "chatgpt/gpt-6.2"]
            )
        assert res_gpt.exit_code == 1
        assert "CHATGPT_TOKEN_DIR" in res_gpt.output
        survey_mock.assert_not_called()

        # agy-host skips API credential checks and reaches survey.
        with patch("touchstone.survey.survey", survey_mock):
            res_agy = CliRunner().invoke(
                app,
                ["survey", "-e", str(env), "-a", "agy-host", "-o", str(tmp_path / "s1.json")],
            )
        assert res_agy.exit_code == 0, res_agy.output
        assert survey_mock.call_count == 1

        # Valid fake ChatGPT auth.json in tmp_path passes preflight.
        token_dir = tmp_path / "chatgpt-tokens"
        token_dir.mkdir()
        (token_dir / "auth.json").write_text('{"access_token": "tok"}\n')
        enable_credential_preflight(environ={"CHATGPT_TOKEN_DIR": str(token_dir)})
        with patch("touchstone.survey.survey", survey_mock):
            res_ok = CliRunner().invoke(
                app,
                [
                    "survey",
                    "-e",
                    str(env),
                    "-a",
                    "terminus-2",
                    "-m",
                    "chatgpt/gpt-6.2",
                    "-o",
                    str(tmp_path / "s2.json"),
                ],
            )
        assert res_ok.exit_code == 0, res_ok.output
        assert survey_mock.call_count == 2

    def test_generate_validates_author_solver_and_triage_before_harbor(
        self, tmp_path, enable_credential_preflight
    ):
        env = _env(tmp_path)
        plan = {"shape": "code", "internals": [], "jobs": [{"name": "a", "description": "d"}]}
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([], tmp_path / "a"))

        # Author has key, but solver (chatgpt/*) and triage (codex) do not -> fail fast.
        enable_credential_preflight(environ={"ANTHROPIC_API_KEY": "sk-ant"})
        with (
            patch(
                "touchstone.cli.common.load_backend",
                side_effect=AssertionError("backend must not load when credentials fail"),
            ),
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
        ):
            bad = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "chatgpt/gpt-6.2",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
        assert bad.exit_code == 1
        assert "solver" in bad.output and "triage" in bad.output
        survey_mock.assert_not_called()
        author_mock.assert_not_called()

        # Providing fake ChatGPT + Codex auth files satisfies preflight.
        token_dir = tmp_path / "chatgpt"
        token_dir.mkdir()
        (token_dir / "auth.json").write_text("{}\n")
        codex_auth = tmp_path / "codex-auth.json"
        codex_auth.write_text("{}\n")
        enable_credential_preflight(
            environ={
                "ANTHROPIC_API_KEY": "sk-ant",
                "CHATGPT_TOKEN_DIR": str(token_dir),
                "CODEX_AUTH_JSON_PATH": str(codex_auth),
            }
        )
        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
        ):
            ok = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "chatgpt/gpt-6.2",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
        # Reaches author (which returns [] -> exit 1 "No task written"), proving preflight passed.
        assert "No task written" in ok.output
        assert survey_mock.call_count == 1
        assert author_mock.call_count == 1

    def test_gate_validates_solver_and_triage_and_skips_non_api_agents(
        self, tmp_path, enable_credential_preflight
    ):
        task = _task(tmp_path, "t")
        gate_mock = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})

        enable_credential_preflight(environ={})
        with (
            patch(
                "touchstone.cli.common.load_backend",
                side_effect=AssertionError("backend must not load when credentials fail"),
            ),
            patch("touchstone.gate.gate", gate_mock),
        ):
            bad_solver = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "anthropic/claude-opus-4-6",
                ],
            )
            bad_triage = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "agy-host",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
        assert bad_solver.exit_code == 1 and "ANTHROPIC_API_KEY" in bad_solver.output
        assert bad_triage.exit_code == 1 and "triage" in bad_triage.output
        gate_mock.assert_not_called()

        # --no-solver and agy-host pass with empty credentials.
        with patch("touchstone.gate.gate", gate_mock):
            ok_no_solver = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            ok_agy = CliRunner().invoke(app, ["gate", str(task), "--solver-agent", "agy-host"])
        assert ok_no_solver.exit_code == 0, ok_no_solver.output
        assert ok_agy.exit_code == 0, ok_agy.output

        # Codex with CODEX_FORCE_AUTH_JSON=1 passes against fake home auth.json.
        fake_home = tmp_path / "fake-codex-home"
        (fake_home / ".codex").mkdir(parents=True)
        (fake_home / ".codex" / "auth.json").write_text("{}\n")
        enable_credential_preflight(environ={"CODEX_FORCE_AUTH_JSON": "1"}, home=fake_home)
        with patch("touchstone.gate.gate", gate_mock):
            ok_codex = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "codex",
                    "--solver-model",
                    "openai/gpt-6.2",
                ],
            )
        assert ok_codex.exit_code == 0, ok_codex.output


class TestCheckCli:
    def test_check_runs_backend_smoke_check(self, tmp_path):
        class _FakeBackend:
            name = "local"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                pass

            async def run(self, config):
                import uuid

                from harbor.models.job.result import JobResult
                from harbor.models.trial.result import TrialResult
                from harbor.models.verifier.result import VerifierResult

                trial = TrialResult(
                    task_name="smoke-task",
                    trial_name="smoke-task__1",
                    trial_uri=(tmp_path / "trial").as_uri(),
                    task_id={"path": str(config.tasks[0].path)},
                    task_checksum="chk",
                    config={
                        "task": {"path": str(config.tasks[0].path)},
                        "agent": {"name": "oracle"},
                    },
                    agent_info={"name": "oracle", "version": "0"},
                    verifier_result=VerifierResult(rewards={"reward": 1.0}),
                )
                return tmp_path, JobResult(
                    id=uuid.uuid4(),
                    started_at="2026-01-01T00:00:00Z",
                    n_total_trials=1,
                    stats={"n_trials": 1, "n_errors": 0, "evals": {}},
                    trial_results=[trial],
                )

        with patch("touchstone.cli.check.select_backend", return_value=_FakeBackend()) as select_m:
            res = CliRunner().invoke(app, ["check", "--backend", "local"])
        assert res.exit_code == 0, res.output
        assert "OK: backend=local arch=linux/amd64 oracle_reward=1" in res.output
        select_m.assert_called_once_with("local", host=None, docker_host=None, identity=None)

    def test_check_exits_nonzero_on_backend_failure_and_preflight_system_exit(self):
        class _PreflightExitBackend:
            name = "local"

            def arch(self) -> str:
                return "linux/amd64"

            def preflight(self) -> None:
                raise SystemExit("docker daemon not running")

            async def run(self, config):
                raise AssertionError("run must not execute after preflight failure")

        with patch("touchstone.cli.check.select_backend", return_value=_PreflightExitBackend()):
            res = CliRunner().invoke(app, ["check", "--backend", "local"])
        assert res.exit_code == 1
        assert "docker daemon not running" in res.output

        with (
            patch("touchstone.cli.check.select_backend", return_value=_PreflightExitBackend()),
            patch(
                "touchstone.cli.check.run_backend_check",
                AsyncMock(side_effect=RuntimeError("Smoke trial expected reward 1.0, got 0.0")),
            ),
        ):
            bad_reward = CliRunner().invoke(app, ["check"])
        assert bad_reward.exit_code == 1
        assert "expected reward 1.0" in bad_reward.output

    def test_check_validates_ssh_overrides_and_env_type(self):
        from touchstone.backends import RemoteSSHBackend

        captured = {}

        async def _fake_run(backend):
            captured["backend"] = backend
            return "linux/arm64", 1.0

        with patch("touchstone.cli.check.run_backend_check", side_effect=_fake_run):
            ok = CliRunner().invoke(
                app,
                [
                    "check",
                    "--host",
                    "ubuntu@worker.example",
                    "--docker-host",
                    "unix:///tmp/colima.sock",
                    "-i",
                    "~/.ssh/id.pem",
                ],
            )
        assert ok.exit_code == 0, ok.output
        assert isinstance(captured["backend"], RemoteSSHBackend)
        assert captured["backend"].host == "ubuntu@worker.example"
        assert captured["backend"].docker_host == "unix:///tmp/colima.sock"
        assert captured["backend"].ssh_options == ("-i", "~/.ssh/id.pem")
        assert "OK: backend=ssh:ubuntu@worker.example arch=linux/arm64 oracle_reward=1" in ok.output

        with (
            patch("touchstone.cli.check.select_backend") as select_m,
            patch(
                "touchstone.cli.check.run_backend_check",
                AsyncMock(return_value=("linux/amd64", 1.0)),
            ),
        ):
            select_m.return_value.name = "local"
            docker_alias = CliRunner().invoke(app, ["check", "--env-type", "docker"])
        assert docker_alias.exit_code == 0, docker_alias.output
        select_m.assert_called_once_with("local", host=None, docker_host=None, identity=None)

        conflict = CliRunner().invoke(app, ["check", "--backend", "local", "--env-type", "ec2"])
        bad_host = CliRunner().invoke(app, ["check", "--backend", "local", "--host", "u@h"])
        bad_id = CliRunner().invoke(app, ["check", "--backend", "ssh", "-i", "~/.ssh/id.pem"])
        assert conflict.exit_code == 1 and "not both" in conflict.output
        assert bad_host.exit_code == 1 and "--backend ssh" in bad_host.output
        assert bad_id.exit_code == 1 and "--host" in bad_id.output

    def test_check_validates_agent_credentials_before_backend(
        self, tmp_path, enable_credential_preflight
    ):
        enable_credential_preflight(environ={})
        backend_spy = patch(
            "touchstone.cli.check.select_backend",
            side_effect=AssertionError("backend must not load when credentials fail"),
        )
        with backend_spy:
            bad = CliRunner().invoke(
                app,
                [
                    "check",
                    "-a",
                    "claude-code",
                    "-m",
                    "anthropic/claude-opus-4-6",
                    "--target",
                    "b=terminus-2:chatgpt/gpt-6.2",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
            no_agents = CliRunner().invoke(app, ["check", "--no-backend"])
            bad_model = CliRunner().invoke(app, ["check", "-m", "anthropic/claude-opus-4-6"])
            bad_solver = CliRunner().invoke(app, ["check", "--solver-agent", "terminus-2"])
            bad_triage = CliRunner().invoke(app, ["check", "--triage-model", "openai/gpt-6.2"])
        assert bad.exit_code == 1
        assert "agent" in bad.output and "target 'b'" in bad.output and "triage" in bad.output
        assert no_agents.exit_code == 1 and "--no-backend" in no_agents.output
        assert bad_model.exit_code == 1 and "--model requires --agent" in bad_model.output
        assert bad_solver.exit_code == 1 and "--solver-model" in bad_solver.output
        assert bad_triage.exit_code == 1 and "--triage-agent" in bad_triage.output

        # Non-API alias passes --no-backend with empty env.
        with backend_spy:
            ok_agy = CliRunner().invoke(
                app, ["check", "--solver-agent", "agy-host", "--no-backend"]
            )
        assert ok_agy.exit_code == 0, ok_agy.output
        assert "Credentials OK:" in ok_agy.output

        # Full panel credentials pass with fake token files, both --no-backend and with backend.
        token_dir = tmp_path / "chatgpt"
        token_dir.mkdir()
        (token_dir / "auth.json").write_text("{}\n")
        codex_auth = tmp_path / "codex-auth.json"
        codex_auth.write_text("{}\n")
        enable_credential_preflight(
            environ={
                "ANTHROPIC_API_KEY": "sk-ant-test",
                "CHATGPT_TOKEN_DIR": str(token_dir),
                "CODEX_AUTH_JSON_PATH": str(codex_auth),
            }
        )
        with backend_spy:
            creds_only = CliRunner().invoke(
                app,
                [
                    "check",
                    "--no-backend",
                    "-a",
                    "claude-code",
                    "--target",
                    "b=terminus-2:chatgpt/gpt-6.2",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
        assert creds_only.exit_code == 0, creds_only.output
        assert "Credentials OK:" in creds_only.output
        assert "sk-ant-test" not in creds_only.output

        fake_backend = type("_Ok", (), {"name": "local"})()
        with (
            patch("touchstone.cli.check.select_backend", return_value=fake_backend),
            patch(
                "touchstone.cli.check.run_backend_check",
                AsyncMock(return_value=("linux/amd64", 1.0)),
            ),
        ):
            both = CliRunner().invoke(
                app,
                [
                    "check",
                    "--backend",
                    "local",
                    "-a",
                    "claude-code",
                    "--target",
                    "b=terminus-2:chatgpt/gpt-6.2",
                ],
            )
        assert both.exit_code == 0, both.output
        assert "Credentials OK:" in both.output
        assert "OK: backend=local arch=linux/amd64 oracle_reward=1" in both.output

    def test_scout_cli_validation_help_and_credential_preflight(
        self, tmp_path, enable_credential_preflight
    ):
        env = _env(tmp_path)
        for cmd in ("generate", "benchmark", "factory"):
            help_res = CliRunner().invoke(app, [cmd, "--help"])
            assert help_res.exit_code == 0, help_res.output
            assert help_res.output.index("Advanced") < help_res.output.index("--scout")

        # --scout requires --triage-agent across benchmark, factory, and generate.
        no_tri_bench = CliRunner().invoke(
            app,
            [
                "benchmark",
                "-e",
                str(env),
                "-o",
                str(tmp_path / "b"),
                "-a",
                "claude-code",
                "--target",
                "a=claude-code:anthropic/m",
                "--band",
                "0.2-0.8",
                "--count",
                "1",
                "--scout",
                "s1=codex:openai/gpt-5",
            ],
        )
        assert no_tri_bench.exit_code == 1
        assert "--triage-agent" in no_tri_bench.output

        no_tri_fac = CliRunner().invoke(
            app,
            [
                "factory",
                "-e",
                str(env),
                "--bank",
                str(tmp_path / "f"),
                "-a",
                "claude-code",
                "--target",
                "a=claude-code:anthropic/m",
                "--when",
                "passes(a, 1)",
                "--scout",
                "s1=codex:openai/gpt-5",
            ],
        )
        assert no_tri_fac.exit_code == 1
        assert "--triage-agent" in no_tri_fac.output

        no_sol_gen = CliRunner().invoke(
            app,
            [
                "generate",
                "-e",
                str(env),
                "-o",
                str(tmp_path / "g"),
                "-a",
                "claude-code",
                "--no-solver",
                "--triage-agent",
                "claude-code",
                "--triage-model",
                "anthropic/m",
                "--scout",
                "s1=codex:openai/gpt-5",
            ],
        )
        assert no_sol_gen.exit_code == 1
        assert "--solver-agent" in no_sol_gen.output

        # Missing credentials for --scout fail fast before loading backend.
        enable_credential_preflight(environ={"ANTHROPIC_API_KEY": "sk-ant-test"})
        backend_spy = patch(
            "touchstone.cli.common.load_backend",
            side_effect=AssertionError("backend must not load when scout credentials fail"),
        )
        with backend_spy:
            missing_scout_cred = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e",
                    str(env),
                    "--bank",
                    str(tmp_path / "f2"),
                    "-a",
                    "claude-code",
                    "--target",
                    "a=claude-code:anthropic/m",
                    "--when",
                    "fails(a, 3)",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "anthropic/m",
                    "--scout",
                    "s2=codex:openai/gpt-5",
                ],
            )
        assert missing_scout_cred.exit_code == 1
        assert "scout 's2'" in missing_scout_cred.output

    def test_skip_cred_check_flag_bypasses_preflight_when_explicitly_set(
        self, tmp_path, enable_credential_preflight
    ):
        env = _env(tmp_path)
        task = _task(tmp_path, "t-skip")
        enable_credential_preflight(environ={})

        for cmd in ("survey", "generate", "gate", "benchmark", "factory"):
            help_res = CliRunner().invoke(app, [cmd, "--help"])
            assert help_res.exit_code == 0, help_res.output
            assert help_res.output.index("Advanced") < help_res.output.index("--skip-cred-check")

        sentinel = RuntimeError("reached-backend-after-skip")
        invocations = [
            ["survey", "-e", str(env), "-a", "claude-code", "-m", "anthropic/m"],
            [
                "generate",
                "-e",
                str(env),
                "-o",
                str(tmp_path / "gen-out"),
                "-a",
                "claude-code",
                "-m",
                "anthropic/m",
                "--no-solver",
            ],
            [
                "gate",
                str(task),
                "--solver-agent",
                "claude-code",
                "--solver-model",
                "anthropic/m",
            ],
            [
                "benchmark",
                "-e",
                str(env),
                "-o",
                str(tmp_path / "bench-out"),
                "-a",
                "claude-code",
                "--target",
                "a=claude-code:anthropic/m",
                "--band",
                "0.1-0.5",
                "--count",
                "1",
            ],
            [
                "factory",
                "-e",
                str(env),
                "--bank",
                str(tmp_path / "bank-out"),
                "-a",
                "claude-code",
                "--target",
                "a=claude-code:anthropic/m",
                "--when",
                "passes(a, 1)",
            ],
        ]

        # Off by default: missing credentials fail before prepare_backend runs.
        with patch(
            "touchstone.cli.common.load_backend",
            side_effect=AssertionError("backend must not load when credentials fail"),
        ):
            for argv in invocations:
                res = CliRunner().invoke(app, argv)
                assert res.exit_code == 1
                assert "ANTHROPIC_API_KEY" in res.output

        # With --skip-cred-check: preflight is skipped and execution reaches prepare_backend.
        with patch("touchstone.cli.common.load_backend", side_effect=sentinel):
            for argv in invocations:
                res = CliRunner().invoke(app, [*argv, "--skip-cred-check"])
                assert res.exit_code == 1
                assert "reached-backend-after-skip" in res.output
