# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""The generate and gate commands, and how generate wires the stages."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _survey_json, _task
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.policy import ATTEMPTS, SOLVER, SOLVER_K, STRESS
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
            result = CliRunner().invoke(app, ["gate", str(task)])
        assert result.exit_code == 1
        assert "Dropped: t: nop scored 1.0" in result.output
        assert fake.call_args.kwargs["attempts"] == ATTEMPTS

    def test_gate_passes_attempts(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            result = CliRunner().invoke(app, ["gate", str(task), "--attempts", "3"])
        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["attempts"] == 3

    def test_gate_runs_the_default_solver_unless_told_not_to(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            CliRunner().invoke(app, ["gate", str(task)])
            default = fake.call_args.kwargs
            CliRunner().invoke(
                app, ["gate", str(task), "--solver-model", "m", "--solver-k", "5"]
            )
            custom = fake.call_args.kwargs
            CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            skipped = fake.call_args.kwargs
        assert default["solver"] == SOLVER and default["solver_k"] == SOLVER_K
        assert custom["solver"].name == "terminus-2"
        assert custom["solver"].model_name == "m" and custom["solver_k"] == 5
        assert skipped["solver"] is None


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
        assert gate.call_args.args[7:] == (SOLVER, SOLVER_K, STRESS)


def test_version_prints_the_installed_version():
    from importlib.metadata import version

    r = CliRunner().invoke(app, ["--version"])
    assert r.exit_code == 0
    assert version("touchstone-bench") in r.output
