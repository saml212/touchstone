# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""Stage 1: survey validation, the job mix, and reusing a saved survey."""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _job, _survey_json, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.author import TEMPLATE
from touchstone.cli import app
from touchstone.survey import SURVEY, check_survey, load_survey, survey


class TestSurvey:
    @pytest.mark.asyncio
    async def test_runs_survey_template_and_reads_survey_json(self, tmp_path):
        env = _env(tmp_path)
        trial = _trial("shop", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        out = job.job_dir / trial.trial_name / "artifacts" / "out"
        out.mkdir(parents=True)
        (out / "survey.json").write_text(_survey_json())
        with patch.object(Job, "create", create):
            plan, job_dir = await survey(
                env, "claude-code", None, None, "docker", tmp_path / "jobs", True
            )
        assert plan["internals"] == ["/opt/sys/src", "/opt/sys/data"]
        assert job_dir == job.job_dir
        task = create.call_args.args[0].tasks[0].path
        assert task.name == "shop-1"
        assert (task / "instruction.md").read_text().startswith("You are surveying")
        assert (task / "environment" / "Dockerfile").exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reward, text", [(0.0, _survey_json()), (1.0, "not json"), (1.0, None)]
    )
    async def test_raises_unless_the_run_scored_and_wrote_a_survey(
        self, tmp_path, reward, text
    ):
        env = _env(tmp_path)
        trial = _trial("shop", "claude-code", reward)
        create, job = _job(tmp_path, [trial])
        if text is not None:
            out = job.job_dir / trial.trial_name / "artifacts" / "out"
            out.mkdir(parents=True)
            (out / "survey.json").write_text(text)
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match="survey"),
        ):
            await survey(
                env, "claude-code", None, None, "docker", tmp_path / "jobs", True
            )

    @pytest.mark.asyncio
    async def test_error_names_what_the_agent_run_raised(self, tmp_path):
        env = _env(tmp_path)
        trial = _trial("shop", "claude-code", None)
        trial.exception_info = NS(
            exception_type="AgentAuthenticationError", exception_message="no key"
        )
        create, _ = _job(tmp_path, [trial])
        with (
            patch.object(Job, "create", create),
            pytest.raises(
                ValueError,
                match="no survey.json: the agent run raised AgentAuthenticationError",
            ),
        ):
            await survey(
                env, "claude-code", None, None, "docker", tmp_path / "jobs", True
            )

    @pytest.mark.parametrize(
        "over",
        [
            {"jobs": [{"name": "only", "description": "d"}]},
            {"internals": ["relative/path"]},
            {"internals": ["/"]},
            {"internals": ["//"]},
            {"internals": ["/opt/x/../.."]},
            {"internals": ["/privileged/environment"]},
            {"internals": ["/logs"]},
            {"internals": ["/opt/x'\\nRUN echo pwned\\n#"]},
            {"internals": {"/opt/x": 1}},
            {"internals": [3]},
            {"jobs": {"name": "x"}},
            {"jobs": [{"name": 3, "description": "d"}] * 5},
            {"shape": "other"},
            {"jobs": [{"name": "Bad Name", "description": "d"}] * 5},
            {"jobs": [{"name": "same", "description": "d"}] * 5},
            {"jobs": [{"name": f"j{i}", "description": " "} for i in range(5)]},
            {"jobs": [{"name": f"j{i}", "description": "d", "kind": "vague"} for i in range(5)]},
        ],
    )
    def test_check_survey_rejects_incomplete_surveys(self, over):
        with pytest.raises(ValueError):
            check_survey(json.loads(_survey_json(**over)))

    def test_check_survey_drops_internals_for_the_code_shape(self):
        plan = check_survey(json.loads(_survey_json(shape="code")))
        assert plan["internals"] == []
        assert check_survey(json.loads(_survey_json()))["internals"] == [
            "/opt/sys/src",
            "/opt/sys/data",
        ]


class TestSurveyMix:
    def test_accepts_incident_jobs_with_a_request_and_evidence(self):
        jobs = [
            {
                "name": f"job-{i}",
                "description": "two imports ran twice",
                "request": "Stock totals look wrong.",
                "evidence": "the tracking endpoint",
                "kind": "incident",
            }
            for i in range(5)
        ]
        plan = check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["kind"] for j in plan["jobs"]] == ["incident"] * 5
        text = " ".join((SURVEY / "instruction.md").read_text().split())
        for asked in (
            '"request": "one or two sentences',
            "incident, at least a third",
            "The request is all the student will be told about the job",
            "At most a quarter of the jobs may turn on a rule the student can only be told",
        ):
            assert asked in text

    def _jobs(self, rows):
        return [
            {"name": f"j{i}", "description": "d", "kind": k, "rule": r, "records": rec}
            for i, (k, r, rec) in enumerate(rows)
        ]

    def test_dedupes_jobs_on_rule_and_record_kind(self):
        jobs = self._jobs(
            [
                ("act", "issue before receive", "purchase order"),
                ("act", "Issue before receive ", "purchase order"),
                ("read-then-decide", "issue before receive", "sales order"),
                ("partly-forbidden", "no shipping to embargoed", "shipment"),
                ("act", "expiry first", "stock item"),
                ("act", "expiry first", "stock item"),
            ]
        )
        plan = check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["name"] for j in plan["jobs"]] == ["j0", "j2", "j3", "j4"]

    def test_keeps_jobs_without_a_rule_label(self):
        plan = check_survey(json.loads(_survey_json()))
        assert len(plan["jobs"]) == 5

    def test_keeps_jobs_with_blank_records(self):
        jobs = self._jobs(
            [
                ("act", "cutoff", ""),
                ("read-then-decide", "cutoff", "   "),
                ("act", "other", "order"),
                ("act", "third", "item"),
                ("act", "fourth", "user"),
            ]
        )
        plan = check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["name"] for j in plan["jobs"]] == ["j0", "j1", "j2", "j3", "j4"]

    def test_survey_template_asks_for_the_mix(self):
        text = (SURVEY / "instruction.md").read_text()
        for phrase in (
            "Coupled multi-gate synthesis",
            "Performance and correctness under an SLO",
            "Multi-artifact noisy forensics and triage",
            "Coupled multi-invariant state machines",
            "read-then-decide, about a third",
            "partly-forbidden, about a quarter",
            "fifteen or more operations",
            "no two share both their rule and their kind of record",
            '"kind"',
            '"rule"',
            '"records"',
        ):
            assert phrase in text
        flat = " ".join(text.split())
        for gate_c_rule in (
            "pinned real upstream system or daemon under a novel failing regime",
            "never replay a historical commit or CVE fix",
            "neutral defensive framing",
        ):
            assert gate_c_rule in flat

    def test_author_template_keeps_rules_and_steps_out_of_the_instruction(self):
        text = (TEMPLATE / "instruction.md").read_text()
        for phrase in (
            "At most 450 words in all",
            "No numbered steps",
            "Leave out any rule the system enforces",
            "accept every\n       end state it allows",
            "check that nothing outside the job changed",
            'check every "do not"',
            "runs to the end, exits 0",
            "The assigned job's description,\nrule and evidence are for you",
        ):
            assert phrase in text, phrase


class TestSurveyReuse:
    PLAN = {
        "shape": "code",
        "internals": [],
        "jobs": [{"name": f"job-{i}", "description": f"d {i}"} for i in range(5)],
    }

    def test_generate_reuses_a_survey_file_without_surveying(self, tmp_path):
        env = _env(tmp_path)
        saved = tmp_path / "survey.json"
        saved.write_text(json.dumps(self.PLAN))
        survey = AsyncMock()
        author = AsyncMock(return_value=([], tmp_path / "j"))
        with (
            patch("touchstone.survey.survey", survey),
            patch("touchstone.author.author", author),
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
                    "-n",
                    "2",
                    "--survey",
                    str(saved),
                    "--no-solver",
                ],
            )
        assert result.exit_code == 1, result.output
        survey.assert_not_called()
        addenda = author.call_args.args[4]
        assert [a.splitlines()[0] for a in addenda] == [
            "Assigned job: job-0: d 0",
            "Assigned job: job-1: d 1",
        ]

    def test_generate_rejects_an_incomplete_survey_file(self, tmp_path):
        env = _env(tmp_path)
        saved = tmp_path / "survey.json"
        saved.write_text(json.dumps({**self.PLAN, "jobs": []}))
        author = AsyncMock()
        with patch("touchstone.author.author", author):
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
                    "--survey",
                    str(saved),
                    "--no-solver",
                ],
            )
        assert result.exit_code == 1
        assert "cannot reuse survey" in result.output
        author.assert_not_called()

    def test_load_survey_reports_a_missing_or_unparsable_file(self, tmp_path):
        with pytest.raises(ValueError, match="cannot reuse survey"):
            load_survey(tmp_path / "absent.json")
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        with pytest.raises(ValueError, match="cannot reuse survey"):
            load_survey(bad)
