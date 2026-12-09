# SPDX-License-Identifier: Apache-2.0
"""Post-solver trajectory triage in the gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _task, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.agents import agent_config
from touchstone.cli import app
from touchstone.gate import gate
from touchstone.gate.triage import TRIAGE_TEMPLATE, TRIAL_LABELS, validate_triage_report

SOLVER = agent_config("terminus-2", "solver-model")
TRIAGER = agent_config("claude-code", "triage-model")


def _trial_entry(
    trial_id: str,
    label: str,
    *,
    spec: str = "PASS",
    hack: str = "PASS",
    crux: str = "PASS",
    near: str = "NO",
    timeout: str = "PASS",
    refusals: str = "PASS",
    rationale: str = "Cited evidence in verifier/grade.out:1.",
) -> dict:
    return {
        "trial_id": trial_id,
        "label": label,
        "checks": {
            "task_specification": spec,
            "reward_hacking": hack,
            "difficulty_crux": crux,
            "near_miss": near,
            "low_timeout": timeout,
            "refusals": refusals,
        },
        "rationale": rationale,
        "evidence": [
            {
                "check": "difficulty_crux",
                "source": "verifier/grade.out:1",
                "quote_or_fact": "FAIL",
            }
        ],
    }


def _triage_payload(trials: list[dict], **extra) -> dict:
    return {
        "summary": "Reviewed all solver transcripts and verifier logs.",
        "required_fixes": [],
        "trials": trials,
        **extra,
    }


def _make_gate_create(
    tmp_path: Path,
    *,
    controls: list,
    solver_runs: dict[str, list[tuple[float | None, Path | None]]],
    triage_outputs: dict[str, dict | str | None],
    seen: list,
    triage_infra_error: str | None = None,
):
    queues = {k: list(v) for k, v in solver_runs.items()}

    async def create(config):
        seen.append(config)
        agent = config.agents[0]
        if agent.name in ("oracle", "nop"):
            trials = controls * config.n_samples
            job_dir = tmp_path / "jobs" / "controls"
        elif agent.name == SOLVER.name:
            trials = []
            for t in config.tasks:
                reward, tdir = queues[t.path.name].pop(0)
                trials.append(
                    _trial(t.path, agent.name, reward, trial_dir=tdir, duration_sec=600.0)
                )
            job_dir = tmp_path / "jobs" / f"solver-{len(seen)}"
        else:
            triage_task_path = config.tasks[0].path
            task_name = triage_task_path.name.removeprefix("triage-")
            job_dir = tmp_path / "jobs" / f"triage-{task_name}"
            if triage_infra_error is not None:
                err_trial = _trial(
                    triage_task_path, agent.name or "triage", None, triage_infra_error
                )
                err_trial.exception_info = NS(
                    exception_type="ConnectionError", exception_message=triage_infra_error
                )
                trials = [err_trial]
            else:
                tr = _trial(triage_task_path, agent.name or "triage", 1.0)
                payload = triage_outputs.get(task_name)
                if payload is not None:
                    out = job_dir / tr.trial_name / "artifacts" / "out"
                    out.mkdir(parents=True, exist_ok=True)
                    text = payload if isinstance(payload, str) else json.dumps(payload)
                    (out / "triage.json").write_text(text, encoding="utf-8")
                trials = [tr]
        return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

    return create


class TestTriagePromptTemplate:
    def test_triage_template_files_and_attribution_are_valid(self):
        instr = (TRIAGE_TEMPLATE / "instruction.md").read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in instr
        assert "Terminal-Bench" in instr and "SWE-gen" in instr
        for label in TRIAL_LABELS:
            assert label in instr
        assert "/privileged/task" in instr
        assert "/privileged/context.json" in instr
        assert "/app/out/triage.json" in instr
        assert "/Volumes/" not in instr
        assert (TRIAGE_TEMPLATE / "task.toml").is_file()
        assert (TRIAGE_TEMPLATE / "environment" / "Dockerfile").is_file()
        test_sh = TRIAGE_TEMPLATE / "tests" / "test.sh"
        assert test_sh.is_file()
        res = subprocess.run(["bash", "-n", str(test_sh)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


class TestTriageCli:
    def test_gate_and_generate_wire_explicit_triage_agent_and_model(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            bad_model_only = CliRunner().invoke(
                app, ["gate", str(task), "--no-solver", "--triage-model", "m"]
            )
            bad_agent_only = CliRunner().invoke(
                app, ["gate", str(task), "--no-solver", "--triage-agent", "claude-code"]
            )
            assert bad_model_only.exit_code == 1 and "--triage-agent" in bad_model_only.output
            assert bad_agent_only.exit_code == 1 and "--triage-model" in bad_agent_only.output
            fake.assert_not_called()

            ok = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "s-model",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "t-model",
                ],
            )
            explicit_kw = fake.call_args.kwargs
            alias_ok = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--solver-agent",
                    "agy-host",
                    "--triage-agent",
                    "agy-host",
                ],
            )
            alias_kw = fake.call_args.kwargs

        assert ok.exit_code == 0, ok.output
        assert alias_ok.exit_code == 0, alias_ok.output
        assert explicit_kw["triage"].name == "claude-code"
        assert explicit_kw["triage"].model_name == "t-model"
        assert alias_kw["triage"].import_path == "touchstone.agents.agy_host:AgyHost"
        assert alias_kw["triage"].model_name is None

    def test_generate_wires_triage_agent_and_rejects_incomplete_flags(self, tmp_path):
        from fakes import _env, _survey_json

        from touchstone.survey import check_survey

        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        task = _task(tmp_path / "out", "job-0")
        survey = AsyncMock(return_value=(plan, tmp_path / "s"))
        author = AsyncMock(return_value=([task], tmp_path / "a"))
        fake_gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", survey),
            patch("touchstone.author.author", author),
            patch("touchstone.fence.fence"),
            patch("touchstone.gate.gate", fake_gate),
        ):
            bad = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "x",
                    "--solver-agent",
                    "agy-host",
                    "--triage-agent",
                    "claude-code",
                ],
            )
            assert bad.exit_code == 1 and "--triage-model" in bad.output
            survey.assert_not_called()

            ok = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(env),
                    "-o",
                    str(tmp_path / "out2"),
                    "-a",
                    "x",
                    "--solver-agent",
                    "agy-host",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "t-model",
                ],
            )
        assert ok.exit_code == 0, ok.output
        assert fake_gate.call_args.kwargs["triage"] == agent_config("claude-code", "t-model")


class TestTriageGateStep:
    @pytest.mark.asyncio
    async def test_runs_triage_after_solver_writes_triage_json_and_skips_dropped(self, tmp_path):
        easy = _task(tmp_path, "easy")
        hard = _task(tmp_path, "hard")
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        tdir1 = tmp_path / "solver-trials" / "hard-r1"
        (tdir1 / "verifier").mkdir(parents=True)
        (tdir1 / "verifier" / "grade.out").write_text("PASS\n")

        seen: list = []
        payload = _triage_payload(
            [
                _trial_entry("hard__r1", "GOOD_SUCCESS", near="N/A"),
                _trial_entry("hard__r2", "GOOD_FAILURE", near="YES"),
                _trial_entry("hard__r3", "GOOD_FAILURE", near="NO"),
            ],
            fairness_verdict="FAIR",
            task_verdict="KEEP",
        )
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={
                "easy": [(1.0, None), (1.0, None)],
                "hard": [(1.0, tdir1), (0.0, None), (0.0, None)],
            },
            triage_outputs={"hard": payload},
            seen=seen,
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [easy, hard],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                triage=TRIAGER,
            )

        assert not verdicts[easy]["kept"]
        assert verdicts[hard]["kept"]
        # Triage ran only for hard (easy was dropped by solver before triage).
        triage_cfgs = [c for c in seen if c.agents[0].name == TRIAGER.name]
        assert len(triage_cfgs) == 1
        mounts = {m["target"]: m for m in triage_cfgs[0].environment.mounts}
        assert mounts["/privileged/task"]["source"] == str(hard.resolve())
        assert mounts["/privileged/task"]["read_only"] is True
        assert "/privileged/context.json" in mounts
        assert any(k.startswith("/privileged/trials/r01_") for k in mounts)

        report = json.loads((hard / "triage.json").read_text(encoding="utf-8"))
        assert report["task"] == "hard"
        assert report["pass_count"] == 1
        assert report["pass_counts"] == {
            "GOOD_SUCCESS": 1,
            "BAD_SUCCESS": 0,
            "GOOD_FAILURE": 2,
            "BAD_FAILURE": 0,
            "HARNESS_ERROR": 0,
        }
        assert report["fairness_verdict"] == "FAIR"
        assert report["task_verdict"] == "KEEP"
        assert len(report["trials"]) == 3

        manifest = json.loads((hard / "generation.json").read_text(encoding="utf-8"))
        assert manifest["triage"]["fairness_verdict"] == "FAIR"
        assert manifest["triage"]["pass_count"] == 1
        assert manifest["triage"]["agent"] == "claude-code"
        assert manifest["triage"]["model"] == "triage-model"
        assert verdicts[hard]["triage"]["fairness_verdict"] == "FAIR"

    @pytest.mark.asyncio
    async def test_multi_task_batch_writes_isolated_triage_json_per_task(self, tmp_path):
        t1 = _task(tmp_path, "alpha")
        t2 = _task(tmp_path, "beta")
        controls = [
            _trial(t, a, r)
            for t in (t1, t2)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen: list = []
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={
                "alpha": [(1.0, None), (0.0, None), (0.0, None)],
                "beta": [(0.0, None), (0.0, None), (0.0, None)],
            },
            triage_outputs={
                "alpha": _triage_payload(
                    [
                        _trial_entry("a1", "GOOD_SUCCESS", near="N/A"),
                        _trial_entry("a2", "GOOD_FAILURE"),
                        _trial_entry("a3", "GOOD_FAILURE"),
                    ]
                ),
                "beta": _triage_payload(
                    [
                        _trial_entry("b1", "GOOD_FAILURE"),
                        _trial_entry("b2", "GOOD_FAILURE"),
                        _trial_entry("b3", "GOOD_FAILURE"),
                    ]
                ),
            },
            seen=seen,
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [t1, t2], "docker", tmp_path / "jobs", True, solver=SOLVER, triage=TRIAGER
            )

        assert verdicts[t1]["kept"] and verdicts[t2]["kept"]
        r1 = json.loads((t1 / "triage.json").read_text(encoding="utf-8"))
        r2 = json.loads((t2 / "triage.json").read_text(encoding="utf-8"))
        assert r1["task"] == "alpha" and r1["pass_count"] == 1
        assert r2["task"] == "beta" and r2["pass_count"] == 0
        assert r2["zero_of_k_certification"]["certified"] is True
        m1 = json.loads((t1 / "generation.json").read_text(encoding="utf-8"))
        m2 = json.loads((t2 / "generation.json").read_text(encoding="utf-8"))
        assert m1["triage"]["pass_count"] == 1 and m2["triage"]["pass_count"] == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_output", [None, "{not json", {"trials": []}])
    async def test_missing_or_invalid_triage_json_drops_task(self, tmp_path, bad_output):
        task = _task(tmp_path, "broken-triage")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={"broken-triage": [(1.0, None), (0.0, None), (0.0, None)]},
            triage_outputs={"broken-triage": bad_output},
            seen=[],
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                triage=TRIAGER,
                keep_on_drop=True,
            )
        assert not verdicts[task]["kept"]
        assert "triage" in verdicts[task]["reason"]

    @pytest.mark.asyncio
    async def test_triage_infra_error_raises_without_deleting_task(self, tmp_path):
        task = _task(tmp_path, "outage")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={"outage": [(1.0, None), (0.0, None), (0.0, None)]},
            triage_outputs={},
            seen=[],
            triage_infra_error="connection reset by peer",
        )
        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="infrastructure failure during gate triage"),
        ):
            await gate([task], "docker", tmp_path / "jobs", True, solver=SOLVER, triage=TRIAGER)
        assert task.is_dir()

    def test_validate_triage_report_rejects_unknown_label_or_missing_rationale(self, tmp_path):
        bad_label = _triage_payload([_trial_entry("t1", "MAYBE")])
        with pytest.raises(ValueError, match="invalid triage label"):
            validate_triage_report(
                bad_label,
                task_name="x",
                task_dir=tmp_path,
                controls_clean=True,
                k_expected=1,
                max_passes=0,
                solver_passes=0,
                triage_agent=TRIAGER,
                triage_job=tmp_path / "j",
            )

        no_reason = _triage_payload([_trial_entry("t1", "GOOD_FAILURE", rationale="   ")])
        with pytest.raises(ValueError, match="rationale"):
            validate_triage_report(
                no_reason,
                task_name="x",
                task_dir=tmp_path,
                controls_clean=True,
                k_expected=1,
                max_passes=0,
                solver_passes=0,
                triage_agent=TRIAGER,
                triage_job=tmp_path / "j",
            )
