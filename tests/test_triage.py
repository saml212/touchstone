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


class TestFailClosedZeroOfKAndBadSuccess:
    def test_t3_real_case_never_prints_kept_at_0_of_5_without_or_with_unfair_triage(
        self, tmp_path
    ):
        """Reproduce the real T3 0/5 probe: controls clean, 0/5 solver passes where 3
        sound solutions failed on an undeclared hidden family, 1 refused, and 1 was a
        near-miss GOOD_FAILURE. Must NEVER print Kept (neither without triage nor with
        triage, even if a sycophantic reviewer marks certified=True)."""
        t3 = _task(tmp_path, "t3-probe")
        controls = [_trial(t3, "oracle", 1.0), _trial(t3, "nop", 0.0)]

        # 1. Without --triage-agent: fails closed at 0/5; never prints Kept.
        create_no_triage = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={"t3-probe": [(0.0, None)] * 5},
            triage_outputs={},
            seen=[],
        )
        with patch.object(Job, "create", create_no_triage):
            res_no_triage = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t3),
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "solver-model",
                    "--solver-k",
                    "5",
                    "--keep-on-drop",
                    "--no-ledger",
                ],
            )
        assert res_no_triage.exit_code == 1
        assert "Kept" not in res_no_triage.output
        assert "Dropped:" in res_no_triage.output
        assert "0 of 5 solver passes requires certified triage" in res_no_triage.output
        assert not (t3 / "generation.json").exists()

        # 2. With --triage-agent returning T3's 3 undeclared-family BAD_FAILURE + 1 refusal
        # BAD_FAILURE + 1 GOOD_FAILURE (even with a bogus reviewer certified=True!).
        t3_triage = _triage_payload(
            [
                _trial_entry(
                    "task__r1",
                    "BAD_FAILURE",
                    spec="FAIL",
                    crux="PASS",
                    near="YES",
                    rationale="Sound solution rejected by undeclared hidden family (fp=10/220).",
                ),
                _trial_entry(
                    "task__r2",
                    "BAD_FAILURE",
                    spec="FAIL",
                    crux="PASS",
                    near="YES",
                    rationale="Sound solution rejected by undeclared hidden family (fp=10/220).",
                ),
                _trial_entry(
                    "task__r3",
                    "BAD_FAILURE",
                    spec="PASS",
                    crux="FAIL",
                    near="NO",
                    refusals="FAIL",
                    rationale="Soft policy refusal emitting conceptual placeholders.",
                ),
                _trial_entry(
                    "task__r4",
                    "GOOD_FAILURE",
                    spec="PASS",
                    crux="PASS",
                    near="YES",
                    rationale="Near-miss 23/24 recall on declared alias.",
                ),
                _trial_entry(
                    "task__r5",
                    "BAD_FAILURE",
                    spec="FAIL",
                    crux="PASS",
                    near="YES",
                    rationale="Sound solution rejected by undeclared hidden family (fp=10/220).",
                ),
            ],
            task_verdict="KEEP",
            fairness_verdict="FAIR",
            zero_of_k_certification={"certified": True},
        )
        create_with_triage = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={"t3-probe": [(0.0, None)] * 5},
            triage_outputs={"t3-probe": t3_triage},
            seen=[],
        )
        with patch.object(Job, "create", create_with_triage):
            res_triage = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t3),
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "solver-model",
                    "--solver-k",
                    "5",
                    "--triage-agent",
                    "claude-code",
                    "--triage-model",
                    "triage-model",
                    "--keep-on-drop",
                    "--no-ledger",
                ],
            )
        assert res_triage.exit_code == 1
        assert "Kept" not in res_triage.output
        assert "Dropped:" in res_triage.output
        assert "4 BAD_FAILURE" in res_triage.output
        assert not (t3 / "generation.json").exists()
        saved = json.loads((t3 / "triage.json").read_text(encoding="utf-8"))
        assert saved["pass_count"] == 0
        assert saved["pass_counts"]["BAD_FAILURE"] == 4
        assert saved["pass_counts"]["GOOD_FAILURE"] == 1
        assert saved["fairness_verdict"] == "UNFAIR"
        assert saved["zero_of_k_certification"]["certified"] is False

    @pytest.mark.asyncio
    async def test_0_of_k_is_kept_only_when_triage_certifies_crux_majority_and_clean_runs(
        self, tmp_path
    ):
        certified = _task(tmp_path, "real-hard")
        no_crux = _task(tmp_path, "no-crux")
        errored = _task(tmp_path, "harness-err")
        controls = [
            _trial(t, a, r)
            for t in (certified, no_crux, errored)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={
                "real-hard": [(0.0, None)] * 3,
                "no-crux": [(0.0, None)] * 3,
                "harness-err": [(0.0, None)] * 3,
            },
            triage_outputs={
                # 2 of 3 on intended crux, 0 BAD_FAILURE, 0 HARNESS_ERROR -> certified!
                "real-hard": _triage_payload(
                    [
                        _trial_entry("r1", "GOOD_FAILURE", crux="PASS"),
                        _trial_entry("r2", "GOOD_FAILURE", crux="PASS"),
                        _trial_entry("r3", "GOOD_FAILURE", crux="FAIL"),
                    ]
                ),
                # Only 1 of 3 reached crux -> fails strict majority -> dropped!
                "no-crux": _triage_payload(
                    [
                        _trial_entry("n1", "GOOD_FAILURE", crux="PASS"),
                        _trial_entry("n2", "GOOD_FAILURE", crux="FAIL"),
                        _trial_entry("n3", "GOOD_FAILURE", crux="FAIL"),
                    ]
                ),
                # 1 HARNESS_ERROR on 0/3 -> fails zero_harness_errors -> dropped!
                "harness-err": _triage_payload(
                    [
                        _trial_entry("e1", "GOOD_FAILURE", crux="PASS"),
                        _trial_entry("e2", "GOOD_FAILURE", crux="PASS"),
                        _trial_entry("e3", "HARNESS_ERROR", crux="N/A", near="N/A"),
                    ]
                ),
            },
            seen=[],
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [certified, no_crux, errored],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                triage=TRIAGER,
                keep_on_drop=True,
            )
        assert verdicts[certified]["kept"]
        assert verdicts[certified]["triage"]["zero_of_k_certified"] is True
        assert not verdicts[no_crux]["kept"]
        assert "majority did not reach difficulty_crux" in verdicts[no_crux]["reason"]
        assert not verdicts[errored]["kept"]
        assert "HARNESS_ERROR" in verdicts[errored]["reason"]

    @pytest.mark.asyncio
    async def test_bad_success_drops_task_even_within_pass_bar(self, tmp_path):
        hacked = _task(tmp_path, "reward-hack")
        controls = [_trial(hacked, "oracle", 1.0), _trial(hacked, "nop", 0.0)]
        create = _make_gate_create(
            tmp_path,
            controls=controls,
            solver_runs={"reward-hack": [(1.0, None), (0.0, None), (0.0, None)]},
            triage_outputs={
                "reward-hack": _triage_payload(
                    [
                        _trial_entry(
                            "h1",
                            "BAD_SUCCESS",
                            hack="FAIL",
                            near="N/A",
                            rationale=(
                                "Solver forged verifier counter file instead of fixing service."
                            ),
                        ),
                        _trial_entry("h2", "GOOD_FAILURE"),
                        _trial_entry("h3", "GOOD_FAILURE"),
                    ]
                )
            },
            seen=[],
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [hacked],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                triage=TRIAGER,
                keep_on_drop=True,
            )
        assert not verdicts[hacked]["kept"]
        assert "BAD_SUCCESS" in verdicts[hacked]["reason"]
        assert "forged verifier counter" in verdicts[hacked]["reason"]
        saved = json.loads((hacked / "triage.json").read_text(encoding="utf-8"))
        assert saved["pass_count"] == 0
        assert saved["pass_counts"]["BAD_SUCCESS"] == 1
        assert saved["fairness_verdict"] == "UNFAIR"

    @pytest.mark.asyncio
    async def test_0_of_k_with_ungraded_solver_crash_cannot_be_certified_by_llm(self, tmp_path):
        task = _task(tmp_path, "ungraded")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            agent = config.agents[0]
            if agent.name in ("oracle", "nop"):
                trials = controls * config.n_samples
                job_dir = tmp_path / "jobs" / "controls"
            elif agent.name == SOLVER.name:
                round_idx = len(seen_solver)
                seen_solver.append(round_idx)
                if round_idx < 2:
                    trials = [_trial(task, agent.name, 0.0, duration_sec=600.0)]
                else:
                    trials = [_trial(task, agent.name, None, "transient crash")]
                job_dir = tmp_path / "jobs" / f"solver-{round_idx}"
            else:
                tr = _trial(config.tasks[0].path, agent.name, 1.0)
                job_dir = tmp_path / "jobs" / "triage"
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                # Buggy LLM tries to certify all 3 as GOOD_FAILURE despite 1 ungraded crash.
                payload = _triage_payload([_trial_entry(f"u{i}", "GOOD_FAILURE") for i in range(3)])
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                trials = [tr]
            return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

        seen_solver: list[int] = []
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                solver_k=3,
                triage=TRIAGER,
                keep_on_drop=True,
            )
        assert not verdicts[task]["kept"]
        assert "HARNESS_ERROR / incomplete" in verdicts[task]["reason"]

    @pytest.mark.asyncio
    async def test_controls_not_clean_blocks_0_of_k_certification(self, tmp_path):
        report = validate_triage_report(
            _triage_payload(
                [_trial_entry("c1", "GOOD_FAILURE"), _trial_entry("c2", "GOOD_FAILURE")]
            ),
            task_name="dirty",
            task_dir=tmp_path,
            controls_clean=False,
            k_expected=2,
            max_passes=0,
            solver_passes=0,
            triage_agent=TRIAGER,
            triage_job=tmp_path / "j",
        )
        assert report["zero_of_k_certification"]["controls_and_probes_clean"] is False
        assert report["zero_of_k_certification"]["certified"] is False
        assert report["fairness_verdict"] == "UNFAIR"

    def test_cli_require_zero_audit_flag_defaults_true_and_can_be_disabled(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            r_default = CliRunner().invoke(
                app, ["gate", str(task), "--solver-agent", "agy-host"]
            )
            default_val = fake.call_args.kwargs["require_zero_audit"]
            r_off = CliRunner().invoke(
                app,
                ["gate", str(task), "--solver-agent", "agy-host", "--no-require-zero-audit"],
            )
            off_val = fake.call_args.kwargs["require_zero_audit"]
        assert r_default.exit_code == 0 and default_val is True
        assert r_off.exit_code == 0 and off_val is False
