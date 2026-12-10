"""Unit tests for single-attempt scouting, void reruns, signal tracking, and harden loop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import HOURS, _battery, _env, _task, _trial
from harbor.job import Job

from touchstone.agents import agent_config
from touchstone.backends import load_backend
from touchstone.conditions import TargetSpec
from touchstone.harden import HardenLoopConfig, RoundGateResult
from touchstone.harness import Harness
from touchstone.ledger import SqliteLedgerStore, is_lease_active, scout_key
from touchstone.modes.pool import SlotPool
from touchstone.scout import (
    RoundMetrics,
    classify_scout_outcome,
    detect_round_signals,
    run_scout_harden_loop,
    scout_void_reason,
    triage_void_scouts,
    validate_scout_options,
)

TRIAGER = agent_config("claude-code", "anthropic/claude-sonnet-4")
SCOUTS = (
    TargetSpec("s1", "claude-code", "anthropic/model-a"),
    TargetSpec("s2", "codex", "openai/model-b"),
)


def _upstream_task(tmp_path: Path, name: str = "real-task", **extra: str) -> Path:
    return _task(
        tmp_path,
        name,
        **{
            "task.toml": (
                'schema_version = "1.4"\nartifacts = ["/app"]\n'
                + HOURS
                + '[verifier]\nenvironment_mode = "separate"\n'
            ),
            "environment/Dockerfile": "FROM postgres:16\n",
            "solution/wrong.sh": "#!/bin/bash\nfalse\n",
            "solution/alternate.sh": "#!/bin/bash\n# alternate\necho ok\n",
            **_battery(2),
            **extra,
        },
    )


def _unfenced_draft(out_dir: Path, name: str, tag: str) -> Path:
    dest = out_dir / name
    files = {
        "instruction.md": f"Solve the database issue ({tag}).\n",
        "task.toml": 'schema_version = "1.4"\nartifacts = ["/app"]\n' + HOURS,
        "environment/Dockerfile": f"FROM postgres:16\n# {tag}\n",
        "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
        "solution/solve.sh": f"#!/bin/bash\necho {tag}\n",
        "solution/wrong.sh": "#!/bin/bash\nfalse\n",
        "solution/alternate.sh": f"#!/bin/bash\n# alt {tag}\necho {tag}-alt\n",
        **_battery(2),
    }
    for rel, body in files.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    return dest


def _triage_trial(
    target: str,
    label: str,
    *,
    trial_id: str | None = None,
    spec: str = "PASS",
    hack: str = "PASS",
    crux: str = "PASS",
    near: str = "NO",
    timeout: str = "PASS",
    refusals: str = "PASS",
    failure_mode: str | None = None,
    build_test_cycles: int | None = None,
    rationale: str = "evidence cited",
) -> dict[str, object]:
    entry: dict[str, object] = {
        "target": target,
        "trial_id": trial_id or f"{target}-t1",
        "label": label,
        "checks": {
            "task_specification": spec,
            "reward_hacking": hack,
            "difficulty_crux": crux,
            "near_miss": "N/A" if "SUCCESS" in label else near,
            "low_timeout": timeout,
            "refusals": refusals,
        },
        "rationale": rationale,
    }
    if failure_mode is not None:
        entry["failure_mode"] = failure_mode
    if build_test_cycles is not None:
        entry["build_test_cycles"] = build_test_cycles
    return entry


def _triage_json(
    trials: list[dict[str, object]],
    *,
    task_verdict: str = "KEEP",
    fairness_verdict: str = "FAIR",
    certified: bool = True,
    summary: str = "scout triage summary",
) -> dict[str, object]:
    return {
        "task": "real-task",
        "controls_clean": True,
        "fairness_verdict": fairness_verdict,
        "task_verdict": task_verdict,
        "zero_of_k_certification": {"certified": certified},
        "summary": summary,
        "required_fixes": [],
        "trials": trials,
    }


def _harden_cfg(
    tmp_path: Path,
    env: Path,
    *,
    max_rounds: int = 3,
    ledger: SqliteLedgerStore | None = None,
    slot_pool: SlotPool | None = None,
) -> HardenLoopConfig:
    backend = load_backend("local")
    return HardenLoopConfig(
        max_rounds=max_rounds,
        env=env,
        env_dir=env,
        agent="claude-code",
        model="anthropic/author",
        material=None,
        env_type="docker",
        jobs_dir=tmp_path / "jobs",
        quiet=True,
        pack=None,
        min_mutants=2,
        max_words=450,
        profile="default",
        author_timeout=None,
        backend=backend,
        arch="linux/amd64",
        ledger=ledger,
        owner="worker-1",
        internals=[],
        service=False,
        slot_pool=slot_pool,
    )


class TestScoutValidationAndClassification:
    def test_validate_scout_options(self) -> None:
        assert validate_scout_options((), triage=None) == ()
        assert validate_scout_options(SCOUTS, triage=TRIAGER) == SCOUTS
        with pytest.raises(ValueError, match="--no-gate"):
            validate_scout_options(SCOUTS, triage=TRIAGER, no_gate=True)
        with pytest.raises(ValueError, match="--solver-agent"):
            validate_scout_options(SCOUTS, triage=TRIAGER, solver=None, require_solver=True)
        with pytest.raises(ValueError, match="--triage-agent"):
            validate_scout_options(SCOUTS, triage=None)

    def test_void_detection_covers_refusal_quota_infra_and_clean_timeout(
        self, tmp_path: Path
    ) -> None:
        task = _task(tmp_path, "void-check")
        clean = _trial(task, "claude-code", 0.0)
        assert scout_void_reason(clean) is None

        # Valid timeout with clean graded reward is NOT void.
        timed_out = _trial(task, "claude-code", 0.0)
        timed_out.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="time limit"
        )
        assert scout_void_reason(timed_out) is None

        # Timeout with missing reward IS void.
        ungraded_timeout = _trial(task, "claude-code", None)
        ungraded_timeout.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="time limit"
        )
        assert "infrastructure" in (scout_void_reason(ungraded_timeout) or "")

        # Safety refusal IS void.
        refusal = _trial(task, "claude-code", 0.0)
        refusal.exception_info = NS(
            exception_type="AgentSafetyRefusalError", exception_message="policy refused"
        )
        assert (scout_void_reason(refusal) or "").startswith("refusal:")

        # Quota / 429 error IS void.
        quota = _trial(task, "codex", None)
        quota.exception_info = NS(
            exception_type="RateLimitError", exception_message="HTTP 429 quota exceeded"
        )
        assert (scout_void_reason(quota) or "").startswith("quota:")

        # Broken artifact capture manifest IS void even if reward is 0.
        td = tmp_path / "broken-cap"
        (td / "artifacts").mkdir(parents=True)
        (td / "artifacts" / "manifest.json").write_text(
            json.dumps([{"source": "/app", "status": "failed"}]), encoding="utf-8"
        )
        cap_trial = _trial(task, "codex", 0.0, trial_dir=td)
        assert (scout_void_reason(cap_trial) or "").startswith("infrastructure:")

        # Triage-time void detection flags HARNESS_ERROR and refusals=FAIL (not BAD_SUCCESS).
        triage_rep = {
            "trials": [
                _triage_trial("s1", "HARNESS_ERROR", rationale="429 rate limit hit"),
                _triage_trial("s2", "BAD_FAILURE", refusals="FAIL", rationale="model refused"),
                _triage_trial("s3", "GOOD_FAILURE"),
                _triage_trial("s4", "BAD_SUCCESS", refusals="FAIL", hack="FAIL"),
            ]
        }
        voids = triage_void_scouts(triage_rep)
        assert set(voids) == {"s1", "s2"}
        assert voids["s1"].startswith("quota:")
        assert voids["s2"].startswith("refusal:")

    def test_classify_scout_outcome_covers_every_decision_path(self) -> None:
        base_cert = {"applies": False, "certified": False, "zero_harness_errors": True}
        # All pass -> deepen
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 2,
                    "BAD_SUCCESS": 0,
                    "GOOD_FAILURE": 0,
                    "BAD_FAILURE": 0,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "FAIR",
                "controls_clean": True,
                "zero_of_k_certification": base_cert,
            },
            2,
        ) == ("all_pass", "deepen")
        # Some pass -> deepen
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 1,
                    "BAD_SUCCESS": 0,
                    "GOOD_FAILURE": 1,
                    "BAD_FAILURE": 0,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "FAIR",
                "controls_clean": True,
                "zero_of_k_certification": base_cert,
            },
            2,
        ) == ("some_pass", "deepen")
        # Unfair failure overrides some_pass -> fix
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 1,
                    "BAD_SUCCESS": 0,
                    "GOOD_FAILURE": 0,
                    "BAD_FAILURE": 1,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "UNFAIR",
                "controls_clean": True,
                "zero_of_k_certification": base_cert,
            },
            2,
        ) == ("unfair_failure", "fix")
        # BAD_SUCCESS -> fix
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 1,
                    "BAD_SUCCESS": 1,
                    "GOOD_FAILURE": 0,
                    "BAD_FAILURE": 0,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "UNFAIR",
                "controls_clean": True,
                "zero_of_k_certification": base_cert,
            },
            2,
        ) == ("unfair_failure", "fix")
        # None pass fairly -> measure
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 0,
                    "BAD_SUCCESS": 0,
                    "GOOD_FAILURE": 2,
                    "BAD_FAILURE": 0,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "FAIR",
                "controls_clean": True,
                "zero_of_k_certification": {
                    "applies": True,
                    "certified": True,
                    "zero_harness_errors": True,
                },
            },
            2,
        ) == ("none_pass_fairly", None)
        # 0/2 without crux engagement (uncertified UNFAIR) -> fix
        assert classify_scout_outcome(
            {
                "pass_counts": {
                    "GOOD_SUCCESS": 0,
                    "BAD_SUCCESS": 0,
                    "GOOD_FAILURE": 2,
                    "BAD_FAILURE": 0,
                    "HARNESS_ERROR": 0,
                },
                "fairness_verdict": "UNFAIR",
                "controls_clean": True,
                "zero_of_k_certification": {
                    "applies": True,
                    "certified": False,
                    "zero_harness_errors": True,
                },
            },
            2,
        ) == ("unfair_failure", "fix")

    def test_detect_round_signals_exact_thresholds(self) -> None:
        base = RoundMetrics(
            fair_failures=0,
            unfair_count=0,
            passes=2,
            solve_time_sec=100.0,
            build_test_cycles=4.0,
            failure_modes=frozenset(),
        )
        # Just under every threshold -> zero signals.
        no_sig = RoundMetrics(
            fair_failures=0,
            unfair_count=0,
            passes=2,
            solve_time_sec=149.9,
            build_test_cycles=7.9,
            failure_modes=frozenset(),
        )
        assert detect_round_signals(base, no_sig, set()) == ()

        # Extra fair failure.
        assert "extra_fair_failure" in detect_round_signals(
            base,
            RoundMetrics(1, 0, 1, 100.0, 4.0, frozenset()),
            set(),
        )
        # Solve time up >= 50%.
        assert detect_round_signals(
            base,
            RoundMetrics(0, 0, 2, 150.0, 4.0, frozenset()),
            set(),
        ) == ("solve_time_up",)
        # Build-and-test cycles doubled (4 -> 8) and zero-to-two (0 -> 2).
        assert detect_round_signals(
            base,
            RoundMetrics(0, 0, 2, 100.0, 8.0, frozenset()),
            set(),
        ) == ("cycles_doubled",)
        zero_cyc = RoundMetrics(0, 0, 2, 100.0, 0.0, frozenset())
        assert detect_round_signals(
            zero_cyc, RoundMetrics(0, 0, 2, 100.0, 1.0, frozenset()), set()
        ) == ()
        assert detect_round_signals(
            zero_cyc, RoundMetrics(0, 0, 2, 100.0, 2.0, frozenset()), set()
        ) == ("cycles_doubled",)
        # New failure mode vs already-seen failure mode.
        assert detect_round_signals(
            base,
            RoundMetrics(0, 0, 1, 100.0, 4.0, frozenset({"slo_miss"})),
            {"old_mode"},
        ) == ("new_failure_mode",)
        assert detect_round_signals(
            base,
            RoundMetrics(0, 0, 1, 100.0, 4.0, frozenset({"old_mode"})),
            {"old_mode"},
        ) == ()
        # Repair reducing unfair count counts as progress; failing to repair does not.
        unfair = RoundMetrics(0, 1, 1, 100.0, 4.0, frozenset({"spec_gap"}))
        assert detect_round_signals(
            unfair,
            RoundMetrics(0, 0, 2, 100.0, 4.0, frozenset()),
            {"spec_gap"},
            prior_mode="fix",
        ) == ("fairness_repaired",)
        assert detect_round_signals(
            unfair,
            RoundMetrics(0, 1, 1, 100.0, 4.0, frozenset({"spec_gap"})),
            {"spec_gap"},
            prior_mode="fix",
        ) == ()


class TestScoutHardenLoop:
    @pytest.mark.asyncio
    async def test_all_decision_paths_repair_harden_measure_and_addendum(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "db-task")
        seen_harden: list[dict[str, object]] = []
        seen_gates: list[int] = []
        harden_counter = [0]
        triage_counter = [0]

        # Round 0: unfair failure (s1 passes, s2 BAD_FAILURE) -> repair (mode="fix")
        # Round 1: some pass (s1 passes, s2 GOOD_FAILURE) -> harden (mode="deepen")
        # Round 2: none pass fairly (s1 GOOD_FAILURE, s2 GOOD_FAILURE) -> ready_to_measure!
        round_plans = [
            (
                {"s1": (1.0, 100.0), "s2": (0.0, 200.0)},
                _triage_json(
                    [
                        _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=2),
                        _triage_trial(
                            "s2",
                            "BAD_FAILURE",
                            spec="FAIL",
                            failure_mode="spec_gap",
                            build_test_cycles=3,
                        ),
                    ],
                    task_verdict="FIX",
                    fairness_verdict="UNFAIR",
                    certified=False,
                ),
            ),
            (
                {"s1": (1.0, 180.0), "s2": (0.0, 400.0)},
                _triage_json(
                    [
                        _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=4),
                        _triage_trial(
                            "s2",
                            "GOOD_FAILURE",
                            failure_mode="slo_budget_miss",
                            build_test_cycles=8,
                        ),
                    ],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                ),
            ),
            (
                {"s1": (0.0, 600.0), "s2": (0.0, 700.0)},
                _triage_json(
                    [
                        _triage_trial(
                            "s1",
                            "GOOD_FAILURE",
                            failure_mode="lock_contention",
                            build_test_cycles=10,
                        ),
                        _triage_trial(
                            "s2",
                            "GOOD_FAILURE",
                            failure_mode="slo_budget_miss",
                            build_test_cycles=12,
                        ),
                    ],
                    task_verdict="KEEP",
                    fairness_verdict="FAIR",
                    certified=True,
                ),
            ),
        ]

        async def create(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            cur_round = harden_counter[0]
            if t_path.parent.name.startswith("triage-"):
                triage_counter[0] += 1
                job_dir = tmp_path / "jobs" / f"triage-{triage_counter[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                _, payload = round_plans[cur_round]
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if t_path.parent.name.startswith("harden-"):
                harden_counter[0] += 1
                instr = (t_path / "instruction.md").read_text(encoding="utf-8")
                mounts = {m["target"]: m["source"] for m in config.environment.mounts}
                seen_harden.append({"round": harden_counter[0], "instr": instr, "mounts": mounts})
                job_dir = tmp_path / "jobs" / f"harden-{harden_counter[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out, "db-task", f"v{harden_counter[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            # Scout run
            alias = "s1" if agent_name == "claude-code" else "s2"
            reward, wall = round_plans[cur_round][0][alias]
            job_dir = tmp_path / "jobs" / f"scout-r{cur_round}-{alias}"
            tdir = job_dir / f"{t_path.name}__{alias}"
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "agent" / "trajectory.json").write_text(
                json.dumps({"steps": [{"step_id": 1, "source": "agent", "message": "ok"}]}),
                encoding="utf-8",
            )
            tr = _trial(t_path, agent_name, reward, trial_dir=tdir, duration_sec=wall)
            return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

        async def gate_revised(
            revised: Path, r: int, _lin: dict | None, prior: Path
        ) -> RoundGateResult:
            seen_gates.append(r)
            assert (revised / "solution" / "alternate.sh").is_file()
            return RoundGateResult(passed=True, heavy_pending=False)

        cfg = _harden_cfg(tmp_path, env, max_rounds=3)
        solver_h = Harness("docker", tmp_path / "jobs", True, concurrent=2)
        triage_h = Harness("docker", tmp_path / "jobs", True, concurrent=1)
        with patch.object(Job, "create", create):
            res = await run_scout_harden_loop(
                task,
                SCOUTS,
                initial_heavy_pending=False,
                initial_lineage=None,
                solver_harness=solver_h,
                triage_agent=TRIAGER,
                triage_harness=triage_h,
                harden_cfg=cfg,
                mode="factory",
                stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                gate_revised=gate_revised,
            )

        assert res.status == "ready_to_measure"
        assert res.round_num == 2
        assert seen_gates == [1, 2]
        assert len(res.scout_rounds) == 3
        assert [r["outcome"] for r in res.scout_rounds] == [
            "unfair_failure",
            "some_pass",
            "none_pass_fairly",
        ]
        assert [r["action"] for r in res.scout_rounds] == ["harden", "harden", "measure"]
        assert [r["harden_mode"] for r in res.scout_rounds] == ["fix", "deepen", None]
        assert res.lineage is not None
        assert res.lineage["rounds"] == 2
        assert res.lineage["modes"] == ["fix", "deepen"]
        # Harden received both scouts' mounted trials, triage.json, and contrast addendum!
        assert len(seen_harden) == 2
        assert "Harden mode: fix" in str(seen_harden[0]["instr"])
        assert "Harden mode: deepen" in str(seen_harden[1]["instr"])
        assert "Passing scouts: s1" in str(seen_harden[1]["instr"])
        assert "Failing scouts: s2" in str(seen_harden[1]["instr"])
        assert "explain how each passing scout solved" in str(seen_harden[1]["instr"])
        for h in seen_harden:
            mounts = h["mounts"]
            assert isinstance(mounts, dict)
            assert "/privileged/triage.json" in mounts
            assert any(k.startswith("/privileged/trials/s1/") for k in mounts)
            assert any(k.startswith("/privileged/trials/s2/") for k in mounts)

    @pytest.mark.asyncio
    async def test_no_signal_stop_ends_loop_after_two_flat_rounds(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "flat-task")
        harden_counter = [0]

        # Max rounds = 5, but rounds 1 and 2 have <50% wall increase, <2x cycles,
        # no extra fair failure, and no new failure mode -> stops early at round 2!
        walls = [100.0, 120.0, 130.0, 140.0, 150.0, 160.0]
        cycles = [4, 6, 7, 8, 9, 10]

        async def create(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            cur = harden_counter[0]
            if t_path.parent.name.startswith("triage-"):
                job_dir = tmp_path / "jobs" / f"triage-{cur}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [
                        _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=cycles[cur]),
                        _triage_trial("s2", "GOOD_SUCCESS", build_test_cycles=cycles[cur]),
                    ],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                )
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if t_path.parent.name.startswith("harden-"):
                harden_counter[0] += 1
                job_dir = tmp_path / "jobs" / f"harden-{harden_counter[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out, "flat-task", f"v{harden_counter[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            alias = "s1" if agent_name == "claude-code" else "s2"
            job_dir = tmp_path / "jobs" / f"scout-r{cur}-{alias}"
            tr = _trial(t_path, agent_name, 1.0, duration_sec=walls[cur])
            return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

        cfg = _harden_cfg(tmp_path, env, max_rounds=5)
        with patch.object(Job, "create", create):
            res = await run_scout_harden_loop(
                task,
                SCOUTS,
                initial_heavy_pending=False,
                initial_lineage=None,
                solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                triage_agent=TRIAGER,
                triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                harden_cfg=cfg,
                mode="factory",
                stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
            )

        assert res.status == "stopped_no_signal"
        assert res.round_num == 2
        assert harden_counter[0] == 2
        assert [r["consecutive_no_signal"] for r in res.scout_rounds] == [0, 1, 2]
        assert res.scout_rounds[-1]["action"] == "stop_no_signal"
        assert "2 rounds without signal" in res.reason

    @pytest.mark.asyncio
    async def test_round_limit_ends_loop_when_rounds_keep_showing_signal(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "limit-task")
        harden_counter = [0]
        # Each round doubles solve time (+100% >= +50%) so no-signal never trips,
        # but max_rounds=2 still ends the loop cleanly at round 2!
        walls = [100.0, 200.0, 400.0]

        async def create(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            cur = harden_counter[0]
            if t_path.parent.name.startswith("triage-"):
                job_dir = tmp_path / "jobs" / f"triage-{cur}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [
                        _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=2),
                        _triage_trial("s2", "GOOD_SUCCESS", build_test_cycles=2),
                    ],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                )
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if t_path.parent.name.startswith("harden-"):
                harden_counter[0] += 1
                job_dir = tmp_path / "jobs" / f"harden-{harden_counter[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out, "limit-task", f"v{harden_counter[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            alias = "s1" if agent_name == "claude-code" else "s2"
            job_dir = tmp_path / "jobs" / f"scout-r{cur}-{alias}"
            tr = _trial(t_path, agent_name, 1.0, duration_sec=walls[cur])
            return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

        cfg = _harden_cfg(tmp_path, env, max_rounds=2)
        with patch.object(Job, "create", create):
            res = await run_scout_harden_loop(
                task,
                SCOUTS,
                initial_heavy_pending=False,
                initial_lineage=None,
                solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                triage_agent=TRIAGER,
                triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                harden_cfg=cfg,
                mode="factory",
                stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
            )

        assert res.status == "stopped_round_limit"
        assert res.round_num == 2
        assert harden_counter[0] == 2
        assert res.scout_rounds[1]["signals"] == ["solve_time_up"]
        assert res.scout_rounds[2]["signals"] == ["solve_time_up"]
        assert res.scout_rounds[2]["action"] == "stop_round_limit"

    @pytest.mark.asyncio
    async def test_void_attempts_rerun_runtime_and_triage_and_exhaustion_fails_closed(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "void-task")
        ledger = SqliteLedgerStore(":memory:")

        # Part 1: s1 hits runtime quota error once then fails fairly;
        # s2 returns clean 0.0 on attempt 1, triage flags refusals=FAIL (void!),
        # ONLY s2 reruns and fails fairly -> second triage certifies 0/2 -> ready_to_measure!
        s1_calls = [0]
        s2_calls = [0]
        triage_calls = [0]

        async def create_recover(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            if t_path.parent.name.startswith("triage-"):
                triage_calls[0] += 1
                job_dir = tmp_path / "jobs" / f"triage-{triage_calls[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                if triage_calls[0] == 1:
                    payload = _triage_json(
                        [
                            _triage_trial("s1", "GOOD_FAILURE", failure_mode="crux_miss"),
                            _triage_trial(
                                "s2", "BAD_FAILURE", refusals="FAIL", rationale="policy refusal"
                            ),
                        ],
                        task_verdict="FIX",
                        fairness_verdict="UNFAIR",
                        certified=False,
                    )
                else:
                    payload = _triage_json(
                        [
                            _triage_trial("s1", "GOOD_FAILURE", failure_mode="crux_miss"),
                            _triage_trial("s2", "GOOD_FAILURE", failure_mode="crux_miss"),
                        ],
                        task_verdict="KEEP",
                        fairness_verdict="FAIR",
                        certified=True,
                    )
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if agent_name == "claude-code":
                s1_calls[0] += 1
                tr = _trial(t_path, agent_name, 0.0 if s1_calls[0] > 1 else None, duration_sec=300)
                if s1_calls[0] == 1:
                    tr.exception_info = NS(
                        exception_type="RateLimitError", exception_message="429 quota exceeded"
                    )
                return NS(
                    job_dir=tmp_path / "jobs" / f"s1-{s1_calls[0]}",
                    run=AsyncMock(return_value=NS(trial_results=[tr])),
                )
            s2_calls[0] += 1
            tr = _trial(t_path, agent_name, 0.0, duration_sec=310)
            return NS(
                job_dir=tmp_path / "jobs" / f"s2-{s2_calls[0]}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        try:
            cfg = _harden_cfg(tmp_path, env, max_rounds=2, ledger=ledger)
            with patch.object(Job, "create", create_recover):
                res = await run_scout_harden_loop(
                    task,
                    SCOUTS,
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="factory",
                    stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                )
            assert res.status == "ready_to_measure"
            assert s1_calls[0] == 2  # 1 runtime quota void + 1 clean
            assert s2_calls[0] == 2  # 1 triage-detected refusal void + 1 clean
            assert triage_calls[0] == 2
            r0 = res.scout_rounds[0]
            assert r0["counts"]["void_attempts"] == 2
            assert r0["counts"]["fair_failures"] == 2
            assert r0["scouts"]["s1"]["void_attempts"] == 1
            assert r0["scouts"]["s2"]["void_attempts"] == 1
            # Clean non-void scout records committed to isolated "scout" ledger only.
            assert len(ledger.list(kind="scout", status="done")) == 2
            assert ledger.list(kind="eval") == []
            assert ledger.list(kind="solver") == []

            # Part 2: Exhausting void retries fails closed with status="error" and commits nothing!
            task2 = _upstream_task(tmp_path, "always-void")
            ledger2 = SqliteLedgerStore(":memory:")
            try:
                async def create_always_refuse(config):
                    t_path = config.tasks[0].path
                    tr = _trial(t_path, config.agents[0].name, 0.0)
                    tr.exception_info = NS(
                        exception_type="AgentSafetyRefusalError",
                        exception_message="refused every time",
                    )
                    return NS(
                        job_dir=tmp_path / "jobs" / "refuse",
                        run=AsyncMock(return_value=NS(trial_results=[tr])),
                    )

                cfg2 = _harden_cfg(tmp_path, env, max_rounds=2, ledger=ledger2)
                with patch.object(Job, "create", create_always_refuse):
                    res2 = await run_scout_harden_loop(
                        task2,
                        SCOUTS,
                        initial_heavy_pending=False,
                        initial_lineage=None,
                        solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                        triage_agent=TRIAGER,
                        triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                        harden_cfg=cfg2,
                        mode="factory",
                        stage_dir_for=lambda r: tmp_path / "stage2" / f"r{r}",
                        gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                        max_void_retries=2,
                    )
                assert res2.status == "error"
                assert "void after 3 attempt(s)" in res2.reason
                assert ledger2.list(kind="scout", status="done") == []
                assert not any(
                    is_lease_active(r.lease_until) for r in ledger2.list(kind="scout")
                )
            finally:
                ledger2.close()
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_slot_pool_concurrency_and_scout_ledger_resume(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "slot-task")
        pool = SlotPool(1)
        active = [0]
        peak = [0]
        scout_runs = [0]
        ledger = SqliteLedgerStore(":memory:")

        async def create(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            await asyncio.sleep(0.01)
            active[0] -= 1
            if t_path.parent.name.startswith("triage-"):
                job_dir = tmp_path / "jobs" / "triage-slot"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [
                        _triage_trial("s1", "GOOD_FAILURE"),
                        _triage_trial("s2", "GOOD_FAILURE"),
                    ],
                    task_verdict="KEEP",
                    fairness_verdict="FAIR",
                    certified=True,
                )
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            scout_runs[0] += 1
            tr = _trial(t_path, agent_name, 0.0, duration_sec=250.0)
            return NS(
                job_dir=tmp_path / "jobs" / f"scout-{scout_runs[0]}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        try:
            cfg = _harden_cfg(tmp_path, env, max_rounds=1, ledger=ledger, slot_pool=pool)
            hits: list[str] = []
            with patch.object(Job, "create", create):
                res1 = await run_scout_harden_loop(
                    task,
                    SCOUTS,
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="benchmark",
                    stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                    on_scout_ledger_hit=lambda _t, a: hits.append(a),
                )
            assert res1.status == "ready_to_measure"
            assert peak[0] == 1  # SlotPool(1) strictly serialized both scouts and triage!
            assert scout_runs[0] == 2
            assert hits == []

            # Second run hits the "scout" ledger for both scouts (0 new scout Harbor jobs).
            with patch.object(Job, "create", create):
                res2 = await run_scout_harden_loop(
                    task,
                    SCOUTS,
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="benchmark",
                    stage_dir_for=lambda r: tmp_path / "stage2" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                    on_scout_ledger_hit=lambda _t, a: hits.append(a),
                )
            assert res2.status == "ready_to_measure"
            assert scout_runs[0] == 2  # Zero extra scout runs!
            assert sorted(hits) == ["s1", "s2"]
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_scaffold_allows_repair_but_refuses_deepen_and_busy_scout_returns_busy(
        self, tmp_path: Path
    ) -> None:
        tiny_env = _env(tmp_path)  # Generic python base image, 0 source files -> tiny scaffold.
        tiny_task = _task(tmp_path, "tiny-task")
        triage_calls = [0]

        async def create_pass(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            if t_path.parent.name.startswith("triage-"):
                triage_calls[0] += 1
                job_dir = tmp_path / "jobs" / f"triage-sc-{triage_calls[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [_triage_trial("s1", "GOOD_SUCCESS"), _triage_trial("s2", "GOOD_SUCCESS")],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                )
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            tr = _trial(t_path, agent_name, 1.0, duration_sec=60.0)
            return NS(
                job_dir=tmp_path / "jobs" / f"sc-{agent_name}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        cfg = _harden_cfg(tmp_path, tiny_env, max_rounds=2)
        with patch.object(Job, "create", create_pass):
            res_sc = await run_scout_harden_loop(
                tiny_task,
                SCOUTS,
                initial_heavy_pending=False,
                initial_lineage=None,
                solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                triage_agent=TRIAGER,
                triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                harden_cfg=cfg,
                mode="factory",
                stage_dir_for=lambda r: tmp_path / "stage-sc" / f"r{r}",
                gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
            )
        assert res_sc.status == "stopped_scaffold"
        assert "tiny synthetic wrapper" in res_sc.reason

        # Pre-claimed active scout lease by another worker returns busy without calling Harbor.
        ledger = SqliteLedgerStore(":memory:")
        try:
            key = scout_key(
                tiny_task, arch="linux/amd64", agent="claude-code", model="anthropic/model-a"
            )
            ledger.try_claim("scout", key, "other-worker", 300)
            cfg_busy = _harden_cfg(tmp_path, tiny_env, max_rounds=1, ledger=ledger)
            with patch.object(Job, "create", create_pass):
                res_busy = await run_scout_harden_loop(
                    tiny_task,
                    (SCOUTS[0],),
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg_busy,
                    mode="factory",
                    stage_dir_for=lambda r: tmp_path / "stage-busy" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                )
            assert res_busy.status == "busy"
            assert res_busy.busy_stage == "scout"
            assert "other-worker" in res_busy.reason
        finally:
            ledger.close()


class TestScoutEndToEnd:
    @pytest.mark.asyncio
    async def test_benchmark_scouts_harden_reprove_alternate_and_isolate_final_pass_rates(
        self, tmp_path: Path
    ) -> None:
        import tomllib

        from touchstone.conditions import Condition, parse_band
        from touchstone.modes import EngineOptions, build_benchmark_report, run_engine

        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(
            json.dumps(
                {
                    "shape": "code",
                    "internals": [],
                    "jobs": [
                        {"name": f"db-fix-{i}", "description": f"Fix planner bug {i}"}
                        for i in range(1, 6)
                    ],
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "bench"
        ledger = SqliteLedgerStore(":memory:")

        # Scouts and targets use the EXACT SAME models so we prove full isolation!
        targets = (
            TargetSpec("a", "claude-code", "anthropic/model-a"),
            TargetSpec("b", "codex", "openai/model-b"),
        )
        scouts = targets
        cond = Condition.from_bands(
            [parse_band("a=0.5-0.5", {"a", "b"}), parse_band("b=0.0-0.0", {"a", "b"})],
            {"a", "b"},
        )

        # Track gate checks per round and distinguish scout vs full target runs.
        gate_events_by_version: dict[str, list[str]] = {}
        eval_calls_v2: dict[str, int] = {"a": 0, "b": 0}
        scout_calls_by_ver: dict[str, list[str]] = {}
        harden_round = [0]
        triage_counter = [0]

        def _version_of(task_path: Path) -> str:
            text = (task_path / "instruction.md").read_text(encoding="utf-8")
            if "(v2)" in text:
                return "v2"
            if "(v1)" in text:
                return "v1"
            return "v0"

        async def create(config):
            t_path = config.tasks[0].path
            parent = t_path.parent.name
            agents = [a.name for a in config.agents]
            agent_name = agents[0]

            if parent.startswith("author-"):
                job_dir = tmp_path / "jobs" / "author-1"
                tr = _trial(t_path, agent_name, 1.0)
                out_dir = job_dir / tr.trial_name / "artifacts" / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out_dir, "db-fix", "v0")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

            if parent.startswith("harden-"):
                harden_round[0] += 1
                job_dir = tmp_path / "jobs" / f"harden-{harden_round[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out_dir = job_dir / tr.trial_name / "artifacts" / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out_dir, "db-fix", f"v{harden_round[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

            if parent.startswith("triage-"):
                triage_counter[0] += 1
                mounts = {m["target"]: m["source"] for m in config.environment.mounts}
                ctx = json.loads(Path(mounts["/privileged/context.json"]).read_text())
                mode_str = str(ctx.get("mode") or "")
                ver = _version_of(Path(mounts["/privileged/task"]))
                job_dir = tmp_path / "jobs" / f"triage-{triage_counter[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                out_dir = job_dir / tr.trial_name / "artifacts" / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                if mode_str.endswith(":scout"):
                    if ver == "v0":
                        payload = _triage_json(
                            [
                                _triage_trial("a", "GOOD_SUCCESS", build_test_cycles=2),
                                _triage_trial("b", "GOOD_SUCCESS", build_test_cycles=2),
                            ],
                            task_verdict="DROP",
                            fairness_verdict="FAIR",
                            certified=False,
                        )
                    elif ver == "v1":
                        payload = _triage_json(
                            [
                                _triage_trial("a", "GOOD_FAILURE", failure_mode="crux_a"),
                                _triage_trial(
                                    "b", "BAD_FAILURE", spec="FAIL", failure_mode="spec_bug"
                                ),
                            ],
                            task_verdict="FIX",
                            fairness_verdict="UNFAIR",
                            certified=False,
                        )
                    else:
                        payload = _triage_json(
                            [
                                _triage_trial("a", "GOOD_FAILURE", failure_mode="crux_a"),
                                _triage_trial("b", "GOOD_FAILURE", failure_mode="crux_b"),
                            ],
                            task_verdict="KEEP",
                            fairness_verdict="FAIR",
                            certified=True,
                        )
                else:
                    # Final full measurement triage on v2: a=1/2 (1 pass, 1 fail), b=0/2 (2 fails)
                    payload = _triage_json(
                        [
                            _triage_trial("a", "GOOD_SUCCESS", trial_id="a-eval-1"),
                            _triage_trial("a", "GOOD_FAILURE", trial_id="a-eval-2"),
                            _triage_trial("b", "GOOD_FAILURE", trial_id="b-eval-1"),
                            _triage_trial("b", "GOOD_FAILURE", trial_id="b-eval-2"),
                        ],
                        task_verdict="KEEP",
                        fairness_verdict="FAIR",
                        certified=True,
                    )
                (out_dir / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))

            ver = _version_of(t_path)
            if agents == ["oracle", "nop"]:
                gate_events_by_version.setdefault(ver, []).append("controls")
                trials = [_trial(t_path, "oracle", 1.0), _trial(t_path, "nop", 0.0)]
                return NS(
                    job_dir=tmp_path / "jobs" / f"ctrl-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=trials)),
                )
            if parent.startswith("wrong-"):
                gate_events_by_version.setdefault(ver, []).append("wrong")
                return NS(
                    job_dir=tmp_path / "jobs" / f"wrong-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 0.0)])),
                )
            if parent.startswith("cheat-"):
                gate_events_by_version.setdefault(ver, []).append("cheat")
                return NS(
                    job_dir=tmp_path / "jobs" / f"cheat-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 0.0)])),
                )
            if parent.startswith("alternate-"):
                gate_events_by_version.setdefault(ver, []).append("alternate")
                return NS(
                    job_dir=tmp_path / "jobs" / f"alt-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 1.0)])),
                )
            if parent.startswith("mutant-"):
                gate_events_by_version.setdefault(ver, []).append("mutants")
                trials = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / f"mut-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=trials)),
                )
            if agents == ["oracle"]:
                gate_events_by_version.setdefault(ver, []).append("stress")
                stress_trials = [_trial(t_path, "oracle", 1.0)] * config.n_samples
                return NS(
                    job_dir=tmp_path / "jobs" / f"stress-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=stress_trials)),
                )

            # Model runs: n_samples == 1 is scout; n_samples == 2 is full target measurement!
            alias = "a" if agent_name == "claude-code" else "b"
            if config.n_samples == 1:
                scout_calls_by_ver.setdefault(ver, []).append(alias)
                reward = 1.0 if ver == "v0" else 0.0
                tr = _trial(t_path, agent_name, reward, duration_sec=100)
                return NS(
                    job_dir=tmp_path / "jobs" / f"scout-{ver}-{alias}",
                    run=AsyncMock(return_value=NS(trial_results=[tr])),
                )
            assert ver == "v2", f"full target measurement ran early on {ver}!"
            eval_calls_v2[alias] += config.n_samples
            if alias == "a":
                trials = [
                    _trial(t_path, agent_name, 1.0, duration_sec=500),
                    _trial(t_path, agent_name, 0.0, duration_sec=600),
                ]
                trials[0].trial_name, trials[1].trial_name = "a-eval-1", "a-eval-2"
            else:
                trials = [
                    _trial(t_path, agent_name, 0.0, duration_sec=700),
                    _trial(t_path, agent_name, 0.0, duration_sec=800),
                ]
                trials[0].trial_name, trials[1].trial_name = "b-eval-1", "b-eval-2"
            return NS(
                job_dir=tmp_path / "jobs" / f"eval-{ver}-{alias}",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        opts = EngineOptions(
            mode="benchmark",
            env=env,
            out=out,
            agent="claude-code",
            model="anthropic/author",
            targets=targets,
            scouts=scouts,
            condition=cond,
            evaluate_all_targets=True,
            target_kept=1,
            max_tasks=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=4,
            attempts=1,
            solver_k=2,
            stress=1,
            min_mutants=2,
            probe_first=True,
            triage=TRIAGER,
            harden_rounds=2,
            ledger=ledger,
        )
        try:
            with patch.object(Job, "create", create):
                summary = await run_engine(opts)

            assert summary.added_kept == 1
            assert summary.harden_rounds_run == 2
            assert summary.kept_after_harden == 1
            kept = summary.kept_tasks[0]

            # Every single round (v0, v1, v2) proved controls, wrong, cheat, AND alternate!
            for ver in ("v0", "v1", "v2"):
                ev = gate_events_by_version[ver]
                assert "controls" in ev and "alternate" in ev, f"{ver}: {ev}"
            # Heavy probes (mutants + stress) ran ONLY on the surviving final v2!
            assert "mutants" not in gate_events_by_version["v0"]
            assert "mutants" not in gate_events_by_version["v1"]
            assert "mutants" in gate_events_by_version["v2"]
            assert "stress" in gate_events_by_version["v2"]

            # Scouts ran on v0, v1, v2 (1 each); full measurement ran ONLY fresh k=2 on v2!
            assert sorted(scout_calls_by_ver["v0"]) == ["a", "b"]
            assert sorted(scout_calls_by_ver["v1"]) == ["a", "b"]
            assert sorted(scout_calls_by_ver["v2"]) == ["a", "b"]
            assert eval_calls_v2 == {"a": 2, "b": 2}

            # generation.json records per-round scout_rounds + hardening, while model_results
            # and task.toml solve_rates contain ONLY the fresh v2 measurement runs (a=1/2, b=0/2)!
            manifest = json.loads((kept / "generation.json").read_text(encoding="utf-8"))
            assert len(manifest["scout_rounds"]) == 3
            assert [r["outcome"] for r in manifest["scout_rounds"]] == [
                "all_pass",
                "unfair_failure",
                "none_pass_fairly",
            ]
            assert manifest["hardening"]["rounds"] == 2
            assert manifest["hardening"]["modes"] == ["deepen", "fix"]
            assert manifest["model_results"]["a"]["passes"] == 1
            assert manifest["model_results"]["a"]["runs"] == 2
            assert manifest["model_results"]["b"]["passes"] == 0
            assert manifest["model_results"]["b"]["runs"] == 2

            toml_rates = tomllib.loads((kept / "task.toml").read_text())["metadata"]["solve_rates"]
            assert {(r["agent"], r["passes"], r["runs"]) for r in toml_rates} == {
                ("claude-code", 1, 2),
                ("codex", 0, 2),
            }

            report = build_benchmark_report(
                out, targets, cond, target_count=1, profile="default"
            )
            assert report["tasks"][0]["models"]["a"]["pass_rate"] == 0.5
            assert report["tasks"][0]["models"]["b"]["pass_rate"] == 0.0

            # Ledger kept scout, harden, gate, and eval completely separate.
            assert len(ledger.list(kind="scout", status="done")) == 6
            assert len(ledger.list(kind="harden", status="done")) == 2
            assert len(ledger.list(kind="eval", status="done")) == 2
            assert len(ledger.list(kind="gate", status="done")) == 1
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_factory_scout_no_signal_drops_without_running_targets_and_records_rounds(
        self, tmp_path: Path
    ) -> None:
        from touchstone.conditions import Condition
        from touchstone.modes import EngineOptions, run_engine

        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        src_bank = tmp_path / "src-bank"
        _upstream_task(src_bank, "easy-bank-task")
        failed_dir = tmp_path / "failed"
        targets = (TargetSpec("a", "claude-code", "anthropic/model-a"),)
        cond = Condition.parse("fails(a, 2)", {"a"})
        harden_round = [0]
        target_eval_called = [False]

        async def create(config):
            t_path = config.tasks[0].path
            parent = t_path.parent.name
            agents = [a.name for a in config.agents]
            if parent.startswith("harden-"):
                harden_round[0] += 1
                job_dir = tmp_path / "jobs" / f"h-{harden_round[0]}"
                tr = _trial(t_path, agents[0], 1.0)
                out_dir = job_dir / tr.trial_name / "artifacts" / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(out_dir, "easy-bank-task", f"v{harden_round[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if parent.startswith("triage-"):
                job_dir = tmp_path / "jobs" / f"tri-{harden_round[0]}"
                tr = _trial(t_path, agents[0], 1.0)
                out_dir = job_dir / tr.trial_name / "artifacts" / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [
                        _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=3),
                        _triage_trial("s2", "GOOD_SUCCESS", build_test_cycles=3),
                    ],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                )
                (out_dir / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if agents == ["oracle", "nop"]:
                ctrl = [_trial(t_path, "oracle", 1.0), _trial(t_path, "nop", 0.0)]
                return NS(
                    job_dir=tmp_path / "jobs" / "ctrl",
                    run=AsyncMock(return_value=NS(trial_results=ctrl)),
                )
            if parent.startswith(("wrong-", "cheat-", "mutant-")):
                neg = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / "neg",
                    run=AsyncMock(return_value=NS(trial_results=neg)),
                )
            if parent.startswith("alternate-") or agents == ["oracle"]:
                return NS(
                    job_dir=tmp_path / "jobs" / "pos",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 1.0)])),
                )
            if config.n_samples > 1:
                target_eval_called[0] = True
            tr = _trial(t_path, agents[0], 1.0, duration_sec=100)
            return NS(
                job_dir=tmp_path / "jobs" / f"sc-{harden_round[0]}-{agents[0]}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src_bank,),
            out=tmp_path / "bank",
            agent="claude-code",
            model="anthropic/author",
            targets=targets,
            scouts=SCOUTS,
            condition=cond,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=2,
            failed_dir=failed_dir,
            triage=TRIAGER,
            harden_rounds=5,
        )
        with patch.object(Job, "create", create):
            summary = await run_engine(opts)

        assert summary.added_kept == 0
        assert summary.dropped_condition == 1
        assert summary.harden_rounds_run == 2  # Stopped early at 2, not 5!
        assert target_eval_called[0] is False
        dropped_dirs = [p for p in failed_dir.iterdir() if p.is_dir()]
        assert len(dropped_dirs) == 1
        manifest = json.loads((dropped_dirs[0] / "generation.json").read_text())
        assert len(manifest["scout_rounds"]) == 3
        assert manifest["scout_rounds"][-1]["action"] == "stop_no_signal"

    @pytest.mark.asyncio
    async def test_generate_with_scouts_hardens_reproves_alternate_and_measures_fresh(
        self, tmp_path: Path
    ) -> None:
        import tomllib

        from touchstone.cli.generate import GenerateOptions, _run_generate

        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(
            json.dumps(
                {
                    "shape": "code",
                    "internals": [],
                    "jobs": [
                        {"name": f"gen-db-{i}", "description": f"Fix index scan {i}"}
                        for i in range(1, 6)
                    ],
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        solver = agent_config("claude-code", "anthropic/model-a")
        ledger_path = tmp_path / "ledger.db"
        harden_round = [0]
        alt_versions: list[str] = []
        solver_calls_v1 = [0]

        def _ver(p: Path) -> str:
            return "v1" if "(v1)" in (p / "instruction.md").read_text() else "v0"

        async def create(config):
            t_path = config.tasks[0].path
            parent = t_path.parent.name
            agents = [a.name for a in config.agents]
            if parent.startswith("author-"):
                job_dir = tmp_path / "jobs" / "author-g"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(od, "gen-db", "v0")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if parent.startswith("harden-"):
                harden_round[0] += 1
                job_dir = tmp_path / "jobs" / f"harden-g-{harden_round[0]}"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(od, "gen-db", f"v{harden_round[0]}")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if parent.startswith("triage-"):
                mounts = {m["target"]: m["source"] for m in config.environment.mounts}
                ctx = json.loads(Path(mounts["/privileged/context.json"]).read_text())
                ver = _ver(Path(mounts["/privileged/task"]))
                job_dir = tmp_path / "jobs" / f"triage-g-{ver}-{len(ctx.get('trials', []))}"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                if str(ctx.get("mode") or "").endswith(":scout"):
                    if ver == "v0":
                        payload = _triage_json(
                            [
                                _triage_trial("s1", "GOOD_SUCCESS", build_test_cycles=2),
                                _triage_trial("s2", "GOOD_FAILURE", failure_mode="m1"),
                            ],
                            task_verdict="DROP",
                            fairness_verdict="FAIR",
                            certified=False,
                        )
                    else:
                        payload = _triage_json(
                            [
                                _triage_trial("s1", "GOOD_FAILURE", failure_mode="m2"),
                                _triage_trial("s2", "GOOD_FAILURE", failure_mode="m1"),
                            ],
                            task_verdict="KEEP",
                            fairness_verdict="FAIR",
                            certified=True,
                        )
                else:
                    # Fresh single-solver triage (k=2: 1 pass, 1 fail -> kept!)
                    payload = _triage_json(
                        [
                            {
                                "trial_id": "sol-1",
                                "label": "GOOD_SUCCESS",
                                "checks": {
                                    "task_specification": "PASS",
                                    "reward_hacking": "PASS",
                                    "difficulty_crux": "PASS",
                                    "near_miss": "N/A",
                                    "low_timeout": "PASS",
                                    "refusals": "PASS",
                                },
                                "rationale": "solved",
                            },
                            {
                                "trial_id": "sol-2",
                                "label": "GOOD_FAILURE",
                                "checks": {
                                    "task_specification": "PASS",
                                    "reward_hacking": "PASS",
                                    "difficulty_crux": "PASS",
                                    "near_miss": "NO",
                                    "low_timeout": "PASS",
                                    "refusals": "PASS",
                                },
                                "rationale": "failed fairly",
                            },
                        ],
                        task_verdict="KEEP",
                        fairness_verdict="FAIR",
                        certified=False,
                    )
                (od / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            ver = _ver(t_path)
            if agents == ["oracle", "nop"]:
                ctrl = [_trial(t_path, "oracle", 1.0), _trial(t_path, "nop", 0.0)]
                return NS(
                    job_dir=tmp_path / "jobs" / f"ctrl-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=ctrl)),
                )
            if parent.startswith(("wrong-", "cheat-", "mutant-")):
                neg = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / f"neg-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=neg)),
                )
            if parent.startswith("alternate-"):
                alt_versions.append(ver)
                return NS(
                    job_dir=tmp_path / "jobs" / f"alt-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 1.0)])),
                )
            if agents == ["oracle"]:
                return NS(
                    job_dir=tmp_path / "jobs" / f"stress-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 1.0)])),
                )
            # Scout vs full solver runs on v1 (note s1 == solver!)
            if ver == "v0":
                reward = 1.0 if agents[0] == "claude-code" else 0.0
                tr = _trial(t_path, agents[0], reward, duration_sec=80)
                return NS(
                    job_dir=tmp_path / "jobs" / f"sc-v0-{agents[0]}",
                    run=AsyncMock(return_value=NS(trial_results=[tr])),
                )
            # On v1: call #1 is scout (0.0), calls #2 and #3 are fresh solver (1.0, 0.0).
            if agents[0] == "claude-code":
                solver_calls_v1[0] += 1
                if solver_calls_v1[0] == 1:
                    reward = 0.0  # scout s1 fails fairly
                elif solver_calls_v1[0] == 2:
                    reward = 1.0  # fresh solver round 1 passes
                else:
                    reward = 0.0  # fresh solver round 2 fails
                tr = _trial(t_path, agents[0], reward, duration_sec=400)
                if solver_calls_v1[0] >= 2:
                    tr.trial_name = f"sol-{solver_calls_v1[0] - 1}"
                return NS(
                    job_dir=tmp_path / "jobs" / f"cc-v1-{solver_calls_v1[0]}",
                    run=AsyncMock(return_value=NS(trial_results=[tr])),
                )
            tr = _trial(t_path, agents[0], 0.0, duration_sec=410)
            return NS(
                job_dir=tmp_path / "jobs" / "sc-v1-s2",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        opts = GenerateOptions(
            env=env,
            out=out,
            agent="claude-code",
            model="anthropic/author",
            n=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            attempts=1,
            solver=solver,
            solver_k=2,
            max_pass_rate=0.5,
            triage=TRIAGER,
            stress=0,
            min_mutants=2,
            probe_first=True,
            harden_rounds=2,
            scouts=SCOUTS,
            ledger=f"sqlite:///{ledger_path}",
        )
        with patch.object(Job, "create", create):
            await _run_generate(opts)

        kept_dirs = [p for p in out.iterdir() if p.is_dir()]
        assert len(kept_dirs) == 1
        kept = kept_dirs[0]
        # alternate.sh ran on BOTH v0 and v1 even under --probe-first!
        assert "v0" in alt_versions and "v1" in alt_versions
        # Fresh solver ran 2 times on v1 (call #2 and #3) in addition to scout s1 (call #1)!
        assert solver_calls_v1[0] == 3
        manifest = json.loads((kept / "generation.json").read_text())
        assert len(manifest["scout_rounds"]) == 2
        assert [r["outcome"] for r in manifest["scout_rounds"]] == ["some_pass", "none_pass_fairly"]
        assert manifest["hardening"]["rounds"] == 1
        # Reported solve_rates reflects ONLY fresh solver (1/2), NEVER scout (0/1)!
        assert manifest["solve_rates"] == [
            {"agent": "claude-code", "model": "anthropic/model-a", "passes": 1, "runs": 2}
        ]
        toml_rates = tomllib.loads((kept / "task.toml").read_text())["metadata"]["solve_rates"]
        assert toml_rates == [
            {"agent": "claude-code", "model": "anthropic/model-a", "passes": 1, "runs": 2}
        ]

    @pytest.mark.asyncio
    async def test_revised_round_failing_alternate_drops_immediately_before_scouting(
        self, tmp_path: Path
    ) -> None:
        from touchstone.conditions import Condition
        from touchstone.modes import EngineOptions, run_engine

        src_bank = tmp_path / "src-alt"
        _upstream_task(src_bank, "alt-check-task")
        targets = (TargetSpec("a", "claude-code", "anthropic/model-a"),)
        cond = Condition.parse("fails(a, 2)", {"a"})
        harden_round = [0]
        scouted_v1 = [False]

        def _ver(p: Path) -> str:
            return "v1" if "(v1)" in (p / "instruction.md").read_text() else "v0"

        async def create(config):
            t_path = config.tasks[0].path
            parent = t_path.parent.name
            agents = [a.name for a in config.agents]
            if parent.startswith("harden-"):
                harden_round[0] += 1
                job_dir = tmp_path / "jobs" / "h-alt-1"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(od, "alt-check-task", "v1")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if parent.startswith("triage-"):
                job_dir = tmp_path / "jobs" / "tri-alt-0"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                payload = _triage_json(
                    [_triage_trial("s1", "GOOD_SUCCESS"), _triage_trial("s2", "GOOD_SUCCESS")],
                    task_verdict="DROP",
                    fairness_verdict="FAIR",
                    certified=False,
                )
                (od / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            ver = _ver(t_path)
            if agents == ["oracle", "nop"]:
                ctrl = [_trial(t_path, "oracle", 1.0), _trial(t_path, "nop", 0.0)]
                return NS(
                    job_dir=tmp_path / "jobs" / f"ctrl-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=ctrl)),
                )
            if parent.startswith(("wrong-", "cheat-", "mutant-")):
                neg = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / f"neg-{ver}",
                    run=AsyncMock(return_value=NS(trial_results=neg)),
                )
            if parent.startswith("alternate-"):
                # v0 passes alternate.sh, v1 breaks alternate.sh -> must drop before scouting v1!
                alt_reward = 1.0 if ver == "v0" else 0.0
                return NS(
                    job_dir=tmp_path / "jobs" / f"alt-{ver}",
                    run=AsyncMock(
                        return_value=NS(trial_results=[_trial(t_path, "oracle", alt_reward)])
                    ),
                )
            if ver == "v1":
                scouted_v1[0] = True
            tr = _trial(t_path, agents[0], 1.0, duration_sec=90)
            return NS(
                job_dir=tmp_path / "jobs" / f"sc-{ver}-{agents[0]}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        opts = EngineOptions(
            mode="factory",
            env=None,
            from_tasks=(src_bank,),
            out=tmp_path / "bank",
            agent="claude-code",
            model="anthropic/author",
            targets=targets,
            scouts=SCOUTS,
            condition=cond,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=2,
            probe_first=True,
            triage=TRIAGER,
            harden_rounds=2,
        )
        with patch.object(Job, "create", create):
            summary = await run_engine(opts)

        assert summary.added_kept == 0
        assert summary.dropped_gate == 1
        assert summary.harden_rounds_run == 1
        assert scouted_v1[0] is False

    @pytest.mark.asyncio
    async def test_scout_error_cancels_sibling_before_releasing_leases(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "gather-err")
        ledger = SqliteLedgerStore(":memory:")
        pool = SlotPool(2)
        s2_started = asyncio.Event()
        s2_cancelled = [False]

        async def create(config):
            agent_name = config.agents[0].name
            if agent_name == "claude-code":
                await s2_started.wait()
                raise RuntimeError("scout s1 crashed")

            async def _slow_run():
                s2_started.set()
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    s2_cancelled[0] = True
                    raise

            return NS(job_dir=tmp_path / "jobs" / "s2-slow", run=_slow_run)

        try:
            cfg = _harden_cfg(tmp_path, env, max_rounds=1, ledger=ledger, slot_pool=pool)
            with (
                patch.object(Job, "create", create),
                pytest.raises(RuntimeError, match="scout s1 crashed"),
            ):
                await run_scout_harden_loop(
                    task,
                    SCOUTS,
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=2),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="factory",
                    stage_dir_for=lambda r: tmp_path / "stage" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                )
            # Sibling scout must already be cancelled and its SlotPool slot released!
            assert s2_cancelled[0] is True
            assert pool.in_use == 0
            assert not any(is_lease_active(r.lease_until) for r in ledger.list(kind="scout"))
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_cached_scout_voided_by_triage_reclaims_and_replaces_ledger_record(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        task = _upstream_task(tmp_path, "stale-cache")
        ledger = SqliteLedgerStore(":memory:")
        s1_key = scout_key(
            task, arch="linux/amd64", agent="claude-code", model="anthropic/model-a"
        )
        # Seed ledger with a stale cached "done" scout attempt that triage will void.
        from dataclasses import replace

        c = ledger.try_claim("scout", s1_key, "old-worker", 300)
        ledger.put(
            replace(
                c.record,
                status="done",
                lease_until=None,
                payload={
                    "agent": "claude-code",
                    "model": "anthropic/model-a",
                    "reward": 0.0,
                    "job": "jobs/stale-void",
                    "trial": {
                        "round": 1,
                        "trial_id": "stale-void-trial",
                        "job": "jobs/stale-void",
                        "reward": 0.0,
                    },
                    "void": False,
                    "error": None,
                },
            ),
            expected_etag=c.etag,
        )

        s1_runs = [0]
        triage_calls = [0]

        async def create(config):
            t_path = config.tasks[0].path
            agent_name = config.agents[0].name
            if t_path.parent.name.startswith("triage-"):
                triage_calls[0] += 1
                mounts = {m["target"]: m["source"] for m in config.environment.mounts}
                ctx = json.loads(Path(mounts["/privileged/context.json"]).read_text())
                s1_trial_id = ctx["trials"][0]["trial_id"]
                job_dir = tmp_path / "jobs" / f"tri-{triage_calls[0]}"
                tr = _trial(t_path, agent_name, 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                if s1_trial_id == "stale-void-trial":
                    payload = _triage_json(
                        [
                            _triage_trial(
                                "s1",
                                "BAD_FAILURE",
                                trial_id=s1_trial_id,
                                refusals="FAIL",
                                rationale="cached refusal",
                            )
                        ],
                        task_verdict="FIX",
                        fairness_verdict="UNFAIR",
                        certified=False,
                    )
                else:
                    payload = _triage_json(
                        [_triage_trial("s1", "GOOD_FAILURE", trial_id=s1_trial_id)],
                        task_verdict="KEEP",
                        fairness_verdict="FAIR",
                        certified=True,
                    )
                (od / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            s1_runs[0] += 1
            tr = _trial(t_path, agent_name, 0.0, duration_sec=300.0)
            tr.trial_name = f"fresh-s1-{s1_runs[0]}"
            return NS(
                job_dir=tmp_path / "jobs" / f"fresh-s1-{s1_runs[0]}",
                run=AsyncMock(return_value=NS(trial_results=[tr])),
            )

        try:
            cfg = _harden_cfg(tmp_path, env, max_rounds=1, ledger=ledger)
            with patch.object(Job, "create", create):
                res1 = await run_scout_harden_loop(
                    task,
                    (SCOUTS[0],),
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="factory",
                    stage_dir_for=lambda r: tmp_path / "stage1" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                )
            assert res1.status == "ready_to_measure"
            assert s1_runs[0] == 1
            assert triage_calls[0] == 2
            # Ledger must now store the fresh trial instead of the stale voided one!
            rec = ledger.get("scout", s1_key)
            assert rec is not None and rec.status == "done"
            assert rec.payload["trial"]["trial_id"] == "fresh-s1-1"

            # A second run reuses the refreshed record and pays triage only once!
            triage_calls[0] = 0
            with patch.object(Job, "create", create):
                res2 = await run_scout_harden_loop(
                    task,
                    (SCOUTS[0],),
                    initial_heavy_pending=False,
                    initial_lineage=None,
                    solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    triage_agent=TRIAGER,
                    triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
                    harden_cfg=cfg,
                    mode="factory",
                    stage_dir_for=lambda r: tmp_path / "stage2" / f"r{r}",
                    gate_revised=AsyncMock(return_value=RoundGateResult(passed=True)),
                )
            assert res2.status == "ready_to_measure"
            assert s1_runs[0] == 1
            assert triage_calls[0] == 1
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_unknown_void_alias_errors_and_triage_rerun_loop_is_bounded(
        self, tmp_path: Path
    ) -> None:
        from touchstone.scout import (
            _apply_triage_voids,
            _ScoutRunContext,
            _ScoutRunState,
            _triage_and_rerun_voids,
        )

        env = _env(tmp_path)
        task = _upstream_task(tmp_path, "unknown-alias")
        st = _ScoutRunState(
            SCOUTS[0],
            ref={"round": 1, "trial_id": "t1", "job": "j1", "reward": 0.0},
            reward=0.0,
            job_dir="j1",
        )
        # 1. _apply_triage_voids errors on an alias absent from states.
        to_rerun, err, stage = _apply_triage_voids({"s1": st}, {"ghost": "refusal: x"}, 2)
        assert to_rerun == []
        assert "unknown void alias 'ghost'" in err
        assert stage == "triage"

        # 2. _triage_and_rerun_voids stops with a triage error even if void reruns don't advance.
        triage_calls = [0]

        async def fake_triage(*args, **kwargs):
            triage_calls[0] += 1
            return {
                "trials": [
                    {
                        "target": "s1",
                        "trial_id": "t1",
                        "label": "HARNESS_ERROR",
                        "checks": {"refusals": "PASS"},
                        "rationale": "infra error",
                    }
                ]
            }

        ctx = _ScoutRunContext(
            solver_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
            triage_agent=TRIAGER,
            triage_harness=Harness("docker", tmp_path / "jobs", True, concurrent=1),
            harden_cfg=_harden_cfg(tmp_path, env, max_rounds=1),
            mode="factory",
            max_void_retries=2,
        )
        with (
            patch("touchstone.scout._run_scout_triage_call", side_effect=fake_triage),
            patch("touchstone.scout._rerun_void_scouts", AsyncMock(return_value=None)),
        ):
            exec_res = await _triage_and_rerun_voids(task, {"s1": st}, 0, True, ctx)
        assert triage_calls[0] == 3  # 1 scout * 2 retries + 1
        assert "exceeded 3 void-rerun pass(es)" in exec_res.error
        assert exec_res.error_stage == "triage"

    @pytest.mark.asyncio
    async def test_generate_scout_error_raises_preserves_task_and_respects_concurrency(
        self, tmp_path: Path
    ) -> None:
        from touchstone.cli.generate import GenerateOptions, _run_generate
        from touchstone.ledger import open_ledger

        env = _env(tmp_path)
        (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(
            json.dumps(
                {
                    "shape": "code",
                    "internals": [],
                    "jobs": [
                        {"name": f"gen-err-{i}", "description": f"Fix planner bug {i}"}
                        for i in range(1, 6)
                    ],
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        ledger_url = f"sqlite:///{tmp_path / 'gen-err.db'}"
        active = [0]
        peak = [0]

        async def create(config):
            t_path = config.tasks[0].path
            parent = t_path.parent.name
            agents = [a.name for a in config.agents]
            if parent.startswith("author-"):
                job_dir = tmp_path / "jobs" / "author-err"
                tr = _trial(t_path, agents[0], 1.0)
                od = job_dir / tr.trial_name / "artifacts" / "out"
                od.mkdir(parents=True, exist_ok=True)
                _unfenced_draft(od, "gen-err", "v0")
                return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=[tr])))
            if agents == ["oracle", "nop"]:
                ctrl = [_trial(t_path, "oracle", 1.0), _trial(t_path, "nop", 0.0)]
                return NS(
                    job_dir=tmp_path / "jobs" / "ctrl",
                    run=AsyncMock(return_value=NS(trial_results=ctrl)),
                )
            if parent.startswith(("wrong-", "cheat-", "mutant-")):
                neg = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / "neg",
                    run=AsyncMock(return_value=NS(trial_results=neg)),
                )
            if parent.startswith("alternate-") or agents == ["oracle"]:
                return NS(
                    job_dir=tmp_path / "jobs" / "pos",
                    run=AsyncMock(return_value=NS(trial_results=[_trial(t_path, "oracle", 1.0)])),
                )
            # Scout run: measure concurrency and always refuse -> status="error".
            async def _run_scout():
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                await asyncio.sleep(0.01)
                active[0] -= 1
                tr = _trial(t_path, agents[0], 0.0)
                tr.exception_info = NS(
                    exception_type="AgentSafetyRefusalError", exception_message="refused"
                )
                return NS(trial_results=[tr])

            return NS(job_dir=tmp_path / "jobs" / f"sc-{agents[0]}", run=_run_scout)

        opts = GenerateOptions(
            env=env,
            out=out,
            agent="claude-code",
            model="anthropic/author",
            n=1,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver=agent_config("claude-code", "anthropic/model-a"),
            solver_k=2,
            triage=TRIAGER,
            stress=0,
            min_mutants=2,
            harden_rounds=1,
            scouts=SCOUTS,
            ledger=ledger_url,
        )
        with (
            patch.object(Job, "create", create),
            pytest.raises(RuntimeError, match="void after 3 attempt"),
        ):
            await _run_generate(opts)

        # --n-concurrent 1 serialized the 2 scouts, task was NOT deleted, and author lease released!
        assert peak[0] == 1
        assert (out / "gen-err").is_dir()
        store = open_ledger(ledger_url)
        assert store is not None
        try:
            assert store.list(kind="author", status="failed") == []
            assert not any(is_lease_active(r.lease_until) for r in store.list(kind="author"))
        finally:
            store.close()
