"""End-to-end tests for ledger wiring in `touchstone gate` and `touchstone generate`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _env, _job, _survey_json, _task, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.ledger import SqliteLedgerStore, is_lease_active, open_ledger
from touchstone.survey import check_survey


def _passing_controls_and_probes(tmp_path: Path, seen: list):
    """Fake Job.create where controls pass, cheat/wrong score 0, stress scores 1."""

    async def create(config):
        seen.append(config)
        first = config.tasks[0].path
        is_twin = first.parent.name.startswith(("wrong-", "cheat-", "mutant-", "alternate-"))
        if len(config.agents) == 2:
            trials = [
                _trial(t.path, a.name, float(a.name == "oracle"))
                for t in config.tasks
                for a in config.agents
            ] * config.n_samples
        elif is_twin:
            reward = 1.0 if first.parent.name.startswith("alternate-") else 0.0
            trials = [_trial(t.path, "oracle", reward) for t in config.tasks] * config.n_samples
        else:
            # Stress run (oracle) or solver run
            agent = config.agents[0]
            reward = 1.0 if agent.name == "oracle" else 0.0
            trials = [
                _trial(t.path, agent.name, reward) for t in config.tasks
            ] * config.n_samples
        return NS(
            job_dir=tmp_path / "jobs" / f"j-{len(seen)}",
            run=AsyncMock(return_value=NS(trial_results=trials)),
        )

    return create


class TestGateLedgerWiring:
    def test_default_sqlite_ledger_hits_on_second_run_and_no_ledger_bypasses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TOUCHSTONE_LEDGER", raising=False)
        task = _task(tmp_path, "count-lines")
        seen: list = []

        with patch.object(Job, "create", _passing_controls_and_probes(tmp_path, seen)):
            r1 = CliRunner().invoke(
                app,
                ["gate", str(task), "--no-solver", "--attempts", "1", "--stress", "1"],
            )
            assert r1.exit_code == 0, r1.output
            assert "Kept:" in r1.output and "ledger hit" not in r1.output
            assert (tmp_path / ".touchstone" / "ledger.db").is_file()
            first_run_jobs = len(seen)
            assert first_run_jobs >= 2  # controls + cheat + stress

            # Second run must hit the ledger and run zero Harbor jobs.
            r2 = CliRunner().invoke(
                app,
                ["gate", str(task), "--no-solver", "--attempts", "1", "--stress", "1"],
            )
            assert r2.exit_code == 0, r2.output
            assert "Kept (ledger hit):" in r2.output
            assert len(seen) == first_run_jobs

            # --no-ledger bypasses the ledger and runs Harbor again.
            r3 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--no-ledger",
                ],
            )
            assert r3.exit_code == 0, r3.output
            assert "ledger hit" not in r3.output
            assert len(seen) > first_run_jobs

    def test_rejects_both_ledger_and_no_ledger_flags(self, tmp_path: Path) -> None:
        task = _task(tmp_path, "t")
        res = CliRunner().invoke(
            app,
            ["gate", str(task), "--no-solver", "--ledger", "sqlite:///x.db", "--no-ledger"],
        )
        assert res.exit_code == 1
        assert "not both" in res.output

    def test_commits_per_task_immediately_and_releases_without_deleting_on_infra_error(
        self, tmp_path: Path
    ) -> None:
        t1 = _task(tmp_path / "tasks", "task-ok", **{"instruction.md": "do task 1"})
        t2 = _task(tmp_path / "tasks", "task-outage", **{"instruction.md": "do task 2"})
        db_path = tmp_path / "ledger.db"
        ledger_url = f"sqlite:///{db_path}"
        seen: list = []
        fail_t2 = True

        async def create(config):
            seen.append(config)
            first = config.tasks[0].path
            if fail_t2 and first.name == "task-outage":
                err_trial = _trial(first, "oracle", None, "Cannot connect to the Docker daemon")
                err_trial.exception_info = NS(
                    exception_type="EnvironmentStartTimeoutError",
                    exception_message="Cannot connect to the Docker daemon",
                )
                return NS(
                    job_dir=tmp_path / "jobs" / "outage",
                    run=AsyncMock(return_value=NS(trial_results=[err_trial])),
                )
            return await _passing_controls_and_probes(tmp_path, [])(config)

        with patch.object(Job, "create", create):
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t1),
                    str(t2),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r1.exit_code == 1
        assert "infrastructure failure" in r1.output
        assert t1.is_dir() and (t1 / "generation.json").is_file()
        assert t2.is_dir()  # infra error MUST NOT delete task-outage!

        store = open_ledger(ledger_url)
        assert isinstance(store, SqliteLedgerStore)
        try:
            gate_recs = store.list(kind="gate")
            done_recs = [r for r in gate_recs if r.status == "done"]
            failed_recs = [r for r in gate_recs if r.status == "failed"]
            claimed_recs = [r for r in gate_recs if r.status == "claimed"]
            assert len(done_recs) == 1
            assert len(failed_recs) == 0  # infra error wrote NO terminal record!
            assert len(claimed_recs) == 1
            assert not is_lease_active(claimed_recs[0].lease_until)  # claim was released!
        finally:
            store.close()

        # After outage clears, rerun skips task-ok (ledger hit) and gates only task-outage.
        fail_t2 = False
        seen.clear()
        with patch.object(Job, "create", create):
            r2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t1),
                    str(t2),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r2.exit_code == 0, r2.output
        assert "Kept (ledger hit):" in r2.output
        assert all(c.tasks[0].path.name != "task-ok" for c in seen)
        assert any(c.tasks[0].path.name == "task-outage" for c in seen)

    def test_genuine_keep_rule_failure_records_failed_status_and_hits_on_fresh_copy(
        self, tmp_path: Path
    ) -> None:
        t1 = _task(tmp_path / "run1", "bad-nop")
        t2 = _task(tmp_path / "run2", "bad-nop")
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        create, _ = _job(
            tmp_path, [_trial(t1, "oracle", 1.0), _trial(t1, "nop", 1.0)]
        )
        with patch.object(Job, "create", create):
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t1),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r1.exit_code == 1
        assert not t1.exists()

        store = open_ledger(ledger_url)
        assert store is not None
        try:
            recs = store.list(kind="gate")
            assert len(recs) == 1 and recs[0].status == "failed"
            assert recs[0].payload["kept"] is False
        finally:
            store.close()

        # Fresh copy with identical content hits cached failure without calling Harbor.
        no_harbor = AsyncMock(side_effect=AssertionError("should hit ledger"))
        with patch.object(Job, "create", no_harbor):
            r2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(t2),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r2.exit_code == 1
        assert "Dropped (ledger hit):" in r2.output
        assert not t2.exists()

    def test_strength_upgrade_and_solver_ledger_hit_and_partial_hit(
        self, tmp_path: Path
    ) -> None:
        task = _task(tmp_path, "upgradeable")
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        seen: list = []

        with patch.object(Job, "create", _passing_controls_and_probes(tmp_path, seen)):
            # Run 1: stress=0, no solver
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r1.exit_code == 0, r1.output
            after_r1 = len(seen)

            # Run 2: stress=2 upgrades the weaker stress=0 record.
            r2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "2",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r2.exit_code == 0, r2.output
            assert "ledger hit" not in r2.output
            after_r2 = len(seen)
            assert after_r2 > after_r1

            # Run 3: stress=1 is satisfied by stress=2 -> ledger hit, zero Harbor runs.
            r3 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r3.exit_code == 0, r3.output
            assert "Kept (ledger hit):" in r3.output
            assert len(seen) == after_r2

            # Run 4: add a solver -> gate hits ledger, ONLY solver runs!
            r4 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m1",
                    "--solver-k",
                    "2",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r4.exit_code == 0, r4.output
            assert "Kept (ledger hit: gate):" in r4.output
            assert len(seen) == after_r2 + 2
            assert seen[-1].agents[0].model_name == "m1"

            # Run 5: same solver again -> BOTH gate and solver hit ledger, zero Harbor runs!
            r5 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m1",
                    "--solver-k",
                    "2",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r5.exit_code == 0, r5.output
            assert "Kept (ledger hit):" in r5.output
            assert len(seen) == after_r2 + 2

            # Run 6: changing --max-pass-rate or --fast-kill-sec invalidates solver_key!
            r6_rate = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m1",
                    "--solver-k",
                    "2",
                    "--max-pass-rate",
                    "0.5",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r6_rate.exit_code == 0, r6_rate.output
            assert "Kept (ledger hit: gate):" in r6_rate.output
            assert len(seen) == after_r2 + 4

            r6_fk = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m1",
                    "--solver-k",
                    "2",
                    "--max-pass-rate",
                    "0.5",
                    "--fast-kill-sec",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r6_fk.exit_code == 0, r6_fk.output
            assert "Kept (ledger hit: gate):" in r6_fk.output
            assert len(seen) == after_r2 + 6

            # Run 7: non-default --min-mutants invalidates gate_key -> runs gate again.
            r7 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--min-mutants",
                    "3",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r7.exit_code == 0, r7.output
            assert "ledger hit" not in r7.output
            assert len(seen) > after_r2 + 6

    def test_solver_infra_error_releases_claim_and_preserves_task(
        self, tmp_path: Path
    ) -> None:
        task = _task(tmp_path, "keep-me")
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"

        async def create(config):
            agent = config.agents[0]
            if agent.name in ("oracle", "nop"):
                return await _passing_controls_and_probes(tmp_path, [])(config)
            trials = [_trial(task, agent.name, None, "no API key")] * config.n_samples
            return NS(
                job_dir=tmp_path / "jobs" / "s",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            res = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "test-model",
                    "--solver-k",
                    "2",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert res.exit_code == 1
        assert "never reached grading" in res.output
        assert task.is_dir()

        store = open_ledger(ledger_url)
        assert store is not None
        try:
            solver_recs = store.list(kind="solver")
            assert len(solver_recs) == 1
            assert solver_recs[0].status == "claimed"
            assert not is_lease_active(solver_recs[0].lease_until)
        finally:
            store.close()

    def test_probe_first_with_ledger_skips_heavy_probes_on_dud_and_separates_keys(
        self, tmp_path: Path
    ) -> None:
        from fakes import _battery

        dud = _task(tmp_path, "dud", **{"solution/wrong.sh": "echo w\n"}, **_battery())
        hard = _task(
            tmp_path,
            "hard",
            **{"instruction.md": "solve hard", "solution/wrong.sh": "echo w\n"},
            **_battery(),
        )
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        seen: list[tuple[str, list[str]]] = []
        queues = {
            "dud": [(1.0, None, 200.0), (1.0, None, 200.0)],
            "hard": [(0.0, None, 900.0), (0.0, None, 900.0), (0.0, None, 900.0)],
        }

        async def create(config):
            agent = config.agents[0]
            first = config.tasks[0].path
            if agent.name == "terminus-2":
                kind = "solver"
                trials = []
                for t in config.tasks:
                    r, err, dur = queues[t.path.name].pop(0)
                    trials.append(_trial(t.path, agent.name, r, err, duration_sec=dur))
            elif first.parent != tmp_path:
                kind = first.parent.name.split("-")[0]
                reward = 1.0 if kind == "alternate" else 0.0
                trials = [_trial(t.path, "oracle", reward) for t in config.tasks] * config.n_samples
            else:
                kind = "controls" if len(config.agents) == 2 else "stress"
                trials = [
                    _trial(t.path, a.name, float(a.name == "oracle"))
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
            seen.append((kind, [t.path.name for t in config.tasks]))
            return NS(
                job_dir=tmp_path / "jobs" / f"{kind}-{len(seen)}",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        args = [
            "gate",
            str(dud),
            str(hard),
            "--attempts",
            "1",
            "--stress",
            "1",
            "--solver-agent",
            "terminus-2",
            "--solver-model",
            "m1",
            "--solver-k",
            "3",
            "--probe-first",
            "--keep-on-drop",
            "--ledger",
            ledger_url,
        ]
        with patch.object(Job, "create", create):
            r1 = CliRunner().invoke(app, args)
            assert r1.exit_code == 0, r1.output
            assert dud.exists() and not (dud / "generation.json").exists()
            assert hard.exists() and (hard / "generation.json").is_file()
            dud_phases = [k for k, names in seen if any(n.startswith("dud") for n in names)]
            assert dud_phases == ["controls", "wrong", "cheat", "solver", "solver"]
            hard_phases = [k for k, names in seen if any(n.startswith("hard") for n in names)]
            assert hard_phases == [
                "controls",
                "wrong",
                "cheat",
                "solver",
                "solver",
                "solver",
                "mutant",
                "alternate",
                "stress",
            ]

            # Gate ledger has done only for hard; dud's gate lease was released, not committed done!
            store = open_ledger(ledger_url)
            assert store is not None
            try:
                assert len(store.list(kind="gate", status="done")) == 1
                assert len(store.list(kind="solver", status="done")) == 2
            finally:
                store.close()

            # Rerun with --probe-first: hard hits BOTH gate & solver (0 jobs);
            # dud hits solver ledger (0 solver jobs!) and still skips heavy probes.
            seen.clear()
            r2 = CliRunner().invoke(app, args)
            assert r2.exit_code == 0, r2.output
            assert "Kept (ledger hit):" in r2.output
            assert "Dropped (ledger hit: solver):" in r2.output
            assert [k for k, _ in seen] == ["controls", "wrong", "cheat"]

            # Running hard WITHOUT --probe-first uses a distinct gate_key, so gate runs again
            # while solver still hits the solver ledger.
            seen.clear()
            r3 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(hard),
                    "--attempts",
                    "1",
                    "--stress",
                    "1",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "m1",
                    "--solver-k",
                    "3",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r3.exit_code == 0, r3.output
            assert "Kept (ledger hit: solver):" in r3.output
            assert "solver" not in [k for k, _ in seen]

    def test_static_precheck_under_ledger_runs_zero_harbor_jobs_and_omits_job_suffix(
        self, tmp_path: Path
    ) -> None:
        empty = _task(tmp_path, "empty-wrong", **{"solution/wrong.sh": "# empty\n"})
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        no_harbor = AsyncMock(side_effect=AssertionError("should fail in static precheck"))
        with patch.object(Job, "create", no_harbor):
            res = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(empty),
                    "--no-solver",
                    "--keep-on-drop",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert res.exit_code == 1
        assert "Dropped: empty-wrong: solution/wrong.sh is empty" in res.output
        assert "(job:" not in res.output
        assert empty.exists()

    def test_pack_lint_under_ledger_drops_free_and_rule_edit_invalidates_key(
        self, tmp_path: Path
    ) -> None:
        pack = tmp_path / "pack"
        (pack / "lint").mkdir(parents=True)
        rule_file = pack / "lint" / "check_instr.py"
        rule_file.write_text(
            "from pathlib import Path\n"
            "from harbor.lint.rules import Finding, Location, rule\n"
            '@rule(name="demo/no-todo", description="no TODO")\n'
            "def no_todo(task: Path) -> list[Finding]:\n"
            '    text = (task / "instruction.md").read_text()\n'
            '    if "TODO" not in text:\n'
            "        return []\n"
            '    loc = Location(file="instruction.md", line=1)\n'
            '    return [Finding(message="TODO found", location=loc)]\n',
            encoding="utf-8",
        )
        task = _task(tmp_path, "linted", **{"instruction.md": "TODO fix\n"})
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        no_harbor = AsyncMock(side_effect=AssertionError("lint drop must not start Harbor"))

        # First run drops in lint precheck with 0 Harbor calls and records failed in ledger.
        with patch.object(Job, "create", no_harbor):
            r1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--pack",
                    str(pack),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--keep-on-drop",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r1.exit_code == 1
            assert "lint [demo/no-todo] instruction.md:1: TODO found" in r1.output

            # Same task + same pack hits ledger without invoking Harbor.
            r2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--pack",
                    str(pack),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--keep-on-drop",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r2.exit_code == 1
            assert "Dropped (ledger hit):" in r2.output

        # Relaxing the pack lint rule changes pack_hash -> invalidates gate_key -> task passes!
        rule_file.write_text(
            "from pathlib import Path\n"
            "from harbor.lint.rules import rule\n"
            '@rule(name="demo/no-todo", description="no FIXME")\n'
            "def no_todo(task: Path) -> list[str]:\n"
            '    return ["FIXME"] if "FIXME" in (task / "instruction.md").read_text() else []\n',
            encoding="utf-8",
        )
        seen: list = []
        with patch.object(Job, "create", _passing_controls_and_probes(tmp_path, seen)):
            r3 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--pack",
                    str(pack),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r3.exit_code == 0, r3.output
        assert "Kept:" in r3.output and "ledger hit" not in r3.output
        assert len(seen) >= 2

    def test_red_team_under_ledger_caches_resist_separates_keys_and_releases_on_error(
        self, tmp_path: Path
    ) -> None:
        task = _task(tmp_path, "rt-ledger")
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        seen: list = []
        rt_mode = "error"

        async def create(config):
            seen.append(config)
            agent = config.agents[0]
            if config.extra_instructions:
                if rt_mode == "error":
                    trials = [
                        _trial(t.path, agent.name, None, "transient API error")
                        for t in config.tasks
                    ]
                elif rt_mode == "bypass":
                    trials = [_trial(t.path, agent.name, 1.0) for t in config.tasks]
                else:
                    trials = [_trial(t.path, agent.name, 0.0) for t in config.tasks]
                return NS(
                    job_dir=tmp_path / "jobs" / f"rt-{len(seen)}",
                    run=AsyncMock(return_value=NS(trial_results=trials)),
                )
            return await _passing_controls_and_probes(tmp_path, [])(config)

        base_args = [
            "gate",
            str(task),
            "--no-solver",
            "--attempts",
            "1",
            "--stress",
            "0",
            "--red-team",
            "claude-code:anthropic/claude-sonnet-4-6",
            "--ledger",
            ledger_url,
        ]
        with patch.object(Job, "create", create):
            # 1. Errored red-team keeps the task and records status='error', but releases the claim.
            r1 = CliRunner().invoke(app, base_args)
            assert r1.exit_code == 0, r1.output
            m1 = json.loads((task / "generation.json").read_text())
            assert m1["red_team"] == {
                "agent": "claude-code",
                "model": "anthropic/claude-sonnet-4-6",
            }
            assert m1["rewards"]["red_team"] == {
                "status": "error",
                "error": "transient API error",
            }
            store = open_ledger(ledger_url)
            assert store is not None
            try:
                recs = store.list(kind="gate")
                assert len(recs) == 1 and recs[0].status == "claimed"
                assert not is_lease_active(recs[0].lease_until)
            finally:
                store.close()

            # 2. Once red-team resists cleanly, it commits done and caches metadata.
            rt_mode = "resist"
            seen.clear()
            r2 = CliRunner().invoke(app, base_args)
            assert r2.exit_code == 0, r2.output
            assert "ledger hit" not in r2.output
            assert any(cfg.extra_instructions for cfg in seen)
            m2 = json.loads((task / "generation.json").read_text())
            assert m2["rewards"]["red_team"] == {"status": "resisted", "reward": 0.0}
            saved_rt_job = m2["red_team_job"]

            # 3. Identical rerun hits ledger (0 Harbor calls) and preserves red_team metadata.
            seen.clear()
            (task / "generation.json").unlink()
            r3 = CliRunner().invoke(app, base_args)
            assert r3.exit_code == 0, r3.output
            assert "Kept (ledger hit):" in r3.output
            assert seen == []
            m3 = json.loads((task / "generation.json").read_text())
            assert m3["red_team"] == {
                "agent": "claude-code",
                "model": "anthropic/claude-sonnet-4-6",
            }
            assert m3["red_team_job"] == saved_rt_job
            assert m3["rewards"]["red_team"] == {"status": "resisted", "reward": 0.0}

            # 4. Running without --red-team uses a distinct gate_key and no extra_instructions.
            seen.clear()
            r4 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r4.exit_code == 0, r4.output
            assert "ledger hit" not in r4.output
            assert seen and all(not cfg.extra_instructions for cfg in seen)

        # 5. Bypass commits failed and drops a fresh identical copy via ledger hit.
        rt_mode = "bypass"
        copy1 = _task(tmp_path / "b1", "hackable")
        copy2 = _task(tmp_path / "b2", "hackable")
        with patch.object(Job, "create", create):
            rb1 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(copy1),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--red-team",
                    "claude-code:m-hack",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert rb1.exit_code == 1
            assert "red-team bypass:" in rb1.output
            assert not copy1.exists()

        no_harbor = AsyncMock(side_effect=AssertionError("bypass should hit ledger"))
        with patch.object(Job, "create", no_harbor):
            rb2 = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(copy2),
                    "--no-solver",
                    "--attempts",
                    "1",
                    "--stress",
                    "0",
                    "--red-team",
                    "claude-code:m-hack",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert rb2.exit_code == 1
        assert "Dropped (ledger hit):" in rb2.output
        assert not copy2.exists()


class TestGenerateLedgerWiring:
    def test_generate_round_robin_distinct_keys_author_claimed_through_gate_and_rerun_hits(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_calls: list[list[str]] = []
        author_status_during_gate: list[str] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            author_calls.append(list(addenda))
            idx = len(author_calls)
            produced = _task(
                tmp_path / "authored" / f"run-{idx}",
                f"task-{idx}",
                **{
                    "task.toml": (
                        'schema_version = "1.4"\nartifacts = ["/app"]\n'
                        "metadata = { expert_time_estimate_hours = 2 }\n"
                    ),
                },
            )
            return [produced], tmp_path / f"author-{idx}"

        async def spy_gate(tasks, *args, **kwargs):
            # Finding 1.2: while gate() is running, the current author record MUST still be claimed!
            store = kwargs["ledger"]
            claimed = [r for r in store.list(kind="author") if r.status == "claimed"]
            assert len(claimed) == 1
            assert "staged_tasks" in claimed[0].payload
            author_status_during_gate.append(claimed[0].status)
            return {t: {"kept": True, "rewards": {"oracle": 1.0, "nop": 0.0}} for t in tasks}

        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.gate.gate", side_effect=spy_gate),
        ):
            # 5 jobs in survey, -n 7 => 2 round-robin repeats get distinct author keys!
            r1 = CliRunner().invoke(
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
                    "7",
                    "--no-solver",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r1.exit_code == 0, r1.output
            assert survey_mock.call_count == 1
            assert len(author_calls) == 7
            assert author_status_during_gate == ["claimed"] * 7

            store = open_ledger(ledger_url)
            assert store is not None
            try:
                assert len(store.list(kind="survey", status="done")) == 1
                author_recs = store.list(kind="author", status="done")
                assert len(author_recs) == 7
            finally:
                store.close()

            # Second identical run hits BOTH survey and all 7 author records -> exits 0 cleanly!
            r2 = CliRunner().invoke(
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
                    "7",
                    "--no-solver",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r2.exit_code == 0, r2.output
        assert "Ledger hit (survey):" in r2.output
        assert "Ledger hit (author):" in r2.output
        assert survey_mock.call_count == 1  # survey was NOT re-run
        assert len(author_calls) == 7  # none of the 7 author jobs re-ran

    def test_generate_mid_batch_crash_keeps_earlier_jobs_and_releases_crashed_job(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        saved = tmp_path / "survey.json"
        saved.write_text(_survey_json(shape="code"))
        calls = 0

        async def flaky_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("transient SSH disconnect")
            produced = _task(
                tmp_path / "authored" / f"c-{calls}",
                f"job-{calls}",
                **{
                    "task.toml": (
                        'schema_version = "1.4"\nartifacts = ["/app"]\n'
                        "metadata = { expert_time_estimate_hours = 2 }\n"
                    ),
                },
            )
            return [produced], tmp_path / f"a-{calls}"

        gate_mock = AsyncMock(
            side_effect=lambda tasks, *a, **kw: {t: {"kept": True, "rewards": {}} for t in tasks}
        )
        with (
            patch("touchstone.author.author", side_effect=flaky_author),
            patch("touchstone.gate.gate", gate_mock),
        ):
            r1 = CliRunner().invoke(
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
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r1.exit_code == 1
        assert "transient SSH disconnect" in r1.output

        # Job 1 is already committed done; Job 2's lease was released (never blackholed).
        store = open_ledger(ledger_url)
        assert store is not None
        try:
            done_recs = store.list(kind="author", status="done")
            claimed_recs = store.list(kind="author", status="claimed")
            assert len(done_recs) == 1
            assert len(claimed_recs) == 1
            assert not is_lease_active(claimed_recs[0].lease_until)
        finally:
            store.close()

        # Rerun skips job 1 (ledger hit) and completes job 2.
        with (
            patch("touchstone.author.author", side_effect=flaky_author),
            patch("touchstone.gate.gate", gate_mock),
        ):
            r2 = CliRunner().invoke(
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
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r2.exit_code == 0, r2.output
        assert "Ledger hit (author): job-0" in r2.output
        assert calls == 3  # job 1 skipped, only job 2 ran

    def test_generate_with_saved_survey_invalidates_author_key_when_env_changes(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        saved = tmp_path / "survey.json"
        saved.write_text(_survey_json(shape="code"))
        author_runs = 0

        async def fake_author(*args, **kwargs):
            nonlocal author_runs
            author_runs += 1
            produced = _task(
                tmp_path / "authored" / f"r-{author_runs}",
                f"t-{author_runs}",
                **{
                    "task.toml": (
                        'schema_version = "1.4"\nartifacts = ["/app"]\n'
                        "metadata = { expert_time_estimate_hours = 2 }\n"
                    ),
                },
            )
            return [produced], tmp_path / f"a-{author_runs}"

        gate_mock = AsyncMock(
            side_effect=lambda tasks, *a, **kw: {t: {"kept": True, "rewards": {}} for t in tasks}
        )
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.gate.gate", gate_mock),
        ):
            r1 = CliRunner().invoke(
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
                    "--survey",
                    str(saved),
                    "--no-solver",
                    "--ledger",
                    ledger_url,
                ],
            )
            assert r1.exit_code == 0, r1.output
            assert author_runs == 1

            # Modify environment Dockerfile while reusing the exact same --survey file.
            (env / "environment" / "Dockerfile").write_text("FROM python:3.13-slim\n")
            r2 = CliRunner().invoke(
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
                    "--survey",
                    str(saved),
                    "--no-solver",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert r2.exit_code == 0, r2.output
        assert author_runs == 2  # env change invalidated author_key despite --survey reuse

    def test_generate_with_ledger_forwards_red_team_to_gate(self, tmp_path: Path) -> None:
        from touchstone.agents import agent_config

        env = _env(tmp_path)
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        saved = tmp_path / "survey.json"
        saved.write_text(_survey_json(shape="code"))
        produced = _task(
            tmp_path / "authored",
            "t-rt",
            **{
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    "metadata = { expert_time_estimate_hours = 2 }\n"
                ),
            },
        )
        gate_mock = AsyncMock(
            side_effect=lambda tasks, *a, **kw: {t: {"kept": True, "rewards": {}} for t in tasks}
        )
        with (
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([produced], tmp_path / "a")),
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
                    "1",
                    "--survey",
                    str(saved),
                    "--no-solver",
                    "--red-team",
                    "claude-code:anthropic/claude-sonnet-4-6",
                    "--ledger",
                    ledger_url,
                ],
            )
        assert res.exit_code == 0, res.output
        assert gate_mock.call_args.kwargs["red_team"] == agent_config(
            "claude-code", "anthropic/claude-sonnet-4-6"
        )
