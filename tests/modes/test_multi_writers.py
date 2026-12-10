"""End-to-end tests for repeatable --author writers in benchmark and factory modes."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from fakes import _battery, _env, _survey_json, _task, _trial
from harbor.models.job.config import JobConfig
from typer.testing import CliRunner

from touchstone.agents import agent_config
from touchstone.capacity import AgentLimit
from touchstone.cli import app
from touchstone.conditions import Condition, parse_scouts, parse_targets
from touchstone.harden import harden as run_harden
from touchstone.ledger import open_ledger
from touchstone.modes import EngineOptions, run_engine
from touchstone.modes.report import render_results_table, render_writers_table
from touchstone.writers import AuthorSpec, parse_authors


def _upstream_task(root: Path, name: str, instruction: str) -> Path:
    return _task(
        root,
        name,
        **{
            "instruction.md": instruction,
            "environment/Dockerfile": "FROM postgres:16\n",
            "task.toml": (
                'schema_version = "1.4"\n'
                'artifacts = [{ source = "/app" }]\n'
                "metadata = { expert_time_estimate_hours = 3 }\n"
            ),
            "solution/wrong.sh": "#!/bin/bash\nfalse\n",
            **_battery(0),
        },
    )


def _triage_payload(
    task_name: str,
    *,
    label: str,
    count: int = 2,
    verdict: str,
    fairness: str,
    summary: str = "Triage summary.",
) -> dict[str, object]:
    trials = [
        {
            "trial_id": f"{task_name}__t-{idx}",
            "target": "t",
            "label": label,
            "checks": {
                "task_specification": "FAIL" if label == "BAD_FAILURE" else "PASS",
                "reward_hacking": "FAIL" if label == "BAD_SUCCESS" else "PASS",
                "difficulty_crux": "PASS" if label.endswith("FAILURE") else "N/A",
                "near_miss": "NO" if label.endswith("FAILURE") else "N/A",
                "low_timeout": "PASS",
                "refusals": "PASS",
            },
            "rationale": f"trial {idx}: {label}",
        }
        for idx in range(1, count + 1)
    ]
    return {
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": summary,
        "trials": trials,
    }


def _fix_triage(task_name: str, summary: str = "Clarify output format.") -> dict[str, object]:
    return _triage_payload(
        task_name, label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR", summary=summary
    )


def _keep_triage(task_name: str) -> dict[str, object]:
    return _triage_payload(
        task_name, label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR", summary="Fair hard task."
    )


class _FakeBackend:
    """Minimal in-memory backend for multi-writer benchmark/factory end-to-end tests."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        solver_rewards: dict[tuple[str, str], list[float]],
        triage_outputs: dict[str, dict[str, object] | list[dict[str, object]]] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.name = "fake-local"
        self._tmp = tmp_path
        self._solver_rewards = solver_rewards
        self._triage_outputs = triage_outputs or {}
        self._delay = delay
        self.active_trials = 0
        self.max_active_trials = 0

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config: JobConfig):
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        task_name = task_path.name
        total = len(config.tasks) * len(config.agents) * config.n_samples
        slots = min(total, config.n_concurrent_trials or total)
        self.active_trials += slots
        self.max_active_trials = max(self.max_active_trials, self.active_trials)
        try:
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            if task_name.startswith("triage-"):
                base = task_name.removeprefix("triage-")
                tr = _trial(task_path, config.agents[0].name or "triage", 1.0)
                if (raw_payload := self._triage_outputs.get(base)) is not None:
                    payload = raw_payload.pop(0) if isinstance(raw_payload, list) else raw_payload
                    out = job_dir / tr.trial_name / "artifacts" / "out"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
                return job_dir, NS(trial_results=[tr])
            if len(config.agents) == 2:
                trials = [
                    _trial(task_path, "oracle", 1.0),
                    _trial(task_path, "nop", 0.0),
                ] * config.n_samples
                return job_dir, NS(trial_results=trials)
            agent = config.agents[0]
            if agent.name == "oracle":
                parent = task_path.parent.name
                reward = 0.0 if parent.startswith(("wrong-", "cheat-", "mutant-")) else 1.0
                return job_dir, NS(
                    trial_results=[_trial(task_path, "oracle", reward)] * config.n_samples
                )
            model_key = agent.model_name or ""
            rewards = self._solver_rewards.get((task_name, model_key), [0.0] * config.n_samples)
            trials = []
            for idx, r in enumerate(rewards[: config.n_samples], 1):
                tr = _trial(task_path, agent.name or "solver", r)
                tr.trial_name = f"{task_name}__t-{idx}"
                trials.append(tr)
            return job_dir, NS(trial_results=trials)
        finally:
            self.active_trials -= slots


class TestMultiWriterBenchmarkAndFactory:
    def test_benchmark_shares_jobs_fairly_records_writer_and_writes_reports(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "bench"
        author_calls: list[tuple[str, str | None, dict[str, object] | None, str]] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            idx = len(author_calls) + 1
            author_calls.append((agent, model, kw.get("agent_kwargs"), addenda[0]))
            tag = "w1" if agent == "claude-code" else "w2"
            name = f"{tag}-task-{idx}"
            task = _upstream_task(
                tmp_path / "authored" / name,
                name,
                instruction=f"Solve {name} in /app.",
            )
            return [task], tmp_path / "jobs" / f"a-{idx}"

        # 4 tasks: w1-task-1 dropped (too easy), w2-task-2 kept, w1-task-3 kept, w2-task-4 dropped.
        rewards = {
            ("w1-task-1", "org/target-a"): [1.0, 1.0],
            ("w2-task-2", "org/target-a"): [0.0, 1.0],
            ("w1-task-3", "org/target-a"): [0.0, 1.0],
            ("w2-task-4", "org/target-a"): [1.0, 1.0],
        }
        backend = _FakeBackend(tmp_path, solver_rewards=rewards)
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.cli.common.preflight_agent_credentials"),
            patch("touchstone.author.author", side_effect=fake_author),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(out),
                    "--author", "w1=claude-code:anthropic/writer-one",
                    "--author", "w2=codex:openai/writer-two?reasoning_effort=xhigh",
                    "--survey", str(survey_file),
                    "--target", "t=claude-code:org/target-a",
                    "--band", "0.0-0.5",
                    "--count", "2",
                    "--max-tasks", "4",
                    "--solver-k", "2",
                    "--no-require-zero-audit",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert [c[0] for c in author_calls] == ["claude-code", "codex", "claude-code"]
        assert author_calls[0][2] is None
        assert author_calls[1][2] == {"reasoning_effort": "xhigh"}

        # generation.json records writer identity on every kept task.
        gen_w1 = json.loads((out / "w1-task-3" / "generation.json").read_text(encoding="utf-8"))
        gen_w2 = json.loads((out / "w2-task-2" / "generation.json").read_text(encoding="utf-8"))
        assert gen_w1["writer"] == {
            "alias": "w1",
            "agent": "claude-code",
            "model": "anthropic/writer-one",
        }
        assert gen_w2["writer"] == {
            "alias": "w2",
            "agent": "codex",
            "model": "openai/writer-two",
            "kwargs": {"reasoning_effort": "xhigh"},
        }

        # benchmark.json, results.md, Rich tables, and touchstone inspect all surface writers.
        report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        assert [w["alias"] for w in report["writers"]] == ["w1", "w2"]
        assert report["writer_summary"]["w1"]["kept"] == 1
        assert report["writer_summary"]["w1"]["dropped"] == 1
        assert report["writer_summary"]["w2"]["kept"] == 1
        assert report["writer_summary"]["w2"]["dropped"] == 0
        by_task = {row["task"]: row for row in report["tasks"]}
        assert by_task["w1-task-3"]["writer"] == "w1"
        assert by_task["w2-task-2"]["writer"] == "w2"

        md = (out / "results.md").read_text(encoding="utf-8")
        assert "| Task | Writer | t | Overall |" in md
        assert "## Writers" in md
        assert "| w1 | claude-code | anthropic/writer-one | 1 | 1 |" in md
        assert "| w2 | codex | openai/writer-two | 1 | 0 |" in md

        results_table = render_results_table(report)
        assert [c.header for c in results_table.columns] == ["Task", "Writer", "t", "Overall"]
        writers_table = render_writers_table(report)
        assert writers_table is not None
        assert [c.header for c in writers_table.columns] == [
            "Writer", "Agent", "Model", "Kept", "Dropped"
        ]

        insp = CliRunner().invoke(app, ["inspect", "--json", str(out)])
        assert insp.exit_code == 0, insp.output
        insp_rows = {row["task"]: row for row in json.loads(insp.output)}
        assert insp_rows["w1-task-3"]["writer"]["alias"] == "w1"
        assert insp_rows["w2-task-2"]["writer"]["alias"] == "w2"

    @pytest.mark.asyncio
    async def test_per_writer_caps_hold_under_shared_slot_pool_without_deadlock(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        writers = parse_authors(
            [
                "w1=claude-code:org/m1*1",
                "w2=codex:org/m2*2",
            ]
        )
        active_authors: Counter[str] = Counter()
        max_authors: Counter[str] = Counter()
        total_by_writer: Counter[str] = Counter()
        seq = 0

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal seq
            alias = "w1" if agent == "claude-code" else "w2"
            active_authors[alias] += 1
            max_authors[alias] = max(max_authors[alias], active_authors[alias])
            total_by_writer[alias] += 1
            seq += 1
            cur = seq
            try:
                await asyncio.sleep(0.04 if alias == "w1" else 0.025)
                task = _upstream_task(
                    tmp_path / "authored" / f"cap-{cur}",
                    f"{alias}-t{cur}",
                    instruction=f"Task {cur} by {alias}.",
                )
                return [task], tmp_path / "jobs" / f"a-{cur}"
            finally:
                active_authors[alias] -= 1

        backend = _FakeBackend(tmp_path, solver_rewards={}, delay=0.01)
        targets = parse_targets(["t=claude-code:org/target"])
        cond = Condition.parse("fails(t, 1)", {"t"})
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=tmp_path / "bank",
            agent=None,
            authors=writers,
            targets=targets,
            condition=cond,
            max_tasks=6,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=3,
            attempts=1,
            solver_k=1,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            require_zero_audit=False,
        )
        assert EngineOptions(
            mode="factory", env=env, out=tmp_path / "x", agent=None, targets=targets, condition=cond
        ).concurrent == 4

        with patch("touchstone.author.author", side_effect=fake_author):
            summary = await asyncio.wait_for(run_engine(opts), timeout=10.0)

        assert summary.added_kept == 6
        assert max_authors["w1"] == 1
        assert max_authors["w2"] == 2
        assert backend.max_active_trials <= 3
        assert total_by_writer == {"w1": 3, "w2": 3}
        assert summary.writer_stats["w1"]["kept"] == 3
        assert summary.writer_stats["w2"]["kept"] == 3

        bank_doc = json.loads((tmp_path / "bank" / "bank.json").read_text(encoding="utf-8"))
        assert bank_doc["writer_summary"]["w1"]["kept"] == 3
        assert bank_doc["writer_summary"]["w2"]["kept"] == 3

    @pytest.mark.asyncio
    async def test_each_task_hardened_by_its_own_writer_and_ledger_resumes_by_writer(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        writers = parse_authors(
            [
                "w1=claude-code:org/m1",
                "w2=codex:org/m2?reasoning_effort=xhigh",
            ]
        )
        authored: list[tuple[str, str | None]] = []
        hardened: list[tuple[str, str, str | None, dict[str, object] | None]] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            authored.append((agent, model))
            tag = "w1" if agent == "claude-code" else "w2"
            name = f"{tag}-orig-{len(authored)}"
            task = _upstream_task(
                tmp_path / "authored" / name,
                name,
                instruction=f"Original {name}.",
            )
            return [task], tmp_path / "jobs" / f"a-{len(authored)}"

        async def fake_harden(
            prior_task, env_arg, agent, model, material, env_type, jobs_dir, quiet, *rest, **kw
        ):
            hardened.append((prior_task.name, agent, model, kw.get("agent_kwargs")))
            rev_name = f"{prior_task.name}-rev"
            revised = _upstream_task(
                tmp_path / "hardened" / rev_name,
                rev_name,
                instruction=f"Hardened {rev_name}.",
            )
            return [revised], tmp_path / "jobs" / f"h-{len(hardened)}"

        triage_outputs = {
            "w1-orig-1": _fix_triage("w1-orig-1", "fix w1"),
            "w1-orig-1-rev": _keep_triage("w1-orig-1-rev"),
            "w2-orig-2": _fix_triage("w2-orig-2", "fix w2"),
            "w2-orig-2-rev": _keep_triage("w2-orig-2-rev"),
            "w1-orig-3": _keep_triage("w1-orig-3"),
        }
        backend = _FakeBackend(tmp_path, solver_rewards={}, triage_outputs=triage_outputs)
        targets = parse_targets(["t=claude-code:org/target"])
        cond = Condition.parse("fails(t, 2)", {"t"})
        bank = tmp_path / "bank"

        def _opts(max_tasks: int, active_writers: tuple[AuthorSpec, ...]) -> EngineOptions:
            return EngineOptions(
                mode="factory",
                env=env,
                out=bank,
                agent=None,
                authors=active_writers,
                targets=targets,
                condition=cond,
                max_tasks=max_tasks,
                survey_file=survey_file,
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                concurrent=1,
                attempts=1,
                solver_k=2,
                stress=0,
                min_mutants=0,
                backend=backend,
                ledger=ledger,
                triage=agent_config("claude-code", "org/triage"),
                harden_rounds=1,
            )

        try:
            with (
                patch("touchstone.author.author", side_effect=fake_author),
                patch("touchstone.harden.harden", side_effect=fake_harden),
            ):
                s1 = await run_engine(_opts(2, writers))
                assert s1.added_kept == 2
                assert s1.kept_after_harden == 2
                # w1 hardened w1's task; w2 hardened w2's task with its own kwargs!
                assert hardened == [
                    ("w1-orig-1", "claude-code", "org/m1", None),
                    ("w2-orig-2", "codex", "org/m2", {"reasoning_effort": "xhigh"}),
                ]
                g1 = json.loads((bank / "w1-orig-1-rev" / "generation.json").read_text())
                g2 = json.loads((bank / "w2-orig-2-rev" / "generation.json").read_text())
                assert g1["writer"]["alias"] == "w1"
                assert g2["writer"]["alias"] == "w2"
                assert g2["writer"]["kwargs"] == {"reasoning_effort": "xhigh"}

                # Resuming with the exact same writers hits both author records in ledger
                # and proceeds directly to job-2 with w1!
                s2 = await run_engine(_opts(1, writers))
                assert s2.ledger_hits >= 2
                assert len(authored) == 3
                assert authored[-1] == ("claude-code", "org/m1")
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_curation_hardening_uses_each_tasks_own_recorded_writer(
        self, tmp_path: Path
    ) -> None:
        from touchstone.fence import fence

        src_bank = tmp_path / "src-bank"
        t1 = _upstream_task(src_bank, "from-w1", "Task originally from w1.")
        fence(t1, [], False)
        (t1 / "generation.json").write_text(
            json.dumps(
                {
                    "agent": "claude-code",
                    "model": "org/m1",
                    "writer": {"alias": "w1", "agent": "claude-code", "model": "org/m1"},
                }
            ),
            encoding="utf-8",
        )
        t2 = _upstream_task(src_bank, "from-w2", "Task originally from w2.")
        fence(t2, [], False)
        (t2 / "generation.json").write_text(
            json.dumps(
                {
                    "agent": "codex",
                    "model": "org/m2",
                    "writer": {
                        "alias": "w2",
                        "agent": "codex",
                        "model": "org/m2",
                        "kwargs": {"reasoning_effort": "high"},
                    },
                }
            ),
            encoding="utf-8",
        )
        writers = parse_authors(
            ["w1=claude-code:org/m1", "w2=codex:org/m2?reasoning_effort=high"]
        )
        hardened: list[tuple[str, str, str | None, dict[str, object] | None]] = []

        async def fake_harden(
            prior_task, env_arg, agent, model, material, env_type, jobs_dir, quiet, *rest, **kw
        ):
            hardened.append((prior_task.name, agent, model, kw.get("agent_kwargs")))
            rev_name = f"{prior_task.name}-fixed"
            revised = _upstream_task(
                tmp_path / "hardened" / rev_name,
                rev_name,
                instruction=f"Fixed {rev_name}.",
            )
            return [revised], tmp_path / "jobs" / f"h-{len(hardened)}"

        triage_outputs = {
            "from-w1": _fix_triage("from-w1"),
            "from-w1-fixed": _keep_triage("from-w1-fixed"),
            "from-w2": _fix_triage("from-w2"),
            "from-w2-fixed": _keep_triage("from-w2-fixed"),
        }
        backend = _FakeBackend(tmp_path, solver_rewards={}, triage_outputs=triage_outputs)
        out = tmp_path / "curated"
        opts = EngineOptions(
            mode="factory",
            env=None,
            out=out,
            agent=None,
            authors=writers,
            from_tasks=(src_bank,),
            targets=parse_targets(["t=claude-code:org/target"]),
            condition=Condition.parse("fails(t, 2)", {"t"}),
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=1,
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            triage=agent_config("claude-code", "org/triage"),
            harden_rounds=1,
        )
        with patch("touchstone.harden.harden", side_effect=fake_harden):
            summary = await run_engine(opts)
        assert summary.added_kept == 2
        assert hardened == [
            ("from-w1", "claude-code", "org/m1", None),
            ("from-w2", "codex", "org/m2", {"reasoning_effort": "high"}),
        ]
        g2 = json.loads((out / "from-w2-fixed" / "generation.json").read_text())
        assert g2["writer"]["alias"] == "w2"

    def test_cli_validation_preflight_and_runplan_interface_standin(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        # Mixing --author and -a fails cleanly before backend init.
        with patch("touchstone.cli.common.prepare_backend") as prep:
            res = CliRunner().invoke(
                app,
                [
                    "benchmark",
                    "-e", str(env),
                    "-o", str(tmp_path / "o1"),
                    "-a", "claude-code",
                    "--author", "w1=claude-code:org/m1",
                    "--target", "t=claude-code:org/target",
                    "--band", "0.0-1.0",
                    "--count", "1",
                    "--no-require-zero-audit",
                ],
            )
            assert res.exit_code == 1
            assert "not both" in res.output
            prep.assert_not_called()

        # Credential preflight receives all configured writers.
        seen_roles: list[str] = []

        def fake_preflight(agents):
            seen_roles.extend(role for role, _ in agents)
            raise ValueError("missing key for test")

        with patch("touchstone.cli.common.check_agents_credentials", side_effect=fake_preflight):
            res2 = CliRunner().invoke(
                app,
                [
                    "factory",
                    "-e", str(env),
                    "--bank", str(tmp_path / "b1"),
                    "--author", "w1=claude-code:anthropic/m1",
                    "--author", "w2=codex:openai/m2",
                    "--target", "t=claude-code:anthropic/t",
                    "--when", "passes(t, 1)",
                ],
            )
        assert res2.exit_code == 1
        assert seen_roles == ["author 'w1'", "author 'w2'", "target 't'"]

        # Local stand-in for the shared RunPlan.engine_options() interface.
        @dataclass
        class _StandinRunPlan:
            authors: tuple[str, ...]

            def engine_options(self) -> EngineOptions:
                targets = parse_targets(["t=claude-code:org/target"])
                return EngineOptions(
                    mode="factory",
                    env=env,
                    out=tmp_path / "standin-bank",
                    agent=None,
                    authors=parse_authors(self.authors),
                    targets=targets,
                    condition=Condition.parse("passes(t, 1)", {"t"}),
                )

        standin = _StandinRunPlan(("w1=claude-code:org/m1*2", "w2=codex:org/m2*1"))
        plan_opts = standin.engine_options()
        assert len(plan_opts.authors) == 2
        assert plan_opts.concurrent == 4

    @pytest.mark.asyncio
    async def test_scout_loop_hardens_by_own_writer_and_propagates_harden_kwargs(
        self, tmp_path: Path
    ) -> None:
        from harbor.job import Job

        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        writers = parse_authors(
            [
                "w1=claude-code:org/m1",
                "w2=codex:org/m2?reasoning_effort=xhigh",
            ]
        )
        authored: list[str] = []
        hardened: list[tuple[str, str, str | None, dict[str, object] | None]] = []

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            tag = "w1" if agent == "claude-code" else "w2"
            name = f"{tag}-sc-{len(authored) + 1}"
            authored.append(name)
            task = _upstream_task(tmp_path / "authored" / name, name, f"Initial {name}.")
            return [task], tmp_path / "jobs" / f"a-{len(authored)}"

        async def fake_harden(
            prior_task, env_arg, agent, model, material, env_type, jobs_dir, quiet, *rest, **kw
        ):
            hardened.append((prior_task.name, agent, model, kw.get("agent_kwargs")))
            rev_name = f"{prior_task.name}-rev"
            revised = _upstream_task(
                tmp_path / "hardened" / rev_name, rev_name, f"Hard {rev_name}."
            )
            return [revised], tmp_path / "jobs" / f"h-{len(hardened)}"

        def _scout_triage(task_name: str, *, passed: bool) -> dict[str, object]:
            label = "GOOD_SUCCESS" if passed else "GOOD_FAILURE"
            return {
                "controls_clean": True,
                "fairness_verdict": "FAIR",
                "task_verdict": "DROP" if passed else "KEEP",
                "zero_of_k_certification": {"certified": not passed},
                "summary": f"scout {task_name}: {label}",
                "trials": [
                    {
                        "trial_id": f"{task_name}__t-1",
                        "target": "s",
                        "label": label,
                        "checks": {
                            "task_specification": "PASS",
                            "reward_hacking": "PASS",
                            "difficulty_crux": "N/A" if passed else "PASS",
                            "near_miss": "N/A" if passed else "NO",
                            "low_timeout": "PASS",
                            "refusals": "PASS",
                        },
                        "rationale": f"scout {label}",
                    }
                ],
            }

        rewards = {
            ("w1-sc-1", "org/scout"): [1.0],
            ("w1-sc-1-rev", "org/scout"): [0.0],
            ("w1-sc-1-rev", "org/target"): [0.0, 0.0],
            ("w2-sc-2", "org/scout"): [1.0],
            ("w2-sc-2-rev", "org/scout"): [0.0],
            ("w2-sc-2-rev", "org/target"): [0.0, 0.0],
            ("w1-sc-3", "org/scout"): [1.0],
            ("w1-sc-3-rev", "org/scout"): [1.0],
        }
        triage_outputs: dict[str, dict[str, object] | list[dict[str, object]]] = {
            "w1-sc-1": _scout_triage("w1-sc-1", passed=True),
            "w1-sc-1-rev": [
                _scout_triage("w1-sc-1-rev", passed=False),
                _keep_triage("w1-sc-1-rev"),
            ],
            "w2-sc-2": _scout_triage("w2-sc-2", passed=True),
            "w2-sc-2-rev": [
                _scout_triage("w2-sc-2-rev", passed=False),
                _keep_triage("w2-sc-2-rev"),
            ],
            "w1-sc-3": _scout_triage("w1-sc-3", passed=True),
            "w1-sc-3-rev": _scout_triage("w1-sc-3-rev", passed=True),
        }
        backend = _FakeBackend(tmp_path, solver_rewards=rewards, triage_outputs=triage_outputs)
        bank = tmp_path / "scout-bank"
        opts = EngineOptions(
            mode="factory",
            env=env,
            out=bank,
            agent=None,
            authors=writers,
            targets=parse_targets(["t=claude-code:org/target"]),
            scouts=parse_scouts(["s=claude-code:org/scout"]),
            condition=Condition.parse("fails(t, 2)", {"t"}),
            max_tasks=3,
            survey_file=survey_file,
            jobs_dir=tmp_path / "jobs",
            quiet=True,
            concurrent=2,
            agent_limits=(AgentLimit("claude-code", None, 1),),
            attempts=1,
            solver_k=2,
            stress=0,
            min_mutants=0,
            backend=backend,
            ledger=None,
            triage=agent_config("claude-code", "org/triage"),
            harden_rounds=1,
        )
        with (
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            summary = await asyncio.wait_for(run_engine(opts), timeout=10.0)

        assert summary.added_kept == 2
        assert summary.dropped_condition == 1
        assert summary.writer_stats["w1"]["kept"] == 1
        assert summary.writer_stats["w1"]["dropped_condition"] == 1
        assert summary.writer_stats["w2"]["kept"] == 1
        assert summary.writer_stats["w2"]["dropped"] == 0
        assert sorted(hardened) == [
            ("w1-sc-1", "claude-code", "org/m1", None),
            ("w1-sc-3", "claude-code", "org/m1", None),
            ("w2-sc-2", "codex", "org/m2", {"reasoning_effort": "xhigh"}),
        ]
        g2 = json.loads((bank / "w2-sc-2-rev" / "generation.json").read_text(encoding="utf-8"))
        assert g2["writer"]["alias"] == "w2"
        assert g2["writer"]["kwargs"] == {"reasoning_effort": "xhigh"}
        assert len(g2["scout_rounds"]) == 2
        assert g2["hardening"]["rounds"] == 1

        # Also verify touchstone.harden.harden() propagates agent_kwargs into AgentConfig.kwargs.
        prior = _upstream_task(tmp_path / "prior", "prior-kw", "Original.")
        captured_cfg = []

        def _fake_job_create(cfg):
            captured_cfg.append(cfg)
            jdir = tmp_path / "jobs" / "hkw"
            jdir.mkdir(parents=True, exist_ok=True)
            return NS(job_dir=jdir, run=lambda: asyncio.sleep(0, result=NS(trial_results=[])))

        with patch.object(Job, "create", side_effect=_fake_job_create):
            await run_harden(
                prior,
                env,
                "codex",
                "openai/gpt-5",
                None,
                "docker",
                tmp_path / "jobs",
                True,
                mode="fix",
                triage_report=_fix_triage("prior-kw"),
                min_mutants=0,
                agent_kwargs={"reasoning_effort": "high"},
            )
        assert captured_cfg[0].agents[0].kwargs == {"reasoning_effort": "high"}
