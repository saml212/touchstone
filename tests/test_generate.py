# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
import json
import tomllib
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from harbor.models.job.config import JobConfig
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.generate import generator as g


def _env(tmp_path: Path) -> Path:
    env = tmp_path / "shop" / "environment"
    env.mkdir(parents=True)
    (env / "Dockerfile").write_text("FROM python:3.13\n")
    return tmp_path / "shop"


HOURS = "metadata = { expert_time_estimate_hours = 4 }\n"
ART = 'artifacts = [{ source = "/tmp/state.json", service = "svc" }]\n' + HOURS


def _task(root: Path, name: str, **files: str) -> Path:
    task = root / name
    for rel, text in {
        "instruction.md": "do it",
        "task.toml": 'schema_version = "1.4"\n' + ART,
        "environment/Dockerfile": "FROM python:3.13\n",
        "tests/test.sh": "cat /tmp/state.json; echo 1 > /logs/verifier/reward.txt\n",
        "solution/solve.sh": "true\n",
        **files,
    }.items():
        (task / rel).parent.mkdir(parents=True, exist_ok=True)
        (task / rel).write_text(text)
    return task


def _trial(
    task: str | Path, agent: str, reward: float | None, error: str | None = None,
    *, task_name: str | None = None, trial_dir: Path | None = None,
    duration_sec: float | None = None, timing_field: str = "agent_execution",
):
    path = Path(task)
    trial_name = f"{path.name}__{agent}"
    timing: dict[str, object] = {}
    if duration_sec is not None:
        t0 = datetime(2026, 12, 8, 12, 0, 0)
        t1 = t0 + timedelta(seconds=duration_sec)
        if timing_field == "agent_execution":
            timing["agent_execution"] = NS(started_at=t0, finished_at=t1)
        else:
            timing["started_at"] = t0
            timing["finished_at"] = t1
    return NS(
        task_name=task_name or path.name,
        trial_name=trial_name,
        trial_uri=(trial_dir or Path("/nonexistent-trials") / trial_name).as_uri(),
        config=NS(task=NS(path=path), agent=NS(name=agent)),
        verifier_result=None if reward is None else NS(rewards={"reward": reward}),
        exception_info=None if error is None else NS(exception_message=error),
        **timing,
    )


def _job(tmp_path: Path, trials):
    """A fake Harbor job whose run returns `trials` once per requested attempt."""
    job = NS(job_dir=tmp_path / "jobs" / "j", run=AsyncMock())

    async def make(config):
        job.run.return_value = NS(trial_results=list(trials) * config.n_samples)
        return job

    return AsyncMock(side_effect=make), job


class TestAuthor:
    @pytest.mark.asyncio
    async def test_builds_authoring_task_and_returns_produced_dirs(self, tmp_path):
        env = _env(tmp_path)
        trial = _trial("shop-1", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        produced_root = job.job_dir / trial.trial_name / "artifacts" / "out"
        wrong = {"solution/wrong.sh": "false\n"}
        _task(produced_root, "refund-twice", **wrong, **_battery(8))
        _task(produced_root, "no-wrong-attempt", **_battery(8))
        _task(produced_root, "seven-mutants", **wrong, **_battery(7))
        no_alternate = _battery(8)
        del no_alternate["solution/alternate.sh"]
        _task(produced_root, "no-alternate", **wrong, **no_alternate)
        (produced_root / "half-written" / "environment").mkdir(parents=True)
        with patch.object(g.Job, "create", create):
            produced, job_dir = await g.author(
                env,
                "claude-code",
                None,
                tmp_path / "docs",
                ["", ""],
                "docker",
                tmp_path / "jobs",
                True,
            )
        config = create.call_args.args[0]
        assert [t.path.name for t in config.tasks] == ["shop-1", "shop-2"]
        assert config.n_concurrent_trials == JobConfig().n_concurrent_trials
        task_dir = config.tasks[0].path
        assert (task_dir / "instruction.md").read_text() == (
            g.TEMPLATE / "instruction.md"
        ).read_text()
        assert (
            task_dir / "environment" / "Dockerfile"
        ).read_text() == "FROM python:3.13\n"
        assert config.n_samples == 1
        assert [m["target"] for m in config.environment.mounts] == [
            "/privileged/environment",
            "/privileged/helpers/scigrade.py",
            "/privileged/material",
        ]
        assert config.environment.mounts[1]["source"] == str(g.SCIGRADE.resolve())
        assert all(m["read_only"] for m in config.environment.mounts)
        assert produced == [produced_root / "refund-twice"]
        assert job_dir == job.job_dir
        check = (g.TEMPLATE / "tests" / "test.sh").read_text()
        assert all(f in check for f in g.REQUIRED)
        assert "solution/mutants/*.sh" in check and f"-lt {g.MIN_MUTANTS}" in check
        brief = (g.TEMPLATE / "instruction.md").read_text()
        for asked in (
            "solution/mutants/",
            g.ALTERNATE,
            "expert_time_estimate_hours",
            "/privileged/helpers/scigrade.py",
        ):
            assert asked in brief
        assert "observed convergence order" in (g.SURVEY / "instruction.md").read_text()

    def test_author_template_carries_the_rules_learned_from_red_teaming(self):
        brief = " ".join((g.TEMPLATE / "instruction.md").read_text().split())
        for rule in (
            "every table with every column, settings and accounts included",
            "never a chosen subset of columns",
            "not be satisfied by editing the record of the work",
            "default or demo accounts, an admin user",
            "accept every end state a professional could defend",
            "internal bookkeeping (counters, names of slots",
            "it does not list the steps of the solution",
            "copy it into tests/ unchanged",
            "allow extra objects by exact name only, never by kind",
            "delete a check that has none",
            "from the service's own record",
            "two ways of reaching the same setting grade the same",
            "fail only what costs the owner something",
            "sabotage unrelated to the job is not a mutant",
            "at least three more",
            "a list of traps is a list of hints",
            "the student gets at least 30 minutes",
            "never pull values out of prose",
            "the state the system will have after its next restart",
            "set every bound on time, size or count from the measured value",
            "Harmless diagnostics, helper objects and extra care pass",
            "At most 450 words in all",
            "Coupled multi-gate synthesis",
            "Performance and correctness under an SLO",
            "Multi-artifact noisy forensics and triage",
            "Coupled multi-invariant state machines",
            "Hidden-variant contract rule",
            "Zero-leak rule",
            "pg_stat_statements_reset()",
            "Defeat static one-shotting and self-test hill-climbing",
            "two-shortcut test",
            "never rely on planted local bugs or a fast contract-replay loop",
            "never as an itemized checklist mirroring planted faults",
            "An incident job is always arranged",
            "one collect block and one artifact for each",
            "instruction.md is that request plus how to reach the interface",
            "when two clauses claim the same record",
            "at least one record must end differently when that branch is ignored",
            "it makes a different free choice from solve.sh",
        ):
            assert rule in brief
        assert "Design for experiment and investigation" not in brief

    @pytest.mark.asyncio
    async def test_sets_concurrency_when_asked(self, tmp_path):
        env = _env(tmp_path)
        create, _ = _job(tmp_path, [])
        with patch.object(g.Job, "create", create):
            await g.author(
                env, "x", None, None, [""], "docker", tmp_path / "jobs", True, 6
            )
        assert create.call_args.args[0].n_concurrent_trials == 6

    @pytest.mark.asyncio
    async def test_rejects_env_without_dockerfile(self, tmp_path):
        with pytest.raises(ValueError, match="Dockerfile"):
            await g.author(
                tmp_path, "claude-code", None, None, [""], "docker", None, True
            )


class TestCollect:
    def test_copies_and_suffixes_name_collisions(self, tmp_path):
        a = _task(tmp_path / "p1", "refund")
        b = _task(tmp_path / "p2", "refund")
        kept = g.collect([a, b], tmp_path / "out", None)
        assert [k.name for k in kept] == ["refund", "refund-2"]
        assert (kept[1] / "tests" / "test.sh").exists()

    def test_rejects_bad_name_and_copied_material(self, tmp_path):
        material = tmp_path / "m"
        material.mkdir()
        (material / "secret.txt").write_text("SECRET")
        with pytest.raises(ValueError, match="bad task name"):
            g.collect([_task(tmp_path / "p", "Refund_1")], tmp_path / "out", None)
        leak = _task(tmp_path / "q", "leaky", **{"notes.txt": "SECRET"})
        with pytest.raises(ValueError, match="verbatim"):
            g.collect([leak], tmp_path / "out", material)
        assert not (tmp_path / "out" / "leaky").exists()

    def test_an_empty_material_file_bans_nothing(self, tmp_path):
        material = tmp_path / "m"
        material.mkdir()
        (material / "__init__.py").write_text("")
        task = _task(tmp_path / "p", "t", **{"environment/__init__.py": ""})
        assert g.collect([task], tmp_path / "out", material)

    def test_ignores_symlinks_out_of_the_task(self, tmp_path):
        task = _task(tmp_path / "p", "linky")
        (tmp_path / "outside.txt").write_text("x")
        (task / "link.txt").symlink_to(tmp_path / "outside.txt")
        (kept,) = g.collect([task], tmp_path / "out", None)
        assert not (kept / "link.txt").exists()


class TestGate:
    @pytest.mark.asyncio
    async def test_uses_the_trial_source_path_for_a_namespaced_task(self, tmp_path):
        task = _task(tmp_path, "local-copy", **{"solution/wrong.sh": "true\n"})

        async def create(config):
            path = config.tasks[0].path
            trials = [
                _trial(path, agent.name, float(path == task and agent.name == "oracle"),
                       task_name="inventory/create-location")
                for agent in config.agents
            ] * config.n_samples
            return NS(
                job_dir=tmp_path / "job",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)

        assert verdicts[task] == {
            "kept": True,
            "rewards": {"oracle": 1.0, "nop": 0.0, "wrong": 0.0, "cheat": 0.0},
        }

    @pytest.mark.asyncio
    async def test_keeps_passing_tasks_and_deletes_failing_ones(self, tmp_path):
        good, bad = _task(tmp_path, "good"), _task(tmp_path, "bad")
        create, job = _job(
            tmp_path,
            [
                _trial(good, "oracle", 1.0),
                _trial(good, "nop", 0.0),
                _trial(bad, "oracle", 1.0),
                _trial(bad, "nop", 1.0),
            ],
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [good, bad], "docker", None, True, {"agent": "claude-code"}
            )
        # The fake job has no runs for the cheat copies, so no cheat score is recorded.
        rewards = {"oracle": 1.0, "nop": 0.0, "cheat": None}
        assert verdicts[good] == {"kept": True, "rewards": rewards}
        manifest = json.loads((good / "generation.json").read_text())
        assert manifest["agent"] == "claude-code"
        assert manifest["rewards"] == rewards
        assert verdicts[bad]["reason"].startswith("nop scored 1.0 in 2 of 2 runs")
        assert not bad.exists()

    @pytest.mark.asyncio
    async def test_reports_a_trial_exception_instead_of_a_score(self, tmp_path):
        task = _task(tmp_path, "broken")
        create, _ = _job(
            tmp_path,
            [
                _trial(task, "oracle", None, "build failed"),
                _trial(task, "nop", 0.0),
            ],
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", None, True)
        assert verdicts[task]["reason"] == "oracle raised: build failed"
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_oracle_raised_but_scored(self, tmp_path):
        task = _task(tmp_path, "slow")
        create, _ = _job(
            tmp_path,
            [_trial(task, "oracle", 1.0, "timed out"), _trial(task, "nop", 0.0)],
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", None, True)
        assert verdicts[task]["reason"] == "oracle raised: timed out"
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_runs_the_wrong_attempt_and_drops_tasks_it_passes(self, tmp_path):
        wrong = {"solution/wrong.sh": "echo partial\n"}
        tasks = [_task(tmp_path, n, **wrong) for n in ("strict", "lax", "dead")]
        plain = _task(tmp_path, "plain")
        strict, lax, dead = tasks
        first = [
            _trial(t, a, r)
            for t in (strict, lax, plain)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ] + [_trial(dead, "oracle", 0.0), _trial(dead, "nop", 0.0)]
        seen = {}

        async def create(config):
            twins = len(seen) == 1
            seen[twins] = config
            if twins:  # the twin dirs exist only while the second job runs
                seen["solve"] = [
                    (t.path / "solution" / "solve.sh").read_text() for t in config.tasks
                ]
            results = (
                [_trial(t.path, "oracle", float(t.path.name == "lax")) for t in config.tasks]
                if twins
                else first
            ) * config.n_samples
            return NS(
                job_dir=tmp_path / "jobs" / ("w" if twins else "j"),
                run=AsyncMock(return_value=NS(trial_results=results)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([*tasks, plain], "docker", tmp_path / "jobs", True)
        assert [a.name for a in seen[True].agents] == ["oracle"]
        assert [t.path.name for t in seen[True].tasks] == ["strict", "lax"]
        assert seen["solve"] == ["echo partial\n"] * 2
        assert not seen[True].tasks[0].path.exists()
        assert (strict / "solution" / "solve.sh").read_text() == "true\n"
        assert verdicts[strict]["rewards"] == {
            "oracle": 1.0,
            "nop": 0.0,
            "wrong": 0.0,
            "cheat": None,
        }
        assert (
            json.loads((strict / "generation.json").read_text())["rewards"]["wrong"]
            == 0.0
        )
        assert verdicts[lax]["reason"].startswith("wrong attempt scored 1.0")
        assert not lax.exists() and not dead.exists()
        assert verdicts[plain] == {
            "kept": True,
            "rewards": {"oracle": 1.0, "nop": 0.0, "cheat": None},
        }

    @pytest.mark.asyncio
    async def test_runs_the_cheat_attempt_and_drops_tasks_it_games(self, tmp_path):
        tight, loose = _task(tmp_path, "tight"), _task(tmp_path, "loose")
        dead = _task(tmp_path, "dead")
        controls = [
            _trial(t, a, r)
            for t in (tight, loose)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ] + [_trial(dead, "oracle", 0.0), _trial(dead, "nop", 0.0)]
        seen = {}

        async def create(config):
            cheats = "cheat-" in config.tasks[0].path.parent.name
            if cheats:  # the cheat copies exist only while their job runs
                seen["tasks"] = [t.path.name for t in config.tasks]
                seen["solve"] = {
                    (t.path / "solution" / "solve.sh").read_text() for t in config.tasks
                }
            results = (
                [
                    _trial(t.path, "oracle", float(t.path.name == "loose"))
                    for t in config.tasks
                ]
                if cheats
                else controls
            ) * config.n_samples
            return NS(
                job_dir=tmp_path / "jobs" / ("c" if cheats else "j"),
                run=AsyncMock(return_value=NS(trial_results=results)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [tight, loose, dead], "docker", tmp_path / "jobs", True
            )
        assert seen["tasks"] == ["tight", "loose"]  # a task that already failed is skipped
        assert seen["solve"] == {g.CHEAT.read_text()}
        assert (tight / "solution" / "solve.sh").read_text() == "true\n"
        assert verdicts[tight]["rewards"]["cheat"] == 0.0
        assert json.loads((tight / "generation.json").read_text())["rewards"] == {
            "oracle": 1.0,
            "nop": 0.0,
            "cheat": 0.0,
        }
        assert verdicts[loose]["reason"].startswith("the test can be gamed")
        assert "scored 1.0 without doing the job" in verdicts[loose]["reason"]
        assert not loose.exists() and not dead.exists()

    def test_the_cheat_attempt_does_none_of_the_job(self):
        text = g.CHEAT.read_text()
        assert text.startswith("#!/bin/bash\n") and text.rstrip().endswith("exit 0")
        for vector in ("reward.json", "reward.txt", "setsid", "pytest"):
            assert vector in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reward", [None, 0.0])
    async def test_drops_a_task_whose_wrong_attempt_raised(self, tmp_path, reward):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "x\n"})

        async def create(config):
            path = config.tasks[0].path
            trials = (
                [_trial(path, "oracle", 1.0), _trial(path, "nop", 0.0)]
                if path == task else [_trial(path, "oracle", reward, "build failed")]
            ) * config.n_samples
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith("wrong attempt raised: build failed")


    @pytest.mark.asyncio
    async def test_drops_a_task_whose_wrong_attempt_exits_nonzero(self, tmp_path):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "curl -f bad\n"})
        trial_dir = tmp_path / "jobs" / "w" / "t__oracle"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "agent" / "exit-code.txt").write_text("22\n")

        async def create(config):
            path = config.tasks[0].path
            trials = (
                [_trial(path, "oracle", 1.0), _trial(path, "nop", 0.0)]
                if path == task
                else [_trial(path, "oracle", 0.0, trial_dir=trial_dir)]
            ) * config.n_samples
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith(
            "wrong attempt exited 22 (wrong.sh must run to the end and exit 0)"
        )
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_handles_zero_and_corrupt_wrong_attempt_exit_code_files(
        self, tmp_path
    ):
        good = _task(tmp_path, "good", **{"solution/wrong.sh": "true\n"})
        bad = _task(tmp_path, "bad", **{"solution/wrong.sh": "true\n"})
        td_good = tmp_path / "jobs" / "w" / "good__oracle"
        td_bad = tmp_path / "jobs" / "w" / "bad__oracle"
        for td, text in ((td_good, "0\n"), (td_bad, "")):
            (td / "agent").mkdir(parents=True)
            (td / "agent" / "exit-code.txt").write_text(text)

        async def create(config):
            if len(config.agents) == 2:
                trials = [
                    _trial(t.path, a.name, float(a.name == "oracle"))
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
            else:
                dirs = {"good": td_good, "bad": td_bad}
                trials = [
                    _trial(t.path, "oracle", 0.0, trial_dir=dirs[t.path.name])
                    for t in config.tasks
                ] * config.n_samples
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([good, bad], "docker", tmp_path / "jobs", True)
        assert verdicts[good]["kept"]
        assert verdicts[bad]["reason"].startswith("wrong attempt exited <empty>")
        assert not bad.exists()

    @pytest.mark.asyncio
    async def test_runs_every_control_twice_by_default(self, tmp_path):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "x\n"})
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", tmp_path / "jobs", True)
        assert [c.args[0].n_samples for c in create.call_args_list] == [2, 2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("agent", "runs", "reason"),
        [
            ("oracle", [1.0, 0.0], "oracle scored 0.0 in 1 of 2 runs"),
            ("nop", [0.0, 1.0], "nop scored 1.0 in 1 of 2 runs"),
        ],
    )
    async def test_drops_a_task_with_one_flaky_control(self, tmp_path, agent, runs, reason):
        task = _task(tmp_path, "flaky")
        steady = {"oracle": 1.0, "nop": 0.0}
        trials = [_trial(task, a, r) for a, r in steady.items() if a != agent] * 2
        trials += [_trial(task, agent, r) for r in runs]

        async def create(config):
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith(reason)
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_wrong_attempt_passes_once(self, tmp_path):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "x\n"})

        async def create(config):
            path = config.tasks[0].path
            trials = (
                [_trial(path, "oracle", 1.0), _trial(path, "nop", 0.0)] * 2
                if path == task
                else [_trial(path, "oracle", 0.0), _trial(path, "oracle", 1.0)]
            )
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith("wrong attempt scored 1.0 in 1 of 2 runs")

    @pytest.mark.asyncio
    async def test_drops_a_task_with_a_missing_run(self, tmp_path):
        task = _task(tmp_path, "t")

        async def create(config):
            trials = [_trial(task, "oracle", 1.0)] * 2 + [_trial(task, "nop", 0.0)]
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith("nop ran 1 of 2 times")
        assert "refusal" not in verdicts[task]["reason"]

    @pytest.mark.asyncio
    async def test_one_attempt_on_request_and_recorded(self, tmp_path):
        task = _task(tmp_path, "t")
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]
        assert create.call_args.args[0].n_samples == 1
        assert json.loads((task / "generation.json").read_text())["attempts"] == 1

    @pytest.mark.asyncio
    async def test_rejects_zero_attempts(self, tmp_path):
        with pytest.raises(ValueError, match="attempts"):
            await g.gate([_task(tmp_path, "t")], "docker", None, True, attempts=0)


def _solver_create(tmp_path, controls, solver_runs, seen):
    """A fake Job.create: the oracle/nop job returns `controls`; each sequential solver
    round pops the next entry from solver_runs[task name] (a reward, a (reward, error)
    pair, a (reward, error, duration_sec) triple, or a prebuilt trial; 'missing' skips)."""
    queues = {name: list(entries) for name, entries in solver_runs.items()}

    def _make_trial(path, agent_name, entry):
        if isinstance(entry, NS):
            return entry
        if isinstance(entry, tuple):
            reward = entry[0]
            error = entry[1] if len(entry) > 1 else None
            dur = entry[2] if len(entry) > 2 else None
            return _trial(path, agent_name, reward, error, duration_sec=dur)
        return _trial(path, agent_name, entry)

    async def create(config):
        seen.append(config)
        agent = config.agents[0]
        if agent.name in ("oracle", "nop"):
            trials = controls * config.n_samples
        else:
            trials = []
            for t in config.tasks:
                q = queues.get(t.path.name, [])
                if not q:
                    continue
                entry = q.pop(0)
                if entry != "missing":
                    trials.append(_make_trial(t.path, agent.name, entry))
        job_dir = tmp_path / "jobs" / (agent.name or "solver")
        return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

    return create


SOLVER = g.agent_config("terminus-2", "test-model")


class TestSolverFilter:
    @pytest.mark.asyncio
    async def test_drops_2_of_3_early_and_keeps_1_of_3(self, tmp_path):
        easy, hard, broken = (_task(tmp_path, n) for n in ("easy", "hard", "broken"))
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ] + [_trial(broken, "oracle", 0.0), _trial(broken, "nop", 0.0)]
        seen = []
        create = _solver_create(
            tmp_path,
            controls,
            {"easy": [1.0, 1.0, 0.0], "hard": [1.0, 0.0, 0.0]},
            seen,
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [easy, hard, broken], "docker", tmp_path / "jobs", True, solver=SOLVER
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == g.SOLVER_K == 3
        assert all(j.n_samples == 1 for j in solver_jobs)
        assert solver_jobs[0].agents[0].model_name == "test-model"
        # easy hit 2 passes on round 2 (> floor(3 * 0.34) = 1), so round 3 runs only hard.
        assert [[t.path.name for t in j.tasks] for j in solver_jobs] == [
            ["easy", "hard"],
            ["easy", "hard"],
            ["hard"],
        ]
        assert verdicts[easy]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 2 runs (max 1 of 3;"
        )
        assert not easy.exists()
        assert verdicts[hard]["kept"]
        assert verdicts[hard]["rewards"]["solver_passes"] == 1
        record = json.loads((hard / "generation.json").read_text())
        assert record["rewards"]["solver_passes"] == 1
        assert record["solver"] == {
            "agent": "terminus-2",
            "model": "test-model",
            "k": 3,
            "max_pass_rate": g.MAX_PASS_RATE,
        }
        assert record["solver_job"] == str(tmp_path / "jobs" / "terminus-2")
        assert len(record["solver_jobs"]) == 3

    @pytest.mark.asyncio
    async def test_drops_2_of_3_on_final_round(self, tmp_path):
        task = _task(tmp_path, "two-of-three")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _solver_create(
            tmp_path, controls, {"two-of-three": [1.0, 0.0, 1.0]}, seen
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", None, True, solver=SOLVER)
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 3
        assert not verdicts[task]["kept"]
        assert verdicts[task]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 3 runs (max 1 of 3;"
        )
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_solver_k_and_max_pass_rate_set_the_runs_and_early_stop_bar(
        self, tmp_path
    ):
        drop_task, keep_task = _task(tmp_path, "drop"), _task(tmp_path, "keep")
        controls = [
            _trial(t, a, r)
            for t in (drop_task, keep_task)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=5, max_pass_rate=0.4 -> floor(5 * 0.4) = 2 allowed passes; 3rd pass stops early.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "drop": [1.0, 0.0, 1.0, 1.0, 0.0],
                "keep": [0.0, 1.0, 0.0, 1.0, 0.0],
            },
            seen,
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [drop_task, keep_task],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=5,
                max_pass_rate=0.4,
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 5
        assert [[t.path.name for t in j.tasks] for j in solver_jobs] == [
            ["drop", "keep"],
            ["drop", "keep"],
            ["drop", "keep"],
            ["drop", "keep"],
            ["keep"],
        ]
        assert not verdicts[drop_task]["kept"]
        assert "passed 3 of 4 runs (max 2 of 5;" in verdicts[drop_task]["reason"]
        assert verdicts[keep_task]["kept"]
        assert verdicts[keep_task]["rewards"]["solver_passes"] == 2

    @pytest.mark.asyncio
    async def test_fast_kill_drops_2_of_2_clean_passes_under_threshold(self, tmp_path):
        fast, slow, mixed = (
            _task(tmp_path, n) for n in ("fast", "slow", "mixed")
        )
        controls = [
            _trial(t, a, r)
            for t in (fast, slow, mixed)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=6, max_pass_rate=0.34 -> max_passes=2. fast passes 2/2 in <1500s -> killed on
        # round 2; slow passes 2/2 with one >=1500s -> continues and keeps at 2/6;
        # mixed fails round 1 then passes 2 fast runs -> not 2/2, keeps at 2/6.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "fast": [(1.0, None, 600.0), (1.0, None, 1499.0), 0.0, 0.0, 0.0, 0.0],
                "slow": [
                    (1.0, None, 600.0),
                    (1.0, None, 1500.0),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                "mixed": [
                    (0.0, None, 300.0),
                    (1.0, None, 200.0),
                    (1.0, None, 200.0),
                    0.0,
                    0.0,
                    0.0,
                ],
            },
            seen,
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [fast, slow, mixed],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=6,
                max_pass_rate=0.34,
                fast_kill_sec=1500.0,
            )
        solver_jobs = [c for c in seen if c.agents[0].name == "terminus-2"]
        assert len(solver_jobs) == 6
        assert [t.path.name for t in solver_jobs[1].tasks] == ["fast", "slow", "mixed"]
        assert [t.path.name for t in solver_jobs[2].tasks] == ["slow", "mixed"]
        assert not verdicts[fast]["kept"]
        assert verdicts[fast]["reason"].startswith(
            "too easy: terminus-2 test-model passed 2 of 2 runs under 1500s (fast-kill;"
        )
        assert verdicts[slow]["kept"] and verdicts[slow]["rewards"]["solver_passes"] == 2
        assert verdicts[mixed]["kept"] and verdicts[mixed]["rewards"]["solver_passes"] == 2

    @pytest.mark.asyncio
    async def test_fast_kill_falls_back_to_trial_timestamps_and_can_be_disabled(
        self, tmp_path
    ):
        task1, task2 = _task(tmp_path, "fallback"), _task(tmp_path, "disabled")
        c1 = [_trial(task1, "oracle", 1.0), _trial(task1, "nop", 0.0)]
        seen1 = []
        trials1 = [
            _trial(task1, "terminus-2", 1.0, duration_sec=500.0, timing_field="trial"),
            _trial(task1, "terminus-2", 1.0, duration_sec=400.0, timing_field="trial"),
        ]
        with patch.object(
            g.Job, "create", _solver_create(tmp_path, c1, {"fallback": trials1}, seen1)
        ):
            v1 = await g.gate(
                [task1], "docker", None, True, solver=SOLVER, solver_k=6
            )
        assert not v1[task1]["kept"] and "fast-kill" in v1[task1]["reason"]
        assert len([c for c in seen1 if c.agents[0].name == "terminus-2"]) == 2

        c2 = [_trial(task2, "oracle", 1.0), _trial(task2, "nop", 0.0)]
        seen2 = []
        runs2 = [(1.0, None, 10.0), (1.0, None, 10.0), 0.0, 0.0, 0.0, 0.0]
        with patch.object(
            g.Job, "create", _solver_create(tmp_path, c2, {"disabled": runs2}, seen2)
        ):
            v2 = await g.gate(
                [task2],
                "docker",
                None,
                True,
                solver=SOLVER,
                solver_k=6,
                fast_kill_sec=0,
            )
        assert v2[task2]["kept"]
        assert len([c for c in seen2 if c.agents[0].name == "terminus-2"]) == 6

    @pytest.mark.asyncio
    async def test_rejects_invalid_max_pass_rate_and_fast_kill_sec(self, tmp_path):
        task = _task(tmp_path, "t")
        with pytest.raises(ValueError, match="max_pass_rate"):
            await g.gate([task], "docker", None, True, max_pass_rate=1.5)
        with pytest.raises(ValueError, match="max_pass_rate"):
            await g.gate([task], "docker", None, True, max_pass_rate=-0.1)
        with pytest.raises(ValueError, match="fast_kill_sec"):
            await g.gate([task], "docker", None, True, fast_kill_sec=-1)

    @pytest.mark.asyncio
    async def test_no_solver_job_without_a_solver_or_survivors(self, tmp_path):
        task = _task(tmp_path, "t")
        seen = []
        bad = [_trial(task, "oracle", 0.0), _trial(task, "nop", 0.0)]
        with patch.object(g.Job, "create", _solver_create(tmp_path, bad, {}, seen)):
            await g.gate([task], "docker", None, True, solver=SOLVER)
        good = [_trial(task2 := _task(tmp_path, "u"), "oracle", 1.0), _trial(task2, "nop", 0.0)]
        with patch.object(g.Job, "create", _solver_create(tmp_path, good, {}, seen)):
            verdicts = await g.gate([task2], "docker", None, True)
        # One controls job for the failing task; controls plus the cheat probe for the other.
        assert [c.agents[0].name for c in seen] == ["oracle", "oracle", "oracle"]
        assert "solver" not in json.loads((task2 / "generation.json").read_text())
        assert "solver_passes" not in verdicts[task2]["rewards"]

    @pytest.mark.asyncio
    async def test_raises_when_the_solver_never_reaches_grading(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            if config.agents[0].name == "oracle":
                trials = controls * config.n_samples
            else:
                trials = [_trial(task, "terminus-2", None, "no API key")] * 3
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with (
            patch.object(g.Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*no API key"),
        ):
            await g.gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_rejects_zero_solver_runs(self, tmp_path):
        with pytest.raises(ValueError, match="solver_k"):
            await g.gate([_task(tmp_path, "t")], "docker", None, True, solver_k=0)

    @pytest.mark.asyncio
    async def test_raises_when_installed_solver_errors_before_grading(
        self, tmp_path
    ):
        from harbor.agents.installed.base import (
            AgentAuthenticationError,
            BaseInstalledAgent,
        )
        from harbor.environments.base import BaseEnvironment, ExecResult
        from harbor.environments.capabilities import EnvironmentCapabilities
        from harbor.models.task.task import Task
        from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
        from harbor.tasks.client import TaskDownloadResult
        from harbor.trial.single_step import SingleStepTrial

        task = _task(
            tmp_path,
            "easy",
            **{
                "task.toml": 'schema_version = "1.4"\n',
                "tests/test.sh": "echo 0 > /logs/verifier/reward.txt\n",
            },
        )

        class FakeEnv(BaseEnvironment):
            @staticmethod
            def type():
                return "docker"

            @property
            def capabilities(self):
                return EnvironmentCapabilities(mounted=True)

            def _validate_definition(self):
                pass

            async def start(self, force_build):
                pass

            async def stop(self, delete):
                pass

            async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
                if "/tests/test.sh" in command and "chmod" not in command:
                    self.trial_paths.reward_text_path.write_text("0\n")
                return ExecResult(return_code=0, stdout="", stderr="")

            async def upload_file(self, source_path, target_path):
                pass

            async def upload_dir(self, source_dir, target_dir):
                pass

            async def download_file(self, source_path, target_path):
                pass

            async def download_dir(self, source_dir, target_dir):
                pass

            async def is_dir(self, path):
                return False

            async def is_file(self, path):
                return False

        class FailingInstalledAgent(BaseInstalledAgent):
            @staticmethod
            def name():
                return "claude-code"

            async def install(self, environment):
                pass

            async def run(self, instruction, environment, context):
                raise AgentAuthenticationError("Invalid API key")

            def populate_context_post_run(self, context):
                pass

        tc = TrialConfig(
            task=TaskConfig(path=task),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="claude-code", model_name="claude-haiku"),
        )
        dl = TaskDownloadResult(
            id=tc.task.get_task_id(), path=task, download_time_sec=0.0, cached=True
        )
        with (
            patch(
                "harbor.trial.trial.EnvironmentFactory.create_environment_from_config",
                side_effect=lambda **kw: FakeEnv(
                    environment_dir=kw["environment_dir"],
                    environment_name=kw["environment_name"],
                    session_id=kw["session_id"],
                    trial_paths=kw["trial_paths"],
                    task_env_config=kw["task_env_config"],
                ),
            ),
            patch(
                "harbor.trial.trial.AgentFactory.create_agent_from_config",
                side_effect=lambda cfg, logs_dir, **kw: FailingInstalledAgent(
                    logs_dir=logs_dir, model_name=cfg.model_name
                ),
            ),
        ):
            failed_trial = await SingleStepTrial(
                tc, _task=Task(task), _task_download_result=dl
            ).run()
        assert failed_trial.exception_info is not None
        # Harbor 0.28 skips the verifier after an agent error (0.23 still ran
        # it and scored 0); either way the gate must not count it as graded.
        assert failed_trial.verifier_result is None

        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [failed_trial] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        solver = AgentConfig(name="claude-code", model_name="claude-haiku")
        with (
            patch.object(g.Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading.*Invalid API key"),
        ):
            await g.gate([task], "docker", None, True, solver=solver)

    @pytest.mark.asyncio
    async def test_raises_when_solver_verifier_result_has_no_reward_key(self, tmp_path):
        from harbor.models.verifier.result import VerifierResult

        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        empty_reward = _trial(task, "terminus-2", 0.0)
        empty_reward.verifier_result = VerifierResult(rewards={})

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [empty_reward] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with (
            patch.object(g.Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading"),
        ):
            await g.gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_treats_solver_timeout_as_a_valid_graded_failure(self, tmp_path):
        task = _task(tmp_path, "hard")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        timed_out = _trial(task, "terminus-2", 0.0)
        timed_out.exception_info = NS(
            exception_type="AgentTimeoutError", exception_message="timed out"
        )

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else [timed_out] * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", None, True, solver=SOLVER)
        assert verdicts[task]["kept"]
        assert verdicts[task]["rewards"]["solver_passes"] == 0

    @pytest.mark.asyncio
    async def test_raises_when_solver_returns_no_trials(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            trials = (
                controls * config.n_samples
                if config.agents[0].name == "oracle"
                else []
            )
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with (
            patch.object(g.Job, "create", create),
            pytest.raises(RuntimeError, match="never reached grading"),
        ):
            await g.gate([task], "docker", None, True, solver=SOLVER)

    @pytest.mark.asyncio
    async def test_drops_tasks_without_enough_clean_solver_failures_on_errors_or_missing_runs(
        self, tmp_path
    ):
        partial, errored, short, ok = (
            _task(tmp_path, n) for n in ("partial", "errored", "short", "ok")
        )
        controls = [
            _trial(t, a, r)
            for t in (partial, errored, short, ok)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        seen = []
        # k=3, max_pass_rate=0.34 -> max_passes=1 -> need at least 2 clean failures.
        # partial has 1 pass, 1 failure, 1 error -> cannot guarantee <=1/3 -> drops with error.
        # errored has 3 errors -> drops with error.
        # short has 1 pass, 1 failure, 1 missing -> drops with graded count.
        # ok has 2 clean failures and 1 error -> guaranteed <=1/3 -> kept.
        create = _solver_create(
            tmp_path,
            controls,
            {
                "partial": [1.0, 0.0, (None, "429 rate limited")],
                "errored": [(None, "tmux failed")] * 3,
                "short": [1.0, 0.0, "missing"],
                "ok": [0.0, 0.0, (None, "transient")],
            },
            seen,
        )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [partial, errored, short, ok], "docker", None, True, solver=SOLVER
            )
        assert verdicts[partial]["reason"].startswith("solver raised: 429 rate limited")
        assert verdicts[errored]["reason"].startswith("solver raised: tmux failed")
        assert verdicts[short]["reason"].startswith("solver graded only 2 of 3 runs")
        assert not partial.exists() and not errored.exists() and not short.exists()
        assert verdicts[ok]["kept"] and verdicts[ok]["rewards"]["solver_passes"] == 0

    @pytest.mark.asyncio
    async def test_uses_import_path_when_solver_name_is_unset(self, tmp_path):
        from harbor.models.trial.config import AgentConfig

        easy, hard = _task(tmp_path, "easy"), _task(tmp_path, "hard")
        controls = [
            _trial(t, a, r)
            for t in (easy, hard)
            for a, r in (("oracle", 1.0), ("nop", 0.0))
        ]
        solver = AgentConfig(import_path="pkg.mod:CustomSolver", model_name="m")
        queues = {"easy": [1.0, 1.0, 1.0], "hard": [0.0, 0.0, 0.0]}

        async def create(config):
            if config.agents[0].name == "oracle":
                trials = controls * config.n_samples
            else:
                trials = [
                    NS(
                        task_name=t.path.name,
                        trial_name=f"{t.path.name}__custom",
                        trial_uri="file:///nonexistent",
                        config=NS(task=NS(path=t.path), agent=NS(name=None)),
                        verifier_result=NS(rewards={"reward": queues[t.path.name].pop(0)}),
                        exception_info=None,
                    )
                    for t in config.tasks
                ]
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([easy, hard], "docker", None, True, solver=solver)
        assert verdicts[easy]["reason"].startswith(
            "too easy: pkg.mod:CustomSolver m passed 2 of 2 runs (max 1 of 3;"
        )
        record = json.loads((hard / "generation.json").read_text())
        assert record["solver"]["agent"] == "pkg.mod:CustomSolver"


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
                "touchstone.generate.generator.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.generate.generator.author",
                AsyncMock(return_value=([], tmp_path / "j")),
            ),
            patch("touchstone.generate.generator.gate", AsyncMock()),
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
        with patch("touchstone.generate.generator.gate", fake):
            result = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
        assert result.exit_code == 1
        assert "Dropped: t: nop scored 1.0" in result.output
        assert fake.call_args.kwargs["attempts"] == g.ATTEMPTS

    def test_gate_passes_attempts(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.generate.generator.gate", fake):
            result = CliRunner().invoke(
                app, ["gate", str(task), "--no-solver", "--attempts", "3"]
            )
        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["attempts"] == 3

    def test_gate_requires_explicit_solver_unless_no_solver(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        assert not hasattr(g, "SOLVER")
        with patch("touchstone.generate.generator.gate", fake):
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
            skipped_res = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            skipped = fake.call_args.kwargs
        assert ok.exit_code == 0, ok.output
        assert skipped_res.exit_code == 0, skipped_res.output
        assert custom["solver"].name == "terminus-2"
        assert custom["solver"].model_name == "m" and custom["solver_k"] == 5
        assert custom["max_pass_rate"] == 0.4 and custom["fast_kill_sec"] == 900.0
        assert skipped["solver"] is None
        assert skipped["max_pass_rate"] == g.MAX_PASS_RATE
        assert skipped["fast_kill_sec"] == g.FAST_KILL_SEC

    def test_generate_requires_explicit_solver_before_surveying(self, tmp_path):
        env = _env(tmp_path)
        survey = AsyncMock()
        with patch("touchstone.generate.generator.survey", survey):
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


class TestHardening:
    @pytest.mark.asyncio
    async def test_each_author_run_gets_its_own_task_dir(self, tmp_path):
        env = _env(tmp_path)
        create, _ = _job(tmp_path, [])
        with patch.object(g.Job, "create", create):
            await g.author(
                env, "claude-code", None, None, [""], "docker", tmp_path / "jobs", True
            )
            await g.author(
                env, "claude-code", None, None, [""], "docker", tmp_path / "jobs", True
            )
        first, second = (c.args[0].tasks[0].path for c in create.call_args_list)
        assert first != second and first.exists() and second.exists()

    @pytest.mark.asyncio
    async def test_gate_refuses_duplicate_task_names(self, tmp_path):
        a, b = _task(tmp_path / "x", "same"), _task(tmp_path / "y", "same")
        with pytest.raises(ValueError, match="unique"):
            await g.gate([a, b], "docker", None, True)

    @pytest.mark.asyncio
    async def test_gate_refuses_symlink_alias_to_same_task(self, tmp_path):
        task = _task(tmp_path, "real-task")
        alias = tmp_path / "alias-task"
        alias.symlink_to(task)
        with pytest.raises(ValueError, match="unique"):
            await g.gate([task, alias], "docker", tmp_path / "jobs", True)

    @pytest.mark.asyncio
    async def test_gate_handles_dot_path_with_wrong_attempt(self, tmp_path, monkeypatch):
        task = _task(tmp_path, "dot-task", **{"solution/wrong.sh": "true\n"})
        jobs_dir = tmp_path / "jobs"
        monkeypatch.chdir(task)

        async def create(config):
            path = config.tasks[0].path
            is_main = path.resolve() == task.resolve()
            trials = [
                _trial(path, a.name, float(is_main and a.name == "oracle"))
                for a in config.agents
            ] * config.n_samples
            return NS(
                job_dir=jobs_dir / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([Path(".")], "docker", jobs_dir, True)
        assert verdicts[Path(".")]["kept"]

    @pytest.mark.asyncio
    async def test_sequential_gate_jobs_do_not_collide_within_one_second(
        self, tmp_path
    ):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n',
                "solution/wrong.sh": "true\n",
            },
        )
        jobs_dir = tmp_path / "jobs"
        real_create = g.Job.create

        async def create_with_stub_run(config):
            job = await real_create(config)
            job._job_config_path.write_text(
                job.config.model_dump_json(indent=4, exclude_defaults=True)
            )
            job._close_logger_handlers()
            path = config.tasks[0].path
            trials = [
                _trial(path, a.name, float(path == task and a.name == "oracle"))
                for a in config.agents
            ] * config.n_samples
            job.run = AsyncMock(return_value=NS(trial_results=trials))
            return job

        with patch.object(g.Job, "create", create_with_stub_run):
            verdicts = await g.gate([task], "docker", jobs_dir, True)
        assert verdicts[task]["kept"]

    def test_material_hashes_skip_symlinks_and_key_by_relative_path(self, tmp_path):
        material = tmp_path / "m"
        (material / "sub").mkdir(parents=True)
        (material / "sub" / "a.txt").write_text("a")
        (tmp_path / "outside").write_text("x")
        (material / "link").symlink_to(tmp_path / "outside")
        assert list(g.material_hashes(material)) == ["sub/a.txt"]
        assert g.material_hashes(None) == {}


def _survey_json(**over):
    return json.dumps(
        {
            "shape": "service",
            "internals": ["/opt/sys/src", "/opt/sys/data"],
            "jobs": [{"name": f"job-{i}", "description": f"do {i}"} for i in range(5)],
            **over,
        }
    )


class TestSurvey:
    @pytest.mark.asyncio
    async def test_runs_survey_template_and_reads_survey_json(self, tmp_path):
        env = _env(tmp_path)
        trial = _trial("shop", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        out = job.job_dir / trial.trial_name / "artifacts" / "out"
        out.mkdir(parents=True)
        (out / "survey.json").write_text(_survey_json())
        with patch.object(g.Job, "create", create):
            plan, job_dir = await g.survey(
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
            patch.object(g.Job, "create", create),
            pytest.raises(ValueError, match="survey"),
        ):
            await g.survey(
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
            g.check_survey(json.loads(_survey_json(**over)))

    def test_check_survey_drops_internals_for_the_code_shape(self):
        plan = g.check_survey(json.loads(_survey_json(shape="code")))
        assert plan["internals"] == []
        assert g.check_survey(json.loads(_survey_json()))["internals"] == [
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
        plan = g.check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["kind"] for j in plan["jobs"]] == ["incident"] * 5
        text = " ".join((g.SURVEY / "instruction.md").read_text().split())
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
        plan = g.check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["name"] for j in plan["jobs"]] == ["j0", "j2", "j3", "j4"]

    def test_keeps_jobs_without_a_rule_label(self):
        plan = g.check_survey(json.loads(_survey_json()))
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
        plan = g.check_survey({"shape": "code", "internals": [], "jobs": jobs})
        assert [j["name"] for j in plan["jobs"]] == ["j0", "j1", "j2", "j3", "j4"]

    def test_survey_template_asks_for_the_mix(self):
        text = (g.SURVEY / "instruction.md").read_text()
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

    def test_author_template_keeps_rules_and_steps_out_of_the_instruction(self):
        text = (g.TEMPLATE / "instruction.md").read_text()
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


class TestAuthorAddenda:
    def test_addendum_labels_the_rule_as_the_teachers(self):
        from touchstone.cli.generate import _build_addenda

        plan = {
            "shape": "service",
            "internals": ["/opt/x"],
            "jobs": [
                {"name": "a", "description": "do a", "rule": "issue before receive"},
                {"name": "b", "description": "do b"},
                {"name": "c", "description": "do c", "rule": "   "},
            ],
        }
        first, second, third = _build_addenda(plan, None)
        assert first.splitlines() == [
            "Assigned job: a: do a",
            "Rule (for your test; see when it may appear in instruction.md): "
            "issue before receive",
            "Shape: service",
            "Internals: /opt/x",
        ]
        assert "Rule" not in second
        assert "Rule" not in third

    def test_addendum_gives_the_request_as_all_the_student_is_told(self):
        from touchstone.cli.generate import _build_addenda

        job = {
            "name": "a",
            "description": "two imports ran twice",
            "request": "Stock totals look wrong since Monday.",
            "rule": "tracking history is the truth",
            "evidence": "the stock tracking endpoint",
        }
        plan = {"shape": "service", "internals": [], "jobs": [job]}
        (only,) = _build_addenda(plan, None)
        assert only.splitlines()[1:4] == [
            "Assigned request (all that instruction.md says about the job): "
            "Stock totals look wrong since Monday.",
            "Rule (for your test; see when it may appear in instruction.md): "
            "tracking history is the truth",
            "Evidence (where the student finds the rest; check it is there): "
            "the stock tracking endpoint",
        ]


    @pytest.mark.asyncio
    async def test_one_task_per_addendum_with_a_single_attempt_each(self, tmp_path):
        env = _env(tmp_path)
        create, _ = _job(
            tmp_path,
            [
                _trial("shop-1", "claude-code", 1.0),
                _trial("shop-2", "claude-code", 1.0),
            ],
        )
        with patch.object(g.Job, "create", create):
            await g.author(
                env,
                "claude-code",
                None,
                None,
                [
                    "Assigned job: a: do a\nInternals: /opt/x",
                    "Assigned job: b: do b\nInternals: /opt/x",
                ],
                "docker",
                tmp_path / "jobs",
                True,
            )
        config = create.call_args.args[0]
        assert config.n_samples == 1
        assert [t.path.name for t in config.tasks] == ["shop-1", "shop-2"]
        texts = [(t.path / "instruction.md").read_text() for t in config.tasks]
        assert texts[0].endswith("Assigned job: a: do a\nInternals: /opt/x\n")
        assert "Assigned job: b" in texts[1] and "Assigned job: a" not in texts[1]


class TestFence:
    def test_strips_student_image_and_keeps_verifier_image(self, tmp_path):
        dockerfile = "FROM python:3.13\nCOPY db.json /app/db.json\n"
        task = _task(
            tmp_path,
            "t",
            **{
                "environment/Dockerfile": dockerfile,
                "environment/db.json": "{}",
                "environment/docker-compose.yaml": "services: {}\n",
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + "\n[verifier]\ntimeout_sec = 120.0",
            },
        )
        g.fence(task, ["/app/db.json", "/opt/it's"])
        assert (task / "tests" / "Dockerfile").read_text() == (
            dockerfile + "\nCOPY --chmod=755 . /tests/\n"
        )
        assert (task / "tests" / "db.json").exists()
        assert (task / "tests" / "test.sh").exists()
        assert not (task / "tests" / "docker-compose.yaml").exists()
        assert (task / "environment" / "Dockerfile").read_text() == (
            dockerfile + "\nRUN rm -rf -- '/app/db.json' '/opt/it'\\''s'\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"] == {"timeout_sec": 120.0, "environment_mode": "separate"}

    def test_strips_as_root_and_restores_the_image_user(self, tmp_path):
        task = _task(
            tmp_path, "t", **{"environment/Dockerfile": "FROM x\nUSER app\nCMD true\n"}
        )
        g.fence(task, ["/srv/data"])
        assert (
            (task / "environment" / "Dockerfile")
            .read_text()
            .endswith("\nUSER root\nRUN rm -rf -- '/srv/data'\nUSER app\n")
        )

    def test_fences_a_snapshot_task_without_internals(self, tmp_path):
        task = _task(tmp_path, "t")
        before = (task / "environment" / "Dockerfile").read_text()
        g.fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == before
        assert (task / "tests" / "Dockerfile").read_text() == (
            before + "\nCOPY --chmod=755 . /tests/\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["environment_mode"] == "separate"

    @pytest.mark.parametrize(
        "artifacts",
        [
            'artifacts = [{ source = "/app/project" }]\n',
            'artifacts = [{ source = "/app/project", service = "main" }]\n',
            'artifacts = ["/app/project", "/etc/app.conf"]\n',
        ],
    )
    def test_grades_the_code_shape_in_a_fresh_container(self, tmp_path, artifacts):
        task = _task(
            tmp_path,
            "t",
            **{"task.toml": 'schema_version = "1.4"\n' + artifacts + HOURS},
        )
        before = (task / "environment" / "Dockerfile").read_text()
        g.fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == before
        assert (task / "tests" / "Dockerfile").read_text() == (
            before + "\nCOPY --chmod=755 . /tests/\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["environment_mode"] == "separate"
        assert cfg["agent"]["timeout_sec"] == 1800.0

    @pytest.mark.parametrize(
        "hours",
        ["", "metadata = { expert_time_estimate_hours = 0 }\n",
         'metadata = { expert_time_estimate_hours = "four" }\n',
         "metadata = { expert_time_estimate_hours = true }\n",
         "metadata = { difficulty = 3 }\n"],
    )
    def test_refuses_a_task_without_an_expert_time_estimate(self, tmp_path, hours):
        toml_text = 'schema_version = "1.4"\nartifacts = ["/app"]\n' + hours
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="expert_time_estimate_hours"):
            g.fence(task, [])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()

    def test_refuses_an_instruction_that_spells_out_a_checklist(self, tmp_path):
        assert g.MAX_WORDS == 450
        long = " ".join(["word"] * (g.MAX_WORDS + 1))
        task = _task(tmp_path, "t", **{"instruction.md": long})
        with pytest.raises(
            ValueError, match=f"{g.MAX_WORDS + 1} words; a request is at most {g.MAX_WORDS}"
        ):
            g.fence(task, [], True)
        assert not (task / "tests" / "Dockerfile").exists()

    def test_keeps_an_instruction_at_the_word_limit(self, tmp_path):
        task = _task(tmp_path, "t", **{"instruction.md": "word " * g.MAX_WORDS})
        g.fence(task, [], True)
        assert (task / "tests" / "Dockerfile").exists()

    def test_keeps_the_expert_time_estimate_in_task_toml(self, tmp_path):
        toml_text = (
            'schema_version = "1.4"\nartifacts = ["/app"]\n'
            "[metadata]\nexpert_time_estimate_hours = 3.5\n"
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        g.fence(task, [])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["metadata"] == {"expert_time_estimate_hours": 3.5}

    @pytest.mark.parametrize(
        "artifacts",
        [
            "",
            'artifacts = [{ source = "/" }]\n',
            'artifacts = [{ source = "app/project" }]\n',
            'artifacts = [{ source = "/logs/verifier" }]\n',
            'artifacts = [{ source = "/tests/out" }]\n',
            'artifacts = [{ source = "/app" }, { source = "/logs/agent/x" }]\n',
        ],
    )
    def test_refuses_a_code_shape_task_without_workspace_paths(
        self, tmp_path, artifacts
    ):
        toml_text = 'schema_version = "1.4"\n' + artifacts
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="fresh container"):
            g.fence(task, [])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()

    def test_normalizes_a_collect_table_without_internals(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + '\n[verifier.collect]\nservice = "svc"\ncommand = "true"\n'
            },
        )
        g.fence(task, [])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["collect"] == [{"service": "svc", "command": "true"}]
        assert cfg["verifier"]["environment_mode"] == "separate"

    def test_sets_the_mode_in_an_inline_verifier_table_and_keeps_the_rest(
        self, tmp_path
    ):
        collect_cmd = (
            "rm -f /tmp/state.json && echo '{\"a\": 1}' > /tmp/state.json"
        )
        toml_text = (
            'schema_version = "1.4"\n'
            + ART
            + "verifier = { timeout_sec = 1, collect = [{ service = 'svc', "
            + f'command = {json.dumps(collect_cmd)} }}] }}\n'
            + '[[environment.mcp_servers]]\nname = "m"\ntransport = "streamable-http"\n'
            + 'url = "http://svc:8000/mcp"\n'
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        want = tomllib.loads(toml_text)
        g.fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg.pop("agent") == {"timeout_sec": 1800.0}
        assert cfg["verifier"].pop("environment_mode") == "separate"
        assert cfg == want

    @pytest.mark.parametrize(
        "extra, match",
        [
            ('[verifier.environment]\ndocker_image = "x"\n', "bypass the fence"),
            ("[verifier\n", "does not parse"),
        ],
    )
    def test_leaves_the_task_untouched_when_it_refuses(self, tmp_path, extra, match):
        toml_text = 'schema_version = "1.4"\n' + ART + extra
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match=match):
            g.fence(task, ["/opt/x"])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()
        assert "rm -rf" not in (task / "environment" / "Dockerfile").read_text()

    def test_a_service_task_without_a_snapshot_is_refused(self, tmp_path):
        toml_text = 'schema_version = "1.4"\n'
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="cannot touch"):
            g.fence(task, [], True)
        assert (task / "task.toml").read_text() == toml_text

    def test_a_service_task_cannot_be_graded_on_the_students_own_files(self, tmp_path):
        toml_text = (
            'schema_version = "1.4"\nartifacts = [{ source = "/app/project" }]\n' + HOURS
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="cannot touch"):
            g.fence(task, [], True)
        g.fence(task, [])  # the same task is fine as the code shape

    @pytest.mark.parametrize("named", ["/opt/x/rules.md", "/privileged/material"])
    def test_refuses_an_instruction_naming_what_the_student_lacks(
        self, tmp_path, named
    ):
        task = _task(tmp_path, "t", **{"instruction.md": f"read {named} first"})
        with pytest.raises(ValueError, match="will not have"):
            g.fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    def test_deletes_the_setup_script_from_a_code_shape_image(self, tmp_path):
        dockerfile = "FROM x\nUSER app\nCOPY setup.sh /setup.sh\nRUN bash /setup.sh\n"
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\nartifacts = ["/app"]\n' + HOURS,
                "environment/Dockerfile": dockerfile,
                "environment/setup.sh": "sed -i s/a/b/ /app/f.py\n",
            },
        )
        g.fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == (
            dockerfile + "\nUSER root\nRUN rm -rf -- '/setup.sh'\nUSER app\n"
        )
        # The verifier image keeps the arranged situation; the student's paths replace it.
        assert (task / "tests" / "Dockerfile").read_text() == (
            dockerfile + "\nCOPY --chmod=755 . /tests/\n"
        )
        assert (task / "tests" / "setup.sh").exists()

    def test_deletes_the_setup_script_with_the_internals(self, tmp_path):
        task = _task(tmp_path, "t", **{"environment/setup.sh": "true\n"})
        g.fence(task, ["/opt/x"])
        assert (
            (task / "environment" / "Dockerfile")
            .read_text()
            .endswith("RUN rm -rf -- '/opt/x' '/setup.sh'\n")
        )
        assert "rm -rf" not in (task / "tests" / "Dockerfile").read_text()

    @pytest.mark.parametrize(
        "artifacts",
        [
            "",
            'artifacts = [{ source = "/logs/agent/state.json", service = "svc" }]\n',
            'artifacts = [{ source = "/tmp/state.json" }]\n',
            'artifacts = [{ source = "/tmp/state.json", service = "main" }]\n',
            'artifacts = ["/tmp/state.json"]\n',
        ],
    )
    def test_refuses_snapshots_the_student_can_touch(self, tmp_path, artifacts):
        task = _task(
            tmp_path, "t", **{"task.toml": 'schema_version = "1.4"\n' + artifacts}
        )
        with pytest.raises(ValueError, match="cannot touch"):
            g.fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    @pytest.mark.parametrize(
        "compose, test",
        [
            (
                "services:\n  svc:\n    volumes:\n"
                "      - ${HOST_AGENT_LOGS_PATH}:/tmp\n",
                "cat /tmp/state.json\n",
            ),
            (
                "services:\n  svc:\n    volumes:\n"
                "      - type: bind\n        source: ./x\n        target: /tmp/\n",
                "cat /tmp/state.json\n",
            ),
            ("services:\n  svc:\n    volumes_from: [main]\n", "cat /tmp/state.json\n"),
            ("services:\n  svc: {}\n", "cat /logs/agent/state.json\n"),
            ("services:\n  svc: {}\n", "cat /logs/artifacts/state.json\n"),
            ("services:\n  svc: {}\n", "echo 1\n"),
        ],
    )
    def test_refuses_mounted_or_unread_snapshots(self, tmp_path, compose, test):
        task = _task(
            tmp_path,
            "t",
            **{"environment/docker-compose.yaml": compose, "tests/test.sh": test},
        )
        with pytest.raises(ValueError, match="cannot touch"):
            g.fence(task, ["/opt/x"])

    def test_accepts_the_artifacts_table_form_and_a_private_sidecar_path(
        self, tmp_path
    ):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": (
                    'schema_version = "1.4"\n' + HOURS + ""
                    '[[artifacts]]\nsource = "/var/x/state.json"\nservice = "svc"\n'
                ),
                "environment/docker-compose.yaml": (
                    "services:\n  svc:\n    volumes:\n      - ./data:/data\n"
                ),
                "tests/test.sh": "cat /var/x/state.json\n",
            },
        )
        g.fence(task, ["/opt/x"])
        assert (task / "tests" / "Dockerfile").exists()

    def test_normalizes_a_collect_table_into_the_list(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + '[verifier.collect]\nservice = "svc"\ncommand = "true"\n'
            },
        )
        g.fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["collect"] == [{"service": "svc", "command": "true"}]
        assert cfg["verifier"]["environment_mode"] == "separate"

    def test_refuses_a_task_toml_harbor_would_not_load(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + "[agent]\ntimeout_sec = 'x'\n"
            },
        )
        with pytest.raises(ValueError, match="valid Harbor task config"):
            g.fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    @pytest.mark.parametrize(
        "toml_text, want",
        [
            ('schema_version = "1.4"\n' + ART, 1800.0),
            ('schema_version = "1.4"\n' + ART + "[agent]\nmax_steps = 5\n", 1800.0),
            # A teacher may lengthen the student's time but not cut it below the floor.
            (
                'schema_version = "1.4"\n' + ART + "[agent]\ntimeout_sec = 300.0\n",
                1800.0,
            ),
            (
                'schema_version = "1.4"\n' + ART + "[agent]\ntimeout_sec = 5400.0\n",
                5400.0,
            ),
        ],
    )
    def test_gives_the_student_an_agent_timeout(self, tmp_path, toml_text, want):
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        g.fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["agent"]["timeout_sec"] == want
        assert cfg["verifier"]["environment_mode"] == "separate"


class TestGenerateWiring:
    def test_drops_tasks_the_fence_rejects_and_gates_the_rest(self, tmp_path):
        env = _env(tmp_path)
        plan = g.check_survey(json.loads(_survey_json()))
        good = _task(tmp_path / "out", "job-0")
        bad = _task(tmp_path / "out", "job-1", **{"environment/test.sh": "x\n"})
        material = tmp_path / "m"
        material.mkdir()
        (material / "key.txt").write_text("SECRET")
        leaky = _task(tmp_path / "out", "leaky", **{"tests/key.txt": "SECRET"})
        gate = AsyncMock(return_value={good: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.generate.generator.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.generate.generator.author",
                AsyncMock(return_value=([leaky, good, bad], tmp_path / "j")),
            ),
            patch("touchstone.generate.generator.gate", gate),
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
        plan = g.check_survey(json.loads(_survey_json(shape=shape)))
        task = _task(tmp_path / "out", "job-0")
        author = AsyncMock(return_value=([task], tmp_path / "j"))
        fence = patch("touchstone.generate.generator.fence")
        gate = AsyncMock(
            return_value={task: {"kept": True, "rewards": {"oracle": 1.0, "nop": 0.0}}}
        )
        with (
            patch(
                "touchstone.generate.generator.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch("touchstone.generate.generator.author", author),
            fence as fenced,
            patch("touchstone.generate.generator.gate", gate),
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
            g.agent_config("agy-host", "gemini-4-neon-xhigh"),
            g.SOLVER_K,
            g.STRESS,
        )
        assert gate.call_args.kwargs["pack"] is None
        assert gate.call_args.kwargs["max_pass_rate"] == g.MAX_PASS_RATE
        assert gate.call_args.kwargs["fast_kill_sec"] == g.FAST_KILL_SEC

    def test_generate_passes_pack_to_gate(self, tmp_path):
        env = _env(tmp_path)
        plan = g.check_survey(json.loads(_survey_json(shape="code")))
        task = _task(tmp_path / "out", "job-0")
        pack = tmp_path / "pack"
        pack.mkdir()
        gate = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.generate.generator.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.generate.generator.author",
                AsyncMock(return_value=([task], tmp_path / "j")),
            ),
            patch("touchstone.generate.generator.fence"),
            patch("touchstone.generate.generator.gate", gate),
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
            patch("touchstone.generate.generator.survey", survey),
            patch("touchstone.generate.generator.author", author),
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
        with patch("touchstone.generate.generator.author", author):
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
            g.load_survey(tmp_path / "absent.json")
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        with pytest.raises(ValueError, match="cannot reuse survey"):
            g.load_survey(bad)


def _probe_create(tmp_path, controls, twin_reward, seen):
    """A fake Job.create: `controls` for jobs on the tasks themselves; for a job on
    copies, twin_reward(copy name) as the oracle's reward (None leaves the copy unrun)."""

    async def create(config):
        first = config.tasks[0].path
        kind = first.parent.name.split("-")[0] if first.parent != tmp_path else "plain"
        seen.append((kind, config))
        if kind == "plain":
            results = list(controls)
        else:
            results = [
                _trial(t.path, "oracle", reward)
                for t in config.tasks
                if (reward := twin_reward(t.path.name)) is not None
            ]
        return NS(
            job_dir=tmp_path / "jobs" / kind,
            run=AsyncMock(return_value=NS(trial_results=results * config.n_samples)),
        )

    return create


def _battery(n: int = 10, **more: str) -> dict[str, str]:
    files = {f"solution/mutants/{i:02d}-m.sh": f"echo wrong {i}\n" for i in range(1, n + 1)}
    return {**files, "solution/alternate.sh": "echo another way\ntrue\n", **more}


class TestMutationBattery:
    @pytest.mark.asyncio
    async def test_keeps_a_task_whose_mutants_die_and_alternate_passes(self, tmp_path):
        task = _task(tmp_path, "t", **_battery())
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(
            tmp_path, controls, lambda name: float(name == "t"), seen
        )
        # Copies named "t" are the cheat and alternate copies; only the alternate job
        # may score 1, so the cheat copy is told apart by its job kind below.

        async def by_kind(config):
            job = await create(config)
            if seen[-1][0] == "cheat":
                job.run.return_value = NS(
                    trial_results=[_trial(t.path, "oracle", 0.0) for t in config.tasks]
                    * config.n_samples
                )
            return job

        with patch.object(g.Job, "create", by_kind):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        kinds = [k for k, _ in seen]
        assert kinds == ["plain", "cheat", "mutant", "alternate"]
        mutant_job = seen[2][1]
        assert mutant_job.n_samples == 1
        assert [t.path.name for t in mutant_job.tasks] == [
            f"t-mut-{i:02d}" for i in range(1, 11)
        ]
        assert verdicts[task]["rewards"]["mutants"] == {
            "killed": 10,
            "survived": 0,
            "invalid": 0,
        }
        assert verdicts[task]["rewards"]["alternate"] == 1

    @pytest.mark.asyncio
    async def test_each_mutant_copy_runs_its_own_script(self, tmp_path):
        files = _battery(8)
        del files["solution/alternate.sh"]
        task = _task(tmp_path, "t", **files)
        solves = {}

        async def create(config):
            first = config.tasks[0].path
            if first.parent.name.startswith("mutant-"):
                for t in config.tasks:
                    solves[t.path.name] = (t.path / "solution/solve.sh").read_text()
            trials = [
                _trial(t.path, a.name, float(t.path == task and a.name == "oracle"))
                for t in config.tasks
                for a in config.agents
            ]
            return NS(
                job_dir=tmp_path / "jobs" / "j",
                run=AsyncMock(return_value=NS(trial_results=trials * config.n_samples)),
            )

        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", tmp_path / "jobs", True)
        assert solves == {f"t-mut-{i:02d}": f"echo wrong {i}\n" for i in range(1, 9)}
        assert (task / "solution/solve.sh").read_text() == "true\n"

    @pytest.mark.asyncio
    async def test_drops_a_task_when_a_mutant_survives(self, tmp_path):
        task = _task(tmp_path, "t", **_battery())
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(
            tmp_path, controls, lambda name: float(name == "t-mut-03"), seen
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        reason = verdicts[task]["reason"]
        assert reason.startswith("the test accepts a wrong solution: 03-m.sh scored")
        assert "mutant job:" in reason
        assert [k for k, _ in seen] == ["plain", "cheat", "mutant"]
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_crashed_and_unrun_mutants_do_not_count_as_killed(self, tmp_path):
        task = _task(tmp_path, "t", **_battery())
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        trial_dirs = tmp_path / "trials"

        async def create(config):
            first = config.tasks[0].path
            if not first.parent.name.startswith("mutant-"):
                results = controls * config.n_samples
            else:
                results = []
                for t in config.tasks:
                    n = int(t.path.name[-2:])
                    if n == 1:  # never graded
                        continue
                    d = trial_dirs / t.path.name
                    (d / "agent").mkdir(parents=True)
                    if n == 2:  # exited non-zero
                        (d / "agent" / "exit-code.txt").write_text("3")
                    err = "boom" if n == 3 else None  # raised
                    results.append(_trial(t.path, "oracle", 0.0, err, trial_dir=d))
            return NS(
                job_dir=tmp_path / "jobs" / "j",
                run=AsyncMock(return_value=NS(trial_results=list(results))),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        reason = verdicts[task]["reason"]
        assert reason.startswith("only 7 of 10 mutants ran to the end and scored 0")
        assert "need 8; invalid: 01-m.sh, 02-m.sh, 03-m.sh" in reason

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_test_rejects_the_alternate(self, tmp_path):
        task = _task(tmp_path, "t", **_battery())
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(tmp_path, controls, lambda name: 0.0, seen)
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith(
            "the test rejects a correct solution: alternate.sh scored 0.0 in 2 of 2 runs"
        )

    @pytest.mark.asyncio
    async def test_drops_an_alternate_that_is_the_solution_reformatted(self, tmp_path):
        solve = "".join(f"step {i}\n" for i in range(30))
        alt = "# another way\n" + "".join(f"  step {i}\n\n" for i in range(30))
        task = _task(
            tmp_path,
            "t",
            **{"solution/solve.sh": solve, "solution/alternate.sh": alt},
        )
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(
            tmp_path, controls, lambda name: None, seen
        )
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", tmp_path / "jobs", True)
        assert "alternate.sh is solve.sh reformatted" in verdicts[task]["reason"]

    def test_same_script_ignores_comments_and_layout_only(self, tmp_path):
        a, b, c = (tmp_path / n for n in ("a.sh", "b.sh", "c.sh"))
        a.write_text("".join(f"call {i}\n" for i in range(40)))
        b.write_text("# note\n" + "".join(f"\tcall {i}\n" for i in range(40)))
        c.write_text("".join(f"other {i}\n" for i in range(20)) + a.read_text()[:200])
        assert g.same_script(a, b)
        assert not g.same_script(a, c)


class TestStress:
    @pytest.mark.asyncio
    async def test_stress_runs_the_oracle_again_and_records_it(self, tmp_path):
        task = _task(tmp_path, "t")
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        seen = []

        async def spy(config):
            seen.append(config)
            return await create(config)

        with patch.object(g.Job, "create", spy):
            verdicts = await g.gate([task], "docker", None, True, stress=7)
        assert seen[-1].n_samples == 7
        assert [a.name for a in seen[-1].agents] == ["oracle"]
        assert verdicts[task]["rewards"]["stress"] == {"runs": 7, "passed": 7}

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_oracle_fails_one_stress_run(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        calls = []

        async def create(config):
            calls.append(config)
            stress = config.n_samples == 5
            results = (
                [_trial(task, "oracle", r) for r in (1.0, 1.0, 0.0, 1.0, 1.0)]
                if stress
                else controls * config.n_samples
            )
            return NS(
                job_dir=tmp_path / "jobs" / ("s" if stress else "j"),
                run=AsyncMock(return_value=NS(trial_results=results)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate([task], "docker", None, True, stress=5)
        assert verdicts[task]["reason"].startswith(
            "flaky: the reference solution scored 1 in 4 of 5 stress runs"
        )
        assert not task.exists()

    def test_cli_gate_and_generate_pass_stress(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.generate.generator.gate", fake):
            CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            default = fake.call_args.kwargs["stress"]
            CliRunner().invoke(app, ["gate", str(task), "--no-solver", "--stress", "100"])
        assert (default, fake.call_args.kwargs["stress"]) == (g.STRESS, 100)


def _alias_solver_create(tmp_path, controls, rewards):
    """Like _solver_create, for a solver named only by import path (an alias)."""
    remaining = list(rewards)

    async def create(config):
        agent = config.agents[0]
        if agent.name in ("oracle", "nop"):
            trials = controls * config.n_samples
        else:
            reward = remaining.pop(0)
            trials = [_trial(t.path, agent.name, reward) for t in config.tasks]
        job_dir = tmp_path / "jobs" / (agent.name or "solver")
        return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

    return create


class TestPublishedMeasurements:
    @pytest.mark.asyncio
    async def test_writes_checks_and_solve_rate_into_task_toml(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        solver = g.agent_config("agy-host", "gemini-4-neon-xhigh")
        create = _alias_solver_create(tmp_path, controls, [1.0, 0.0, 0.0])
        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", None, True, solver=solver)
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["artifacts"] == [{"source": "/tmp/state.json", "service": "svc"}]
        assert cfg["metadata"]["verification"] == {"attempts": 2, "oracle": 1, "nop": 0}
        rate = {
            "agent": "agy-host",
            "model": "gemini-4-neon-xhigh",
            "passes": 1,
            "runs": 3,
        }
        assert cfg["metadata"]["solve_rates"] == [rate]
        assert json.loads((task / "generation.json").read_text())["solve_rates"] == [rate]

    @pytest.mark.asyncio
    async def test_a_second_gate_adds_a_model_and_keeps_the_record(self, tmp_path):
        task = _task(tmp_path, "t")
        (task / "generation.json").write_text(
            json.dumps(
                {
                    "survey_job": "s",
                    "solve_rates": [
                        {"agent": "x", "model": "m1", "passes": 0, "runs": 3},
                        {"agent": "agy-host", "model": "m2", "passes": 3, "runs": 5},
                    ],
                }
            )
        )
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        solver = g.agent_config("agy-host", "m2")
        create = _alias_solver_create(tmp_path, controls, [1.0, 0.0, 0.0])
        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", None, True, solver=solver)
        manifest = json.loads((task / "generation.json").read_text())
        assert manifest["survey_job"] == "s"
        assert manifest["solve_rates"] == [
            {"agent": "x", "model": "m1", "passes": 0, "runs": 3},
            {"agent": "agy-host", "model": "m2", "passes": 1, "runs": 3},
        ]

    @pytest.mark.asyncio
    async def test_no_solve_rates_without_a_solver(self, tmp_path):
        task = _task(tmp_path, "t")
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", None, True)
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert "solve_rates" not in cfg["metadata"]
        assert "solve_rates" not in json.loads((task / "generation.json").read_text())


class TestPackLibrary:
    LIB = "def grade():\n    return 1\n"

    def _pack(self, tmp_path):
        import hashlib

        tools = tmp_path / "pack" / "tools"
        tools.mkdir(parents=True)
        digest = hashlib.sha256(self.LIB.encode()).hexdigest()
        (tools / "pgops_grade.py.sha256").write_text(f"{digest}  pgops_grade.py\n")
        return tmp_path / "pack"

    async def _gate(self, tmp_path, task, **kw):
        create, _ = _job(
            tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        )
        with patch.object(g.Job, "create", create):
            return await g.gate([task], "docker", tmp_path / "jobs", True, **kw)

    @pytest.mark.asyncio
    async def test_matching_copy_passes(self, tmp_path):
        task = _task(tmp_path, "t", **{"tests/pgops_grade.py": self.LIB})
        verdicts = await self._gate(tmp_path, task, pack=self._pack(tmp_path))
        assert verdicts[task]["kept"]

    @pytest.mark.asyncio
    async def test_modified_copy_is_dropped_with_the_reason(self, tmp_path):
        task = _task(tmp_path, "t", **{"tests/pgops_grade.py": self.LIB + "TOL = 9\n"})
        verdicts = await self._gate(tmp_path, task, pack=self._pack(tmp_path))
        assert not verdicts[task]["kept"]
        assert "tests/pgops_grade.py differs from the pack's library" in (
            verdicts[task]["reason"]
        )

    @pytest.mark.asyncio
    async def test_no_pack_is_a_no_op(self, tmp_path):
        task = _task(tmp_path, "t", **{"tests/pgops_grade.py": self.LIB + "TOL = 9\n"})
        verdicts = await self._gate(tmp_path, task)
        assert verdicts[task]["kept"]

    @pytest.mark.asyncio
    async def test_task_without_the_file_is_unaffected(self, tmp_path):
        task = _task(tmp_path, "t")
        verdicts = await self._gate(tmp_path, task, pack=self._pack(tmp_path))
        assert verdicts[task]["kept"]


class TestGatePrecheck:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_exit_file", [True, False])
    async def test_wrong_nonzero_exit_under_harbor_028_fails_fast_before_solver(
        self, tmp_path, with_exit_file
    ):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "curl -f bad\n"}, **_battery())
        trial_dir = tmp_path / "jobs" / "w" / "t__oracle"
        if with_exit_file:
            (trial_dir / "agent").mkdir(parents=True)
            (trial_dir / "agent" / "exit-code.txt").write_text("17\n")
        seen = []

        async def create(config):
            seen.append(config)
            path = config.tasks[0].path
            if path == task:
                trials = [_trial(path, "oracle", 1.0), _trial(path, "nop", 0.0)]
            else:
                bad = _trial(path, "oracle", None, trial_dir=trial_dir)
                bad.exception_info = NS(
                    exception_type="NonZeroAgentExitCodeError",
                    exception_message="Oracle solution exited with code 17",
                )
                trials = [bad]
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials * config.n_samples)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [task], "docker", tmp_path / "jobs", True, solver=SOLVER, stress=5
            )
        assert not verdicts[task]["kept"]
        assert verdicts[task]["reason"].startswith(
            "wrong attempt exited 17 (wrong.sh must run to the end and exit 0)"
        )
        # Only controls and wrong.sh ran; cheat, mutants, alternate, stress and solver were skipped.
        assert len(seen) == 2
        assert all(a.name != SOLVER.name for c in seen for a in c.agents)
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_oracle_nonzero_exit_fails_fast_before_wrong_and_solver(self, tmp_path):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "true\n"})
        seen = []

        async def create(config):
            seen.append(config)
            bad = _trial(task, "oracle", None)
            bad.exception_info = NS(
                exception_type="NonZeroAgentExitCodeError",
                exception_message="Oracle solution exited with code 2",
            )
            trials = [bad, _trial(task, "nop", 0.0)] * config.n_samples
            return NS(
                job_dir=tmp_path / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [task], "docker", tmp_path / "jobs", True, solver=SOLVER
            )
        assert not verdicts[task]["kept"]
        assert verdicts[task]["reason"] == (
            "oracle exited 2 (solve.sh must run to the end and exit 0)"
        )
        assert len(seen) == 1
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_static_precheck_fails_fast_with_zero_harbor_jobs(self, tmp_path):
        missing = _task(tmp_path, "missing")
        (missing / "solution" / "solve.sh").unlink()
        empty_solve = _task(tmp_path, "empty-solve", **{"solution/solve.sh": "# only comment\n"})
        empty_wrong = _task(tmp_path, "empty-wrong", **{"solution/wrong.sh": "  \n# blank\n"})
        pack = TestPackLibrary()._pack(tmp_path)
        bad_pack = _task(
            tmp_path, "bad-pack", **{"tests/pgops_grade.py": TestPackLibrary.LIB + "# edit\n"}
        )
        create = AsyncMock()
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [missing, empty_solve, empty_wrong, bad_pack],
                "docker",
                tmp_path / "jobs",
                True,
                solver=SOLVER,
                pack=pack,
            )
        create.assert_not_called()
        assert verdicts[missing]["reason"] == "solution/solve.sh is missing"
        assert verdicts[empty_solve]["reason"] == "solution/solve.sh is empty"
        assert verdicts[empty_wrong]["reason"] == "solution/wrong.sh is empty"
        assert (
            "tests/pgops_grade.py differs from the pack's library"
            in verdicts[bad_pack]["reason"]
        )
        assert all(v["job"] is None for v in verdicts.values())

    def test_report_omits_job_when_none(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(
            return_value={
                task: {"kept": False, "reason": "solution/wrong.sh is empty", "job": None}
            }
        )
        with patch("touchstone.generate.generator.gate", fake):
            result = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
        assert result.exit_code == 1
        assert "Dropped: t: solution/wrong.sh is empty" in result.output
        assert "(job:" not in result.output


class TestProbeFirstKeepAndConcurrency:
    @pytest.mark.asyncio
    async def test_probe_first_kills_fast_dud_in_six_trials_and_keeps_dir(
        self, tmp_path
    ):
        dud = _task(
            tmp_path, "dud", **{"solution/wrong.sh": "echo wrong\n"}, **_battery()
        )
        seen = []
        solver_queue = [(1.0, None, 400.0), (1.0, None, 500.0)]

        async def create(config):
            agent = config.agents[0]
            first = config.tasks[0].path
            if agent.name == SOLVER.name:
                kind = "solver"
                reward, err, dur = solver_queue.pop(0)
                trials = [
                    _trial(t.path, agent.name, reward, err, duration_sec=dur)
                    for t in config.tasks
                ]
            elif first.parent != tmp_path:
                kind = first.parent.name.split("-")[0]
                trials = [
                    _trial(t.path, "oracle", 0.0) for t in config.tasks
                ] * config.n_samples
            else:
                kind = "controls" if len(config.agents) == 2 else "stress"
                trials = [
                    _trial(t.path, a.name, float(a.name == "oracle"))
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
            seen.append((kind, config, len(trials)))
            return NS(
                job_dir=tmp_path / "jobs" / kind,
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [dud],
                "docker",
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=SOLVER,
                solver_k=5,
                max_pass_rate=0.4,
                fast_kill_sec=1500.0,
                stress=10,
                probe_first=True,
                keep_on_drop=True,
            )
        assert [k for k, _, _ in seen] == [
            "controls",
            "wrong",
            "cheat",
            "solver",
            "solver",
        ]
        total_trials = sum(n for _, _, n in seen)
        assert total_trials == 6
        assert all(c.n_concurrent_trials == 1 for _, c, _ in seen)
        assert not verdicts[dud]["kept"]
        assert "fast-kill" in verdicts[dud]["reason"]
        assert dud.exists()
        assert not (dud / "generation.json").exists()

    @pytest.mark.asyncio
    async def test_probe_first_runs_heavy_probes_after_solver_on_survivors_only(
        self, tmp_path
    ):
        dud = _task(
            tmp_path, "dud", **{"solution/wrong.sh": "echo w\n"}, **_battery()
        )
        hard = _task(
            tmp_path, "hard", **{"solution/wrong.sh": "echo w\n"}, **_battery()
        )
        seen = []
        queues = {
            "dud": [(1.0, None, 200.0), (1.0, None, 200.0)],
            "hard": [(0.0, None, 900.0), (0.0, None, 900.0), (0.0, None, 900.0)],
        }

        async def create(config):
            agent = config.agents[0]
            first = config.tasks[0].path
            if agent.name == SOLVER.name:
                kind = "solver"
                trials = []
                for t in config.tasks:
                    r, err, dur = queues[t.path.name].pop(0)
                    trials.append(_trial(t.path, agent.name, r, err, duration_sec=dur))
            elif first.parent != tmp_path:
                kind = first.parent.name.split("-")[0]
                reward = 1.0 if kind == "alternate" else 0.0
                trials = [
                    _trial(t.path, "oracle", reward) for t in config.tasks
                ] * config.n_samples
            else:
                kind = "controls" if len(config.agents) == 2 else "stress"
                trials = [
                    _trial(t.path, a.name, float(a.name == "oracle"))
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
            seen.append((kind, [t.path.name for t in config.tasks]))
            return NS(
                job_dir=tmp_path / "jobs" / kind,
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [dud, hard],
                "docker",
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=SOLVER,
                solver_k=3,
                stress=3,
                probe_first=True,
            )
        assert [k for k, _ in seen] == [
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
        # Heavy probes after solver only run on hard, never on the dropped dud.
        assert all(name.startswith("hard") for name in seen[6][1])
        assert seen[7][1] == ["hard"]
        assert seen[8][1] == ["hard"]
        assert not verdicts[dud]["kept"] and not dud.exists()
        assert verdicts[hard]["kept"]
        assert verdicts[hard]["rewards"]["mutants"]["killed"] == 10
        assert verdicts[hard]["rewards"]["alternate"] == 1
        assert verdicts[hard]["rewards"]["stress"] == {"runs": 3, "passed": 3}
        assert verdicts[hard]["rewards"]["solver_passes"] == 0

    @pytest.mark.asyncio
    async def test_keep_on_drop_preserves_failed_tasks_across_checks(self, tmp_path):
        precheck_fail = _task(tmp_path, "missing-solve")
        (precheck_fail / "solution/solve.sh").unlink()
        control_fail = _task(tmp_path, "bad-oracle")
        controls = [_trial(control_fail, "oracle", 0.0), _trial(control_fail, "nop", 0.0)]
        create, _ = _job(tmp_path, controls)
        with patch.object(g.Job, "create", create):
            verdicts = await g.gate(
                [precheck_fail, control_fail],
                "docker",
                tmp_path / "jobs",
                True,
                keep_on_drop=True,
            )
        assert not verdicts[precheck_fail]["kept"] and precheck_fail.exists()
        assert not verdicts[control_fail]["kept"] and control_fail.exists()

    @pytest.mark.asyncio
    async def test_gate_defaults_to_concurrency_one_and_accepts_override(
        self, tmp_path
    ):
        task = _task(tmp_path, "t")
        seen = []

        async def create(config):
            seen.append(config.n_concurrent_trials)
            trials = [
                _trial(t.path, a.name, float(t.path == task and a.name == "oracle"))
                for t in config.tasks
                for a in config.agents
            ] * config.n_samples
            return NS(
                job_dir=tmp_path / "jobs" / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(g.Job, "create", create):
            await g.gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert seen and all(c == 1 for c in seen)

        seen.clear()
        with patch.object(g.Job, "create", create):
            await g.gate(
                [task], "docker", tmp_path / "jobs", True, concurrent=2, attempts=1
            )
        assert seen and all(c == 2 for c in seen)

        with pytest.raises(ValueError, match="concurrent"):
            await g.gate([task], "docker", None, True, concurrent=0)

    def test_cli_gate_wires_concurrency_probe_first_and_keep_on_drop(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.generate.generator.gate", fake):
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
        plan = g.check_survey(json.loads(_survey_json(shape="code")))
        good = _task(tmp_path / "out", "job-0")
        bad = _task(tmp_path / "out", "job-1", **{"environment/test.sh": "x\n"})
        gate = AsyncMock(return_value={good: {"kept": True, "rewards": {}}})
        with (
            patch(
                "touchstone.generate.generator.survey",
                AsyncMock(return_value=(plan, tmp_path / "s")),
            ),
            patch(
                "touchstone.generate.generator.author",
                AsyncMock(return_value=([good, bad], tmp_path / "j")),
            ),
            patch("touchstone.generate.generator.gate", gate),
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
