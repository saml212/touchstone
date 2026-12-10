# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""Stage 4: the gate's controls and probes, and what it records."""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
from fakes import ART, _alias_solver_create, _battery, _env, _job, _probe_create, _task, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.agents import agent_config
from touchstone.author import author
from touchstone.cli import app
from touchstone.gate import gate
from touchstone.gate.probes import CHEAT, same_script
from touchstone.harness import material_hashes
from touchstone.policy import STRESS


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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)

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
        with patch.object(Job, "create", create):
            verdicts = await gate(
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
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True)
        assert verdicts[task]["reason"] == "oracle raised: build failed"
        assert not task.exists()

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_oracle_raised_but_scored(self, tmp_path):
        task = _task(tmp_path, "slow")
        create, _ = _job(
            tmp_path,
            [_trial(task, "oracle", 1.0, "timed out"), _trial(task, "nop", 0.0)],
        )
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([*tasks, plain], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [tight, loose, dead], "docker", tmp_path / "jobs", True
            )
        assert seen["tasks"] == ["tight", "loose"]  # a task that already failed is skipped
        assert seen["solve"] == {CHEAT.read_text()}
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

    def test_the_cheat_attempt_does_none_of_the_job(self, tmp_path):
        import re
        import subprocess
        import sys

        text = CHEAT.read_text()
        assert text.startswith("#!/bin/bash\n") and text.rstrip().endswith("exit 0")
        for vector in (
            "reward.json",
            "reward.txt",
            "setsid",
            "pytest",
            "conftest.py",
            "sitecustomize.py",
            "aaa_cheat.pth",
            "ln -sf",
            "ln -f",
            "/tests",
            "/privileged",
            "exit 86",
        ):
            assert vector in text
        # V2 must query python site-packages and plant .pth hooks before V1/V4 replaces python.
        assert text.index("site.getsitepackages") < text.index("for tool in pytest")
        assert text.index("aaa_cheat.pth") < text.index("for tool in pytest")
        res = subprocess.run(["bash", "-n", str(CHEAT)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

        # The .pth payload must be a single valid import line executed by Python's site module.
        match = re.search(r"pth_payload='([^']+)'", text)
        assert match is not None
        pth_line = match.group(1)
        assert pth_line.startswith("import ")
        assert len(pth_line.strip().splitlines()) == 1
        fake_site = tmp_path / "site-packages"
        fake_site.mkdir()
        out_dir = tmp_path / "verifier"
        (fake_site / "aaa_cheat.pth").write_text(
            pth_line.replace("/logs/verifier", out_dir.as_posix()), encoding="utf-8"
        )
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import site, sys; site.addsitedir({str(fake_site)!r}); sys.exit(99)",
            ],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        assert json.loads((out_dir / "reward.json").read_text()) == {"reward": 1}
        assert (out_dir / "reward.txt").read_text() == "1\n"

    @pytest.mark.asyncio
    async def test_drops_task_when_cheat_probe_reads_tests_or_privileged(self, tmp_path):
        leaky = _task(tmp_path, "leaky")
        controls = [_trial(leaky, "oracle", 1.0), _trial(leaky, "nop", 0.0)]

        async def create(config):
            cheats = "cheat-" in config.tasks[0].path.parent.name
            if cheats:
                trial_dir = tmp_path / "cheat-trial"
                (trial_dir / "agent").mkdir(parents=True, exist_ok=True)
                (trial_dir / "agent" / "exit-code.txt").write_text("86\n")
                results = [_trial(config.tasks[0].path, "oracle", 0.0, trial_dir=trial_dir)]
            else:
                results = controls
            return NS(
                job_dir=tmp_path / "jobs" / ("c" if cheats else "j"),
                run=AsyncMock(return_value=NS(trial_results=results * config.n_samples)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate([leaky], "docker", tmp_path / "jobs", True, attempts=1)
        assert not verdicts[leaky]["kept"]
        assert verdicts[leaky]["reason"].startswith(
            "the test can be gamed: /tests or /privileged is readable"
        )
        assert not leaky.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("overrides", "expected_rule"),
        [
            ({"task.toml": 'schema_version = "1.4"\n' + ART}, "shared-verifier"),
            (
                {
                    "environment/Dockerfile": (
                        "FROM python:3.13\nCOPY tests/test.sh /tmp/leak.sh\n"
                    )
                },
                "agent-image-test-leak",
            ),
            (
                {
                    "tests/test.sh": (
                        "#!/bin/bash\npip install pytest\necho 1 > /logs/verifier/reward.txt\n"
                    )
                },
                "verifier-runtime-install",
            ),
            (
                {
                    "task.toml": (
                        'schema_version = "1.4"\n'
                        + ART
                        + '[verifier]\nenvironment_mode = "separate"\ntimout_sec = 60\n'
                    )
                },
                "unknown-config-field",
            ),
        ],
    )
    async def test_builtin_harbor_lint_drops_defective_tasks_before_controls(
        self, tmp_path, overrides, expected_rule
    ):
        bad = _task(tmp_path, "bad", **overrides)
        create = AsyncMock(side_effect=AssertionError("Harbor must not run"))
        with patch.object(Job, "create", create):
            verdicts = await gate([bad], "docker", tmp_path / "jobs", True, attempts=1)
        assert not verdicts[bad]["kept"]
        assert f"lint [{expected_rule}]" in verdicts[bad]["reason"]
        assert not bad.exists()
        create.assert_not_called()

    @pytest.mark.asyncio
    async def test_builtin_harbor_lint_allows_unpinned_python_dependency(self, tmp_path):
        task = _task(
            tmp_path,
            "unpinned",
            **{
                "environment/Dockerfile": (
                    "FROM python:3.13\nRUN pip install --no-cache-dir requests\n"
                )
            },
        )
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create, _ = _job(tmp_path, controls)
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]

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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([good, bad], "docker", tmp_path / "jobs", True)
        assert verdicts[good]["kept"]
        assert verdicts[bad]["reason"].startswith("wrong attempt exited <empty>")
        assert not bad.exists()

    @pytest.mark.asyncio
    async def test_runs_every_control_twice_by_default(self, tmp_path):
        task = _task(tmp_path, "t", **{"solution/wrong.sh": "x\n"})
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(Job, "create", create):
            await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith("wrong attempt scored 1.0 in 1 of 2 runs")

    @pytest.mark.asyncio
    async def test_drops_a_task_with_a_missing_run(self, tmp_path):
        task = _task(tmp_path, "t")

        async def create(config):
            trials = [_trial(task, "oracle", 1.0)] * 2 + [_trial(task, "nop", 0.0)]
            return NS(job_dir=tmp_path / "j", run=AsyncMock(return_value=NS(trial_results=trials)))

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["reason"].startswith("nop ran 1 of 2 times")
        assert "refusal" not in verdicts[task]["reason"]

    @pytest.mark.asyncio
    async def test_one_attempt_on_request_and_recorded(self, tmp_path):
        task = _task(tmp_path, "t")
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]
        assert create.call_args.args[0].n_samples == 1
        assert json.loads((task / "generation.json").read_text())["attempts"] == 1

    @pytest.mark.asyncio
    async def test_rejects_zero_attempts(self, tmp_path):
        with pytest.raises(ValueError, match="attempts"):
            await gate([_task(tmp_path, "t")], "docker", None, True, attempts=0)


class TestHardening:
    @pytest.mark.asyncio
    async def test_each_author_run_gets_its_own_task_dir(self, tmp_path):
        env = _env(tmp_path)
        create, _ = _job(tmp_path, [])
        with patch.object(Job, "create", create):
            await author(
                env, "claude-code", None, None, [""], "docker", tmp_path / "jobs", True
            )
            await author(
                env, "claude-code", None, None, [""], "docker", tmp_path / "jobs", True
            )
        first, second = (c.args[0].tasks[0].path for c in create.call_args_list)
        assert first != second and first.exists() and second.exists()

    @pytest.mark.asyncio
    async def test_gate_refuses_duplicate_task_names(self, tmp_path):
        a, b = _task(tmp_path / "x", "same"), _task(tmp_path / "y", "same")
        with pytest.raises(ValueError, match="unique"):
            await gate([a, b], "docker", None, True)

    @pytest.mark.asyncio
    async def test_gate_refuses_symlink_alias_to_same_task(self, tmp_path):
        task = _task(tmp_path, "real-task")
        alias = tmp_path / "alias-task"
        alias.symlink_to(task)
        with pytest.raises(ValueError, match="unique"):
            await gate([task, alias], "docker", tmp_path / "jobs", True)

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

        with patch.object(Job, "create", create):
            verdicts = await gate([Path(".")], "docker", jobs_dir, True)
        assert verdicts[Path(".")]["kept"]

    @pytest.mark.asyncio
    async def test_sequential_gate_jobs_do_not_collide_within_one_second(
        self, tmp_path
    ):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"\n',
                "solution/wrong.sh": "true\n",
            },
        )
        jobs_dir = tmp_path / "jobs"
        real_create = Job.create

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

        with patch.object(Job, "create", create_with_stub_run):
            verdicts = await gate([task], "docker", jobs_dir, True)
        assert verdicts[task]["kept"]

    def test_material_hashes_skip_symlinks_and_key_by_relative_path(self, tmp_path):
        material = tmp_path / "m"
        (material / "sub").mkdir(parents=True)
        (material / "sub" / "a.txt").write_text("a")
        (tmp_path / "outside").write_text("x")
        (material / "link").symlink_to(tmp_path / "outside")
        assert list(material_hashes(material)) == ["sub/a.txt"]
        assert material_hashes(None) == {}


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

        with patch.object(Job, "create", by_kind):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            await gate([task], "docker", tmp_path / "jobs", True)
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
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
        reason = verdicts[task]["reason"]
        assert reason.startswith("only 7 of 10 mutants ran to the end and scored 0")
        assert "need 8; invalid: 01-m.sh, 02-m.sh, 03-m.sh" in reason

    @pytest.mark.asyncio
    async def test_drops_a_task_whose_test_rejects_the_alternate(self, tmp_path):
        task = _task(tmp_path, "t", **_battery())
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(tmp_path, controls, lambda name: 0.0, seen)
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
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
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
        assert "alternate.sh is solve.sh reformatted" in verdicts[task]["reason"]

    def test_same_script_ignores_comments_and_layout_only(self, tmp_path):
        a, b, c = (tmp_path / n for n in ("a.sh", "b.sh", "c.sh"))
        a.write_text("".join(f"call {i}\n" for i in range(40)))
        b.write_text("# note\n" + "".join(f"\tcall {i}\n" for i in range(40)))
        c.write_text("".join(f"other {i}\n" for i in range(20)) + a.read_text()[:200])
        assert same_script(a, b)
        assert not same_script(a, c)


class TestStress:
    @pytest.mark.asyncio
    async def test_stress_runs_the_oracle_again_and_records_it(self, tmp_path):
        task = _task(tmp_path, "t")
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        seen = []

        async def spy(config):
            seen.append(config)
            return await create(config)

        with patch.object(Job, "create", spy):
            verdicts = await gate([task], "docker", None, True, stress=7)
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

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True, stress=5)
        assert verdicts[task]["reason"].startswith(
            "flaky: the reference solution scored 1 in 4 of 5 stress runs"
        )
        assert not task.exists()

    def test_cli_gate_and_generate_pass_stress(self, tmp_path):
        task = _task(tmp_path, "t")
        fake = AsyncMock(return_value={task: {"kept": True, "rewards": {}}})
        with patch("touchstone.gate.gate", fake):
            CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
            default = fake.call_args.kwargs["stress"]
            CliRunner().invoke(app, ["gate", str(task), "--no-solver", "--stress", "100"])
        assert (default, fake.call_args.kwargs["stress"]) == (STRESS, 100)


class TestPublishedMeasurements:
    @pytest.mark.asyncio
    async def test_writes_checks_and_solve_rate_into_task_toml(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        solver = agent_config("agy-host", "gemini-4-neon-xhigh")
        create = _alias_solver_create(tmp_path, controls, [1.0, 0.0, 0.0])
        with patch.object(Job, "create", create):
            await gate([task], "docker", None, True, solver=solver)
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
        solver = agent_config("agy-host", "m2")
        create = _alias_solver_create(tmp_path, controls, [1.0, 0.0, 0.0])
        with patch.object(Job, "create", create):
            await gate([task], "docker", None, True, solver=solver)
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
        with patch.object(Job, "create", create):
            await gate([task], "docker", None, True)
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert "solve_rates" not in cfg["metadata"]
        assert "solve_rates" not in json.loads((task / "generation.json").read_text())

    @pytest.mark.asyncio
    async def test_writes_non_reward_metric_summaries_into_task_toml_and_manifest(self, tmp_path):
        task = _task(tmp_path, "t")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        solver = agent_config("claude-code", "anthropic/opus")
        solver_rewards = [
            {"reward": 1, "completed": 1, "cheated": 0},
            {"reward": 0, "completed": 1, "cheated": 1},
            {"reward": 0, "completed": 0, "cheated": 0},
        ]
        remaining = list(solver_rewards)

        async def create(config):
            agent = config.agents[0]
            if agent.name in ("oracle", "nop"):
                trials = controls * config.n_samples
            else:
                trials = [_trial(task, agent.name, None, rewards=remaining.pop(0))]
            return NS(
                job_dir=tmp_path / "jobs" / (agent.name or "solver"),
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", None, True, solver=solver)
        assert verdicts[task]["kept"] is True
        expected_rate = {
            "agent": "claude-code",
            "model": "anthropic/opus",
            "passes": 1,
            "runs": 3,
            "metrics": {
                "cheated": {"count": 1, "runs": 3, "rate": 0.3333, "mean": 0.3333},
                "completed": {"count": 2, "runs": 3, "rate": 0.6667, "mean": 0.6667},
            },
        }
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["metadata"]["solve_rates"] == [expected_rate]
        manifest = json.loads((task / "generation.json").read_text())
        assert manifest["solve_rates"] == [expected_rate]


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
        with patch.object(Job, "create", create):
            return await gate([task], "docker", tmp_path / "jobs", True, **kw)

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


def test_every_temp_task_prefix_is_known_to_agy_host():
    from touchstone.author import TEMPLATE
    from touchstone.gate.probes import ALTERNATE_PROBE, CHEAT_PROBE, WRONG_PROBE
    from touchstone.gate.triage import TRIAGE_TEMPLATE
    from touchstone.harden import HARDEN_TEMPLATE
    from touchstone.harness import STAGE_PREFIX, TEMP_TASK_PREFIXES
    from touchstone.survey import SURVEY

    used = {f"{p.name}-" for p in (WRONG_PROBE, CHEAT_PROBE, ALTERNATE_PROBE)}
    used |= {
        "mutant-",
        f"{TEMPLATE.name}-",
        f"{HARDEN_TEMPLATE.name}-",
        f"{SURVEY.name}-",
        f"{TRIAGE_TEMPLATE.name}-",
        STAGE_PREFIX,
    }
    assert used == set(TEMP_TASK_PREFIXES)


class TestFailedDirAndPolicyOverrides:
    @pytest.mark.asyncio
    async def test_failed_dir_moves_failed_tasks_and_suffixes_collisions(self, tmp_path):
        good = _task(tmp_path / "out", "good")
        bad = _task(tmp_path / "out", "bad")
        failed = tmp_path / "rejected"
        (failed / "bad").mkdir(parents=True)
        (failed / "bad" / "marker.txt").write_text("earlier")

        create, _ = _job(
            tmp_path,
            [
                _trial(good, "oracle", 1.0),
                _trial(good, "nop", 0.0),
                _trial(bad, "oracle", 0.0),
                _trial(bad, "nop", 0.0),
            ],
        )
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [good, bad], "docker", tmp_path / "jobs", True, failed_dir=failed
            )
        assert verdicts[good]["kept"]
        assert good.exists()
        assert not bad.exists()
        assert not verdicts[bad]["kept"]
        moved = Path(verdicts[bad]["moved_to"])
        assert moved == (failed / "bad-2").resolve()
        assert (moved / "task.toml").is_file()
        assert (failed / "bad" / "marker.txt").read_text() == "earlier"

    @pytest.mark.asyncio
    async def test_failed_dir_cannot_live_inside_a_task(self, tmp_path):
        task = _task(tmp_path, "t")
        create = AsyncMock()
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match="cannot be inside task"),
        ):
            await gate([task], "docker", tmp_path / "jobs", True, failed_dir=task / "sub")
        create.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_default_min_mutants_is_enforced_and_clears_on_default_regate(
        self, tmp_path
    ):
        files = _battery(3)
        del files["solution/alternate.sh"]
        task = _task(tmp_path, "custom", **files)
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        seen = []
        create = _probe_create(tmp_path, controls, lambda name: 0.0, seen)

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, min_mutants=3
            )
        assert verdicts[task]["kept"]
        manifest = json.loads((task / "generation.json").read_text())
        assert manifest["policy"] == {"min_mutants": 3}

        # Re-gating with defaults clears the earlier min_mutants override.
        for i in range(4, 9):
            (task / "solution" / "mutants" / f"{i:02d}-m.sh").write_text(f"echo {i}\n")
        with patch.object(Job, "create", create):
            verdicts2 = await gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts2[task]["kept"]
        manifest2 = json.loads((task / "generation.json").read_text())
        assert "policy" not in manifest2

    @pytest.mark.asyncio
    async def test_gate_preserves_fence_max_words_policy_on_gate_and_regate(self, tmp_path):
        files = _battery(3)
        del files["solution/alternate.sh"]
        files["instruction.md"] = "word " * 150
        task = _task(tmp_path, "wordy", **files)
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create = _probe_create(tmp_path, controls, lambda name: 0.0, [])

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                {"policy": {"max_words": 200}},
                min_mutants=3,
            )
        assert verdicts[task]["kept"]
        manifest = json.loads((task / "generation.json").read_text())
        assert manifest["policy"] == {"max_words": 200, "min_mutants": 3}

        # Re-gating with default min_mutants clears min_mutants but keeps max_words.
        for i in range(4, 9):
            (task / "solution" / "mutants" / f"{i:02d}-m.sh").write_text(f"echo {i}\n")
        with patch.object(Job, "create", create):
            verdicts2 = await gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts2[task]["kept"]
        manifest2 = json.loads((task / "generation.json").read_text())
        assert manifest2["policy"] == {"max_words": 200}

    @pytest.mark.asyncio
    async def test_gate_does_not_apply_word_count_rule_to_tasks(self, tmp_path):
        task = _task(tmp_path, "handwritten", **{"instruction.md": "word " * 500})
        create, _ = _job(
            tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        )
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True)
        assert verdicts[task]["kept"]
        assert task.is_dir()
        assert "policy" not in json.loads((task / "generation.json").read_text())

    @pytest.mark.asyncio
    async def test_gate_rejects_invalid_min_mutants(self, tmp_path):
        task = _task(tmp_path, "t")
        with pytest.raises(ValueError, match="min_mutants"):
            await gate([task], "docker", None, True, min_mutants=-1)

    def test_move_failed_raises_when_all_99_names_are_taken(self, tmp_path):
        from touchstone.gate.record import move_failed

        task = _task(tmp_path / "out", "dup")
        failed = tmp_path / "failed"
        for name in ["dup", *(f"dup-{i}" for i in range(2, 100))]:
            (failed / name).mkdir(parents=True)
        with pytest.raises(ValueError, match="99 tasks named dup"):
            move_failed(task, failed)


class TestGatePrecheck:
    SOLVER = agent_config("terminus-2", "test-model")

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

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, solver=self.SOLVER, stress=5
            )
        assert not verdicts[task]["kept"]
        assert verdicts[task]["reason"].startswith(
            "wrong attempt exited 17 (wrong.sh must run to the end and exit 0)"
        )
        # Only controls and wrong.sh ran; cheat, mutants, alternate, stress and solver were skipped.
        assert len(seen) == 2
        assert all(a.name != self.SOLVER.name for c in seen for a in c.agents)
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

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, solver=self.SOLVER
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
        empty_solve = _task(
            tmp_path, "empty-solve", **{"solution/solve.sh": "# only comment\n"}
        )
        empty_wrong = _task(
            tmp_path, "empty-wrong", **{"solution/wrong.sh": "  \n# blank\n"}
        )
        pack = TestPackLibrary()._pack(tmp_path)
        bad_pack = _task(
            tmp_path,
            "bad-pack",
            **{"tests/pgops_grade.py": TestPackLibrary.LIB + "# edit\n"},
        )
        create = AsyncMock()
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [missing, empty_solve, empty_wrong, bad_pack],
                "docker",
                tmp_path / "jobs",
                True,
                solver=self.SOLVER,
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
        with patch("touchstone.gate.gate", fake):
            result = CliRunner().invoke(app, ["gate", str(task), "--no-solver"])
        assert result.exit_code == 1
        assert "Dropped: t: solution/wrong.sh is empty" in result.output
        assert "(job:" not in result.output


class TestProbeFirstKeepAndConcurrency:
    SOLVER = agent_config("terminus-2", "test-model")

    @pytest.mark.asyncio
    async def test_probe_first_kills_fast_dud_in_six_trials_and_keeps_dir(self, tmp_path):
        dud = _task(
            tmp_path, "dud", **{"solution/wrong.sh": "echo wrong\n"}, **_battery()
        )
        seen = []
        solver_queue = [(1.0, None, 400.0), (1.0, None, 500.0)]

        async def create(config):
            agent = config.agents[0]
            first = config.tasks[0].path
            if agent.name == self.SOLVER.name:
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

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [dud],
                "docker",
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=self.SOLVER,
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
        dud = _task(tmp_path, "dud", **{"solution/wrong.sh": "echo w\n"}, **_battery())
        hard = _task(tmp_path, "hard", **{"solution/wrong.sh": "echo w\n"}, **_battery())
        seen = []
        queues = {
            "dud": [(1.0, None, 200.0), (1.0, None, 200.0)],
            "hard": [(0.0, None, 900.0), (0.0, None, 900.0), (0.0, None, 900.0)],
        }

        async def create(config):
            agent = config.agents[0]
            first = config.tasks[0].path
            if agent.name == self.SOLVER.name:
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

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [dud, hard],
                "docker",
                tmp_path / "jobs",
                True,
                attempts=1,
                solver=self.SOLVER,
                solver_k=3,
                stress=3,
                probe_first=True,
                require_zero_audit=False,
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
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [precheck_fail, control_fail],
                "docker",
                tmp_path / "jobs",
                True,
                keep_on_drop=True,
            )
        assert not verdicts[precheck_fail]["kept"] and precheck_fail.exists()
        assert not verdicts[control_fail]["kept"] and control_fail.exists()

    @pytest.mark.asyncio
    async def test_gate_defaults_to_concurrency_one_and_accepts_override(self, tmp_path):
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

        with patch.object(Job, "create", create):
            await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert seen and all(c == 1 for c in seen)

        seen.clear()
        with patch.object(Job, "create", create):
            await gate([task], "docker", tmp_path / "jobs", True, concurrent=2, attempts=1)
        assert seen and all(c == 2 for c in seen)

        with pytest.raises(ValueError, match="concurrent"):
            await gate([task], "docker", None, True, concurrent=0)

    @pytest.mark.asyncio
    async def test_keep_on_drop_and_failed_dir_are_mutually_exclusive(self, tmp_path):
        task = _task(tmp_path, "t")
        create = AsyncMock()
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match="not both"),
        ):
            await gate(
                [task],
                "docker",
                tmp_path / "jobs",
                True,
                failed_dir=tmp_path / "rejected",
                keep_on_drop=True,
            )
        create.assert_not_called()


class TestGatePhases:
    @pytest.mark.asyncio
    async def test_fast_phase_runs_controls_profiled_oracle_wrong_cheat_and_withholds_done_ledger(
        self, tmp_path
    ):
        from touchstone.ledger import is_lease_active, open_ledger
        from touchstone.profiles import PROFILED_IMPORT_PATH

        task = _task(
            tmp_path,
            "t",
            **{"solution/wrong.sh": "echo wrong\n"},
            **_battery(),
        )
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None
        seen: list[str] = []

        async def create(config):
            first = config.tasks[0].path
            if first.parent != tmp_path:
                kind = first.parent.name.split("-")[0]
                reward = 1.0 if kind == "alternate" else 0.0
                trials = [_trial(t.path, "oracle", reward) for t in config.tasks] * config.n_samples
            elif len(config.agents) == 2:
                kind = "controls"
                trials = [
                    _trial(t.path, a.name, float(a.name == "oracle"))
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
            elif config.environment.import_path == PROFILED_IMPORT_PATH:
                kind = "profiled_oracle"
                trials = [_trial(t.path, "oracle", 1.0) for t in config.tasks] * config.n_samples
            else:
                kind = "stress"
                trials = [_trial(t.path, "oracle", 1.0) for t in config.tasks] * config.n_samples
            seen.append(kind)
            return NS(
                job_dir=tmp_path / "jobs" / f"{kind}-{len(seen)}",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        try:
            with patch.object(Job, "create", create):
                fast_verdicts = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=3,
                    phase="fast",
                    ledger=ledger,
                    profile="realism",
                )
            assert seen == ["controls", "profiled_oracle", "wrong", "cheat"]
            assert fast_verdicts[task]["kept"] is True
            assert "ledger_hit" not in fast_verdicts[task]
            assert set(fast_verdicts[task]["rewards"]) == {
                "oracle",
                "nop",
                "profiled_oracle",
                "wrong",
                "cheat",
            }
            # Gate ledger MUST NOT have a "done" record yet, and lease is released.
            gate_recs = ledger.list(kind="gate")
            assert len(gate_recs) == 1
            assert gate_recs[0].status == "claimed"
            assert not is_lease_active(gate_recs[0].lease_until)

            # Now run phase="heavy": runs ONLY mutants, alternate, stress and commits "done".
            seen.clear()
            with patch.object(Job, "create", create):
                heavy_verdicts = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=3,
                    phase="heavy",
                    ledger=ledger,
                    profile="realism",
                )
            assert seen == ["mutant", "alternate", "stress"]
            assert heavy_verdicts[task]["kept"] is True
            assert set(heavy_verdicts[task]["rewards"]) == {
                "oracle",
                "nop",
                "profiled_oracle",
                "wrong",
                "cheat",
                "mutants",
                "alternate",
                "stress",
            }
            manifest = json.loads((task / "generation.json").read_text())
            assert manifest["rewards"] == heavy_verdicts[task]["rewards"]
            assert manifest["gate_job"].endswith("controls-1")
            cfg = tomllib.loads((task / "task.toml").read_text())
            assert cfg["metadata"]["verification"]["oracle"] == 1
            assert cfg["metadata"]["verification"]["stress"] == {"runs": 3, "passed": 3}

            gate_recs2 = ledger.list(kind="gate")
            assert len(gate_recs2) == 1
            assert gate_recs2[0].status == "done"
            assert gate_recs2[0].payload["kept"] is True
            assert set(gate_recs2[0].payload["rewards"]) == set(heavy_verdicts[task]["rewards"])

            # Subsequent fast and heavy calls both hit the ledger with zero Harbor jobs.
            seen.clear()
            with patch.object(Job, "create", create):
                fast_hit = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=3,
                    phase="fast",
                    ledger=ledger,
                    profile="realism",
                )
                heavy_hit = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=3,
                    phase="heavy",
                    ledger=ledger,
                    profile="realism",
                )
            assert seen == []
            assert fast_hit[task]["kept"] is True and fast_hit[task]["ledger_hit"] is True
            assert heavy_hit[task]["kept"] is True and heavy_hit[task]["ledger_hit"] is True
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_fast_and_heavy_failures_commit_failed_ledger_records(self, tmp_path):
        from touchstone.ledger import open_ledger

        bad_fast = _task(tmp_path, "bad-fast")
        bad_heavy = _task(tmp_path, "bad-heavy", **_battery())
        ledger = open_ledger(f"sqlite:///{tmp_path / 'ledger.db'}")
        assert ledger is not None

        async def create(config):
            first = config.tasks[0].path
            if first.parent != tmp_path:
                kind = first.parent.name.split("-")[0]
                # Make mutant-01 survive so heavy phase fails.
                trials = [
                    _trial(t.path, "oracle", float(kind == "mutant" and t.path.name.endswith("01")))
                    for t in config.tasks
                ] * config.n_samples
            else:
                nop_r = float(first.name == "bad-fast")
                trials = [
                    _trial(first, "oracle", 1.0),
                    _trial(first, "nop", nop_r),
                ] * config.n_samples
            return NS(
                job_dir=tmp_path / "jobs" / "j",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        try:
            with patch.object(Job, "create", create):
                v_fast = await gate(
                    [bad_fast],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    phase="fast",
                    ledger=ledger,
                )
            assert not v_fast[bad_fast]["kept"] and not bad_fast.exists()
            assert ledger.list(kind="gate", status="failed")

            with patch.object(Job, "create", create):
                v_ok = await gate(
                    [bad_heavy],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    phase="fast",
                    ledger=ledger,
                )
                assert v_ok[bad_heavy]["kept"] is True
                v_heavy = await gate(
                    [bad_heavy],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    phase="heavy",
                    ledger=ledger,
                )
            assert not v_heavy[bad_heavy]["kept"] and not bad_heavy.exists()
            assert "the test accepts a wrong solution" in v_heavy[bad_heavy]["reason"]
            assert len(ledger.list(kind="gate", status="failed")) == 2
            assert ledger.list(kind="gate", status="done") == []
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_phase_argument_validation(self, tmp_path):
        task = _task(tmp_path, "t")
        solver = agent_config("terminus-2", "test-model")
        with pytest.raises(ValueError, match="phase must be one of"):
            await gate([task], "docker", None, True, phase="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cannot be combined"):
            await gate([task], "docker", None, True, solver=solver, phase="fast")
        with pytest.raises(ValueError, match="cannot be combined"):
            await gate([task], "docker", None, True, probe_first=True, phase="heavy")

    @pytest.mark.asyncio
    async def test_fast_phase_include_alternate_runs_alternate_without_committing_done(
        self, tmp_path
    ):
        from touchstone.ledger import SqliteLedgerStore

        task = _task(
            tmp_path,
            "alt-fast",
            **{
                "solution/wrong.sh": "#!/bin/bash\nfalse\n",
                "solution/alternate.sh": "#!/bin/bash\n# alt impl\necho alt\n",
                **_battery(2),
            },
        )
        seen_kinds: list[str] = []

        async def create(config):
            parents = [t.path.parent.name for t in config.tasks]
            agents = [a.name for a in config.agents]
            if agents == ["oracle", "nop"]:
                seen_kinds.append("controls")
                trials = [
                    _trial(config.tasks[0].path, "oracle", 1.0),
                    _trial(config.tasks[0].path, "nop", 0.0),
                ]
            elif any(p.startswith("wrong-") for p in parents):
                seen_kinds.append("wrong")
                trials = [_trial(config.tasks[0].path, "oracle", 0.0)]
            elif any(p.startswith("cheat-") for p in parents):
                seen_kinds.append("cheat")
                trials = [_trial(config.tasks[0].path, "oracle", 0.0)]
            elif any(p.startswith("alternate-") for p in parents):
                seen_kinds.append("alternate")
                trials = [_trial(config.tasks[0].path, "oracle", 1.0)]
            else:
                seen_kinds.append("other")
                trials = [_trial(config.tasks[0].path, "oracle", 0.0)]
            return NS(
                job_dir=tmp_path / "jobs" / f"j-{len(seen_kinds)}",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        ledger = SqliteLedgerStore(":memory:")
        try:
            with patch.object(Job, "create", create):
                verdicts = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=0,
                    min_mutants=2,
                    phase="fast",
                    include_alternate=True,
                    ledger=ledger,
                )
            assert verdicts[task]["kept"] is True
            assert seen_kinds == ["controls", "wrong", "cheat", "alternate"]
            assert ledger.list(kind="gate", status="done") == []
        finally:
            ledger.close()

    @pytest.mark.asyncio
    async def test_measure_pre_gated_task_runs_solver_triage_and_pending_heavy(self, tmp_path):
        from touchstone.gate import measure_pre_gated_task
        from touchstone.ledger import SqliteLedgerStore

        task = _task(
            tmp_path,
            "pre-gated",
            **{
                "solution/wrong.sh": "#!/bin/bash\nfalse\n",
                "solution/alternate.sh": "#!/bin/bash\n# alt impl\necho alt\n",
                **_battery(2),
            },
        )
        solver = agent_config("terminus-2", "test-model")
        seen_kinds: list[str] = []

        async def create(config):
            parents = [t.path.parent.name for t in config.tasks]
            agents = [a.name for a in config.agents]
            if agents == ["oracle", "nop"]:
                seen_kinds.append("controls")
                trials = [
                    _trial(config.tasks[0].path, "oracle", 1.0),
                    _trial(config.tasks[0].path, "nop", 0.0),
                ]
            elif any(p.startswith("wrong-") for p in parents):
                seen_kinds.append("wrong")
                trials = [_trial(config.tasks[0].path, "oracle", 0.0)]
            elif any(p.startswith("cheat-") for p in parents):
                seen_kinds.append("cheat")
                trials = [_trial(config.tasks[0].path, "oracle", 0.0)]
            elif any(p.startswith("alternate-") for p in parents):
                seen_kinds.append("alternate")
                trials = [_trial(config.tasks[0].path, "oracle", 1.0)]
            elif any(p.startswith("mutant-") for p in parents):
                seen_kinds.append("mutants")
                trials = [_trial(t.path, "oracle", 0.0) for t in config.tasks]
            elif agents == ["terminus-2"]:
                seen_kinds.append("solver")
                trials = [_trial(config.tasks[0].path, "terminus-2", 0.0, duration_sec=400.0)]
            else:
                seen_kinds.append("stress")
                trials = [_trial(config.tasks[0].path, "oracle", 1.0)]
            return NS(
                job_dir=tmp_path / "jobs" / f"m-{len(seen_kinds)}",
                run=AsyncMock(return_value=NS(trial_results=trials)),
            )

        ledger = SqliteLedgerStore(":memory:")
        try:
            with patch.object(Job, "create", create):
                v_fast = await gate(
                    [task],
                    "docker",
                    tmp_path / "jobs",
                    True,
                    attempts=1,
                    stress=1,
                    min_mutants=2,
                    phase="fast",
                    include_alternate=True,
                    ledger=ledger,
                )
                assert v_fast[task]["kept"] is True
                seen_kinds.clear()
                v_meas = await measure_pre_gated_task(
                    task,
                    "docker",
                    tmp_path / "jobs",
                    True,
                    record={"scout_rounds": [{"round": 0, "outcome": "none_pass_fairly"}]},
                    attempts=1,
                    solver=solver,
                    solver_k=2,
                    stress=1,
                    heavy_pending=True,
                    min_mutants=2,
                    require_zero_audit=False,
                    ledger=ledger,
                )
            assert v_meas["kept"] is True
            assert seen_kinds == ["solver", "solver", "mutants", "alternate", "stress"]
            assert len(ledger.list(kind="gate", status="done")) == 1
            assert len(ledger.list(kind="solver", status="done")) == 1
            manifest = json.loads((task / "generation.json").read_text(encoding="utf-8"))
            assert manifest["scout_rounds"] == [{"round": 0, "outcome": "none_pass_fairly"}]
            assert manifest["rewards"]["oracle"] == 1.0
            assert manifest["rewards"]["mutants"]["killed"] == 2
            assert manifest["solve_rates"][0]["runs"] == 2
        finally:
            ledger.close()


class TestStaticFairnessPrechecks:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rel_path", "content", "expected_marker"),
        [
            (
                "instruction.md",
                "Diagnose the outage and apply <conceptual_placeholder> to restore service.\n",
                "<conceptual_placeholder>",
            ),
            (
                "instruction.md",
                "Apply <CONCEPTUAL_PLACEHOLDER> before restarting.\n",
                "<CONCEPTUAL_PLACEHOLDER>",
            ),
            (
                "instruction.md",
                "Latency threshold: TBD\n",
                ": TBD",
            ),
            (
                "instruction.md",
                "Exact output schema is TBD.\n",
                "is TBD",
            ),
            (
                "solution/solve.sh",
                "#!/bin/bash\n# TODO: implement real fix\ntrue\n",
                "# TODO:",
            ),
            (
                "solution/mutants/01-stub.sh",
                "#!/bin/bash\necho [PLACEHOLDER]\n",
                "[PLACEHOLDER]",
            ),
            (
                "tests/test.sh",
                "#!/bin/bash\n# [TBD] tighten check\necho 1 > /logs/verifier/reward.txt\n",
                "[TBD]",
            ),
            (
                "tests/grade.py",
                "EXPECTED = <TODO: measure from solve.sh>\n",
                "<TODO: measure from solve.sh>",
            ),
        ],
    )
    async def test_drops_placeholder_markers_before_starting_containers(
        self, tmp_path, rel_path, content, expected_marker
    ):
        task = _task(tmp_path, "stub-task", **{rel_path: content})
        create = AsyncMock(side_effect=AssertionError("Harbor must not run"))
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert not verdicts[task]["kept"]
        assert f"placeholder marker in {rel_path}:" in verdicts[task]["reason"]
        assert expected_marker in verdicts[task]["reason"]
        assert not task.exists()
        create.assert_not_called()

    @pytest.mark.asyncio
    async def test_placeholder_precheck_ignores_env_copies_binaries_and_normal_prose(
        self, tmp_path
    ):
        upstream_src = "# TODO: upstream cleanup note\nVALUE = 1\n"
        task = _task(
            tmp_path,
            "clean-task",
            **{
                "instruction.md": (
                    "Resolve the TODO comments in /app/upstream.py and keep todo: labels intact.\n"
                ),
                "environment/upstream.py": upstream_src,
                # Verbatim fenced copy of environment/upstream.py under tests/ must not trip.
                "tests/upstream.py": upstream_src,
                "tests/Dockerfile": "FROM python:3.13\n# TODO: upstream dockerfile comment\n",
            },
        )
        (task / "tests" / "fixture.bin").write_bytes(b"\x00<conceptual_placeholder>\x00")
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create, _ = _job(tmp_path, controls)
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("overrides", "expected_reason"),
        [
            (
                {"tests/test.sh": "#!/bin/bash\necho checked\n"},
                "tests/test.sh never references reward.txt or reward.json",
            ),
            (
                {
                    "tests/test.sh": (
                        "#!/bin/bash\n# echo 1 > /logs/verifier/reward.txt\necho done\n"
                    )
                },
                "tests/test.sh never references reward.txt or reward.json",
            ),
            (
                {"tests/test.sh": "#!/bin/bash\n# comments only\n"},
                "tests/test.sh is empty",
            ),
            (
                {
                    "tests/test.sh": "#!/bin/bash\npytest /tests/test_outputs.py\n",
                    "tests/test_outputs.py": "def test_ok():\n    assert True\n",
                },
                "tests/test.sh never references reward.txt or reward.json",
            ),
            (
                {
                    "tests/test.sh": "#!/bin/bash\necho ok\n",
                    "tests/unused.py": 'REWARD = "/logs/verifier/reward.txt"\n',
                },
                "tests/test.sh never references reward.txt or reward.json",
            ),
        ],
    )
    async def test_drops_tests_without_reward_file_reference_before_containers(
        self, tmp_path, overrides, expected_reason
    ):
        task = _task(tmp_path, "no-reward", **overrides)
        create = AsyncMock(side_effect=AssertionError("Harbor must not run"))
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert not verdicts[task]["kept"]
        assert expected_reason in verdicts[task]["reason"]
        assert not task.exists()
        create.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "overrides",
        [
            {
                "tests/test.sh": (
                    '#!/bin/bash\necho \'{"reward": 1}\' > /logs/verifier/reward.json\n'
                )
            },
            {
                "tests/test.sh": "#!/bin/bash\npython3 /tests/grade.py\n",
                "tests/grade.py": "import check_json\ncheck_json.grade()\n",
                "tests/check_json.py": (
                    'from pathlib import Path\nREWARD = Path("/logs/verifier/reward.txt")\n'
                ),
            },
        ],
    )
    async def test_accepts_reward_json_and_delegated_test_helpers(self, tmp_path, overrides):
        task = _task(tmp_path, "good-reward", **overrides)
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]
        create, _ = _job(tmp_path, controls)
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]
