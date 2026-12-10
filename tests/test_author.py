# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""Stage 2: authoring, collecting, and per-job prompt addenda."""

from unittest.mock import patch

import pytest
from fakes import _battery, _env, _job, _task, _trial
from harbor.job import Job
from harbor.models.job.config import JobConfig

from touchstone.author import ALTERNATE, REQUIRED, TEMPLATE, author, collect
from touchstone.harness import SCIGRADE, UNPRIV
from touchstone.policy import MIN_MUTANTS
from touchstone.survey import SURVEY


class TestAuthor:
    @pytest.mark.asyncio
    async def test_builds_authoring_task_and_returns_produced_dirs(self, tmp_path, capsys):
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
        with patch.object(Job, "create", create):
            produced, job_dir = await author(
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
            TEMPLATE / "instruction.md"
        ).read_text()
        assert (
            task_dir / "environment" / "Dockerfile"
        ).read_text() == "FROM python:3.13\n"
        assert config.n_samples == 1
        assert [m["target"] for m in config.environment.mounts] == [
            "/privileged/environment",
            "/privileged/helpers/scigrade.py",
            "/privileged/helpers/unpriv.sh",
            "/privileged/material",
        ]
        assert config.environment.mounts[1]["source"] == str(SCIGRADE.resolve())
        assert config.environment.mounts[2]["source"] == str(UNPRIV.resolve())
        assert all(m["read_only"] for m in config.environment.mounts)
        assert produced == [produced_root / "refund-twice"]
        said = capsys.readouterr().out
        assert "Skipped seven-mutants: 7 mutants (need 8)" in said
        assert "Skipped no-wrong-attempt: missing solution/wrong.sh" in said
        assert "Skipped half-written: missing instruction.md" in said
        assert job_dir == job.job_dir
        check = (TEMPLATE / "tests" / "test.sh").read_text()
        assert all(f in check for f in REQUIRED)
        assert "solution/mutants/*.sh" in check and f"-lt {MIN_MUTANTS}" in check
        brief = (TEMPLATE / "instruction.md").read_text()
        for asked in (
            "solution/mutants/",
            ALTERNATE,
            "expert_time_estimate_hours",
            "/privileged/helpers/scigrade.py",
            "/privileged/helpers/unpriv.sh",
        ):
            assert asked in brief
        assert "observed convergence order" in (SURVEY / "instruction.md").read_text()

    def test_author_template_carries_the_rules_learned_from_red_teaming(self):
        brief = " ".join((TEMPLATE / "instruction.md").read_text().split())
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
            "pinned real upstream system or daemon under a novel regime or extension",
            "never a replayed historical fix",
            "effort journal",
            "at least three empirical redesigns",
            "samples shipped to the student must never mirror hidden grader topologies",
            "declare every hidden input family",
            "neutral defensive framing for security tasks",
            "single-threaded deterministic execution",
            "multithreaded runs whose scheduling jitter",
            "verify seed invariance across multiple deterministic seeds",
            "seed_sweep_pass_rate()",
            "all-continue multi-family reporting",
            "CheckCollector",
            "verifier-vs-student tool parity",
            "divergent verifier-proxy options",
            "live-duration resource headroom",
            "container resource exhaustion",
            "sh /tests/unpriv.sh",
            "rewardkit.Worker",
        ):
            assert rule in brief
        assert "Design for experiment and investigation" not in brief

    @pytest.mark.asyncio
    async def test_sets_concurrency_when_asked(self, tmp_path):
        env = _env(tmp_path)
        create, _ = _job(tmp_path, [])
        with patch.object(Job, "create", create):
            await author(
                env, "x", None, None, [""], "docker", tmp_path / "jobs", True, 6
            )
        assert create.call_args.args[0].n_concurrent_trials == 6

    @pytest.mark.asyncio
    async def test_rejects_env_without_dockerfile(self, tmp_path):
        with pytest.raises(ValueError, match="Dockerfile"):
            await author(
                tmp_path, "claude-code", None, None, [""], "docker", None, True
            )


class TestCollect:
    def test_copies_and_suffixes_name_collisions(self, tmp_path):
        a = _task(tmp_path / "p1", "refund")
        b = _task(tmp_path / "p2", "refund")
        kept = collect([a, b], tmp_path / "out", None)
        assert [k.name for k in kept] == ["refund", "refund-2"]
        assert (kept[1] / "tests" / "test.sh").exists()

    def test_rejects_bad_name_and_copied_material(self, tmp_path):
        material = tmp_path / "m"
        material.mkdir()
        (material / "secret.txt").write_text("SECRET")
        with pytest.raises(ValueError, match="bad task name"):
            collect([_task(tmp_path / "p", "Refund_1")], tmp_path / "out", None)
        leak = _task(tmp_path / "q", "leaky", **{"notes.txt": "SECRET"})
        with pytest.raises(ValueError, match="verbatim"):
            collect([leak], tmp_path / "out", material)
        assert not (tmp_path / "out" / "leaky").exists()

    def test_an_empty_material_file_bans_nothing(self, tmp_path):
        material = tmp_path / "m"
        material.mkdir()
        (material / "__init__.py").write_text("")
        task = _task(tmp_path / "p", "t", **{"environment/__init__.py": ""})
        assert collect([task], tmp_path / "out", material)

    def test_ignores_symlinks_out_of_the_task(self, tmp_path):
        task = _task(tmp_path / "p", "linky")
        (tmp_path / "outside.txt").write_text("x")
        (task / "link.txt").symlink_to(tmp_path / "outside.txt")
        (kept,) = collect([task], tmp_path / "out", None)
        assert not (kept / "link.txt").exists()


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
        with patch.object(Job, "create", create):
            await author(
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


class TestAuthorDiagnostics:
    def test_collect_says_when_every_name_is_taken(self, tmp_path):
        from touchstone.author import _collect_one

        src = tmp_path / "src" / "t"
        src.mkdir(parents=True)
        (src / "a.txt").write_text("a")
        out = tmp_path / "out"
        for d in ["t", *(f"t-{i}" for i in range(2, 100))]:
            (out / d).mkdir(parents=True)
        with pytest.raises(ValueError, match="99 tasks named t"):
            _collect_one(src, out, set())

    @pytest.mark.asyncio
    async def test_author_honors_custom_min_mutants(self, tmp_path):
        env = _env(tmp_path)
        trial = _trial("shop-1", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        produced_root = job.job_dir / trial.trial_name / "artifacts" / "out"
        wrong = {"solution/wrong.sh": "false\n"}
        _task(produced_root, "three-mutants", **wrong, **_battery(3))
        _task(produced_root, "two-mutants", **wrong, **_battery(2))
        with patch.object(Job, "create", create):
            produced, _ = await author(
                env,
                "claude-code",
                None,
                None,
                [""],
                "docker",
                tmp_path / "jobs",
                True,
                min_mutants=3,
            )
        assert produced == [produced_root / "three-mutants"]

    @pytest.mark.asyncio
    async def test_author_rejects_negative_min_mutants(self, tmp_path):
        with pytest.raises(ValueError, match="min_mutants"):
            await author(
                _env(tmp_path), "x", None, None, [""], "docker", None, True, min_mutants=-1
            )

    @pytest.mark.asyncio
    async def test_author_propagates_override_timeout_sec_and_preserves_default(self, tmp_path):
        env = _env(tmp_path)
        create_default, _ = _job(tmp_path / "d", [])
        with patch.object(Job, "create", create_default):
            await author(env, "claude-code", "m", None, [""], "docker", tmp_path / "j1", True)
        assert create_default.call_args.args[0].agents[0].override_timeout_sec is None

        create_override, _ = _job(tmp_path / "o", [])
        with patch.object(Job, "create", create_override):
            await author(
                env,
                "claude-code",
                "m",
                None,
                [""],
                "docker",
                tmp_path / "j2",
                True,
                timeout_sec=7200,
            )
        assert create_override.call_args.args[0].agents[0].override_timeout_sec == 7200.0

        for bad in (0, -60, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="positive finite"):
                await author(
                    env,
                    "claude-code",
                    "m",
                    None,
                    [""],
                    "docker",
                    tmp_path / "j3",
                    True,
                    timeout_sec=bad,
                )

    @pytest.mark.asyncio
    async def test_author_and_survey_propagate_agent_kwargs(self, tmp_path):
        from touchstone.survey import survey

        env = _env(tmp_path)
        create_a, _ = _job(tmp_path / "a", [])
        with patch.object(Job, "create", create_a):
            await author(
                env,
                "codex",
                "openai/gpt-5",
                None,
                [""],
                "docker",
                tmp_path / "ja",
                True,
                agent_kwargs={"reasoning_effort": "xhigh"},
            )
        assert create_a.call_args.args[0].agents[0].kwargs == {"reasoning_effort": "xhigh"}

        trial = _trial("shop-1", "codex", 1.0)
        create_s, job_s = _job(tmp_path / "s", [trial])
        out = job_s.job_dir / trial.trial_name / "artifacts" / "out"
        out.mkdir(parents=True, exist_ok=True)
        from fakes import _survey_json

        (out / "survey.json").write_text(_survey_json(shape="code"))
        with patch.object(Job, "create", create_s):
            await survey(
                env,
                "codex",
                "openai/gpt-5",
                None,
                "docker",
                tmp_path / "js",
                True,
                agent_kwargs={"reasoning_effort": "high"},
            )
        assert create_s.call_args.args[0].agents[0].kwargs == {"reasoning_effort": "high"}
