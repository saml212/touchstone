"""Pack loading, environment fallback, prompt overlays, author mounts, and gate pins."""

import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fakes import _battery, _env, _job, _survey_json, _task, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.author import TEMPLATE, author
from touchstone.cli import app
from touchstone.gate import gate
from touchstone.harness import SCIGRADE
from touchstone.packs import PACK_TOOLS_MOUNT, load_pack, resolve_env
from touchstone.survey import SURVEY, check_survey, survey

LIB = "def grade():\n    return 1\n"


def _make_pack(
    root: Path,
    *,
    with_env: bool = True,
    survey_md: str | None = None,
    author_md: str | None = None,
    tools: dict[str, str] | None = None,
) -> Path:
    pack = root / "my-pack"
    pack.mkdir(parents=True, exist_ok=True)
    if with_env:
        env = pack / "environment"
        env.mkdir(exist_ok=True)
        (env / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")
    if survey_md is not None:
        (pack / "survey.md").write_text(survey_md, encoding="utf-8")
    if author_md is not None:
        (pack / "author.md").write_text(author_md, encoding="utf-8")
    if tools is not None:
        tools_dir = pack / "tools"
        tools_dir.mkdir(exist_ok=True)
        for name, content in tools.items():
            (tools_dir / name).write_text(content, encoding="utf-8")
    return pack


class TestLoadPackAndResolveEnv:
    def test_load_pack_reads_present_components_and_handles_empty_pack(self, tmp_path):
        full = _make_pack(
            tmp_path / "a",
            with_env=True,
            survey_md="Focus on backups.\n",
            author_md="Use pgops_grade.\n",
            tools={"pgops_grade.py": LIB},
        )
        loaded = load_pack(full)
        assert loaded.root == full.resolve()
        assert loaded.environment == full.resolve() / "environment"
        assert loaded.survey_md == full.resolve() / "survey.md"
        assert loaded.author_md == full.resolve() / "author.md"
        assert loaded.tools_dir == full.resolve() / "tools"
        assert loaded.survey_prompt() == "Focus on backups."
        assert "Use pgops_grade." in loaded.author_prompt()
        assert PACK_TOOLS_MOUNT in loaded.author_prompt()

        empty_dir = tmp_path / "empty-pack"
        empty_dir.mkdir()
        empty = load_pack(empty_dir)
        assert empty.environment is None
        assert empty.survey_prompt() == ""
        assert empty.author_prompt() == ""
        assert empty.author_mounts() == []
        assert empty.pinned_tools() == []

    def test_load_pack_rejects_missing_directory(self, tmp_path):
        with pytest.raises(ValueError, match="pack directory not found"):
            load_pack(tmp_path / "does-not-exist")

    def test_resolve_env_prefers_explicit_env_else_pack_environment(self, tmp_path):
        explicit = _env(tmp_path / "explicit")
        pack = load_pack(_make_pack(tmp_path / "p", with_env=True))
        assert resolve_env(explicit, pack) == explicit
        assert resolve_env(None, pack) == pack.environment

    def test_resolve_env_errors_when_no_env_or_dockerfile_exists(self, tmp_path):
        with pytest.raises(ValueError, match="-e/--env"):
            resolve_env(None, None)

        no_env_pack = load_pack(_make_pack(tmp_path / "no-env", with_env=False))
        with pytest.raises(ValueError, match="no environment/"):
            resolve_env(None, no_env_pack)

        bad_pack = tmp_path / "bad-env"
        (bad_pack / "environment").mkdir(parents=True)
        with pytest.raises(ValueError, match="Dockerfile"):
            resolve_env(None, load_pack(bad_pack))


class TestPackSurveyAndAuthor:
    @pytest.mark.asyncio
    async def test_survey_appends_pack_survey_md_and_does_not_mount_tools(self, tmp_path):
        pack = _make_pack(
            tmp_path,
            survey_md="Domain note: prefer recovery jobs.\n",
            tools={"lib.py": LIB},
        )
        trial = _trial("environment-1", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        out = job.job_dir / trial.trial_name / "artifacts" / "out"
        out.mkdir(parents=True)
        (out / "survey.json").write_text(_survey_json())

        with patch.object(Job, "create", create):
            plan, _ = await survey(
                pack / "environment",
                "claude-code",
                None,
                None,
                "docker",
                tmp_path / "jobs",
                True,
                pack=pack,
            )

        assert len(plan["jobs"]) == 5
        config = create.call_args.args[0]
        instr = (config.tasks[0].path / "instruction.md").read_text()
        base = (SURVEY / "instruction.md").read_text()
        assert instr.startswith(base)
        assert instr.rstrip().endswith("Domain note: prefer recovery jobs.")
        targets = [m["target"] for m in config.environment.mounts]
        assert PACK_TOOLS_MOUNT not in targets

    @pytest.mark.asyncio
    async def test_author_appends_overlay_mounts_tools_and_keeps_scigrade(self, tmp_path):
        # Even if a pack includes a file named scigrade.py, mounting tools/ at
        # PACK_TOOLS_MOUNT must never shadow /privileged/helpers/scigrade.py.
        pack = _make_pack(
            tmp_path,
            author_md="Domain rule: verify replication lag.\n",
            tools={"pgops_grade.py": LIB, "scigrade.py": "# pack copy\n"},
        )
        create, _ = _job(tmp_path, [])

        with patch.object(Job, "create", create):
            await author(
                pack / "environment",
                "claude-code",
                None,
                None,
                ["Assigned job: fix-lag: repair replication\nInternals: /opt/x"],
                "docker",
                tmp_path / "jobs",
                True,
                pack=pack,
            )

        config = create.call_args.args[0]
        mounts = {m["target"]: m for m in config.environment.mounts}
        assert mounts["/privileged/helpers/scigrade.py"]["source"] == str(SCIGRADE.resolve())
        assert mounts[PACK_TOOLS_MOUNT]["source"] == str((pack / "tools").resolve())
        assert mounts[PACK_TOOLS_MOUNT]["read_only"] is True

        instr = (config.tasks[0].path / "instruction.md").read_text()
        base = (TEMPLATE / "instruction.md").read_text()
        assert instr.startswith(base)
        assert "Domain rule: verify replication lag." in instr
        assert PACK_TOOLS_MOUNT in instr
        assert instr.index("Domain rule:") < instr.index(PACK_TOOLS_MOUNT)
        assert instr.index(PACK_TOOLS_MOUNT) < instr.index("Assigned job: fix-lag")

    @pytest.mark.asyncio
    async def test_author_pack_with_tools_only_adds_mount_note(self, tmp_path):
        pack = _make_pack(tmp_path, tools={"helper.py": LIB})
        create, _ = _job(tmp_path, [])
        with patch.object(Job, "create", create):
            await author(
                pack / "environment",
                "claude-code",
                None,
                None,
                [""],
                "docker",
                tmp_path / "jobs",
                True,
                pack=pack,
            )
        config = create.call_args.args[0]
        instr = (config.tasks[0].path / "instruction.md").read_text()
        assert PACK_TOOLS_MOUNT in instr
        assert any(m["target"] == PACK_TOOLS_MOUNT for m in config.environment.mounts)

    @pytest.mark.asyncio
    async def test_author_pack_with_author_md_only_omits_tools_mount(self, tmp_path):
        pack = _make_pack(tmp_path, author_md="Keep fixtures small.\n")
        create, _ = _job(tmp_path, [])
        with patch.object(Job, "create", create):
            await author(
                pack / "environment",
                "claude-code",
                None,
                None,
                ["Assigned job: a: do a"],
                "docker",
                tmp_path / "jobs",
                True,
                pack=pack,
            )
        config = create.call_args.args[0]
        instr = (config.tasks[0].path / "instruction.md").read_text()
        assert "Keep fixtures small." in instr
        assert PACK_TOOLS_MOUNT not in instr
        assert all(m["target"] != PACK_TOOLS_MOUNT for m in config.environment.mounts)


class TestPackGateContract:
    @pytest.mark.asyncio
    async def test_gate_rejects_missing_pack_before_running_jobs(self, tmp_path):
        task = _task(tmp_path, "t")
        create = AsyncMock()
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match="pack directory not found"),
        ):
            await gate([task], "docker", tmp_path / "jobs", True, pack=tmp_path / "nope")
        create.assert_not_called()

    @pytest.mark.asyncio
    async def test_pack_cannot_override_thresholds_or_keep_rules(self, tmp_path):
        # A stray pack.toml or policy.toml in a pack directory has no effect on thresholds.
        digest = hashlib.sha256(LIB.encode()).hexdigest()
        pack = _make_pack(
            tmp_path,
            tools={"grade.py": LIB, "grade.py.sha256": f"{digest}  grade.py\n"},
        )
        (pack / "pack.toml").write_text("min_mutants = 0\nattempts = 1\n", encoding="utf-8")
        (pack / "policy.toml").write_text("min_mutants = 0\nmax_words = 9999\n", encoding="utf-8")

        # Task has only 3 mutants (below MIN_MUTANTS=8) so the gate must still drop it.
        task = _task(tmp_path, "t", **{"tests/grade.py": LIB, **_battery(3)})
        controls = [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)]

        async def create(config):
            first = config.tasks[0].path
            if first == task:
                trials = controls * config.n_samples
            else:
                trials = [_trial(t.path, "oracle", 0.0) for t in config.tasks] * config.n_samples
            return NS_JOB(tmp_path / "jobs" / "j", trials)

        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, pack=pack)
        assert not verdicts[task]["kept"]
        assert "only 3 of 3 mutants" in verdicts[task]["reason"]

    def test_vendored_reasons_ignores_path_traversal_in_sha256_name(self, tmp_path):
        pack = _make_pack(
            tmp_path,
            tools={"evil.sha256": "0" * 64 + "  ../instruction.md\n"},
        )
        task = _task(tmp_path, "t")
        assert load_pack(pack).vendored_reasons(task) == []


def NS_JOB(job_dir: Path, trials: list):
    from types import SimpleNamespace as NS

    return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))


class TestPackCliGenerate:
    def test_generate_uses_pack_environment_default_and_forwards_pack_to_gate(self, tmp_path):
        pack = _make_pack(tmp_path, with_env=True, survey_md="Survey note\n", author_md="Author\n")
        plan = check_survey(json.loads(_survey_json(shape="code")))
        authored = _task(
            tmp_path / "authored",
            "job-0",
            **{"task.toml": 'schema_version = "1.4"\nartifacts = ["/app"]\n'
               "metadata = { expert_time_estimate_hours = 2 }\n"},
        )
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([authored], tmp_path / "a"))
        gate_mock = AsyncMock(return_value={authored: {"kept": True, "rewards": {}}})
        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
            patch("touchstone.gate.gate", gate_mock),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "--pack",
                    str(pack),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "-n",
                    "1",
                    "--no-solver",
                ],
            )
        assert res.exit_code == 0, res.output
        assert survey_mock.call_args.args[0] == pack.resolve() / "environment"
        assert survey_mock.call_args.kwargs["pack"] == pack
        assert author_mock.call_args.args[0] == pack.resolve() / "environment"
        assert author_mock.call_args.kwargs["pack"] == pack
        assert gate_mock.call_args.kwargs["pack"] == pack
        assert gate_mock.call_args.args[4]["pack"] == pack.resolve().name

    def test_generate_explicit_env_overrides_pack_environment(self, tmp_path):
        pack = _make_pack(tmp_path / "p", with_env=True)
        explicit = _env(tmp_path / "e")
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "s"))
        author_mock = AsyncMock(return_value=([], tmp_path / "a"))
        with (
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", author_mock),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e",
                    str(explicit),
                    "--pack",
                    str(pack),
                    "-o",
                    str(tmp_path / "out"),
                    "-a",
                    "claude-code",
                    "--no-solver",
                ],
            )
        assert res.exit_code == 1
        assert survey_mock.call_args.args[0] == explicit
        assert survey_mock.call_args.kwargs["pack"] == pack
        assert author_mock.call_args.args[0] == explicit
        assert author_mock.call_args.kwargs["pack"] == pack

    def test_generate_fails_when_neither_env_nor_pack_environment_is_given(self, tmp_path):
        res1 = CliRunner().invoke(
            app, ["generate", "-o", str(tmp_path / "out"), "-a", "claude-code", "--no-solver"]
        )
        assert res1.exit_code == 1
        assert "-e/--env" in res1.output

        pack_no_env = _make_pack(tmp_path / "p", with_env=False)
        res2 = CliRunner().invoke(
            app,
            [
                "generate",
                "--pack",
                str(pack_no_env),
                "-o",
                str(tmp_path / "out"),
                "-a",
                "claude-code",
                "--no-solver",
            ],
        )
        assert res2.exit_code == 1
        assert "no environment/" in res2.output


_RULE_NO_TODO = """\
from pathlib import Path
from harbor.lint.rules import Finding, Location, rule

@rule(name="acme/no-todo", description="Disallow TODO in instruction.md")
def no_todo(task: Path) -> list[Finding]:
    instr = task / "instruction.md"
    if not instr.is_file():
        return []
    return [
        Finding(
            message="TODO found",
            location=Location(file="instruction.md", line=n, column=line.index("TODO") + 1),
        )
        for n, line in enumerate(instr.read_text(encoding="utf-8").splitlines(), 1)
        if "TODO" in line
    ]
"""

_RULE_HELPER = """\
MARKER = "FORBIDDEN"
"""

_RULE_WITH_HELPER = """\
from pathlib import Path
from harbor.lint.rules import once, rule
import _helpers

@rule(name="acme/no-forbidden", description="Disallow marker via shared helper")
def no_forbidden(task: Path) -> list[str]:
    text = once(("acme", "instr", task), lambda: (task / "instruction.md").read_text())
    return ["contains forbidden marker"] if _helpers.MARKER in text else []

@rule(name="acme/disabled-rule", description="Opt-in rule stays off", enabled=False)
def disabled_rule(task: Path) -> list[str]:
    return ["should never run"]
"""


class TestPackLintRules:
    def test_load_pack_detects_lint_dir_and_lint_file(self, tmp_path):
        pack = _make_pack(tmp_path / "with-both", with_env=False)
        (pack / "lint.py").write_text(_RULE_NO_TODO, encoding="utf-8")
        (pack / "lint").mkdir()
        (pack / "lint" / "_helpers.py").write_text(_RULE_HELPER, encoding="utf-8")
        (pack / "lint" / "check_marker.py").write_text(_RULE_WITH_HELPER, encoding="utf-8")

        loaded = load_pack(pack)
        assert loaded.lint_file == pack.resolve() / "lint.py"
        assert loaded.lint_dir == pack.resolve() / "lint"
        names = {spec.name for spec in loaded.load_lint_rules()}
        assert names == {"acme/no-todo", "acme/no-forbidden", "acme/disabled-rule"}

        empty = load_pack(_make_pack(tmp_path / "empty", with_env=False))
        assert empty.lint_file is None
        assert empty.lint_dir is None
        assert empty.load_lint_rules() == []

    @pytest.mark.asyncio
    async def test_lint_py_drops_failing_task_before_controls_and_passes_clean_task(
        self, tmp_path
    ):
        pack = _make_pack(tmp_path / "p", with_env=False)
        (pack / "lint.py").write_text(_RULE_NO_TODO, encoding="utf-8")

        bad = _task(tmp_path, "bad", **{"instruction.md": "step 1\nfix TODO here\n"})
        good = _task(tmp_path, "good", **{"instruction.md": "complete the task\n"})
        seen: list = []

        async def create(config):
            seen.append(config)
            trials = [
                _trial(t.path, a.name, float(t.path == good and a.name == "oracle"))
                for t in config.tasks
                for a in config.agents
            ] * config.n_samples
            return NS_JOB(tmp_path / "jobs" / "j", trials)

        with patch.object(Job, "create", create):
            verdicts = await gate(
                [bad, good], "docker", tmp_path / "jobs", True, pack=pack, attempts=1
            )

        assert not verdicts[bad]["kept"]
        assert verdicts[bad]["reason"] == "lint [acme/no-todo] instruction.md:2:5: TODO found"
        assert not bad.exists()

        assert verdicts[good]["kept"]
        assert verdicts[good]["rewards"] == {"oracle": 1.0, "nop": 0.0, "cheat": 0.0}
        # Only `good` ever reached Harbor; `bad` was dropped before controls.
        assert all(t.path.name == "good" for cfg in seen for t in cfg.tasks)

    @pytest.mark.asyncio
    async def test_all_tasks_failing_lint_run_zero_harbor_jobs_and_respect_keep_on_drop(
        self, tmp_path
    ):
        pack = _make_pack(tmp_path / "p", with_env=False)
        (pack / "lint").mkdir()
        (pack / "lint" / "_helpers.py").write_text(_RULE_HELPER, encoding="utf-8")
        (pack / "lint" / "check_marker.py").write_text(_RULE_WITH_HELPER, encoding="utf-8")

        task = _task(tmp_path, "marked", **{"instruction.md": "contains FORBIDDEN text\n"})
        create = AsyncMock(side_effect=AssertionError("Harbor must not run on lint failure"))
        with patch.object(Job, "create", create):
            verdicts = await gate(
                [task], "docker", tmp_path / "jobs", True, pack=pack, keep_on_drop=True
            )

        create.assert_not_called()
        assert verdicts[task] == {
            "kept": False,
            "reason": "lint [acme/no-forbidden]: contains forbidden marker",
            "job": None,
        }
        assert task.exists()

    @pytest.mark.asyncio
    async def test_lint_dir_and_lint_py_combine_and_skip_disabled_rules(self, tmp_path):
        pack = _make_pack(tmp_path / "p", with_env=False)
        (pack / "lint.py").write_text(_RULE_NO_TODO, encoding="utf-8")
        (pack / "lint").mkdir()
        (pack / "lint" / "_helpers.py").write_text(_RULE_HELPER, encoding="utf-8")
        (pack / "lint" / "check_marker.py").write_text(_RULE_WITH_HELPER, encoding="utf-8")

        both_bad = _task(tmp_path, "both-bad", **{"instruction.md": "TODO FORBIDDEN\n"})
        clean = _task(tmp_path, "clean", **{"instruction.md": "all good\n"})

        create = AsyncMock(side_effect=AssertionError("should fail in precheck"))
        with patch.object(Job, "create", create):
            verdicts_bad = await gate([both_bad], "docker", tmp_path / "jobs", True, pack=pack)
        reason = verdicts_bad[both_bad]["reason"]
        assert "lint [acme/no-todo] instruction.md:1:1: TODO found" in reason
        assert "lint [acme/no-forbidden]: contains forbidden marker" in reason
        assert "disabled-rule" not in reason

        ok_create, _ = _job(tmp_path, [_trial(clean, "oracle", 1.0), _trial(clean, "nop", 0.0)])
        with patch.object(Job, "create", ok_create):
            verdicts_clean = await gate(
                [clean], "docker", tmp_path / "jobs", True, pack=pack, attempts=1
            )
        assert verdicts_clean[clean]["kept"]

    @pytest.mark.asyncio
    async def test_without_pack_nothing_changes(self, tmp_path):
        task = _task(tmp_path, "has-todo", **{"instruction.md": "TODO allowed without pack\n"})
        create, _ = _job(tmp_path, [_trial(task, "oracle", 1.0), _trial(task, "nop", 0.0)])
        with patch.object(Job, "create", create):
            verdicts = await gate([task], "docker", tmp_path / "jobs", True, attempts=1)
        assert verdicts[task]["kept"]
        assert verdicts[task]["rewards"] == {"oracle": 1.0, "nop": 0.0, "cheat": None}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rule_code", "match"),
        [
            (
                'from harbor.lint.rules import rule\n'
                '@rule(name="bare", description="missing namespace")\n'
                "def bare(task): return []\n",
                "namespace",
            ),
            (
                'from harbor.lint.rules import rule\n'
                '@rule(name="acme/dup", description="a")\n'
                "def a(task): return []\n"
                '@rule(name="acme/dup", description="b")\n'
                "def b(task): return []\n",
                "defined twice",
            ),
            ("def broken(:\n", "Could not import lint rules"),
        ],
    )
    async def test_invalid_pack_lint_rules_abort_before_running_or_deleting(
        self, tmp_path, rule_code, match
    ):
        pack = _make_pack(tmp_path / "bad-pack", with_env=False)
        (pack / "lint.py").write_text(rule_code, encoding="utf-8")
        task = _task(tmp_path, "t")
        create = AsyncMock()
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match=match),
        ):
            await gate([task], "docker", tmp_path / "jobs", True, pack=pack)
        create.assert_not_called()
        assert task.exists()

    @pytest.mark.asyncio
    async def test_crashing_lint_rule_aborts_without_deleting_task(self, tmp_path):
        pack = _make_pack(tmp_path / "crash-pack", with_env=False)
        (pack / "lint.py").write_text(
            "from harbor.lint.rules import rule\n"
            '@rule(name="acme/boom", description="crashes")\n'
            "def boom(task):\n"
            "    raise ZeroDivisionError('secret-token')\n",
            encoding="utf-8",
        )
        task = _task(tmp_path, "t")
        create = AsyncMock()
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match=r"acme/boom failed \(ZeroDivisionError\)") as exc_info,
        ):
            await gate([task], "docker", tmp_path / "jobs", True, pack=pack)
        assert "secret-token" not in str(exc_info.value)
        create.assert_not_called()
        assert task.exists()

    def test_cli_gate_reports_pack_lint_drop_without_job_suffix(self, tmp_path):
        pack = _make_pack(tmp_path / "p", with_env=False)
        (pack / "lint.py").write_text(_RULE_NO_TODO, encoding="utf-8")
        task = _task(tmp_path, "todo-task", **{"instruction.md": "TODO finish\n"})
        create = AsyncMock(side_effect=AssertionError("Harbor must not run"))
        with patch.object(Job, "create", create):
            res = CliRunner().invoke(
                app,
                [
                    "gate",
                    str(task),
                    "--pack",
                    str(pack),
                    "--no-solver",
                    "--no-ledger",
                    "--keep-on-drop",
                ],
            )
        assert res.exit_code == 1
        want = "Dropped: todo-task: lint [acme/no-todo] instruction.md:1:1: TODO found"
        assert want in res.output
        assert "(job:" not in res.output
        assert task.exists()
