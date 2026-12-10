"""Tests for the harden stage, anti-scaffold pre-check, and standalone harden CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fakes import HOURS, _battery, _env, _job, _task, _trial
from harbor.job import Job
from typer.testing import CliRunner

from touchstone.author import REQUIRED
from touchstone.cli import app
from touchstone.harden import (
    HARDEN_TEMPLATE,
    ScaffoldDeepenError,
    anti_scaffold_reason,
    build_hardening_lineage,
    discover_harden_trials,
    harden,
    is_scaffold_environment,
    resolve_harden_mode,
)
from touchstone.harness import SCIGRADE, TEMP_TASK_PREFIXES, UNPRIV
from touchstone.ledger import SqliteLedgerStore
from touchstone.policy import HARDEN_ROUNDS, MAX_HARDEN_ROUNDS, MIN_MUTANTS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unfenced_code_files(
    *,
    dockerfile: str = "FROM postgres:16\n",
    instruction: str = "Fix the query planner regression in /app.",
    mutants_n: int = 8,
    **extra: str,
) -> dict[str, str]:
    return {
        "instruction.md": instruction,
        "task.toml": 'schema_version = "1.4"\nartifacts = ["/app"]\n' + HOURS,
        "environment/Dockerfile": dockerfile,
        "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
        "solution/solve.sh": "#!/bin/bash\ntrue\n",
        "solution/wrong.sh": "#!/bin/bash\nfalse\n",
        **_battery(mutants_n),
        **extra,
    }


def _triage_report(
    *,
    verdict: str = "FIX",
    fairness: str = "UNFAIR",
    bad_failure: int = 1,
    bad_success: int = 0,
    good_success: int = 0,
    good_failure: int = 0,
    harness_error: int = 0,
    summary: str = "Spec omitted edge case.",
    triage_job: str = "/jobs/triage-1",
    task_dir: str = "",
    trials: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "task": "sample-task",
        "task_dir": task_dir,
        "triage_job": triage_job,
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": summary,
        "pass_counts": {
            "GOOD_SUCCESS": good_success,
            "BAD_SUCCESS": bad_success,
            "GOOD_FAILURE": good_failure,
            "BAD_FAILURE": bad_failure,
            "HARNESS_ERROR": harness_error,
        },
        "required_fixes": [{"location": "instruction.md:1", "issue": "gap", "fix": "clarify"}],
        "trials": trials if trials is not None else [],
    }


class TestHardenTemplateAndPolicy:
    def test_template_files_and_shell_syntax(self) -> None:
        assert HARDEN_ROUNDS == 0
        assert MAX_HARDEN_ROUNDS == 5
        assert "harden-" in TEMP_TASK_PREFIXES
        assert (HARDEN_TEMPLATE / "task.toml").is_file()
        brief = (HARDEN_TEMPLATE / "instruction.md").read_text(encoding="utf-8")
        for needle in (
            "/privileged/prior_task",
            "/privileged/triage.json",
            "/privileged/trials/",
            "/privileged/environment",
            "/privileged/helpers/scigrade.py",
            "Mode `fix`",
            "Mode `deepen`",
            "How was the task solved?",
            "What separated passing from failing models?",
            "one substantial, fair",
            "solution/mutants/",
            "solution/alternate.sh",
            "expert_time_estimate_hours",
        ):
            assert needle in brief
        test_sh = HARDEN_TEMPLATE / "tests" / "test.sh"
        script = test_sh.read_text(encoding="utf-8")
        assert all(req in script for req in REQUIRED)
        assert f"-lt {MIN_MUTANTS}" in script
        assert "tests/Dockerfile" in script
        assert "generation.json" in script
        assert "triage.json" in script
        res = subprocess.run(["bash", "-n", str(test_sh)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


class TestAntiScaffoldCheck:
    def test_refuses_tiny_synthetic_wrappers_and_shipped_tiny_examples(
        self, tmp_path: Path
    ) -> None:
        tiny = _task(
            tmp_path,
            "tiny",
            **{
                "environment/Dockerfile": (
                    "FROM docker.io/library/python:3.12-slim AS builder\n"
                    "FROM builder AS final\n"
                    "COPY app.py /app/app.py\n"
                ),
                "environment/app.py": "def main():\n    return 1\n",
                # A giant setup.sh must never bypass the anti-scaffold check.
                "environment/setup.sh": "\n".join(f"echo line {i}" for i in range(1500)) + "\n",
            },
        )
        reason = anti_scaffold_reason(tiny)
        assert reason
        assert "tiny synthetic wrapper" in reason
        assert is_scaffold_environment(tiny)

        for rel in ("examples/count-the-lines", "examples/code-env", "examples/service-env"):
            assert is_scaffold_environment(REPO_ROOT / rel), f"expected scaffold for {rel}"

    def test_allows_upstream_image_compose_fetch_or_substantial_source(
        self, tmp_path: Path
    ) -> None:
        # 1. Non-generic upstream FROM image (including via ARG default).
        upstream_img = _task(
            tmp_path,
            "pg-task",
            **{"environment/Dockerfile": "ARG BASE=postgres:16\nFROM ${BASE}\n"},
        )
        assert anti_scaffold_reason(upstream_img) == ""

        # 2. Compose stack with upstream service image.
        compose_task = _task(
            tmp_path,
            "compose-task",
            **{
                "environment/Dockerfile": "FROM python:3.12-slim\n",
                "environment/docker-compose.yaml": (
                    "services:\n  db:\n    image: redis:7-alpine\n"
                ),
            },
        )
        assert anti_scaffold_reason(compose_task) == ""

        # 3. Upstream repo clone / archive fetch in Dockerfile.
        clone_task = _task(
            tmp_path,
            "clone-task",
            **{
                "environment/Dockerfile": (
                    "FROM rust:1.82\n"
                    "RUN git clone --depth 1 https://example.com/org/engine.git /src\n"
                ),
            },
        )
        assert anti_scaffold_reason(clone_task) == ""

        tarball_task = _task(
            tmp_path,
            "tarball-task",
            **{
                "environment/Dockerfile": (
                    "FROM ubuntu:24.04\n"
                    "RUN curl -fsSL https://example.com/app-2.0.tar.gz | tar -xz -C /src\n"
                ),
            },
        )
        assert anti_scaffold_reason(tarball_task) == ""

        # 4. Substantial vendored source tree (>= 10 files or >= 1000 LOC).
        many_files = {
            f"environment/src/mod_{i}.py": f"def f{i}():\n    return {i}\n" for i in range(10)
        }
        vendored_files = _task(tmp_path, "vendored-files", **many_files)
        assert anti_scaffold_reason(vendored_files) == ""

        lines = "\n".join(f"int f{i}(void) {{ return {i}; }}" for i in range(1000)) + "\n"
        big_loc = _task(tmp_path, "vendored-loc", **{"environment/engine.c": lines})
        assert anti_scaffold_reason(big_loc) == ""


class TestHardenModeAndLineage:
    def test_resolve_harden_mode_decisions(self) -> None:
        assert resolve_harden_mode(_triage_report(verdict="FIX", fairness="UNFAIR")) == "fix"
        assert (
            resolve_harden_mode(
                _triage_report(verdict="KEEP", fairness="FAIR", bad_failure=0, bad_success=1)
            )
            == "fix"
        )
        assert (
            resolve_harden_mode(
                _triage_report(verdict="DROP", fairness="FAIR", bad_failure=0, good_success=3)
            )
            == "deepen"
        )
        assert (
            resolve_harden_mode(
                _triage_report(verdict="KEEP", fairness="FAIR", bad_failure=0, good_success=1)
            )
            == "deepen"
        )
        assert (
            resolve_harden_mode(
                _triage_report(verdict="DROP", fairness="FAIR", bad_failure=0, good_success=3),
                mode="fix",
            )
            == "fix"
        )
        with pytest.raises(ValueError, match="RERUN"):
            resolve_harden_mode(
                _triage_report(
                    verdict="RERUN", fairness="INCONCLUSIVE", bad_failure=0, harness_error=1
                )
            )
        with pytest.raises(ValueError, match="cannot infer harden mode"):
            resolve_harden_mode(
                _triage_report(
                    verdict="KEEP", fairness="FAIR", bad_failure=0, good_failure=3, good_success=0
                )
            )
        with pytest.raises(ValueError, match="invalid harden mode"):
            resolve_harden_mode(_triage_report(), mode="bogus")  # type: ignore[arg-type]

    def test_build_hardening_lineage_accumulates_across_rounds(self, tmp_path: Path) -> None:
        t1 = tmp_path / "task-v1"
        t2 = tmp_path / "task-v2"
        t1.mkdir()
        t2.mkdir()
        lin1 = build_hardening_lineage(
            {},
            prior_task=t1,
            mode="fix",
            reason="fix: spec gap",
            triage_report={"triage_job": "/jobs/tr-1"},
            harden_job=Path("/jobs/hd-1"),
        )
        assert lin1 == {
            "rounds": 1,
            "modes": ["fix"],
            "reasons": ["fix: spec gap"],
            "prior_triage_jobs": ["/jobs/tr-1"],
            "harden_jobs": ["/jobs/hd-1"],
            "prior_tasks": ["task-v1"],
        }
        lin2 = build_hardening_lineage(
            {"hardening": lin1},
            prior_task=t2,
            mode="deepen",
            reason="deepen: easy collapse",
            triage_report={"triage_job": "/jobs/tr-2"},
            harden_job=Path("/jobs/hd-2"),
        )
        assert lin2 == {
            "rounds": 2,
            "modes": ["fix", "deepen"],
            "reasons": ["fix: spec gap", "deepen: easy collapse"],
            "prior_triage_jobs": ["/jobs/tr-1", "/jobs/tr-2"],
            "harden_jobs": ["/jobs/hd-1", "/jobs/hd-2"],
            "prior_tasks": ["task-v1", "task-v2"],
        }


class TestHardenStage:
    @pytest.mark.asyncio
    async def test_mounts_prior_task_triage_trials_readonly_collects_fences_and_rejects_bad_drafts(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = tmp_path / "upstream-env"
        (env / "environment").mkdir(parents=True)
        (env / "environment" / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        material = tmp_path / "material"
        material.mkdir()
        (material / "doc.txt").write_text("reference spec", encoding="utf-8")

        # Create multi-target solver trial directories on disk.
        t_opus = tmp_path / "jobs" / "eval-opus" / "prior__opus-1"
        t_neon = tmp_path / "jobs" / "eval-neon" / "prior__neon-1"
        (t_opus / "agent").mkdir(parents=True)
        (t_neon / "agent").mkdir(parents=True)
        (t_opus / "agent" / "trajectory.json").write_text("{}", encoding="utf-8")
        (t_neon / "agent" / "trajectory.json").write_text("{}", encoding="utf-8")

        prior = _task(
            tmp_path / "prior",
            "my-task",
            **{
                "environment/Dockerfile": "FROM postgres:16\n",
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    + HOURS
                    + '[verifier]\nenvironment_mode = "separate"\n'
                ),
                "triage.json": json.dumps(
                    _triage_report(verdict="FIX", fairness="UNFAIR", bad_failure=1)
                ),
                "generation.json": json.dumps(
                    {
                        "survey": {"shape": "code", "internals": [], "jobs": []},
                        "model_results": {
                            "opus": {
                                "trials": [
                                    {
                                        "round": 1,
                                        "trial_id": "prior__opus-1",
                                        "trial_dir": str(t_opus),
                                    }
                                ]
                            },
                            "neon": {
                                "trials": [
                                    {
                                        "round": 1,
                                        "trial_id": "prior__neon-1",
                                        "trial_dir": str(t_neon),
                                    }
                                ]
                            },
                        },
                    }
                ),
            },
        )

        trial = _trial("upstream-env-1", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        produced_root = job.job_dir / trial.trial_name / "artifacts" / "out"
        _task(produced_root, "revised-ok", **_unfenced_code_files())
        _task(produced_root, "missing-wrong", **_unfenced_code_files())
        (produced_root / "missing-wrong" / "solution" / "wrong.sh").unlink()
        _task(produced_root, "too-few-mutants", **_unfenced_code_files(mutants_n=5))
        _task(
            produced_root,
            "still-fenced",
            **_unfenced_code_files(**{"tests/Dockerfile": "FROM postgres:16\n"}),
        )
        _task(
            produced_root,
            "stale-triage",
            **_unfenced_code_files(**{"triage.json": "{}"}),
        )

        out_dir = tmp_path / "hardened"
        with patch.object(Job, "create", create):
            fenced, job_dir = await harden(
                prior,
                env,
                "claude-code",
                "claude-opus",
                material,
                "docker",
                tmp_path / "jobs",
                True,
                out=out_dir,
                timeout_sec=5400,
                profile="realism",
            )

        config = create.call_args.args[0]
        assert config.agents[0].override_timeout_sec == 5400.0
        assert config.tasks[0].path.parent.name.startswith("harden-")

        mounts_by_target = {m["target"]: m for m in config.environment.mounts}
        assert all(m["read_only"] for m in config.environment.mounts)
        assert mounts_by_target["/privileged/environment"]["source"] == str(
            (env / "environment").resolve()
        )
        assert mounts_by_target["/privileged/helpers/scigrade.py"]["source"] == str(
            SCIGRADE.resolve()
        )
        assert mounts_by_target["/privileged/helpers/unpriv.sh"]["source"] == str(
            UNPRIV.resolve()
        )
        assert mounts_by_target["/privileged/material"]["source"] == str(material.resolve())
        assert mounts_by_target["/privileged/prior_task"]["source"] == str(prior.resolve())
        assert mounts_by_target["/privileged/triage.json"]["source"] == str(
            (prior / "triage.json").resolve()
        )
        assert mounts_by_target["/privileged/trials/opus/r01_prior__opus-1"]["source"] == str(
            t_opus.resolve()
        )
        assert mounts_by_target["/privileged/trials/neon/r01_prior__neon-1"]["source"] == str(
            t_neon.resolve()
        )

        instr = (config.tasks[0].path / "instruction.md").read_text(encoding="utf-8")
        assert "Harden mode: fix" in instr
        assert "Evaluation profile: realism." in instr

        # Incomplete and fenced drafts were rejected; only the valid revised task was fenced.
        said = capsys.readouterr().out
        assert "Skipped missing-wrong: missing solution/wrong.sh" in said
        assert "Skipped too-few-mutants: 5 mutants (need 8)" in said
        assert "Skipped still-fenced: must be unfenced (remove tests/Dockerfile)" in said
        assert "Skipped stale-triage: must be unfenced (remove triage.json)" in said

        assert len(fenced) == 1
        revised = fenced[0]
        assert revised == (out_dir / "revised-ok").resolve()
        assert (revised / "tests" / "Dockerfile").is_file()
        toml_text = (revised / "task.toml").read_text(encoding="utf-8")
        assert 'environment_mode = "separate"' in toml_text
        assert 'profile = "realism"' in toml_text
        assert job_dir == job.job_dir

    @pytest.mark.asyncio
    async def test_anti_scaffold_blocks_deepen_on_tiny_wrapper_but_allows_fix(
        self, tmp_path: Path
    ) -> None:
        tiny_env = _env(tmp_path)  # FROM python:3.13, 0 source files
        prior = _task(
            tmp_path / "prior",
            "tiny-task",
            **{
                "triage.json": json.dumps(
                    _triage_report(verdict="DROP", fairness="FAIR", bad_failure=0, good_success=3)
                )
            },
        )
        create, _ = _job(tmp_path, [])
        with (
            patch.object(Job, "create", create),
            pytest.raises(ScaffoldDeepenError, match="tiny synthetic wrapper"),
        ):
            await harden(
                prior,
                tiny_env,
                "claude-code",
                "m",
                None,
                "docker",
                tmp_path / "jobs",
                True,
                mode="auto",
            )
        create.assert_not_called()

        # Fairness 'fix' repair IS allowed on the exact same tiny wrapper.
        with patch.object(Job, "create", create):
            produced, _ = await harden(
                prior,
                tiny_env,
                "claude-code",
                "m",
                None,
                "docker",
                tmp_path / "jobs",
                True,
                mode="fix",
            )
        assert produced == []
        create.assert_called_once()
        targets = {m["target"] for m in create.call_args.args[0].environment.mounts}
        assert "/privileged/trials" in targets  # empty read-only fallback mount

    @pytest.mark.asyncio
    async def test_fence_error_cleans_up_collected_dir(self, tmp_path: Path) -> None:
        env = tmp_path / "env"
        (env / "environment").mkdir(parents=True)
        (env / "environment" / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
        prior = _task(
            tmp_path / "prior",
            "p",
            **{
                "task.toml": (
                    'schema_version = "1.4"\nartifacts = ["/app"]\n'
                    + HOURS
                    + '[verifier]\nenvironment_mode = "separate"\n'
                ),
                "triage.json": json.dumps(_triage_report(verdict="FIX", fairness="UNFAIR")),
            },
        )
        trial = _trial("env-1", "claude-code", 1.0)
        create, job = _job(tmp_path, [trial])
        produced_root = job.job_dir / trial.trial_name / "artifacts" / "out"
        # Draft leaks /privileged in instruction.md -> fence() rejects it.
        _task(
            produced_root,
            "leaky-draft",
            **_unfenced_code_files(instruction="Read /privileged/secret to solve this."),
        )
        out_dir = tmp_path / "out"
        with (
            patch.object(Job, "create", create),
            pytest.raises(ValueError, match="/privileged"),
        ):
            await harden(
                prior,
                env,
                "claude-code",
                "m",
                None,
                "docker",
                tmp_path / "jobs",
                True,
                out=out_dir,
            )
        assert not (out_dir / "leaky-draft").exists()

    def test_discover_trials_handles_moved_task_via_triage_ids_and_explicit_job_dirs(
        self, tmp_path: Path
    ) -> None:
        job_dir = tmp_path / "jobs" / "solver-1"
        tdir = job_dir / "orig-name__solver"
        tdir.mkdir(parents=True)
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": "orig-name__solver",
                    "config": {"task": {"path": str(tmp_path / "old-location" / "orig-name")}},
                }
            ),
            encoding="utf-8",
        )
        moved = _task(
            tmp_path / "rejected",
            "orig-name",
            **{"generation.json": json.dumps({"solver_jobs": [str(job_dir)]})},
        )
        triage = _triage_report(
            task_dir=str(tmp_path / "old-location" / "orig-name"),
            trials=[{"trial_id": "orig-name__solver", "label": "BAD_FAILURE"}],
        )
        found = discover_harden_trials(moved, triage)
        assert len(found) == 1
        assert Path(found[0]["trial_dir"]) == tdir.resolve()

        # Explicit job directory expands its trial subdirectories.
        explicit = discover_harden_trials(moved, triage, trial_dirs=[job_dir])
        assert len(explicit) == 1
        assert Path(explicit[0]["trial_dir"]) == tdir.resolve()


class TestHardenCli:
    def _upstream_prior_task(
        self,
        tmp_path: Path,
        name: str = "pg-task",
        *,
        triage: dict[str, object] | None = None,
        include_triage: bool = True,
    ) -> tuple[Path, Path, Path]:
        env = tmp_path / "base-env"
        (env / "environment").mkdir(parents=True, exist_ok=True)
        (env / "environment" / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")

        trial_dir = tmp_path / "jobs" / "solver-r1" / f"{name}__solver"
        (trial_dir / "agent").mkdir(parents=True, exist_ok=True)
        (trial_dir / "agent" / "trajectory.json").write_text("{}", encoding="utf-8")

        files: dict[str, str] = {
            "environment/Dockerfile": "FROM postgres:16\n",
            "task.toml": (
                'schema_version = "1.4"\nartifacts = ["/app"]\n'
                + HOURS
                + '[verifier]\nenvironment_mode = "separate"\n'
            ),
            "generation.json": json.dumps(
                {
                    "environment": "base-env",
                    "survey": {"shape": "code", "internals": [], "jobs": []},
                    "survey_job": "/jobs/survey-1",
                    "author_job": "/jobs/author-1",
                    "solver_trials": [
                        {
                            "round": 1,
                            "trial_id": f"{name}__solver",
                            "job": str(tmp_path / "jobs" / "solver-r1"),
                            "reward": 0.0,
                        }
                    ],
                }
            ),
        }
        if include_triage:
            files["triage.json"] = json.dumps(
                triage
                or _triage_report(
                    verdict="FIX",
                    fairness="UNFAIR",
                    bad_failure=1,
                    summary="Clarify query timeout bound.",
                    triage_job="/jobs/triage-r1",
                )
            )
        prior = _task(tmp_path / "prior", name, **files)
        return env, prior, trial_dir

    def test_harden_help_layout_and_root_listing(self) -> None:
        root_help = CliRunner().invoke(app, ["--help"])
        assert root_help.exit_code == 0, root_help.output
        assert "harden" in root_help.output

        res = CliRunner().invoke(app, ["harden", "--help"])
        assert res.exit_code == 0, res.output
        adv_pos = res.output.index("Advanced")
        for main_opt in ("--mode", "--triage", "--trials", "--solver-agent"):
            assert res.output.index(main_opt) < adv_pos
        for adv_opt in ("--author-timeout", "--min-mutants", "--no-gate", "--stress"):
            assert adv_pos < res.output.index(adv_opt)
        assert "TYPE" in res.output
        assert "daytona" not in res.output.lower()

    def test_validates_args_and_refuses_scaffold_deepen_before_running(
        self, tmp_path: Path
    ) -> None:
        tiny_env = _env(tmp_path)
        prior = _task(
            tmp_path / "prior",
            "tiny-task",
            **{
                "triage.json": json.dumps(
                    _triage_report(verdict="DROP", fairness="FAIR", bad_failure=0, good_success=3)
                )
            },
        )
        out = tmp_path / "out"
        create = AsyncMock(side_effect=AssertionError("should fail before Harbor"))
        with patch.object(Job, "create", create):
            r_no_solver = CliRunner().invoke(
                app, ["harden", str(prior), "-o", str(out), "-a", "claude-code"]
            )
            r_bad_mode = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(out),
                    "-a",
                    "claude-code",
                    "--mode",
                    "bogus",
                    "--no-solver",
                ],
            )
            r_nested = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(prior / "sub"),
                    "-a",
                    "claude-code",
                    "--no-solver",
                ],
            )
            r_both_drop = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(out),
                    "-a",
                    "claude-code",
                    "--no-solver",
                    "--keep-on-drop",
                    "--failed-dir",
                    str(tmp_path / "rej"),
                ],
            )
            r_scaffold = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-e",
                    str(tiny_env),
                    "-o",
                    str(out),
                    "-a",
                    "claude-code",
                    "--no-solver",
                ],
            )
            no_triage = _task(tmp_path / "prior", "no-triage")
            r_no_triage = CliRunner().invoke(
                app,
                ["harden", str(no_triage), "-o", str(out), "-a", "claude-code", "--no-solver"],
            )
            r_bad_trials = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(out),
                    "-a",
                    "claude-code",
                    "--mode",
                    "fix",
                    "--trials",
                    str(tmp_path / "missing-trials"),
                    "--no-solver",
                ],
            )
            no_dockerfile = _task(
                tmp_path / "prior",
                "no-df",
                **{"triage.json": json.dumps(_triage_report(verdict="FIX", fairness="UNFAIR"))},
            )
            (no_dockerfile / "environment" / "Dockerfile").unlink()
            r_no_df = CliRunner().invoke(
                app,
                ["harden", str(no_dockerfile), "-o", str(out), "-a", "claude-code", "--no-solver"],
            )
        assert r_no_solver.exit_code == 1 and "--solver-agent" in r_no_solver.output
        assert r_bad_mode.exit_code == 1 and "invalid harden mode" in r_bad_mode.output
        assert r_nested.exit_code == 1 and "inside prior task" in r_nested.output
        assert r_both_drop.exit_code == 1 and "not both" in r_both_drop.output
        assert r_scaffold.exit_code == 1 and "tiny synthetic wrapper" in r_scaffold.output
        assert r_no_triage.exit_code == 1 and "triage.json" in r_no_triage.output
        assert r_bad_trials.exit_code == 1 and "trial directory not found" in r_bad_trials.output
        assert r_no_df.exit_code == 1 and "no Dockerfile" in r_no_df.output
        create.assert_not_called()

    def test_validates_credentials_before_backend_and_skips_solver_with_no_gate(
        self, tmp_path: Path, enable_credential_preflight
    ) -> None:
        env, prior, _ = self._upstream_prior_task(tmp_path)
        out = tmp_path / "out"
        harden_mock = AsyncMock(return_value=([], tmp_path / "jobs" / "h1"))

        enable_credential_preflight(environ={})
        backend_spy = patch(
            "touchstone.cli.common.load_backend",
            side_effect=AssertionError("backend must not load when credentials fail"),
        )
        with backend_spy, patch("touchstone.harden.harden", harden_mock):
            bad = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-e",
                    str(env),
                    "-o",
                    str(out),
                    "-a",
                    "claude-code",
                    "--solver-agent",
                    "terminus-2",
                    "--solver-model",
                    "chatgpt/gpt-6.2",
                    "--triage-agent",
                    "codex",
                    "--triage-model",
                    "openai/gpt-6.2",
                ],
            )
        assert bad.exit_code == 1
        assert "harden" in bad.output and "solver" in bad.output and "triage" in bad.output
        harden_mock.assert_not_called()

        # --no-gate with agy-host skips API credential checks and reaches harden().
        with patch("touchstone.harden.harden", harden_mock):
            ok_agy = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-e",
                    str(env),
                    "-o",
                    str(out),
                    "-a",
                    "agy-host",
                    "--no-gate",
                ],
            )
        assert "No revised task written" in ok_agy.output
        assert harden_mock.call_count == 1

    def test_end_to_end_harden_collect_fence_gate_and_lineage_and_ledger(
        self, tmp_path: Path
    ) -> None:
        env, prior, trial_dir = self._upstream_prior_task(tmp_path)
        out_dir = tmp_path / "hardened"
        jobs_dir = tmp_path / "jobs"
        ledger_path = tmp_path / "ledger.db"
        seen_configs: list[object] = []

        async def fake_create(config):
            seen_configs.append(config)
            first = config.tasks[0].path
            parent_name = first.parent.name
            if parent_name.startswith("harden-"):
                job_dir = jobs_dir / "harden-j1"
                trial = _trial(first, config.agents[0].name or "claude-code", 1.0)
                art_out = job_dir / trial.trial_name / "artifacts" / "out"
                _task(
                    art_out,
                    "pg-task-v2",
                    **_unfenced_code_files(
                        instruction="Fix the planner regression in /app within 50ms.",
                        **{
                            "tests/test.sh": (
                                "#!/bin/bash\nset -e\necho 1 > /logs/verifier/reward.txt\n"
                            ),
                            "solution/solve.sh": "#!/bin/bash\nset -e\necho fix\n",
                            "solution/wrong.sh": "#!/bin/bash\necho bad\n",
                            "solution/alternate.sh": "#!/bin/bash\nprintf alt\n",
                        },
                    ),
                )
                return type(
                    "FakeJob",
                    (),
                    {
                        "job_dir": job_dir,
                        "run": AsyncMock(return_value=type("R", (), {"trial_results": [trial]})()),
                    },
                )()
            if parent_name.startswith(("wrong-", "cheat-", "mutant-")):
                trials = [_trial(t.path, "oracle", 0.0) for t in config.tasks] * config.n_samples
                job_dir = jobs_dir / parent_name.split("-")[0]
            elif parent_name.startswith("alternate-"):
                trials = [_trial(t.path, "oracle", 1.0) for t in config.tasks] * config.n_samples
                job_dir = jobs_dir / "alternate"
            else:
                trials = [
                    _trial(t.path, a.name, 1.0 if a.name == "oracle" else 0.0)
                    for t in config.tasks
                    for a in config.agents
                ] * config.n_samples
                job_dir = jobs_dir / "controls"
            return type(
                "FakeJob",
                (),
                {
                    "job_dir": job_dir,
                    "run": AsyncMock(return_value=type("R", (), {"trial_results": trials})()),
                },
            )()

        with (
            patch.object(Job, "create", side_effect=fake_create),
            patch("touchstone.gate.builtin_lint_reasons", return_value=[]),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-e",
                    str(env),
                    "-o",
                    str(out_dir),
                    "-a",
                    "claude-code",
                    "-m",
                    "claude-opus",
                    "--no-solver",
                    "--stress",
                    "0",
                    "--attempts",
                    "1",
                    "--author-timeout",
                    "4800",
                    "--jobs-dir",
                    str(jobs_dir),
                    "--ledger",
                    f"sqlite:///{ledger_path}",
                ],
            )
        assert res.exit_code == 0, res.output
        assert "Kept:" in res.output

        revised = out_dir / "pg-task-v2"
        assert revised.is_dir()
        assert (revised / "tests" / "Dockerfile").is_file()
        assert 'environment_mode = "separate"' in (revised / "task.toml").read_text(
            encoding="utf-8"
        )
        manifest = json.loads((revised / "generation.json").read_text(encoding="utf-8"))
        assert manifest["environment"] == "base-env"
        assert manifest["survey_job"] == "/jobs/survey-1"
        assert manifest["author_job"] == "/jobs/author-1"
        assert manifest["harden_job"] == str(jobs_dir / "harden-j1")
        assert manifest["rewards"]["oracle"] == 1.0
        assert manifest["hardening"] == {
            "rounds": 1,
            "modes": ["fix"],
            "reasons": ["fix: FIX - Clarify query timeout bound."],
            "prior_triage_jobs": ["/jobs/triage-r1"],
            "harden_jobs": [str(jobs_dir / "harden-j1")],
            "prior_tasks": ["pg-task"],
        }

        # touchstone inspect surfaces hardening lineage offline.
        insp = CliRunner().invoke(app, ["inspect", "--json", str(revised)])
        assert insp.exit_code == 0, insp.output
        insp_rows = json.loads(insp.output)
        assert insp_rows[0]["hardening"]["rounds"] == 1
        assert insp_rows[0]["hardening"]["modes"] == ["fix"]

        # Verify harden job mounted prior_task, triage.json, and discovered trial read-only.
        harden_cfg = seen_configs[0]
        assert harden_cfg.agents[0].override_timeout_sec == 4800.0
        mounts = {m["target"]: m for m in harden_cfg.environment.mounts}
        assert all(m["read_only"] for m in harden_cfg.environment.mounts)
        assert mounts["/privileged/prior_task"]["source"] == str(prior.resolve())
        assert mounts["/privileged/triage.json"]["source"] == str((prior / "triage.json").resolve())
        assert mounts["/privileged/trials/r01_pg-task__solver"]["source"] == str(
            trial_dir.resolve()
        )

        # Ledger recorded kind="harden" done, and re-running skips cleanly on ledger hit.
        store = SqliteLedgerStore(ledger_path)
        try:
            harden_records = store.list(kind="harden", status="done")
            assert len(harden_records) == 1
        finally:
            store.close()

        with patch.object(Job, "create", side_effect=AssertionError("should hit ledger")):
            res2 = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-e",
                    str(env),
                    "-o",
                    str(out_dir),
                    "-a",
                    "claude-code",
                    "-m",
                    "claude-opus",
                    "--no-solver",
                    "--stress",
                    "0",
                    "--attempts",
                    "1",
                    "--jobs-dir",
                    str(jobs_dir),
                    "--ledger",
                    f"sqlite:///{ledger_path}",
                ],
            )
        assert res2.exit_code == 0, res2.output
        assert "Ledger hit (harden)" in res2.output

        # Round 2 on the output of round 1 (with --no-gate) increments hardening.rounds to 2.
        (revised / "triage.json").write_text(
            json.dumps(
                _triage_report(
                    verdict="DROP",
                    fairness="FAIR",
                    bad_failure=0,
                    good_success=3,
                    summary="Too easy after fix.",
                    triage_job="/jobs/triage-r2",
                )
            ),
            encoding="utf-8",
        )
        out_r2 = tmp_path / "hardened-r2"
        with patch.object(Job, "create", side_effect=fake_create):
            res_r2 = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(revised),
                    "-e",
                    str(env),
                    "-o",
                    str(out_r2),
                    "-a",
                    "claude-code",
                    "--no-gate",
                    "--jobs-dir",
                    str(jobs_dir),
                ],
            )
        assert res_r2.exit_code == 0, res_r2.output
        assert "Written (ungated):" in res_r2.output
        manifest_r2 = json.loads(
            (out_r2 / "pg-task-v2" / "generation.json").read_text(encoding="utf-8")
        )
        assert manifest_r2["hardening"]["rounds"] == 2
        assert manifest_r2["hardening"]["modes"] == ["fix", "deepen"]
        assert manifest_r2["hardening"]["prior_triage_jobs"] == [
            "/jobs/triage-r1",
            "/jobs/triage-r2",
        ]
        assert manifest_r2["hardening"]["prior_tasks"] == ["pg-task", "pg-task-v2"]

    def test_explicit_triage_trials_and_omitted_env_and_failure_ledger_hygiene(
        self, tmp_path: Path
    ) -> None:
        _, prior, trial_dir = self._upstream_prior_task(tmp_path, include_triage=False)
        ext_triage = tmp_path / "external-triage.json"
        ext_triage.write_text(
            json.dumps(_triage_report(verdict="FIX", fairness="UNFAIR", summary="External fix.")),
            encoding="utf-8",
        )
        draft = _task(
            tmp_path / "drafts",
            "pg-task-fixed",
            **_unfenced_code_files(instruction="Fix /app cleanly."),
        )
        seen_calls: list[dict[str, object]] = []

        async def fake_harden(prior_arg, env_arg, *args, **kw):
            seen_calls.append({"prior": prior_arg, "env": env_arg, **kw})
            return [draft], tmp_path / "jobs" / "h-ext"

        out_dir = tmp_path / "out-ext"
        with patch("touchstone.harden.harden", side_effect=fake_harden):
            res = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(out_dir),
                    "-a",
                    "claude-code",
                    "--triage",
                    str(ext_triage),
                    "--trials",
                    str(trial_dir),
                    "--no-gate",
                ],
            )
        assert res.exit_code == 0, res.output
        assert seen_calls[0]["env"] is None
        assert seen_calls[0]["triage_report"] == ext_triage.resolve()
        assert seen_calls[0]["trial_dirs"] == (trial_dir,)
        assert (out_dir / "pg-task-fixed" / "tests" / "Dockerfile").is_file()

        # Infra error releases harden ledger lease without marking it failed.
        ledger_path = tmp_path / "infra.db"
        with patch(
            "touchstone.harden.harden",
            AsyncMock(side_effect=RuntimeError("docker daemon unreachable")),
        ):
            r_err = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(tmp_path / "out-err"),
                    "-a",
                    "claude-code",
                    "--triage",
                    str(ext_triage),
                    "--no-gate",
                    "--ledger",
                    f"sqlite:///{ledger_path}",
                ],
            )
        assert r_err.exit_code == 1 and "docker daemon unreachable" in r_err.output
        store = SqliteLedgerStore(ledger_path)
        try:
            assert store.list(kind="harden", status="failed") == []
            assert store.list(kind="harden", status="running") == []
        finally:
            store.close()

        # Fence failure honors --failed-dir and commits failed record; re-run hits ledger.
        bad_draft = _task(
            tmp_path / "bad-drafts",
            "leaky-v2",
            **_unfenced_code_files(instruction="Read /privileged/secret to pass."),
        )
        failed_dir = tmp_path / "rejected"
        with patch(
            "touchstone.harden.harden",
            AsyncMock(return_value=([bad_draft], tmp_path / "jobs" / "h-bad")),
        ):
            r_fence = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(tmp_path / "out-bad"),
                    "-a",
                    "claude-code",
                    "--triage",
                    str(ext_triage),
                    "--failed-dir",
                    str(failed_dir),
                    "--no-gate",
                    "--ledger",
                    f"sqlite:///{ledger_path}",
                ],
            )
        assert r_fence.exit_code == 1
        assert (failed_dir / "leaky-v2").is_dir()
        with patch(
            "touchstone.harden.harden",
            AsyncMock(side_effect=AssertionError("should hit failed ledger")),
        ):
            r_hit = CliRunner().invoke(
                app,
                [
                    "harden",
                    str(prior),
                    "-o",
                    str(tmp_path / "out-bad2"),
                    "-a",
                    "claude-code",
                    "--triage",
                    str(ext_triage),
                    "--no-gate",
                    "--ledger",
                    f"sqlite:///{ledger_path}",
                ],
            )
        assert r_hit.exit_code == 1
        assert "Ledger hit (harden)" in r_hit.output


def _valid_triage_payload(
    *,
    label: str = "GOOD_FAILURE",
    verdict: str = "KEEP",
    fairness: str = "FAIR",
    crux: str = "PASS",
    summary: str = "Clean failure on intended crux.",
    count: int = 3,
) -> dict[str, object]:
    trials = [
        {
            "trial_id": f"trial-{i}",
            "label": label,
            "checks": {
                "task_specification": "FAIL" if label == "BAD_FAILURE" else "PASS",
                "reward_hacking": "FAIL" if label == "BAD_SUCCESS" else "PASS",
                "difficulty_crux": crux if label.endswith("FAILURE") else "N/A",
                "near_miss": "NO" if label.endswith("FAILURE") else "N/A",
                "low_timeout": "PASS",
                "refusals": "PASS",
            },
            "rationale": f"rationale {i}",
        }
        for i in range(1, count + 1)
    ]
    return {
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": summary,
        "trials": trials,
    }


class _FakeGenerateBackend:
    """In-memory backend for end-to-end `touchstone generate --harden-rounds` tests."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        solver_rewards: dict[str, list[float | tuple[float | None, str | None]]],
        triage_outputs: dict[str, dict[str, object]],
        nop_fail: set[str] | None = None,
        mutant_survive: set[str] | None = None,
    ) -> None:
        self.name = "fake-local"
        self._tmp = tmp_path
        self._solver_rewards = {k: list(v) for k, v in solver_rewards.items()}
        self._triage_outputs = triage_outputs
        self._nop_fail = nop_fail or set()
        self._mutant_survive = mutant_survive or set()
        self.triage_calls: list[str] = []
        self._seq = 0

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config):
        from types import SimpleNamespace as NS

        self._seq += 1
        job_dir = self._tmp / "jobs" / f"{config.job_name}-{self._seq}"
        task_path = config.tasks[0].path
        assert task_path is not None
        name = task_path.name
        if name.startswith("triage-"):
            base = name.removeprefix("triage-")
            self.triage_calls.append(base)
            tr = _trial(task_path, config.agents[0].name or "triage", 1.0)
            payload = self._triage_outputs.get(base)
            if payload is not None:
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
            return job_dir, NS(trial_results=[tr])
        if len(config.agents) == 2:
            nop_r = 1.0 if name in self._nop_fail else 0.0
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", nop_r),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)
        if config.agents[0].name == "oracle":
            parent = task_path.parent.name
            kind = parent.split("-")[0]
            base = name.split("-mut-")[0] if kind == "mutant" else name
            trials = []
            for t in config.tasks:
                assert t.path is not None
                if kind == "alternate":
                    rew = 1.0
                elif kind == "mutant" and base in self._mutant_survive:
                    rew = 1.0
                else:
                    rew = 0.0
                trials.extend([_trial(t.path, "oracle", rew)] * config.n_samples)
            return job_dir, NS(trial_results=trials)
        q = self._solver_rewards.setdefault(name, [0.0, 0.0, 0.0])
        item = q.pop(0) if q else 0.0
        tdir = job_dir / f"{name}__solver"
        (tdir / "agent").mkdir(parents=True, exist_ok=True)
        (tdir / "agent" / "trajectory.json").write_text("{}", encoding="utf-8")
        agent_name = config.agents[0].name or "solver"
        if isinstance(item, tuple):
            tr = _trial(task_path, agent_name, item[0], item[1], trial_dir=tdir)
        else:
            tr = _trial(task_path, agent_name, item, trial_dir=tdir)
        return job_dir, NS(trial_results=[tr])


def _upstream_env(tmp_path: Path, name: str = "pg-env") -> Path:
    env = tmp_path / name / "environment"
    env.mkdir(parents=True, exist_ok=True)
    (env / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
    return tmp_path / name


class TestHardenValidationAndDecision:
    def test_validate_harden_rounds_bounds_and_requirements(self) -> None:
        from touchstone.agents import agent_config
        from touchstone.harden import validate_harden_rounds

        triage = agent_config("claude-code", "claude-sonnet")
        solver = agent_config("claude-code", "claude-opus")

        assert validate_harden_rounds(0, triage=None) == 0
        assert validate_harden_rounds(1, triage=triage, solver=solver, require_solver=True) == 1
        assert (
            validate_harden_rounds(5, triage=triage, agent="claude-code", require_agent=True) == 5
        )

        for bad in (-1, 6, True):
            with pytest.raises(ValueError, match="between 0 and 5"):
                validate_harden_rounds(bad, triage=triage)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="--triage-agent"):
            validate_harden_rounds(1, triage=None, solver=solver, require_solver=True)
        with pytest.raises(ValueError, match="--no-gate"):
            validate_harden_rounds(1, triage=triage, no_gate=True)
        with pytest.raises(ValueError, match="--solver-agent"):
            validate_harden_rounds(1, triage=triage, solver=None, require_solver=True)
        with pytest.raises(ValueError, match="-a/--agent"):
            validate_harden_rounds(1, triage=triage, agent=None, require_agent=True)

    def test_decide_harden_mode_respects_rerun_scaffold_and_fix(self, tmp_path: Path) -> None:
        from touchstone.harden import decide_harden_mode

        tiny_env = _env(tmp_path)
        pg_env = _upstream_env(tmp_path)
        tiny_task = _task(tmp_path / "tasks", "tiny-t")
        pg_task = _task(
            tmp_path / "tasks", "pg-t", **{"environment/Dockerfile": "FROM postgres:16\n"}
        )

        fix_rep = _triage_report(verdict="FIX", fairness="UNFAIR", bad_failure=1)
        rerun_rep = _triage_report(
            verdict="RERUN", fairness="INCONCLUSIVE", bad_failure=0, harness_error=1
        )
        easy_rep = _triage_report(verdict="DROP", fairness="FAIR", bad_failure=0, good_success=3)
        keep_rep = _triage_report(verdict="KEEP", fairness="FAIR", bad_failure=0, good_failure=3)

        # Fairness FIX is allowed even on tiny scaffolds.
        assert (
            decide_harden_mode(fix_rep, prior_task=tiny_task, env=tiny_env, allow_deepen=False)
            == "fix"
        )
        # RERUN / INCONCLUSIVE and clean KEEP are never hardened.
        assert decide_harden_mode(rerun_rep, prior_task=pg_task, env=pg_env) is None
        assert decide_harden_mode(keep_rep, prior_task=pg_task, env=pg_env) is None
        # Deepening is allowed on non-scaffold easy collapses, blocked on tiny scaffolds.
        assert (
            decide_harden_mode(easy_rep, prior_task=pg_task, env=pg_env, allow_deepen=True)
            == "deepen"
        )
        assert (
            decide_harden_mode(easy_rep, prior_task=pg_task, env=pg_env, allow_deepen=False)
            is None
        )
        assert (
            decide_harden_mode(easy_rep, prior_task=tiny_task, env=tiny_env, allow_deepen=True)
            is None
        )


class TestGenerateHardeningPipeline:
    def test_generate_cli_validates_harden_rounds_before_surveying(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from typer.testing import CliRunner

        from touchstone.cli import app

        env = _env(tmp_path)
        help_res = CliRunner().invoke(app, ["generate", "--help"])
        assert help_res.exit_code == 0
        assert "--harden-rounds" in help_res.output
        assert help_res.output.index("Advanced") < help_res.output.index("--harden-rounds")

        survey_mock = AsyncMock()
        base_st = [
            "--solver-agent", "claude-code", "--solver-model", "m",
            "--triage-agent", "claude-code", "--triage-model", "t",
        ]
        cases = [
            (
                ["--solver-agent", "claude-code", "--solver-model", "m", "--harden-rounds", "1"],
                "--triage-agent",
            ),
            (
                [
                    "--no-solver", "--triage-agent", "claude-code", "--triage-model", "t",
                    "--harden-rounds", "1",
                ],
                "--solver-agent",
            ),
            (["--no-gate", "--harden-rounds", "1"], "--no-gate"),
            ([*base_st, "--harden-rounds", "6"], "6"),
            ([*base_st, "--harden-rounds", "-1"], "-1"),
        ]
        with patch("touchstone.survey.survey", survey_mock):
            for extra, needle in cases:
                cmd = [
                    "generate", "-e", str(env), "-o", str(tmp_path / "out"),
                    "-a", "claude-code", *extra,
                ]
                res = CliRunner().invoke(app, cmd)
                assert res.exit_code != 0, f"expected failure for {extra}"
                assert needle in res.output
        survey_mock.assert_not_called()

    def test_generate_repairs_triage_fix_stops_immediately_and_records_lineage(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock

        from fakes import _survey_json
        from typer.testing import CliRunner

        from touchstone.cli import app
        from touchstone.ledger import open_ledger
        from touchstone.survey import check_survey

        env = _upstream_env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(json.dumps(plan), encoding="utf-8")
        out_dir = tmp_path / "out"
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"

        draft_v0 = _task(
            tmp_path / "authored", "fix-me", **_unfenced_code_files(mutants_n=0)
        )
        harden_calls: list[dict[str, object]] = []

        async def fake_harden(prior_task, env_arg, agent, model, material, *rest, **kw):
            harden_calls.append(
                {"prior": prior_task.name, "mode": kw["mode"], "round": kw["round_num"]}
            )
            revised = _task(
                tmp_path / "harden-out" / f"r{kw['round_num']}",
                "fix-me-v1",
                **_unfenced_code_files(instruction="Clarified spec for /app.", mutants_n=0),
            )
            return [revised], tmp_path / "jobs" / f"harden-{kw['round_num']}"

        backend = _FakeGenerateBackend(
            tmp_path,
            solver_rewards={"fix-me": [0.0, 0.0, 0.0], "fix-me-v1": [0.0, 0.0, 0.0]},
            triage_outputs={
                "fix-me": _valid_triage_payload(
                    label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR", summary="Ambiguous spec."
                ),
                "fix-me-v1": _valid_triage_payload(
                    label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR", summary="Hard and fair."
                ),
            },
        )
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([draft_v0], tmp_path / "jobs" / "a0")),
            ),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate", "-e", str(env), "-o", str(out_dir), "-a", "claude-code",
                    "--survey", str(survey_file), "-n", "1",
                    "--solver-agent", "claude-code", "--solver-model", "opus",
                    "--triage-agent", "claude-code", "--triage-model", "sonnet",
                    "--harden-rounds", "3",
                    "--attempts", "1", "--stress", "0", "--min-mutants", "0",
                    "--ledger", ledger_url, "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert harden_calls == [{"prior": "fix-me", "mode": "fix", "round": 1}]
        assert not (out_dir / "fix-me").exists()
        kept = out_dir / "fix-me-v1"
        assert kept.is_dir()
        manifest = json.loads((kept / "generation.json").read_text(encoding="utf-8"))
        lin = manifest["hardening"]
        assert lin["rounds"] == 1
        assert lin["modes"] == ["fix"]
        assert len(lin["reasons"]) == 1 and "Ambiguous spec." in lin["reasons"][0]
        assert len(lin["prior_triage_jobs"]) == 1
        assert lin["harden_jobs"] == [str(tmp_path / "jobs" / "harden-1")]
        assert lin["prior_tasks"] == ["fix-me"]

        store = open_ledger(ledger_url)
        assert store is not None
        try:
            harden_recs = store.list(kind="harden")
            assert len(harden_recs) == 1 and harden_recs[0].status == "done"
            author_recs = store.list(kind="author")
            assert len(author_recs) == 1 and author_recs[0].status == "done"
        finally:
            store.close()

    def test_generate_deepens_easy_collapse_multi_round_and_skips_non_hardenable_failures(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock

        from fakes import _survey_json
        from typer.testing import CliRunner

        from touchstone.cli import app
        from touchstone.survey import check_survey

        env = _upstream_env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(json.dumps(plan), encoding="utf-8")

        # 1. Easy collapse (r0) -> deepen (r1) -> triage FIX (r1) -> fix (r2) -> KEPT
        draft = _task(tmp_path / "authored", "easy-v0", **_unfenced_code_files(mutants_n=0))
        harden_modes: list[tuple[int, str]] = []

        async def fake_harden(prior_task, *args, **kw):
            r = kw["round_num"]
            harden_modes.append((r, kw["mode"]))
            revised = _task(
                tmp_path / "harden-out" / f"r{r}",
                f"easy-v{r}",
                **_unfenced_code_files(instruction=f"Harder task version {r}.", mutants_n=0),
            )
            return [revised], tmp_path / "jobs" / f"h-{r}"

        backend = _FakeGenerateBackend(
            tmp_path,
            solver_rewards={
                "easy-v0": [1.0, 1.0, 1.0],
                "easy-v1": [0.0, 0.0, 0.0],
                "easy-v2": [0.0, 0.0, 0.0],
            },
            triage_outputs={
                "easy-v0": _valid_triage_payload(
                    label="GOOD_SUCCESS",
                    verdict="DROP",
                    fairness="FAIR",
                    summary="Solved in 2 min.",
                    count=2,
                ),
                "easy-v1": _valid_triage_payload(
                    label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR", summary="Missing bound."
                ),
                "easy-v2": _valid_triage_payload(
                    label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR", summary="Fair hard crux."
                ),
            },
        )
        out_dir = tmp_path / "out-deepen"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([draft], tmp_path / "jobs" / "a")),
            ),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate", "-e", str(env), "-o", str(out_dir), "-a", "claude-code",
                    "--survey", str(survey_file), "-n", "1",
                    "--solver-agent", "claude-code", "--solver-model", "opus",
                    "--triage-agent", "claude-code", "--triage-model", "sonnet",
                    "--harden-rounds", "2", "--attempts", "1", "--stress", "0",
                    "--min-mutants", "0", "--no-ledger", "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert harden_modes == [(1, "deepen"), (2, "fix")]
        manifest = json.loads((out_dir / "easy-v2" / "generation.json").read_text(encoding="utf-8"))
        assert manifest["hardening"]["rounds"] == 2
        assert manifest["hardening"]["modes"] == ["deepen", "fix"]
        assert len(manifest["hardening"]["prior_triage_jobs"]) == 2

        # 2. Controls failure, solver infra error, triage RERUN, --probe-first heavy failure,
        # and scaffold easy collapse are NEVER hardened.
        for case_name, use_scaffold, probe_first, b_kwargs in (
            (
                "nop-fail",
                False,
                False,
                {"solver_rewards": {}, "triage_outputs": {}, "nop_fail": {"case-t"}},
            ),
            (
                "solver-infra",
                False,
                False,
                {
                    "solver_rewards": {
                        "case-t": [0.0, (None, "429 rate limited"), (None, "429 rate limited")]
                    },
                    "triage_outputs": {},
                },
            ),
            (
                "triage-rerun",
                False,
                False,
                {
                    "solver_rewards": {"case-t": [0.0, 0.0, 0.0]},
                    "triage_outputs": {
                        "case-t": _valid_triage_payload(
                            label="HARNESS_ERROR",
                            verdict="RERUN",
                            fairness="INCONCLUSIVE",
                            summary="Crash",
                        )
                    },
                },
            ),
            (
                "heavy-probe-fail",
                False,
                True,
                {
                    "solver_rewards": {"case-t": [0.0, 0.0, 0.0]},
                    "triage_outputs": {
                        "case-t": _valid_triage_payload(
                            label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
                        )
                    },
                    "mutant_survive": {"case-t"},
                },
            ),
            (
                "scaffold-easy",
                True,
                False,
                {"solver_rewards": {"case-t": [1.0, 1.0, 1.0]}, "triage_outputs": {}},
            ),
        ):
            case_env = (
                _env(tmp_path / case_name) if use_scaffold else _upstream_env(tmp_path / case_name)
            )
            dockerfile = "FROM python:3.13\n" if use_scaffold else "FROM postgres:16\n"
            case_draft = _task(
                tmp_path / case_name / "authored",
                "case-t",
                **_unfenced_code_files(dockerfile=dockerfile, mutants_n=1 if probe_first else 0),
            )
            case_backend = _FakeGenerateBackend(tmp_path / case_name, **b_kwargs)
            never_harden = AsyncMock(side_effect=AssertionError(f"must not harden {case_name}"))
            failed_dir = tmp_path / case_name / "rejected"
            extra_flags = ["--probe-first"] if probe_first else []
            with (
                patch("touchstone.cli.common.prepare_backend", return_value=case_backend),
                patch(
                    "touchstone.author.author",
                    AsyncMock(return_value=([case_draft], tmp_path / "jobs" / "a")),
                ),
                patch("touchstone.harden.harden", never_harden),
            ):
                r = CliRunner().invoke(
                    app,
                    [
                        "generate", "-e", str(case_env), "-o", str(tmp_path / case_name / "out"),
                        "-a", "claude-code", "--survey", str(survey_file), "-n", "1",
                        "--solver-agent", "claude-code", "--solver-model", "opus",
                        "--triage-agent", "claude-code", "--triage-model", "sonnet",
                        "--harden-rounds", "2", "--attempts", "1", "--stress", "0",
                        "--min-mutants", "1" if probe_first else "0",
                        "--failed-dir", str(failed_dir), "--no-ledger",
                        "--jobs-dir", str(tmp_path / case_name / "jobs"),
                        *extra_flags,
                    ],
                )
            assert r.exit_code == 1, f"{case_name}: {r.output}"
            never_harden.assert_not_called()
            assert (failed_dir / "case-t").is_dir()
            if case_name == "scaffold-easy":
                assert case_backend.triage_calls == []

    def test_generate_respects_round_cap_failed_dir_and_busy_harden_lease(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock

        from fakes import _survey_json
        from typer.testing import CliRunner

        from touchstone.cli import app
        from touchstone.harness import SCIGRADE
        from touchstone.ledger import harden_key, open_ledger
        from touchstone.survey import check_survey

        env = _upstream_env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(json.dumps(plan), encoding="utf-8")

        # 1. Bounded stop after harden_rounds=1 moves the final failed task into --failed-dir.
        draft = _task(
            tmp_path / "cap" / "authored", "still-bad", **_unfenced_code_files(mutants_n=0)
        )
        harden_count = 0

        async def fake_harden(prior_task, *args, **kw):
            nonlocal harden_count
            harden_count += 1
            revised = _task(
                tmp_path / "cap" / "harden" / f"r{harden_count}",
                f"still-bad-v{harden_count}",
                **_unfenced_code_files(instruction=f"Revision {harden_count}.", mutants_n=0),
            )
            return [revised], tmp_path / "cap" / "jobs" / f"h-{harden_count}"

        fix_payload = _valid_triage_payload(
            label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR"
        )
        backend = _FakeGenerateBackend(
            tmp_path / "cap",
            solver_rewards={"still-bad": [0.0, 0.0, 0.0], "still-bad-v1": [0.0, 0.0, 0.0]},
            triage_outputs={"still-bad": fix_payload, "still-bad-v1": fix_payload},
        )
        out_dir = tmp_path / "cap" / "out"
        failed_dir = tmp_path / "cap" / "rejected"
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([draft], tmp_path / "cap" / "jobs" / "a")),
            ),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate", "-e", str(env), "-o", str(out_dir), "-a", "claude-code",
                    "--survey", str(survey_file), "-n", "1",
                    "--solver-agent", "claude-code", "--solver-model", "opus",
                    "--triage-agent", "claude-code", "--triage-model", "sonnet",
                    "--harden-rounds", "1", "--attempts", "1", "--stress", "0",
                    "--min-mutants", "0", "--failed-dir", str(failed_dir), "--no-ledger",
                    "--jobs-dir", str(tmp_path / "cap" / "jobs"),
                ],
            )
        assert res.exit_code == 1
        assert harden_count == 1
        assert not (out_dir / "still-bad").exists()
        assert not (out_dir / "still-bad-v1").exists()
        assert (failed_dir / "still-bad-v1").is_dir()

        # 2. Busy harden lease releases author lease without marking author unit failed.
        ledger_url = f"sqlite:///{tmp_path / 'busy.db'}"
        busy_draft = _task(
            tmp_path / "busy" / "authored", "busy-t", **_unfenced_code_files(mutants_n=0)
        )
        triage_raw = _valid_triage_payload(
            label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR", summary="Busy flaw."
        )
        busy_backend = _FakeGenerateBackend(
            tmp_path / "busy",
            solver_rewards={"busy-t": [0.0, 0.0, 0.0]},
            triage_outputs={"busy-t": triage_raw},
        )
        from touchstone.agents import agent_config
        from touchstone.fence import fence as _fence_fn
        from touchstone.gate.triage import validate_triage_report

        preview = _task(
            tmp_path / "busy" / "preview", "busy-t", **_unfenced_code_files(mutants_n=0)
        )
        _fence_fn(preview, [], False)
        canonical_triage = validate_triage_report(
            triage_raw,
            task_name="busy-t",
            task_dir=preview,
            controls_clean=True,
            k_expected=3,
            max_passes=1,
            solver_passes=0,
            triage_agent=agent_config("claude-code", "sonnet"),
            triage_job=tmp_path / "dummy-job",
        )
        store = open_ledger(ledger_url)
        assert store is not None
        try:
            hk = harden_key(
                preview,
                canonical_triage,
                harden_template=HARDEN_TEMPLATE,
                round_num=1,
                mode="fix",
                scigrade=SCIGRADE,
                env_dir=env / "environment",
                agent="claude-code",
            )
            store.try_claim("harden", hk, "other-worker", 600)
        finally:
            store.close()

        never_harden = AsyncMock(side_effect=AssertionError("must skip when harden lease is busy"))
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=busy_backend),
            patch(
                "touchstone.author.author",
                AsyncMock(return_value=([busy_draft], tmp_path / "busy" / "jobs" / "a")),
            ),
            patch("touchstone.harden.harden", never_harden),
        ):
            r_busy = CliRunner().invoke(
                app,
                [
                    "generate", "-e", str(env), "-o", str(tmp_path / "busy" / "out"),
                    "-a", "claude-code", "--survey", str(survey_file), "-n", "1",
                    "--solver-agent", "claude-code", "--solver-model", "opus",
                    "--triage-agent", "claude-code", "--triage-model", "sonnet",
                    "--harden-rounds", "1", "--attempts", "1", "--stress", "0",
                    "--min-mutants", "0", "--ledger", ledger_url,
                    "--jobs-dir", str(tmp_path / "busy" / "jobs"),
                ],
            )
        assert r_busy.exit_code == 0, r_busy.output
        assert "Skipped (busy)" in r_busy.output
        never_harden.assert_not_called()
        store = open_ledger(ledger_url)
        assert store is not None
        try:
            author_recs = store.list(kind="author")
            assert len(author_recs) == 1 and author_recs[0].status != "failed"
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_cached_harden_with_missing_local_draft_reruns_as_cache_miss(
        self, tmp_path: Path
    ) -> None:
        from dataclasses import replace
        from unittest.mock import AsyncMock

        from touchstone.fence import fence as _fence_fn
        from touchstone.harden import HardenLoopConfig, run_harden_round
        from touchstone.harness import SCIGRADE
        from touchstone.ledger import SqliteLedgerStore, harden_key

        env = _upstream_env(tmp_path)
        prior = _task(tmp_path / "prior", "remote-h", **_unfenced_code_files(mutants_n=0))
        _fence_fn(prior, [], False)
        triage_report = _valid_triage_payload(
            label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR", summary="Ambiguous spec."
        )
        ledger = SqliteLedgerStore(":memory:")
        try:
            hk = harden_key(
                prior,
                triage_report,
                harden_template=HARDEN_TEMPLATE,
                round_num=1,
                mode="fix",
                scigrade=SCIGRADE,
                env_dir=env / "environment",
                agent="claude-code",
                model="anthropic/opus",
            )
            # Seed a "done" record from another machine whose draft_path does not exist here.
            c = ledger.try_claim("harden", hk, "remote-machine", 300)
            ledger.put(
                replace(
                    c.record,
                    status="done",
                    lease_until=None,
                    payload={
                        "mode": "fix",
                        "round": 1,
                        "harden_job": "/other-host/jobs/h-1",
                        "draft_path": str(tmp_path / "nonexistent-other-machine-draft"),
                    },
                ),
                expected_etag=c.etag,
            )

            fresh_draft = _task(
                tmp_path / "fresh-out",
                "remote-h-v1",
                **_unfenced_code_files(instruction="Clarified locally.", mutants_n=0),
            )
            fake_harden = AsyncMock(return_value=([fresh_draft], tmp_path / "jobs" / "h-local"))
            fake_backend = type("_B", (), {"name": "local"})()
            cfg = HardenLoopConfig(
                max_rounds=1,
                env=env,
                env_dir=env / "environment",
                agent="claude-code",
                model="anthropic/opus",
                material=None,
                env_type="docker",
                jobs_dir=tmp_path / "jobs",
                quiet=True,
                pack=None,
                min_mutants=0,
                max_words=450,
                profile="default",
                author_timeout=None,
                backend=fake_backend,  # type: ignore[arg-type]
                arch="linux/amd64",
                ledger=ledger,
                owner="local-worker",
            )
            with patch("touchstone.harden.harden", fake_harden):
                res = await run_harden_round(
                    prior,
                    triage_report=triage_report,
                    trial_refs=(),
                    mode="fix",
                    round_num=1,
                    stage_dir=tmp_path / "stage1",
                    prior_lineage=None,
                    cfg=cfg,
                )
            assert res.status == "produced"
            assert res.ledger_hit is False
            assert res.task is not None and res.task.is_dir()
            fake_harden.assert_awaited_once()
            rec = ledger.get("harden", hk)
            assert rec is not None and rec.status == "done"
            assert rec.payload["draft_path"] == str(fresh_draft.resolve())

            # Now that the local draft exists, a second call hits cache without calling harden!
            never_again = AsyncMock(side_effect=AssertionError("should reuse local draft"))
            with patch("touchstone.harden.harden", never_again):
                res2 = await run_harden_round(
                    prior,
                    triage_report=triage_report,
                    trial_refs=(),
                    mode="fix",
                    round_num=1,
                    stage_dir=tmp_path / "stage2",
                    prior_lineage=None,
                    cfg=cfg,
                )
            assert res2.status == "produced" and res2.ledger_hit is True
            never_again.assert_not_called()

            # A cached "failed" harden record still skips without re-running.
            c_fail = ledger.try_claim("harden", hk, "w", 300, satisfies=lambda _r: False)
            ledger.put(
                replace(
                    c_fail.record,
                    status="failed",
                    lease_until=None,
                    payload={"reason": "harden wrote no task"},
                ),
                expected_etag=c_fail.etag,
            )
            with patch("touchstone.harden.harden", never_again):
                res_fail = await run_harden_round(
                    prior,
                    triage_report=triage_report,
                    trial_refs=(),
                    mode="fix",
                    round_num=1,
                    stage_dir=tmp_path / "stage3",
                    prior_lineage=None,
                    cfg=cfg,
                )
            assert res_fail.status == "ledger_skip" and res_fail.ledger_hit is True
        finally:
            ledger.close()


