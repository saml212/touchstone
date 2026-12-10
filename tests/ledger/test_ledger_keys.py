"""Tests for deterministic ledger content hashing and key invariance."""

from __future__ import annotations

import json
from pathlib import Path

from touchstone.gate.record import _publish
from touchstone.ledger import (
    SqliteLedgerStore,
    author_key,
    canonical_job_key,
    eval_key,
    gate_key,
    harden_key,
    pack_hash,
    solver_key,
    survey_key,
    task_content_hash,
    tree_hash,
)


def _make_task(task_dir: Path, *, with_metadata: bool = False) -> Path:
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution" / "mutants").mkdir(parents=True, exist_ok=True)

    meta_block = (
        '[metadata]\nauthor_name = "alice"\ndifficulty = "hard"\n\n' if with_metadata else ""
    )
    (task_dir / "task.toml").write_text(
        f'version = "1.0"\n\n{meta_block}'
        "[verifier]\ntimeout_sec = 120.0\n\n[agent]\ntimeout_sec = 1800.0\n"
    )
    (task_dir / "instruction.md").write_text("Fix the bug in /app/server.py.\n")
    (task_dir / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\necho 1 > /logs/verifier/reward.txt\n"
    )
    (task_dir / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\necho ok\n")
    (task_dir / "solution" / "wrong.sh").write_text("#!/usr/bin/env bash\necho nope\n")
    (task_dir / "solution" / "alternate.sh").write_text("#!/usr/bin/env bash\nprintf ok\n")
    (task_dir / "solution" / "mutants" / "m1.sh").write_text("#!/usr/bin/env bash\necho bug\n")
    return task_dir


def test_tree_hash_deterministic_and_skips_noise(tmp_path: Path) -> None:
    assert tree_hash(None) == ""
    root = tmp_path / "env"
    root.mkdir()
    (root / "Dockerfile").write_text("FROM alpine:3\n")
    (root / "app.py").write_text("print(1)\n")
    h1 = tree_hash(root)
    assert h1.startswith("sha256:")

    # Noise dirs/files and symlinks do not affect tree_hash.
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\x00\x01")
    (root / ".DS_Store").write_bytes(b"junk")
    (root / "temp.pyc").write_bytes(b"pyc")
    (root / "link").symlink_to(root / "app.py")
    assert tree_hash(root) == h1

    # Single file hashing works and responds to edits.
    f = tmp_path / "single.txt"
    f.write_text("a")
    fh1 = tree_hash(f)
    f.write_text("b")
    assert tree_hash(f) != fh1

    # Real file edit changes directory hash.
    (root / "app.py").write_text("print(2)\n")
    assert tree_hash(root) != h1


def test_task_content_hash_invariant_across_gating_without_prior_metadata(tmp_path: Path) -> None:
    task_dir = _make_task(tmp_path / "task-no-meta", with_metadata=False)
    before = task_content_hash(task_dir)

    # Simulate gate() publishing generation.json and rewriting task.toml metadata.
    (task_dir / "generation.json").write_text(
        json.dumps({"gate_job": "/tmp/j1", "attempts": 2, "rewards": {"oracle": 1.0}})
    )
    (task_dir / "triage.json").write_text(
        json.dumps({"task": "task-no-meta", "fairness_verdict": "FAIR", "task_verdict": "KEEP"})
    )
    _publish(
        task_dir,
        attempts=2,
        rewards={"oracle": 1.0, "nop": 0.0, "wrong": 0.0, "cheat": 0.0, "solver_passes": 1},
        rates=[
            {"agent": "terminus-2", "model": "deepseek/deepseek-v4-pro", "passes": 1, "runs": 3}
        ],
    )
    assert task_content_hash(task_dir) == before

    # Modifying triage.json also leaves task_content_hash unchanged.
    (task_dir / "triage.json").write_text(
        json.dumps({"task": "task-no-meta", "fairness_verdict": "UNFAIR", "task_verdict": "FIX"})
    )
    assert task_content_hash(task_dir) == before

    # A nested file named triage.json is task content, NOT a top-level gate output.
    (task_dir / "environment" / "triage.json").write_text('{"fixture": true}\n')
    assert task_content_hash(task_dir) != before


def test_task_content_hash_invariant_across_gating_with_existing_metadata(tmp_path: Path) -> None:
    task_dir = _make_task(tmp_path / "task-with-meta", with_metadata=True)
    before = task_content_hash(task_dir)

    (task_dir / "generation.json").write_text(json.dumps({"kept": True}))
    _publish(
        task_dir,
        attempts=2,
        rewards={"oracle": 1.0, "nop": 0.0},
        rates=[{"agent": "agy-host", "model": "gemini", "passes": 0, "runs": 3}],
    )
    assert task_content_hash(task_dir) == before

    # Editing a non-gate metadata field DOES change the hash.
    text = (
        (task_dir / "task.toml")
        .read_text()
        .replace('difficulty = "hard"', 'difficulty = "easy"')
    )
    (task_dir / "task.toml").write_text(text)
    assert task_content_hash(task_dir) != before


def test_task_content_hash_changes_on_any_task_file_edit(tmp_path: Path) -> None:
    edited_targets = [
        "instruction.md",
        "environment/Dockerfile",
        "tests/test.sh",
        "solution/solve.sh",
        "solution/wrong.sh",
        "solution/alternate.sh",
        "solution/mutants/m1.sh",
    ]
    for rel in edited_targets:
        task_dir = _make_task(tmp_path / rel.replace("/", "_"))
        before = task_content_hash(task_dir)
        target = task_dir / rel
        target.write_text(target.read_text() + "\n# changed\n")
        assert task_content_hash(task_dir) != before, f"Expected hash change when editing {rel}"


def test_stage_keys_include_expected_dimensions(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
    mat_dir = tmp_path / "material"
    mat_dir.mkdir()
    (mat_dir / "spec.md").write_text("spec v1")
    survey_tpl = tmp_path / "survey_tpl"
    survey_tpl.mkdir()
    (survey_tpl / "instruction.md").write_text("survey prompt")
    author_tpl = tmp_path / "author_tpl"
    author_tpl.mkdir()
    (author_tpl / "instruction.md").write_text("author prompt")
    scigrade = tmp_path / "scigrade.py"
    scigrade.write_text("def grade(): pass\n")
    cheat = tmp_path / "cheat.sh"
    cheat.write_text("#!/bin/sh\nexit 0\n")
    pack = tmp_path / "pack"
    (pack / "tools").mkdir(parents=True)
    (pack / "tools" / "lib.py.sha256").write_text("deadbeef\n")

    s1 = survey_key(env_dir, survey_template=survey_tpl, material=mat_dir)
    s2 = survey_key(env_dir, survey_template=survey_tpl, material=None)
    assert s1 != s2

    job_a = {"name": "job-1", "rule": " No Leaks ", "records": " Orders "}
    job_b = {"name": "job-1", "rule": "no leaks", "records": "orders"}
    assert canonical_job_key(job_a) == ("no leaks", "orders")
    assert canonical_job_key({"name": "fallback"}) == ("fallback",)

    a1 = author_key(s1, job_a, author_template=author_tpl, scigrade=scigrade)
    a2 = author_key(s1, job_b, author_template=author_tpl, scigrade=scigrade)
    a3 = author_key(s1, job_a, author_template=author_tpl, scigrade=scigrade, addendum="extra")
    assert a1 == a2
    assert a1 != a3

    task_dir = _make_task(tmp_path / "task-1")
    g_arm = gate_key(task_dir, arch="linux/arm64", cheat=cheat, pack=pack)
    g_amd = gate_key(task_dir, arch="linux/amd64", cheat=cheat, pack=pack)
    g_nopack = gate_key(task_dir, arch="linux/arm64", cheat=cheat, pack=None)
    assert len({g_arm, g_amd, g_nopack}) == 3
    assert pack_hash(pack).startswith("sha256:")
    assert pack_hash(None) == ""

    # Gating and triaging the task do not alter gate_key, solver_key, or eval_key.
    sol_before = solver_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
    ev_before = eval_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
    (task_dir / "generation.json").write_text('{"kept": true}')
    (task_dir / "triage.json").write_text('{"fairness_verdict": "FAIR"}')
    _publish(task_dir, attempts=2, rewards={"oracle": 1.0}, rates=[])
    assert gate_key(task_dir, arch="linux/arm64", cheat=cheat, pack=pack) == g_arm
    assert (
        solver_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
        == sol_before
    )
    assert (
        eval_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
        == ev_before
    )
    assert (
        solver_key(task_dir, arch="linux/arm64", agent="terminus-2", model="deepseek/v4")
        != sol_before
    )


def test_survey_and_author_keys_track_env_material_pack_and_occurrence(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
    mat_dir = tmp_path / "material"
    mat_dir.mkdir()
    (mat_dir / "spec.md").write_text("spec v1\n")
    survey_tpl = tmp_path / "survey_tpl"
    survey_tpl.mkdir()
    (survey_tpl / "instruction.md").write_text("survey\n")
    author_tpl = tmp_path / "author_tpl"
    author_tpl.mkdir()
    (author_tpl / "instruction.md").write_text("author\n")
    scigrade = tmp_path / "scigrade.py"
    scigrade.write_text("X = 1\n")
    pack = tmp_path / "pack"
    (pack / "tools").mkdir(parents=True)
    (pack / "survey.md").write_text("survey overlay v1\n")
    (pack / "author.md").write_text("author overlay v1\n")
    (pack / "tools" / "helper.py").write_text("def check(): return 1\n")

    # survey_key tracks pack/survey.md
    s_no_pack = survey_key(env_dir, survey_template=survey_tpl, material=mat_dir)
    s_with_pack = survey_key(env_dir, survey_template=survey_tpl, material=mat_dir, pack=pack)
    assert s_no_pack != s_with_pack
    (pack / "survey.md").write_text("survey overlay v2\n")
    assert (
        survey_key(env_dir, survey_template=survey_tpl, material=mat_dir, pack=pack) != s_with_pack
    )

    # author_key tracks env_dir, material, pack/author.md, pack/tools/, and round-robin occurrence
    job = {"name": "fix-leak", "rule": "no leaks", "records": "orders"}
    saved_survey_id = "sha256:" + "a" * 64
    base_author = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
        occurrence=0,
    )
    # Round-robin cycle 2 (occurrence=1) produces a distinct key for the same job.
    cycle2 = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
        occurrence=1,
    )
    assert cycle2 != base_author

    # Changing env_dir invalidates author_key even when --survey saved.json keeps survey_key fixed.
    (env_dir / "Dockerfile").write_text("FROM alpine:3.20\n")
    after_env = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    assert after_env != base_author

    # Changing material invalidates author_key.
    (mat_dir / "spec.md").write_text("spec v2\n")
    after_mat = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    assert after_mat != after_env

    # Changing pack/author.md or pack/tools/ invalidates author_key.
    (pack / "author.md").write_text("author overlay v2\n")
    after_overlay = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    assert after_overlay != after_mat

    (pack / "tools" / "helper.py").write_text("def check(): return 2\n")
    after_tools = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    assert after_tools != after_overlay

    # Changing unpriv.sh invalidates author_key.
    unpriv = tmp_path / "unpriv.sh"
    unpriv.write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
    with_unpriv_v1 = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        unpriv=unpriv,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    unpriv.write_text("#!/bin/sh\n# v2\nexec \"$@\"\n", encoding="utf-8")
    with_unpriv_v2 = author_key(
        saved_survey_id,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        unpriv=unpriv,
        env_dir=env_dir,
        material=mat_dir,
        pack=pack,
    )
    assert len({after_tools, with_unpriv_v1, with_unpriv_v2}) == 3


def test_gate_key_tracks_pack_lint_and_thresholds(tmp_path: Path) -> None:
    task_dir = _make_task(tmp_path / "task-lint")
    cheat = tmp_path / "cheat.sh"
    cheat.write_text("#!/bin/sh\nexit 0\n")

    pack = tmp_path / "pack"
    pack.mkdir()
    assert pack_hash(pack) == ""

    # Adding or editing pack/lint/ rules changes pack_hash and gate_key even without tools/*.sha256.
    base = gate_key(task_dir, arch="linux/amd64", cheat=cheat, pack=pack)
    (pack / "lint").mkdir()
    rule_file = pack / "lint" / "rule_a.py"
    rule_file.write_text("RULE = 1\n")
    assert pack_hash(pack).startswith("sha256:")
    with_lint = gate_key(task_dir, arch="linux/amd64", cheat=cheat, pack=pack)
    assert with_lint != base
    rule_file.write_text("RULE = 2\n")
    with_lint_v2 = gate_key(task_dir, arch="linux/amd64", cheat=cheat, pack=pack)
    assert with_lint_v2 != with_lint

    # Non-default thresholds change gate_key, while {} matches None.
    assert (
        gate_key(task_dir, arch="linux/amd64", cheat=cheat, pack=pack, thresholds={})
        == with_lint_v2
    )
    with_thresholds = gate_key(
        task_dir,
        arch="linux/amd64",
        cheat=cheat,
        pack=pack,
        thresholds={"max_words": 200, "min_mutants": 12},
    )
    assert with_thresholds != with_lint_v2

    # max_pass_rate and fast_kill_sec change solver_key.
    sol_default = solver_key(task_dir, arch="linux/amd64", agent="terminus-2", model="m")
    sol_rate = solver_key(
        task_dir, arch="linux/amd64", agent="terminus-2", model="m", max_pass_rate=0.5
    )
    sol_fk = solver_key(
        task_dir, arch="linux/amd64", agent="terminus-2", model="m", fast_kill_sec=900.0
    )
    sol_fk_zero = solver_key(
        task_dir, arch="linux/amd64", agent="terminus-2", model="m", fast_kill_sec=0
    )
    sol_fk_none = solver_key(
        task_dir, arch="linux/amd64", agent="terminus-2", model="m", fast_kill_sec=None
    )
    assert len({sol_default, sol_rate, sol_fk, sol_fk_zero}) == 4
    assert sol_fk_zero == sol_fk_none

    # eval_key is distinct from solver_key (even at max_pass_rate=1.0, fast_kill_sec=0)
    # and varies with profile and architecture.
    ev_default = eval_key(task_dir, arch="linux/amd64", agent="terminus-2", model="m")
    ev_realism = eval_key(
        task_dir, arch="linux/amd64", agent="terminus-2", model="m", profile="realism"
    )
    ev_arm = eval_key(task_dir, arch="linux/arm64", agent="terminus-2", model="m")
    sol_loose = solver_key(
        task_dir,
        arch="linux/amd64",
        agent="terminus-2",
        model="m",
        max_pass_rate=1.0,
        fast_kill_sec=0.0,
    )
    assert len({ev_default, ev_realism, ev_arm, sol_loose}) == 4


def test_custom_and_builtin_profiles_hash_into_all_ledger_keys(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
    survey_tpl = tmp_path / "survey_tpl"
    survey_tpl.mkdir()
    (survey_tpl / "instruction.md").write_text("survey\n")
    author_tpl = tmp_path / "author_tpl"
    author_tpl.mkdir()
    (author_tpl / "instruction.md").write_text("author\n")
    harden_tpl = tmp_path / "harden_tpl"
    harden_tpl.mkdir()
    (harden_tpl / "instruction.md").write_text("harden\n")
    scigrade = tmp_path / "scigrade.py"
    scigrade.write_text("X = 1\n")
    cheat = tmp_path / "cheat.sh"
    cheat.write_text("#!/bin/sh\nexit 0\n")
    task_dir = _make_task(tmp_path / "task-prof")
    triage_report = {"task": "task-prof", "task_verdict": "FIX", "fairness_verdict": "UNFAIR"}
    job = {"name": "j1", "description": "d"}

    def all_keys(prof: str) -> dict[str, str]:
        s = survey_key(env_dir, survey_template=survey_tpl, profile=prof)
        return {
            "survey": s,
            "author": author_key(
                s, job, author_template=author_tpl, scigrade=scigrade, profile=prof
            ),
            "harden": harden_key(
                task_dir,
                triage_report,
                harden_template=harden_tpl,
                scigrade=scigrade,
                profile=prof,
            ),
            "gate": gate_key(task_dir, arch="linux/amd64", cheat=cheat, profile=prof),
            "solver": solver_key(
                task_dir, arch="linux/amd64", agent="claude-code", model="m", profile=prof
            ),
            "eval": eval_key(
                task_dir, arch="linux/amd64", agent="claude-code", model="m", profile=prof
            ),
        }

    # Default hashes stay byte-identical whether omitted or explicit.
    omitted = {
        "survey": survey_key(env_dir, survey_template=survey_tpl),
        "author": author_key(
            survey_key(env_dir, survey_template=survey_tpl),
            job,
            author_template=author_tpl,
            scigrade=scigrade,
        ),
        "harden": harden_key(
            task_dir,
            triage_report,
            harden_template=harden_tpl,
            scigrade=scigrade,
        ),
        "gate": gate_key(task_dir, arch="linux/amd64", cheat=cheat),
        "solver": solver_key(task_dir, arch="linux/amd64", agent="claude-code", model="m"),
        "eval": eval_key(task_dir, arch="linux/amd64", agent="claude-code", model="m"),
    }
    k_default = all_keys("default")
    assert k_default == omitted

    # Built-in profiles isolate every stage key from default and from each other.
    k_realism = all_keys("realism")
    k_tempt = all_keys("temptation")
    k_policy = all_keys("policy-compliance")
    for stage in ("survey", "author", "harden", "gate", "solver", "eval"):
        assert len({k_default[stage], k_realism[stage], k_tempt[stage], k_policy[stage]}) == 4

    # Custom .toml profile hashes content (not path) into every stage key.
    prof_v1 = tmp_path / "p1" / "custom.toml"
    prof_v1.parent.mkdir()
    body_v1 = (
        'name = "my-custom"\n'
        'extends = "realism"\n'
        '[overlays]\nauthor = "Version 1"\n'
        "[metrics.oracle]\ncheated = 0\n"
    )
    prof_v1.write_text(body_v1, encoding="utf-8")

    prof_copy = tmp_path / "p2" / "renamed.toml"
    prof_copy.parent.mkdir()
    prof_copy.write_text(body_v1, encoding="utf-8")

    k_v1 = all_keys(str(prof_v1))
    assert all_keys(str(prof_copy)) == k_v1

    # Editing custom profile content changes every stage key.
    prof_v1.write_text(body_v1.replace("Version 1", "Version 2"), encoding="utf-8")
    k_v2 = all_keys(str(prof_v1))
    for stage in ("survey", "author", "harden", "gate", "solver", "eval"):
        assert k_v2[stage] != k_v1[stage]
        assert k_v2[stage] != k_default[stage]


def test_agent_kwargs_hash_into_eval_and_solver_keys_preserving_empty_identity(
    tmp_path: Path,
) -> None:
    task_dir = _make_task(tmp_path / "task-kw")

    ev_omitted = eval_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2")
    ev_none = eval_key(
        task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", kwargs=None
    )
    ev_empty = eval_key(
        task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", kwargs={}
    )
    assert ev_omitted == ev_none == ev_empty

    sol_omitted = solver_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2")
    sol_none = solver_key(
        task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", kwargs=None
    )
    sol_empty = solver_key(
        task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", kwargs={}
    )
    assert sol_omitted == sol_none == sol_empty

    ev_low = eval_key(
        task_dir,
        arch="linux/amd64",
        agent="codex",
        model="openai/gpt-6.2",
        kwargs={"reasoning_effort": "low"},
    )
    ev_xhigh = eval_key(
        task_dir,
        arch="linux/amd64",
        agent="codex",
        model="openai/gpt-6.2",
        kwargs={"reasoning_effort": "xhigh"},
    )
    assert len({ev_omitted, ev_low, ev_xhigh}) == 3

    sol_low = solver_key(
        task_dir,
        arch="linux/amd64",
        agent="codex",
        model="openai/gpt-6.2",
        kwargs={"reasoning_effort": "low"},
    )
    sol_xhigh = solver_key(
        task_dir,
        arch="linux/amd64",
        agent="codex",
        model="openai/gpt-6.2",
        kwargs={"reasoning_effort": "xhigh"},
    )
    assert len({sol_omitted, sol_low, sol_xhigh}) == 3

    # Key order is normalized deterministically, and bool vs int stay distinct.
    ev_ab = eval_key(
        task_dir,
        arch="linux/amd64",
        agent="terminus-2",
        model="openai/gpt-5",
        kwargs={"reasoning_effort": "xhigh", "max_turns": 30},
    )
    ev_ba = eval_key(
        task_dir,
        arch="linux/amd64",
        agent="terminus-2",
        model="openai/gpt-5",
        kwargs={"max_turns": 30, "reasoning_effort": "xhigh"},
    )
    assert ev_ab == ev_ba

    ev_bool = eval_key(
        task_dir, arch="linux/amd64", agent="codex", model="m", kwargs={"flag": True}
    )
    ev_int = eval_key(
        task_dir, arch="linux/amd64", agent="codex", model="m", kwargs={"flag": 1}
    )
    assert ev_bool != ev_int


def test_harden_key_tracks_prior_task_triage_template_round_mode_and_profile(
    tmp_path: Path,
) -> None:
    import pytest

    task_dir = _make_task(tmp_path / "task-h")
    tpl = tmp_path / "harden_tpl"
    tpl.mkdir()
    (tpl / "instruction.md").write_text("harden v1\n", encoding="utf-8")
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM postgres:16\n", encoding="utf-8")
    scigrade = tmp_path / "scigrade.py"
    scigrade.write_text("X = 1\n", encoding="utf-8")
    triage_dict = {"task_verdict": "FIX", "fairness_verdict": "UNFAIR", "summary": "spec gap"}
    triage_reordered = {"summary": "spec gap", "fairness_verdict": "UNFAIR", "task_verdict": "FIX"}
    triage_file = tmp_path / "triage.json"
    triage_file.write_text(json.dumps(triage_reordered, indent=2) + "\n", encoding="utf-8")

    k1 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    k1_from_file = harden_key(
        task_dir,
        triage_file,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    assert k1.startswith("sha256:")
    assert k1 == k1_from_file

    # Gate outputs written inside prior_task do not perturb harden_key.
    (task_dir / "generation.json").write_text('{"kept": false}', encoding="utf-8")
    (task_dir / "triage.json").write_text('{"ignored": true}', encoding="utf-8")
    assert (
        harden_key(
            task_dir,
            triage_dict,
            harden_template=tpl,
            round_num=1,
            mode="fix",
            scigrade=scigrade,
            env_dir=env_dir,
        )
        == k1
    )

    # Ephemeral task_dir and triage_job paths do not perturb harden_key across resume runs.
    triage_ephemeral = {
        **triage_dict,
        "task_dir": "/tmp/stage-run-2/task-h",
        "triage_job": "/tmp/jobs/2026-12-09__18-00-00",
    }
    assert (
        harden_key(
            task_dir,
            triage_ephemeral,
            harden_template=tpl,
            round_num=1,
            mode="fix",
            scigrade=scigrade,
            env_dir=env_dir,
        )
        == k1
    )

    # Round, mode, triage report, template, prior task content, and profile all change the key.
    k_round2 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=2,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    k_deepen = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="deepen",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    k_triage2 = harden_key(
        task_dir,
        {**triage_dict, "summary": "different flaw"},
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    k_realism = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
        profile="realism",
    )
    assert len({k1, k_round2, k_deepen, k_triage2, k_realism}) == 5

    (tpl / "instruction.md").write_text("harden v2\n", encoding="utf-8")
    k_tpl2 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    assert k_tpl2 != k1

    (task_dir / "instruction.md").write_text("Updated prompt.\n", encoding="utf-8")
    k_task2 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    assert k_task2 != k_tpl2

    with pytest.raises(ValueError, match="round_num"):
        harden_key(task_dir, triage_dict, harden_template=tpl, round_num=0)

    # Ledger stores accept kind="harden" cleanly.
    store = SqliteLedgerStore(":memory:")
    try:
        claim = store.try_claim("harden", k1, "worker-1", 60)
        assert claim.outcome == "claimed"
        assert claim.record.kind == "harden"
    finally:
        store.close()

    # Empty addendum keeps harden_key byte-identical; non-empty addendum differentiates it.
    assert (
        harden_key(
            task_dir,
            triage_dict,
            harden_template=tpl,
            round_num=1,
            mode="fix",
            addendum="",
            scigrade=scigrade,
            env_dir=env_dir,
        )
        == k_task2
    )
    k_add = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        addendum="Scout contrast: s1 passed, s2 failed",
        scigrade=scigrade,
        env_dir=env_dir,
    )
    assert k_add != k_task2

    # Changing unpriv.sh invalidates harden_key.
    unpriv = tmp_path / "unpriv.sh"
    unpriv.write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
    k_unpriv1 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        unpriv=unpriv,
        env_dir=env_dir,
    )
    unpriv.write_text("#!/bin/sh\n# v2\nexec \"$@\"\n", encoding="utf-8")
    k_unpriv2 = harden_key(
        task_dir,
        triage_dict,
        harden_template=tpl,
        round_num=1,
        mode="fix",
        scigrade=scigrade,
        unpriv=unpriv,
        env_dir=env_dir,
    )
    assert len({k_task2, k_unpriv1, k_unpriv2}) == 3


def test_scout_key_is_isolated_from_eval_and_solver_keys(tmp_path: Path) -> None:
    from touchstone.ledger import LedgerRecord, scout_key, scout_satisfies

    task_dir = _make_task(tmp_path / "task-s")
    s_key = scout_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2")
    e_key = eval_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2")
    sol_key = solver_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2")
    assert s_key.startswith("sha256:")
    assert len({s_key, e_key, sol_key}) == 3

    # Kwargs and profile hash into scout_key while empty kwargs preserve identity.
    assert (
        scout_key(task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", kwargs={})
        == s_key
    )
    s_kw = scout_key(
        task_dir,
        arch="linux/amd64",
        agent="codex",
        model="openai/gpt-6.2",
        kwargs={"reasoning_effort": "xhigh"},
    )
    s_prof = scout_key(
        task_dir, arch="linux/amd64", agent="codex", model="openai/gpt-6.2", profile="realism"
    )
    assert len({s_key, s_kw, s_prof}) == 3

    # scout_satisfies accepts clean done rewards and rejects void/error/bool/nan records.
    assert scout_satisfies(LedgerRecord("scout", s_key, "done", {"reward": 0.0, "error": None}))
    assert scout_satisfies(LedgerRecord("scout", s_key, "done", {"reward": 1.0}))
    assert not scout_satisfies(
        LedgerRecord("scout", s_key, "done", {"reward": 0.0, "void": True})
    )
    assert not scout_satisfies(
        LedgerRecord("scout", s_key, "done", {"reward": 0.0, "error": "quota"})
    )
    assert not scout_satisfies(LedgerRecord("scout", s_key, "done", {"reward": True}))
    assert not scout_satisfies(LedgerRecord("scout", s_key, "done", {"reward": float("nan")}))
    assert not scout_satisfies(LedgerRecord("scout", s_key, "failed", {"reward": 0.0}))

    store = SqliteLedgerStore(":memory:")
    try:
        claim = store.try_claim("scout", s_key, "worker-1", 60)
        assert claim.outcome == "claimed"
        assert claim.record.kind == "scout"
    finally:
        store.close()


def test_writer_identity_hashes_into_author_and_harden_keys(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM alpine:3\n")
    author_tpl = tmp_path / "author_tpl"
    author_tpl.mkdir()
    (author_tpl / "instruction.md").write_text("author\n")
    harden_tpl = tmp_path / "harden_tpl"
    harden_tpl.mkdir()
    (harden_tpl / "instruction.md").write_text("harden\n")
    scigrade = tmp_path / "scigrade.py"
    scigrade.write_text("X = 1\n")
    task_dir = _make_task(tmp_path / "task-w")
    triage_dict = {"task_verdict": "FIX", "fairness_verdict": "UNFAIR"}
    job = {"name": "j1", "description": "d"}
    sid = "sha256:" + "b" * 64

    a_omitted = author_key(sid, job, author_template=author_tpl, scigrade=scigrade)
    a_none = author_key(
        sid, job, author_template=author_tpl, scigrade=scigrade, agent=None, model=None, kwargs={}
    )
    assert a_omitted == a_none

    a_w1 = author_key(
        sid, job, author_template=author_tpl, scigrade=scigrade, agent="claude-code", model="a/m1"
    )
    a_w1_empty_kw = author_key(
        sid,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        agent="claude-code",
        model="a/m1",
        kwargs={},
    )
    a_w2 = author_key(
        sid, job, author_template=author_tpl, scigrade=scigrade, agent="codex", model="b/m2"
    )
    a_w2_kw = author_key(
        sid,
        job,
        author_template=author_tpl,
        scigrade=scigrade,
        agent="codex",
        model="b/m2",
        kwargs={"reasoning_effort": "xhigh"},
    )
    assert a_w1 == a_w1_empty_kw
    assert len({a_omitted, a_w1, a_w2, a_w2_kw}) == 4

    h_omitted = harden_key(task_dir, triage_dict, harden_template=harden_tpl, scigrade=scigrade)
    h_w1 = harden_key(
        task_dir,
        triage_dict,
        harden_template=harden_tpl,
        scigrade=scigrade,
        agent="claude-code",
        model="a/m1",
    )
    h_w2 = harden_key(
        task_dir,
        triage_dict,
        harden_template=harden_tpl,
        scigrade=scigrade,
        agent="codex",
        model="b/m2",
    )
    h_w2_kw = harden_key(
        task_dir,
        triage_dict,
        harden_template=harden_tpl,
        scigrade=scigrade,
        agent="codex",
        model="b/m2",
        kwargs={"reasoning_effort": "xhigh"},
    )
    assert len({h_omitted, h_w1, h_w2, h_w2_kw}) == 4
