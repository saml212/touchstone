"""Tests for deterministic ledger content hashing and key invariance."""

from __future__ import annotations

import json
from pathlib import Path

from touchstone.generate.generator import _publish
from touchstone.ledger import (
    author_key,
    canonical_job_key,
    gate_key,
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
    _publish(
        task_dir,
        attempts=2,
        rewards={"oracle": 1.0, "nop": 0.0, "wrong": 0.0, "cheat": 0.0, "solver_passes": 1},
        rates=[
            {"agent": "terminus-2", "model": "deepseek/deepseek-v4-pro", "passes": 1, "runs": 3}
        ],
    )
    assert task_content_hash(task_dir) == before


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

    # Gating the task does not alter gate_key or solver_key.
    sol_before = solver_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
    (task_dir / "generation.json").write_text('{"kept": true}')
    _publish(task_dir, attempts=2, rewards={"oracle": 1.0}, rates=[])
    assert gate_key(task_dir, arch="linux/arm64", cheat=cheat, pack=pack) == g_arm
    assert (
        solver_key(task_dir, arch="linux/amd64", agent="terminus-2", model="deepseek/v4")
        == sol_before
    )
    assert (
        solver_key(task_dir, arch="linux/arm64", agent="terminus-2", model="deepseek/v4")
        != sol_before
    )
