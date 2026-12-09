"""Fast static checks for the repository's minimal examples."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import tomllib
import unittest
from pathlib import Path
from typing import Any

import yaml

from touchstone.author import REQUIRED
from touchstone.fence import _mounts, _snapshot_sound, fence
from touchstone.gate import _vendored_reasons
from touchstone.gate.probes import same_script
from touchstone.packs import _pinned, load_pack

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_code_env_structure_and_unit_tests() -> None:
    env = EXAMPLES / "code-env"
    dockerfile = env / "Dockerfile"
    assert dockerfile.is_file()
    assert "FROM " in dockerfile.read_text()
    for name in ("README.md", "inventory.py", "test_inventory.py"):
        assert (env / name).is_file()

    suite = unittest.defaultTestLoader.discover(str(env), pattern="test_*.py")
    result = unittest.TestResult()
    suite.run(result)
    assert result.wasSuccessful(), result.errors + result.failures
    assert result.testsRun >= 2


def test_service_env_compose_and_snapshot_isolation(tmp_path: Path) -> None:
    env = EXAMPLES / "service-env"
    for dockerfile in (env / "Dockerfile", env / "service" / "Dockerfile"):
        assert dockerfile.is_file()
        assert "FROM " in dockerfile.read_text()

    compose = yaml.safe_load((env / "docker-compose.yaml").read_text())
    services = compose["services"]
    assert "main" in services and "store" in services
    assert not services["store"].get("volumes")
    assert not services["store"].get("volumes_from")

    mounts = _mounts(env)
    artifact = {"source": "/tmp/state.json", "service": "store"}
    assert _snapshot_sound(artifact, mounts, "python3 -c \"open('/tmp/state.json')\"")

    server = _load_module("example_service_server", env / "service" / "server.py")
    db_path = tmp_path / "store.db"
    server.init_db(db_path)
    snap = server.dump_db(db_path)
    assert len(snap["items"]) == 3
    assert len(snap["orders"]) == 3


def test_pack_minimal_overlay_and_sha256_pins(tmp_path: Path) -> None:
    pack = EXAMPLES / "pack-minimal"
    assert (pack / "author.md").read_text().strip()

    sha_files = sorted((pack / "tools").glob("*.sha256"))
    assert sha_files
    for sha_file in sha_files:
        digest, name = _pinned(sha_file)
        helper = pack / "tools" / name
        assert helper.is_file()
        assert hashlib.sha256(helper.read_bytes()).hexdigest() == digest

    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    helper = pack / "tools" / "check_json.py"
    vendored = task / "tests" / "check_json.py"
    shutil.copy2(helper, vendored)
    assert _vendored_reasons(task, pack) == []

    vendored.write_text(vendored.read_text() + "# tampered\n")
    assert _vendored_reasons(task, pack) == ["tests/check_json.py differs from the pack's library"]

    check_json = _load_module("example_check_json", helper)
    missing_reward = tmp_path / "missing-reward.txt"
    try:
        check_json.grade_json(tmp_path / "absent.json", {"status": "shipped"}, missing_reward)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing capture must raise instead of writing reward 0")
    assert not missing_reward.exists()

    data = tmp_path / "state.json"
    reward = tmp_path / "reward.txt"
    data.write_text(json.dumps({"status": "shipped", "stock": 6}))
    assert check_json.grade_json(data, {"status": "shipped", "stock": 6}, reward) == 1
    assert reward.read_text() == "1\n"
    assert check_json.grade_json(data, {"status": "pending"}, reward) == 0
    assert reward.read_text() == "0\n"


def test_pack_minimal_lint_rule(tmp_path: Path) -> None:
    pack = load_pack(EXAMPLES / "pack-minimal", load_lint=True)
    assert pack.lint_dir == (EXAMPLES / "pack-minimal" / "lint").resolve()
    assert [r.name for r in pack.lint_rules] == ["pack-minimal/no-todo"]

    # Clean smoke task passes.
    assert pack.lint_reasons(EXAMPLES / "count-the-lines") == []

    # Task with TODO / FIXME in instruction.md fails with line numbers.
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "instruction.md").write_text("Step 1\nTODO: fill this in\nFIXME later\n")
    reasons = pack.lint_reasons(dirty)
    assert len(reasons) == 2
    assert reasons[0].startswith("lint [pack-minimal/no-todo] instruction.md:2:")
    assert reasons[1].startswith("lint [pack-minimal/no-todo] instruction.md:3:")


def test_count_the_lines_smoke_task_is_ready_for_gate(tmp_path: Path) -> None:
    src = EXAMPLES / "count-the-lines"
    for rel in REQUIRED:
        assert (src / rel).is_file(), f"missing {rel}"
    assert not same_script(src / "solution" / "alternate.sh", src / "solution" / "solve.sh")

    # The example ships fenced, so `touchstone gate` on a copy works as the README says.
    # An unfenced task grades where the student is root, and the generic cheat passes.
    cfg = tomllib.loads((src / "task.toml").read_text())
    assert cfg["verifier"]["environment_mode"] == "separate"
    assert cfg["artifacts"] == [{"source": "/app/work"}]

    # Fencing the unfenced form reproduces exactly what is shipped.
    copy = tmp_path / "count-the-lines"
    shutil.copytree(src, copy)
    (copy / "tests" / "Dockerfile").unlink()
    fence(copy, [])
    assert (copy / "tests" / "Dockerfile").read_text() == (src / "tests" / "Dockerfile").read_text()
    assert (copy / "task.toml").read_text() == (src / "task.toml").read_text()
