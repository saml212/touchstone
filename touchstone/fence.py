# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Stage 3: hide internals from the student and grade in a separate container."""

from __future__ import annotations

import copy
import re
import shutil
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

import toml
import yaml
from harbor.models.task.config import TaskConfig as TaskToml

from .harness import _files
from .policy import MAX_WORDS, MIN_AGENT_SEC
from .profiles import DEFAULT_PROFILE, audit_patterns, audit_realism, get_profile
from .survey import HARBOR_DIRS, _valid_internal

COMPOSE = re.compile(r"^docker-compose.*\.ya?ml$")


def _volume_target(volume: Any) -> str | None:
    if isinstance(volume, dict):
        target = volume.get("target")
    else:
        parts = str(volume).split(":")
        target = parts[1] if len(parts) > 1 else parts[0]
    return str(PurePosixPath(target)) if target else None


def _service_targets(svc: Any) -> list[str]:
    targets: list[str] = []
    if (svc or {}).get("volumes_from"):
        targets.append("*")
    for volume in (svc or {}).get("volumes") or []:
        target = _volume_target(volume)
        if target:
            targets.append(target)
    return targets


def _mounts(env_dir: Path) -> dict[str, list[str]]:
    """Volume targets per compose service, plus '*' for services using volumes_from."""
    out: dict[str, list[str]] = {}
    for f in env_dir.iterdir():
        if not (COMPOSE.match(f.name) and f.is_file()):
            continue
        services = (yaml.safe_load(f.read_text()) or {}).get("services") or {}
        for name, svc in services.items():
            out.setdefault(name, []).extend(_service_targets(svc))
    return out


def _snapshot_sound(artifact: Any, mounts: dict[str, list[str]], tests: str) -> bool:
    if not isinstance(artifact, dict) or artifact.get("service") in (None, "main"):
        return False
    src = "/" + str(PurePosixPath(str(artifact.get("source", "")))).lstrip("/")
    roots = [*HARBOR_DIRS, *mounts.get(artifact["service"], [])]
    reachable = any(m == "*" or src == m or src.startswith(m.rstrip("/") + "/") for m in roots)
    return not reachable and str(artifact.get("source")) in tests


def _check_snapshot(task: Path, artifacts: list[Any]) -> None:
    """Every artifact must be a sidecar file the student's container cannot reach, and the
    test must read it and nothing from the shared log tree."""
    mounts = _mounts(task / "environment")
    tests = "".join(
        f.read_text(errors="replace") for f in _files(task / "tests") if f.name != "Dockerfile"
    )
    if (
        not artifacts
        or not all(_snapshot_sound(a, mounts, tests) for a in artifacts)
        or "/logs/agent" in tests
        or "/logs/artifacts" in tests
    ):
        raise ValueError(
            "the test needs a state snapshot the student cannot touch: every artifact must be "
            "a file in a compose service other than main, outside /logs and outside that "
            "service's mounted volumes, and tests/ must read each one and nothing under "
            f"/logs/agent or /logs/artifacts ({task.name})"
        )


def _workspace_sound(artifact: Any) -> bool:
    if isinstance(artifact, str):
        artifact = {"source": artifact}
    if not isinstance(artifact, dict) or artifact.get("service") not in (None, "main"):
        return False
    return _valid_internal(artifact.get("source"))


def _check_workspace(task: Path, artifacts: list[Any]) -> None:
    """A code-shape task is graded in a fresh container, where a student who is root in
    its own container cannot write the reward, leave a process behind or replace the
    test's tools. The task must name the paths that carry the student's work across."""
    if not artifacts or not all(_workspace_sound(a) for a in artifacts):
        raise ValueError(
            "the test runs in a fresh container, not the student's: task.toml must list "
            'the paths the job changes as artifacts = [{ source = "/abs/path" }], each an '
            "absolute path in the student's own container outside /logs, /tests, "
            f"/solution and /privileged ({task.name})"
        )


def _check_expert_time(task: Path, cfg: dict[str, Any]) -> None:
    """Require a positive expert-hours estimate in task.toml [metadata]."""
    hours = (cfg.get("metadata") or {}).get("expert_time_estimate_hours")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours <= 0:
        raise ValueError(
            "task.toml needs [metadata] expert_time_estimate_hours: the hours an expert "
            f"needs to do the job by hand, as a number above 0 ({task.name})"
        )


def _load_task_toml(toml_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        before = tomllib.loads(toml_path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"task.toml does not parse: {e}") from None
    cfg = copy.deepcopy(before)
    verifier = cfg.get("verifier")
    # A single [verifier.collect] table is a common slip for the [[verifier.collect]] list.
    if isinstance(verifier, dict) and isinstance(verifier.get("collect"), dict):
        verifier["collect"] = [verifier["collect"]]
    try:
        TaskToml.model_validate(cfg)
    except ValueError as e:
        raise ValueError(
            f"task.toml is not a valid Harbor task config: {str(e).splitlines()[-1][:160]}"
        ) from None
    return before, cfg


def _verifier_copies(env_dir: Path, tests_dir: Path) -> dict[Path, Path]:
    copies = {
        f: tests_dir / f.relative_to(env_dir)
        for f in _files(env_dir)
        if not (f.parent == env_dir and (COMPOSE.match(f.name) or f.name == ".dockerignore"))
    }
    clash = [c for c in copies.values() if c.exists()]
    if clash:
        raise ValueError(f"environment file would overwrite a test file: {clash[0]}")
    return copies


def _check_instruction(task: Path, internals: list[str], max_words: int = MAX_WORDS) -> None:
    instruction = (task / "instruction.md").read_text(errors="replace")
    named = [p for p in [*internals, "/privileged"] if p in instruction]
    if named:
        raise ValueError(f"instruction.md names a path the student will not have: {named[0]}")
    words = len(instruction.split())
    if words > max_words:
        # A request that spells out every condition is a checklist a capable agent
        # completes every time; a real ticket states the goal or the symptom.
        raise ValueError(f"instruction.md is {words} words; a request is at most {max_words}")


def _prepare_separate_verifier(
    task: Path,
    cfg: dict[str, Any],
    internals: list[str],
    snapshot: bool,
    max_words: int = MAX_WORDS,
) -> dict[Path, Path]:
    verifier = cfg.get("verifier") or {}
    if "environment" in verifier:
        raise ValueError(f"[verifier.environment] would bypass the fence in {task / 'task.toml'}")
    check = _check_snapshot if snapshot else _check_workspace
    check(task, cfg.get("artifacts") or [])
    _check_expert_time(task, cfg)
    _check_instruction(task, internals, max_words)
    cfg["verifier"] = {**verifier, "environment_mode": "separate"}
    agent = cfg.setdefault("agent", {})
    # A short clock fails a student on time, not on the job: measured hardness must come
    # from the task, so the teacher can lengthen the student's time but not cut it.
    agent["timeout_sec"] = max(float(agent.get("timeout_sec") or 0), MIN_AGENT_SEC)
    return _verifier_copies(task / "environment", task / "tests")


def _quote_paths(paths: list[str]) -> str:
    return " ".join("'" + p.replace("'", "'\\''") + "'" for p in paths)


def _final_stage_user(dockerfile: str) -> str | None:
    users = re.findall(r"(?im)^\s*USER\s+(\S+)", re.split(r"(?im)^\s*FROM\b", dockerfile)[-1])
    return users[-1] if users else None


def _is_non_root_user(user: str | None) -> bool:
    return bool(user) and user.split(":")[0].lower() not in ("root", "0")


def _artifact_source(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    return entry.get("source") if isinstance(entry, dict) else None


def _artifact_parents(artifacts: list[Any]) -> list[str]:
    parents: list[str] = []
    for entry in artifacts:
        src = _artifact_source(entry)
        if not src:
            continue
        parent = str(PurePosixPath("/" + str(src).lstrip("/")).parent)
        if parent != "/" and parent not in parents:
            parents.append(parent)
    return parents


def _verifier_dockerfile(dockerfile: str, artifacts: list[Any]) -> str:
    """Build tests/Dockerfile: root-only /tests (700) and pre-created artifact parent dirs."""
    lines: list[str] = []
    if _is_non_root_user(_final_stage_user(dockerfile)):
        lines.append("USER root")
    parents = _artifact_parents(artifacts)
    if parents:
        lines.append(f"RUN mkdir -p -- {_quote_paths(parents)}")
    lines.append("COPY --chmod=700 . /tests/")
    return dockerfile + "\n" + "\n".join(lines) + "\n"


def _strip_dockerfile(dockerfile: str, doomed: list[str]) -> str:
    strip = f"RUN rm -rf -- {_quote_paths(doomed)}\n"
    user = _final_stage_user(dockerfile)
    if user:
        strip = f"USER root\n{strip}USER {user}\n"
    return dockerfile + "\n" + strip


def _needs_snapshot(cfg: dict[str, Any], internals: list[str], service: bool) -> bool:
    verifier = cfg.get("verifier") or {}
    artifacts = cfg.get("artifacts") or []
    return bool(
        service
        or internals
        or verifier.get("collect")
        or any(isinstance(a, dict) and a.get("service") not in (None, "main") for a in artifacts)
    )


def _check_profile(task: Path, cfg: dict[str, Any], profile: str) -> None:
    active = get_profile(profile)
    issues = (
        audit_realism(task, extra_patterns=active.extra_audit_patterns)
        if active.hide_eval_signals
        else audit_patterns(task, active.extra_audit_patterns)
    )
    if issues:
        raise ValueError(f"{active.name} profile rejected {task.name}: {'; '.join(issues)}")
    if active.name != DEFAULT_PROFILE or active.is_custom:
        cfg.setdefault("metadata", {})["profile"] = active.name


def fence(
    task: Path,
    internals: list[str],
    service: bool = False,
    *,
    max_words: int = MAX_WORDS,
    profile: str = DEFAULT_PROFILE,
) -> None:
    """Hide the teacher's material from the student and grade out of the student's reach.

    Every task gets a separate verifier: Harbor builds it from tests/ and expects the image
    to own /tests, so tests/ gets the environment as the teacher left it plus a COPY of
    itself. A task with internals, a service snapshot, or service=True is graded on a
    sidecar snapshot; any other task is the code shape and is graded on the paths it lists
    as artifacts, copied from the student's container into the fresh one. environment/
    gets a final RUN (as root) that deletes the internals and environment/setup.sh (the
    arranged situation) from the student's image. Raises before writing anything.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    env_dir, tests_dir = task / "environment", task / "tests"
    toml_path = task / "task.toml"
    before, cfg = _load_task_toml(toml_path)
    snapshot = _needs_snapshot(cfg, internals, service)
    copies = _prepare_separate_verifier(task, cfg, internals, snapshot, max_words)
    _check_profile(task, cfg, profile)
    text = toml.dumps(cfg)
    if tomllib.loads(text) != cfg:
        raise ValueError(f"cannot rewrite {toml_path}")
    dockerfile = (env_dir / "Dockerfile").read_text()
    for file, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    (tests_dir / "Dockerfile").write_text(
        _verifier_dockerfile(dockerfile, cfg.get("artifacts") or [])
    )
    doomed = internals + ["/setup.sh"] * (env_dir / "setup.sh").is_file()
    if doomed:
        (env_dir / "Dockerfile").write_text(_strip_dockerfile(dockerfile, doomed))
    if cfg != before:
        toml_path.write_text(text)
