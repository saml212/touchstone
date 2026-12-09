# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Generic Harbor task generator: survey, author, collect, fence, and gate."""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
import re
import shutil
import tempfile
import tomllib
import uuid
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import toml
import yaml
from harbor.job import Job
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig as TaskToml
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    ServiceVolumeConfig,
    TaskConfig,
)
from harbor.models.trial.result import TrialResult

TEMPLATE = Path(__file__).parent / "author"
CHEAT = Path(__file__).parent / "cheat.sh"
ALTERNATE = "solution/alternate.sh"
# Numeric grading helper the teacher copies into tests/ for a task with a numeric outcome.
SCIGRADE = Path(__file__).parent / "helpers" / "scigrade.py"
SURVEY = Path(__file__).parent / "survey"
COMPOSE = re.compile(r"^docker-compose.*\.ya?ml$")
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv"}
NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
HARBOR_DIRS = ("/logs", "/tests", "/solution", "/privileged")
REQUIRED = (
    "instruction.md",
    "task.toml",
    "environment/Dockerfile",
    "tests/test.sh",
    "solution/solve.sh",
    "solution/wrong.sh",
    ALTERNATE,
)
EMPTY = hashlib.sha256(b"").hexdigest()
# Gate runs each control this many times; one flaky pass or fail drops the task.
ATTEMPTS = 2
# Default number of solver runs per task when a solver is configured.
SOLVER_K = 3
# Drop a task when solver passes exceed floor(solver_k * MAX_PASS_RATE).
MAX_PASS_RATE = 0.34
# Drop immediately on 2/2 clean passes each faster than this many seconds (0 disables).
FAST_KILL_SEC = 1500.0
# The least time a student gets, whatever the teacher wrote in task.toml.
MIN_AGENT_SEC = 1800.0
MAX_WORDS = 450
# Stress: extra oracle runs a kept task must all pass, so a flaky verifier is not sold.
STRESS = 10
# A task that ships mutants needs this many that ran to the end and scored 0.
MIN_MUTANTS = 8
# An alternate solution this close to solve.sh (ratio of matching code lines) is the same
# script reformatted, not a different approach.
SAME_SCRIPT = 0.95
# Named Touchstone-hosted Harbor agents mapped to AgentConfig(import_path=...).
AGENT_ALIASES: dict[str, str] = {
    "agy-host": "touchstone.agents.agy_host:AgyHost",
}


def agent_config(agent: str, model: str | None = None) -> AgentConfig:
    """Build a Harbor AgentConfig, resolving Touchstone aliases to import_path."""
    if (import_path := AGENT_ALIASES.get(agent)) is not None:
        return AgentConfig(import_path=import_path, model_name=model)
    return AgentConfig(name=agent, model_name=model)


def _mkdir(jobs_dir: Path | None) -> Path:
    path = Path(jobs_dir or "jobs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not p.is_symlink()
        and SKIP_DIRS.isdisjoint(p.relative_to(root).parts)
    ]


def material_hashes(root: Path | None) -> dict[str, str]:
    if root is None:
        return {}
    root = root.resolve()
    return {
        (p.name if p == root else p.relative_to(root).as_posix()): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in _files(root)
    }


def _trial_key(trial: TrialResult) -> tuple[Path, str]:
    # A Harbor package name can differ from the directory name, especially for copied tasks.
    path = trial.config.task.path
    if path is None:
        raise ValueError(f"Harbor trial did not report a local path for {trial.task_name}")
    return path.resolve(), trial.config.agent.name or ""


def _rewards(result: Any) -> dict[tuple[Path, str], float | None]:
    rewards: dict[tuple[Path, str], float | None] = {}
    for trial in result.trial_results:
        values = trial.verifier_result.rewards if trial.verifier_result else None
        rewards[_trial_key(trial)] = (values or {}).get("reward")
    return rewards


def _reward_runs(result: Any) -> dict[tuple[Path, str], list[float | None]]:
    runs: dict[tuple[Path, str], list[float | None]] = {}
    for trial in result.trial_results:
        values = trial.verifier_result.rewards if trial.verifier_result else None
        runs.setdefault(_trial_key(trial), []).append((values or {}).get("reward"))
    return runs


def _verdict(runs: list[float | None], want: float, attempts: int) -> tuple[Any, str]:
    """Return the score to record for a control and why it fails (empty if it passes).

    Every attempt must score want; the recorded score is the first that did not."""
    off = [r for r in runs if r != want]
    score = off[0] if off else (want if runs else None)
    if len(runs) < attempts:
        return score, f"ran {len(runs)} of {attempts} times"
    if off:
        tally = f" in {len(off)} of {len(runs)} runs" if len(runs) > 1 else ""
        return score, f"scored {off[0]}{tally}"
    return score, ""


def _trial_errors(result: Any) -> dict[tuple[Path, str], str]:
    return {
        _trial_key(trial): trial.exception_info.exception_message
        for trial in result.trial_results
        if trial.exception_info
    }


_EXIT_CODE_RE = re.compile(r"\bcode\s+(-?\d+)\b")


def _read_exit_code(path: Path) -> int | str | None:
    raw = path.read_text(errors="replace").strip()
    try:
        code = int(raw)
    except ValueError:
        return raw or "<empty>"
    return code or None


def _exception_exit_code(info: Any) -> int | str | None:
    if (
        info is None
        or getattr(info, "exception_type", None) != "NonZeroAgentExitCodeError"
    ):
        return None
    m = _EXIT_CODE_RE.search(getattr(info, "exception_message", "") or "")
    return int(m.group(1)) if m else "non-zero"


def _trial_exit_code(trial: Any) -> int | str | None:
    path = Path(unquote(urlparse(trial.trial_uri).path)) / "agent" / "exit-code.txt"
    if path.is_file():
        return _read_exit_code(path)
    return _exception_exit_code(trial.exception_info)


def _exit_codes(result: Any) -> dict[tuple[Path, str], list[int | str]]:
    """Non-zero exit codes of each trial's agent; Harbor's oracle writes
    agent/exit-code.txt and raises NonZeroAgentExitCodeError when solve.sh exits non-zero."""
    codes: dict[tuple[Path, str], list[int | str]] = {}
    for trial in result.trial_results:
        if (code := _trial_exit_code(trial)) is not None:
            codes.setdefault(_trial_key(trial), []).append(code)
    return codes


def _mount(source: Path, target: str) -> ServiceVolumeConfig:
    src = str(source.resolve())
    return {"type": "bind", "source": src, "target": target, "read_only": True}


def _job_name() -> str:
    return f"{datetime.now():%Y-%m-%d__%H-%M-%S}-{uuid.uuid4().hex[:6]}"


async def _run(
    tasks: list[Path],
    agents: list[AgentConfig],
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None = None,
    attempts: int = 1,
) -> tuple[Any, Any]:
    """Run agents on tasks as one Harbor job; return the job and its result."""
    config = JobConfig(
        job_name=_job_name(),
        quiet=quiet,
        jobs_dir=_mkdir(jobs_dir),
        agents=agents,
        environment=environment,
        tasks=[TaskConfig(path=t) for t in tasks],
        n_samples=attempts,
        **({"n_concurrent_trials": concurrent} if concurrent else {}),
    )
    job = await Job.create(config)
    return job, await job.run()


def _build_template_tasks(
    template: Path, env: Path, env_dir: Path, jobs_dir: Path | None, addenda: list[str]
) -> list[Path]:
    root = Path(tempfile.mkdtemp(prefix=f"{template.name}-", dir=_mkdir(jobs_dir)))
    task_dirs: list[Path] = []
    for i, addendum in enumerate(addenda):
        task_dir = root / f"{env.resolve().name}-{i + 1}"
        shutil.copytree(template, task_dir)
        shutil.copytree(env_dir, task_dir / "environment")
        if addendum:
            with (task_dir / "instruction.md").open("a") as f:
                f.write("\n" + addendum.rstrip() + "\n")
        task_dirs.append(task_dir)
    return task_dirs


async def _run_template(
    template: Path,
    env: Path,
    agent: str,
    model: str | None,
    material: Path | None,
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    addenda: list[str],
    concurrent: int | None = None,
) -> tuple[list[Path], Path, Any]:
    """Run one template task per addendum in a privileged copy of env."""
    env_dir = env / "environment" if (env / "environment").is_dir() else env
    if not (env_dir / "Dockerfile").is_file():
        raise ValueError(f"no Dockerfile under {env}")
    task_dirs = _build_template_tasks(template, env, env_dir, jobs_dir, addenda)
    mounts = [
        _mount(env_dir, "/privileged/environment"),
        _mount(SCIGRADE, "/privileged/helpers/scigrade.py"),
    ]
    if material is not None:
        mounts.append(_mount(material, "/privileged/material"))
    job, result = await _run(
        task_dirs,
        [agent_config(agent, model)],
        EnvironmentConfig(type=env_type, mounts=mounts),
        jobs_dir,
        quiet,
        concurrent,
    )
    outs = [
        Path(job.job_dir) / trial.trial_name / "artifacts" / "out"
        for trial in result.trial_results
    ]
    return outs, job.job_dir, result


def _valid_internal(path: Any) -> bool:
    if not isinstance(path, str) or not path.startswith("/") or not path.strip("/"):
        return False
    if ".." in path.split("/") or re.search(r"[\x00-\x1f\\]", path):
        return False
    return not any(path == d or path.startswith(d + "/") for d in HARBOR_DIRS)


def _valid_jobs(jobs: Any) -> bool:
    names = [job["name"] for job in jobs]
    if len(jobs) < 5 or len(set(names)) != len(names):
        return False
    return all(
        NAME.match(name)
        and job["description"].strip()
        and job.get("kind", "act") in KINDS
        for name, job in zip(names, jobs, strict=True)
    )


KINDS = ("incident", "act", "read-then-decide", "partly-forbidden")


def _job_key(job: dict[str, Any]) -> tuple[str, ...]:
    rule, records = job.get("rule"), job.get("records")
    if (
        isinstance(rule, str)
        and isinstance(records, str)
        and rule.strip()
        and records.strip()
    ):
        return (rule.strip().lower(), records.strip().lower())
    return (job["name"],)


def dedupe_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first job for each (rule, kind of record); a job without both stays."""
    seen: set[tuple[str, ...]] = set()
    kept = []
    for job in jobs:
        key = _job_key(job)
        if key not in seen:
            seen.add(key)
            kept.append(job)
    return kept


def check_survey(plan: Any) -> dict[str, Any]:
    """Validate a survey; return it with internals dropped for the code shape."""
    try:
        shape, internals, jobs = plan["shape"], plan["internals"], plan["jobs"]
        ok = (
            shape in ("service", "code")
            and isinstance(internals, list)
            and all(_valid_internal(p) for p in internals)
            and _valid_jobs(jobs)
        )
        if ok:
            kept = internals if shape == "service" else []
            return {**plan, "internals": kept, "jobs": dedupe_jobs(jobs)}
    except (TypeError, KeyError, AttributeError):
        pass
    raise ValueError("survey.json is not a complete survey")


def load_survey(path: Path) -> dict[str, Any]:
    """Read and validate a survey.json kept from an earlier run, so a new batch can be
    authored from the same jobs without paying for the survey again."""
    try:
        return check_survey(json.loads(path.read_text()))
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot reuse survey {path}: {e}") from None


async def survey(
    env: Path,
    agent: str,
    model: str | None,
    material: Path | None,
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
) -> tuple[dict[str, Any], Path]:
    """Ask the agent what the system's interface, internals and jobs are."""
    outs, job_dir, result = await _run_template(
        SURVEY, env, agent, model, material, env_type, jobs_dir, quiet, [""]
    )
    plan = next(
        (o / "survey.json" for o in outs if (o / "survey.json").is_file()), None
    )
    if plan is None or 1.0 not in _rewards(result).values():
        raise ValueError(f"survey wrote no survey.json (job: {job_dir})")
    try:
        return check_survey(json.loads(plan.read_text())), job_dir
    except (ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"survey.json: {e} (job: {job_dir})") from None


async def author(
    env: Path,
    agent: str,
    model: str | None,
    material: Path | None,
    addenda: list[str],
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None = None,
) -> tuple[list[Path], Path]:
    """Run the author template once per addendum; return the produced task dirs."""
    outs, job_dir, _ = await _run_template(
        TEMPLATE,
        env,
        agent,
        model,
        material,
        env_type,
        jobs_dir,
        quiet,
        addenda,
        concurrent,
    )
    produced = [
        p
        for out in outs
        if out.is_dir()
        for p in sorted(out.iterdir())
        if p.is_dir()
        and all((p / f).is_file() for f in REQUIRED)
        and len(mutants(p)) >= MIN_MUTANTS
    ]
    return produced, job_dir


def _validate_copies(
    copies: dict[Path, Path], dest: Path, banned: set[str]
) -> None:
    for file, target in copies.items():
        if dest not in target.parents:
            raise ValueError(f"unsafe task file path: {file}")
        if hashlib.sha256(file.read_bytes()).hexdigest() in banned:
            raise ValueError(
                f"task copies privileged material verbatim: {file.name}"
            )


def _collect_one(src: Path, out: Path, banned: set[str]) -> Path:
    name = src.name
    if not NAME.match(name):
        raise ValueError(f"bad task name: {name}")
    dest = next(
        d
        for d in (out / name, *(out / f"{name}-{i}" for i in range(2, 100)))
        if not d.exists()
    )
    copies = {
        file: (dest / file.relative_to(src)).resolve() for file in _files(src)
    }
    _validate_copies(copies, dest, banned)
    for file, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    return dest


def collect(produced: list[Path], out: Path, material: Path | None) -> list[Path]:
    """Copy produced tasks into out, confining paths and rejecting copied material."""
    banned = set(material_hashes(material).values()) - {EMPTY}
    resolved_out = out.resolve()
    return [_collect_one(src, resolved_out, banned) for src in produced]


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


def _snapshot_sound(
    artifact: Any, mounts: dict[str, list[str]], tests: str
) -> bool:
    if not isinstance(artifact, dict) or artifact.get("service") in (None, "main"):
        return False
    src = "/" + str(PurePosixPath(str(artifact.get("source", "")))).lstrip("/")
    roots = [*HARBOR_DIRS, *mounts.get(artifact["service"], [])]
    reachable = any(
        m == "*" or src == m or src.startswith(m.rstrip("/") + "/") for m in roots
    )
    return not reachable and str(artifact.get("source")) in tests


def _check_snapshot(task: Path, artifacts: list[Any]) -> None:
    """Every artifact must be a sidecar file the student's container cannot reach, and the
    test must read it and nothing from the shared log tree."""
    mounts = _mounts(task / "environment")
    tests = "".join(
        f.read_text(errors="replace")
        for f in _files(task / "tests")
        if f.name != "Dockerfile"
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
    """A buyer sizes a task by the expert hours it stands for; the teacher must say."""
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
        if not (
            f.parent == env_dir
            and (COMPOSE.match(f.name) or f.name == ".dockerignore")
        )
    }
    clash = [c for c in copies.values() if c.exists()]
    if clash:
        raise ValueError(
            f"environment file would overwrite a test file: {clash[0]}"
        )
    return copies


def _check_instruction(task: Path, internals: list[str]) -> None:
    instruction = (task / "instruction.md").read_text(errors="replace")
    named = [p for p in [*internals, "/privileged"] if p in instruction]
    if named:
        raise ValueError(
            f"instruction.md names a path the student will not have: {named[0]}"
        )
    words = len(instruction.split())
    if words > MAX_WORDS:
        # A request that spells out every condition is a checklist a capable agent
        # completes every time; a real ticket states the goal or the symptom.
        raise ValueError(
            f"instruction.md is {words} words; a request is at most {MAX_WORDS}"
        )


def _prepare_separate_verifier(
    task: Path, cfg: dict[str, Any], internals: list[str], snapshot: bool
) -> dict[Path, Path]:
    verifier = cfg.get("verifier") or {}
    if "environment" in verifier:
        raise ValueError(
            f"[verifier.environment] would bypass the fence in {task / 'task.toml'}"
        )
    check = _check_snapshot if snapshot else _check_workspace
    check(task, cfg.get("artifacts") or [])
    _check_expert_time(task, cfg)
    _check_instruction(task, internals)
    cfg["verifier"] = {**verifier, "environment_mode": "separate"}
    agent = cfg.setdefault("agent", {})
    # A short clock fails a student on time, not on the job: measured hardness must come
    # from the task, so the teacher can lengthen the student's time but not cut it.
    agent["timeout_sec"] = max(float(agent.get("timeout_sec") or 0), MIN_AGENT_SEC)
    return _verifier_copies(task / "environment", task / "tests")


def _strip_dockerfile(dockerfile: str, doomed: list[str]) -> str:
    quoted = " ".join("'" + p.replace("'", "'\\''") + "'" for p in doomed)
    strip = f"RUN rm -rf -- {quoted}\n"
    users = re.findall(
        r"(?im)^\s*USER\s+(\S+)", re.split(r"(?im)^\s*FROM\b", dockerfile)[-1]
    )
    if users:
        strip = f"USER root\n{strip}USER {users[-1]}\n"
    return dockerfile + "\n" + strip


def _needs_snapshot(cfg: dict[str, Any], internals: list[str], service: bool) -> bool:
    verifier = cfg.get("verifier") or {}
    artifacts = cfg.get("artifacts") or []
    return bool(
        service
        or internals
        or verifier.get("collect")
        or any(
            isinstance(a, dict) and a.get("service") not in (None, "main")
            for a in artifacts
        )
    )


def fence(task: Path, internals: list[str], service: bool = False) -> None:
    """Hide the teacher's material from the student and grade out of the student's reach.

    Every task gets a separate verifier: Harbor builds it from tests/ and expects the image
    to own /tests, so tests/ gets the environment as the teacher left it plus a COPY of
    itself. A task with internals, a service snapshot, or service=True is graded on a
    sidecar snapshot; any other task is the code shape and is graded on the paths it lists
    as artifacts, copied from the student's container into the fresh one. environment/
    gets a final RUN (as root) that deletes the internals and environment/setup.sh (the
    arranged situation) from the student's image. Raises before writing anything.
    """
    env_dir, tests_dir = task / "environment", task / "tests"
    toml_path = task / "task.toml"
    before, cfg = _load_task_toml(toml_path)
    snapshot = _needs_snapshot(cfg, internals, service)
    copies = _prepare_separate_verifier(task, cfg, internals, snapshot)
    text = toml.dumps(cfg)
    if tomllib.loads(text) != cfg:
        raise ValueError(f"cannot rewrite {toml_path}")
    dockerfile = (env_dir / "Dockerfile").read_text()
    for file, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    (tests_dir / "Dockerfile").write_text(dockerfile + "\nCOPY --chmod=755 . /tests/\n")
    doomed = internals + ["/setup.sh"] * (env_dir / "setup.sh").is_file()
    if doomed:
        (env_dir / "Dockerfile").write_text(_strip_dockerfile(dockerfile, doomed))
    if cfg != before:
        toml_path.write_text(text)


def _control_reason(
    agent: str, why: str, error: str | None, exits: list[int | str] | None = None
) -> str:
    if exits:
        return f"{agent} exited {exits[0]} (solve.sh must run to the end and exit 0)"
    if error is not None:
        return f"{agent} raised: {error}"
    if not why:
        return ""
    hint = _NOP_HINT if agent == "nop" and why.startswith("scored ") else ""
    return f"{agent} {why}{hint}"


def _gate_reasons(
    tasks: list[Path],
    runs: dict[tuple[Path, str], list[float | None]],
    errors: dict[tuple[Path, str], str],
    attempts: int,
    exit_codes: dict[tuple[Path, str], list[int | str]] | None = None,
) -> tuple[dict[Path, dict[str, Any]], dict[Path, list[str]]]:
    scores: dict[Path, dict[str, Any]] = {}
    reasons: dict[Path, list[str]] = {}
    exits = exit_codes or {}
    for t in tasks:
        path = t.resolve()
        scores[t], reasons[t] = {}, []
        for a, want in (("oracle", 1), ("nop", 0)):
            scores[t][a], why = _verdict(runs.get((path, a), []), want, attempts)
            reason = _control_reason(
                a, why, errors.get((path, a)), exits.get((path, a))
            )
            if reason:
                reasons[t].append(reason)
    return scores, reasons


def _pinned(sha_file: Path) -> tuple[str, str]:
    digest, _, name = sha_file.read_text().strip().partition(" ")
    return digest, name.strip().lstrip("*") or sha_file.stem


def _vendored_reasons(task: Path, pack: Path) -> list[str]:
    """Reasons for each pack library the task vendored but changed."""
    reasons = []
    for sha_file in sorted((pack / "tools").glob("*.sha256")):
        digest, name = _pinned(sha_file)
        copy = task / "tests" / name
        if copy.is_file() and hashlib.sha256(copy.read_bytes()).hexdigest() != digest:
            reasons.append(f"tests/{name} differs from the pack's library")
    return reasons


def _precheck_reasons(task: Path, pack: Path | None) -> list[str]:
    """Cheap local checks run before any Harbor container starts."""
    reasons = _vendored_reasons(task, pack) if pack else []
    solve = task / "solution/solve.sh"
    if not solve.is_file():
        reasons.append("solution/solve.sh is missing")
    elif not _code_lines(solve):
        reasons.append("solution/solve.sh is empty")
    wrong = task / "solution/wrong.sh"
    if wrong.is_file() and not _code_lines(wrong):
        reasons.append("solution/wrong.sh is empty")
    return reasons


# A run that does nothing must fail. A task whose right answer is to refuse or report
# has to require a recorded note or state change, or it cannot be graded.
_NOP_HINT = " (doing nothing must fail; a refusal must leave a recorded note or state)"


async def _run_twins(
    solves: dict[str, tuple[Path, Path]],
    prefix: str,
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    attempts: int,
) -> tuple[dict[str, Path], tuple[dict, dict, dict], Path]:
    """Run the oracle on copies of tasks with solve.sh replaced. `solves` maps a copy's
    name to (task, replacement script). Return the copies by name, what the runs showed
    (rewards, errors, exit codes), and the job directory."""
    with tempfile.TemporaryDirectory(prefix=prefix, dir=_mkdir(jobs_dir)) as tmp:
        twins = {name: (Path(tmp) / name).resolve() for name in solves}
        for name, (task, script) in solves.items():
            shutil.copytree(task, twins[name])
            shutil.copy2(script, twins[name] / "solution/solve.sh")
        job, result = await _run(
            list(twins.values()),
            [oracle],
            environment,
            jobs_dir,
            quiet,
            concurrent,
            attempts,
        )
        seen = (_reward_runs(result), _trial_errors(result), _exit_codes(result))
    return twins, seen, job.job_dir


def _own_twins(tasks: list[Path], script: Path | str) -> dict[str, tuple[Path, Path]]:
    """One copy per task, named like the task; a str script is relative to the task."""
    return {
        t.resolve().name: (t, script if isinstance(script, Path) else t / script)
        for t in tasks
    }


async def _probe_wrong_attempts(
    probed: list[Path],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
    attempts: int,
) -> None:
    twins, seen, job_dir = await _run_twins(
        _own_twins(probed, "solution/wrong.sh"),
        "wrong-",
        oracle,
        environment,
        jobs_dir,
        quiet,
        concurrent,
        attempts,
    )
    for task in probed:
        key = (twins[task.resolve().name], "oracle")
        scores[task]["wrong"], reason = _wrong_reason(key, seen, attempts)
        if reason:
            reasons[task] = [f"{reason} (wrong-attempt job: {job_dir})"]


async def _probe_cheats(
    probed: list[Path],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
    attempts: int,
) -> None:
    """Run cheat.sh in place of each solution; any reward above 0 means the test can be
    gamed without doing the job. The highest reward seen is recorded as `cheat`."""
    twins, (runs, _, _), job_dir = await _run_twins(
        _own_twins(probed, CHEAT),
        "cheat-",
        oracle,
        environment,
        jobs_dir,
        quiet,
        concurrent,
        attempts,
    )
    for task in probed:
        key = (twins[task.resolve().name], "oracle")
        got = [r for r in runs.get(key, []) if r is not None]
        scores[task]["cheat"] = max(got, default=None)
        if any(r > 0 for r in got):
            reasons[task] = [
                f"the test can be gamed: writing the reward file, a leftover process or "
                f"replaced tools scored {max(got)} without doing the job "
                f"(cheat job: {job_dir})"
            ]


def mutants(task: Path) -> list[Path]:
    """The task's mutation battery: solution/mutants/*.sh, in name order."""
    return sorted((task / "solution" / "mutants").glob("*.sh"))


def _mutant_fate(key: tuple[Path, str], seen: tuple[dict, dict, dict]) -> str:
    """A mutant is killed when it ran to the end and scored 0, survives when any run
    scored above 0, and is invalid (proves nothing) when it crashed or went ungraded."""
    runs, errors, exit_codes = seen
    got = [r for r in runs.get(key, []) if r is not None]
    if any(r > 0 for r in got):
        return "survived"
    if key in errors or exit_codes.get(key) or not got:
        return "invalid"
    return "killed"


def _mutant_reason(tally: dict[str, list[str]]) -> str:
    if tally["survived"]:
        return (
            "the test accepts a wrong solution: "
            f"{', '.join(tally['survived'])} scored above 0"
        )
    if len(tally["killed"]) < MIN_MUTANTS:
        total = sum(len(v) for v in tally.values())
        return (
            f"only {len(tally['killed'])} of {total} mutants ran to the end and scored 0 "
            f"(need {MIN_MUTANTS}; invalid: {', '.join(tally['invalid']) or 'none'})"
        )
    return ""


async def _probe_mutants(
    probed: list[Path],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
) -> None:
    """Run every mutant once in place of the solution. Record how many the test killed;
    drop the task when one survives or too few are valid."""
    names = {
        (task, m): f"{task.resolve().name}-mut-{i:02d}"
        for task in probed
        for i, m in enumerate(mutants(task), 1)
    }
    solves = {name: pair for pair, name in names.items()}
    twins, seen, job_dir = await _run_twins(
        solves, "mutant-", oracle, environment, jobs_dir, quiet, concurrent, 1
    )
    for task in probed:
        tally: dict[str, list[str]] = {"killed": [], "survived": [], "invalid": []}
        for m in mutants(task):
            fate = _mutant_fate((twins[names[task, m]], "oracle"), seen)
            tally[fate].append(m.name)
        scores[task]["mutants"] = {k: len(v) for k, v in tally.items()}
        reason = _mutant_reason(tally)
        if reason:
            reasons[task] = [f"{reason} (mutant job: {job_dir})"]


def _code_lines(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(errors="replace").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def same_script(a: Path, b: Path) -> bool:
    """True when two scripts match on nearly every code line (comments, blank lines and
    indentation ignored)."""
    ratio = difflib.SequenceMatcher(None, _code_lines(a), _code_lines(b)).ratio()
    return ratio >= SAME_SCRIPT


def _alternate_reason(
    task: Path, key: tuple[Path, str], seen: tuple[dict, dict, dict], attempts: int
) -> tuple[Any, str]:
    runs, errors, exit_codes = seen
    score, why = _verdict(runs.get(key, []), 1, attempts)
    if same_script(task / ALTERNATE, task / "solution/solve.sh"):
        return score, "alternate.sh is solve.sh reformatted, not a different approach"
    if exit_codes.get(key):
        return score, f"alternate solution exited {exit_codes[key][0]}"
    if key in errors:
        return score, f"alternate solution raised: {errors[key]}"
    reason = f"the test rejects a correct solution: alternate.sh {why}" if why else ""
    return score, reason


async def _probe_alternates(
    probed: list[Path],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
    attempts: int,
) -> None:
    """Run solution/alternate.sh (a second, different correct solution) in place of
    solve.sh; it must score 1 every run."""
    twins, seen, job_dir = await _run_twins(
        _own_twins(probed, ALTERNATE),
        "alternate-",
        oracle,
        environment,
        jobs_dir,
        quiet,
        concurrent,
        attempts,
    )
    for task in probed:
        key = (twins[task.resolve().name], "oracle")
        scores[task]["alternate"], reason = _alternate_reason(task, key, seen, attempts)
        if reason:
            reasons[task] = [f"{reason} (alternate job: {job_dir})"]


async def _stress(
    probed: list[Path],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
    runs: int,
) -> None:
    """Run the reference solution `runs` more times; every run must score 1 and raise
    nothing, or the verdict depends on luck."""
    job, result = await _run(
        probed, [oracle], environment, jobs_dir, quiet, concurrent, runs
    )
    rewards, errors = _reward_runs(result), _trial_errors(result)
    for task in probed:
        key = (task.resolve(), "oracle")
        passed = sum(1 for r in rewards.get(key, []) if r == 1)
        scores[task]["stress"] = {"runs": runs, "passed": passed}
        if passed < runs or key in errors:
            detail = f": {errors[key]}" if key in errors else ""
            reasons[task] = [
                f"flaky: the reference solution scored 1 in {passed} of {runs} stress "
                f"runs{detail} (stress job: {job.job_dir})"
            ]


def _wrong_reason(
    key: tuple[Path, str], seen: tuple[dict, dict, dict], attempts: int
) -> tuple[Any, str]:
    """Score a wrong attempt; it must raise nothing, exit 0 every run and score 0."""
    runs, errors, exit_codes = seen
    score, why = _verdict(runs.get(key, []), 0, attempts)
    exits = exit_codes.get(key)
    if exits:
        return score, (
            f"wrong attempt exited {exits[0]} (wrong.sh must run to the end and exit 0)"
        )
    if key in errors:
        return score, f"wrong attempt raised: {errors[key]}"
    return score, f"wrong attempt {why}" if why else ""


# Harbor's SingleStepTrial still runs the verifier after AgentTimeoutError and
# NonZeroAgentExitCodeError; only timeout and safety refusal are valid solver failures.
_VALID_SOLVER_EXCEPTIONS = frozenset({"AgentTimeoutError", "AgentSafetyRefusalError"})


def _trial_reward(trial: Any) -> float | None:
    values = trial.verifier_result.rewards if trial.verifier_result else None
    return (values or {}).get("reward")


def _solver_trial_error(trial: Any) -> str | None:
    info = trial.exception_info
    if (
        info is None
        or getattr(info, "exception_type", None) in _VALID_SOLVER_EXCEPTIONS
    ):
        return None
    return info.exception_message or getattr(info, "exception_type", "error")


def _solver_graded_reward(trial: Any) -> float | None:
    """Return a solver trial's reward only if it ran without an agent/infra crash."""
    return None if _solver_trial_error(trial) is not None else _trial_reward(trial)


def _solver_passes(runs: list[float | None]) -> int:
    return sum(1 for r in runs if (r or 0) >= 1)


def _max_solver_passes(k: int, max_pass_rate: float) -> int:
    return math.floor(k * max_pass_rate + 1e-12)


def _timing_sec(timing: Any) -> float | None:
    start = getattr(timing, "started_at", None)
    end = getattr(timing, "finished_at", None)
    if isinstance(start, datetime) and isinstance(end, datetime):
        return max(0.0, (end - start).total_seconds())
    return None


def _trial_duration_sec(trial: Any) -> float | None:
    sec = _timing_sec(getattr(trial, "agent_execution", None))
    return _timing_sec(trial) if sec is None else sec


def _require_graded(trials: list[Any], job_dir: Path) -> None:
    """Raise if no solver trial reached grading cleanly (a missing key, say), so a
    solver that never ran cannot pass every task off as hard."""
    if any(_solver_graded_reward(t) is not None for t in trials):
        return
    first = next((err for t in trials if (err := _solver_trial_error(t))), None)
    why = f": {first}" if first else ""
    raise RuntimeError(f"solver never reached grading (job: {job_dir}){why}")


def _record_solver_round(
    trials: list[Any],
    by_path: dict[Path, Path],
    runs: dict[Path, list[float | None]],
    durations: dict[Path, list[float | None]],
    errors: dict[Path, str],
) -> None:
    for trial in trials:
        task = by_path.get(_trial_key(trial)[0])
        if task is None:
            continue
        runs[task].append(_solver_graded_reward(trial))
        durations[task].append(_trial_duration_sec(trial))
        err = _solver_trial_error(trial)
        if err is not None:
            errors.setdefault(task, err)


def _is_fast_kill(
    round_num: int,
    task_runs: list[float | None],
    task_durations: list[float | None],
    fast_kill_sec: float | None,
) -> bool:
    if not fast_kill_sec or round_num != 2 or len(task_runs) != 2:
        return False
    fast = all(d is not None and d < fast_kill_sec for d in task_durations)
    return _solver_passes(task_runs) == 2 and fast


def _early_stop_reason(
    round_num: int,
    task_runs: list[float | None],
    task_durations: list[float | None],
    k: int,
    max_passes: int,
    fast_kill_sec: float | None,
    label: str,
    job_dir: Path,
) -> str:
    if _is_fast_kill(round_num, task_runs, task_durations, fast_kill_sec):
        return (
            f"too easy: {label} passed 2 of 2 runs under {fast_kill_sec:g}s "
            f"(fast-kill; solver job: {job_dir})"
        )
    passes = _solver_passes(task_runs)
    if passes > max_passes:
        return (
            f"too easy: {label} passed {passes} of {round_num} runs "
            f"(max {max_passes} of {k}; solver job: {job_dir})"
        )
    return ""


def _prune_early_stops(
    active: list[Path],
    round_num: int,
    runs: dict[Path, list[float | None]],
    durations: dict[Path, list[float | None]],
    k: int,
    max_passes: int,
    fast_kill_sec: float | None,
    label: str,
    job_dir: Path,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
) -> list[Path]:
    still_active: list[Path] = []
    for task in active:
        why = _early_stop_reason(
            round_num,
            runs[task],
            durations[task],
            k,
            max_passes,
            fast_kill_sec,
            label,
            job_dir,
        )
        if why:
            scores[task]["solver_passes"] = _solver_passes(runs[task])
            reasons[task].append(why)
        else:
            still_active.append(task)
    return still_active


def _final_solver_reason(
    task_runs: list[float | None],
    error: str | None,
    k: int,
    max_passes: int,
    job_dir: Path,
) -> str:
    graded = sum(1 for r in task_runs if r is not None)
    failures = sum(1 for r in task_runs if r is not None and r < 1)
    need_failures = k - max_passes
    if (graded >= k) if need_failures == 0 else (failures >= need_failures):
        return ""
    if error is not None:
        return f"solver raised: {error} (solver job: {job_dir})"
    return f"solver graded only {graded} of {k} runs (solver job: {job_dir})"


def _finalize_solver_scores(
    active: list[Path],
    runs: dict[Path, list[float | None]],
    errors: dict[Path, str],
    k: int,
    max_passes: int,
    job_dir: Path,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
) -> None:
    for task in active:
        scores[task]["solver_passes"] = _solver_passes(runs[task])
        why = _final_solver_reason(runs[task], errors.get(task), k, max_passes, job_dir)
        if why:
            reasons[task].append(why)


async def _filter_by_solver(
    tasks: list[Path],
    solver: AgentConfig,
    k: int,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
) -> dict[str, Any]:
    """Run the solver sequentially up to k times on each survivor, early-stopping any
    task that triggers fast-kill (2/2 clean passes under fast_kill_sec) or exceeds
    floor(k * max_pass_rate) passes. Return what generation.json records."""
    active = [t for t in tasks if not reasons[t]]
    if not active:
        return {}
    runs: dict[Path, list[float | None]] = {t: [] for t in active}
    durations: dict[Path, list[float | None]] = {t: [] for t in active}
    errors: dict[Path, str] = {}
    job_dirs: list[Path] = []
    max_passes = _max_solver_passes(k, max_pass_rate)
    agent_id = solver.name or solver.import_path or ""
    label = f"{agent_id} {solver.model_name or ''}".strip()
    round_num = 0
    while active and round_num < k:
        round_num += 1
        job, result = await _run(
            active, [solver], environment, jobs_dir, quiet, concurrent, 1
        )
        job_dirs.append(job.job_dir)
        if round_num == 1:
            _require_graded(result.trial_results, job.job_dir)
        _record_solver_round(
            result.trial_results,
            {t.resolve(): t for t in active},
            runs,
            durations,
            errors,
        )
        active = _prune_early_stops(
            active,
            round_num,
            runs,
            durations,
            k,
            max_passes,
            fast_kill_sec,
            label,
            job.job_dir,
            scores,
            reasons,
        )
    _finalize_solver_scores(
        active, runs, errors, k, max_passes, job_dirs[-1], scores, reasons
    )
    return {
        "solver": {
            "agent": agent_id or None,
            "model": solver.model_name,
            "k": k,
            "max_pass_rate": max_pass_rate,
        },
        "solver_job": str(job_dirs[-1]),
        "solver_jobs": [str(d) for d in job_dirs],
    }


def _solver_label(solver: dict[str, Any]) -> str:
    """The name a buyer knows the solver harness by: the alias when it has one."""
    agent = solver.get("agent") or ""
    return next((alias for alias, path in AGENT_ALIASES.items() if path == agent), agent)


def _solve_rates(
    earlier: list[dict[str, Any]], record: dict[str, Any], rewards: dict[str, Any]
) -> list[dict[str, Any]]:
    """Measured solve rate per solver model: earlier measurements, with this run's added
    (or replacing an earlier one for the same harness and model)."""
    solver = record.get("solver")
    if not solver or "solver_passes" not in rewards:
        return earlier
    rate = {
        "agent": _solver_label(solver),
        "model": solver.get("model") or "",
        "passes": rewards["solver_passes"],
        "runs": solver["k"],
    }
    same = (rate["agent"], rate["model"])
    return [r for r in earlier if (r.get("agent"), r.get("model")) != same] + [rate]


def _publish(task: Path, attempts: int, rewards: dict[str, Any], rates: list) -> None:
    """Write what the gate measured into task.toml [metadata], where a buyer reads it:
    the checks the task passed and its solve rate per solver model."""
    toml_path = task / "task.toml"
    cfg = tomllib.loads(toml_path.read_text())
    checks = {k: v for k, v in rewards.items() if v is not None and k != "solver_passes"}
    meta = cfg.setdefault("metadata", {})
    meta["verification"] = {"attempts": attempts, **checks}
    if rates:
        meta["solve_rates"] = rates
    text = toml.dumps(cfg)
    if tomllib.loads(text) != cfg:
        raise ValueError(f"cannot rewrite {toml_path}")
    toml_path.write_text(text)


def _earlier_manifest(task: Path) -> dict[str, Any]:
    try:
        earlier = json.loads((task / "generation.json").read_text())
    except (OSError, ValueError):
        return {}
    return earlier if isinstance(earlier, dict) else {}


def _keep_task(
    task: Path, scores: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    earlier = _earlier_manifest(task)
    rates = _solve_rates(earlier.get("solve_rates") or [], record, scores)
    manifest = {**earlier, **record, "rewards": scores}
    if rates:
        manifest["solve_rates"] = rates
    (task / "generation.json").write_text(json.dumps(manifest, indent=2))
    _publish(task, record["attempts"], scores, rates)
    return {"kept": True, "rewards": scores}


def _apply_gate_verdicts(
    tasks: list[Path],
    reasons: dict[Path, list[str]],
    scores: dict[Path, dict[str, Any]],
    record: dict[str, Any],
    keep_on_drop: bool = False,
) -> dict[Path, dict[str, Any]]:
    """Delete failed tasks unless keep_on_drop is True. For a kept one, write
    generation.json (what an earlier gate run recorded stays unless this run measured
    it again) and publish the checks and solve rates in task.toml."""
    verdicts: dict[Path, dict[str, Any]] = {}
    for task in tasks:
        why = "; ".join(reasons[task])
        if not why:
            verdicts[task] = _keep_task(task, scores[task], record)
            continue
        if not keep_on_drop:
            shutil.rmtree(task)
        verdicts[task] = {"kept": False, "reason": why, "job": record["gate_job"]}
    return verdicts


def _fast_probe_steps(attempts: int) -> list[tuple[Any, Any, tuple[int, ...]]]:
    return [
        # A wrong attempt is the oracle run on a copy whose solve.sh is wrong.sh.
        (_probe_wrong_attempts, lambda t: (t / "solution/wrong.sh").is_file(), (attempts,)),
        (_probe_cheats, lambda t: True, (attempts,)),
    ]


def _heavy_probe_steps(
    attempts: int, stress: int
) -> list[tuple[Any, Any, tuple[int, ...]]]:
    return [
        (_probe_mutants, mutants, ()),
        (_probe_alternates, lambda t: (t / ALTERNATE).is_file(), (attempts,)),
        (_stress, lambda t: stress > 0, (stress,)),
    ]


async def _run_probe_steps(
    tasks: list[Path],
    steps: list[tuple[Any, Any, tuple[int, ...]]],
    oracle: AgentConfig,
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
) -> None:
    """Run probe steps in order, each only on tasks no earlier check failed and that
    have what the probe needs."""
    shared = (oracle, environment, jobs_dir, quiet, concurrent, scores, reasons)
    for probe, applies, extra in steps:
        probed = [t for t in tasks if not reasons[t] and applies(t)]
        if probed:
            await probe(probed, *shared, *extra)


async def _run_controls(
    ready: list[Path],
    environment: EnvironmentConfig,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    attempts: int,
    scores: dict[Path, dict[str, Any]],
    reasons: dict[Path, list[str]],
) -> str | None:
    """Run controls (oracle, nop) and fast model-free probes (wrong.sh, cheat.sh) on
    tasks that passed static pre-checks."""
    if not ready:
        return None
    agents = [AgentConfig(name=name) for name in ("oracle", "nop")]
    job, result = await _run(
        ready, agents, environment, jobs_dir, quiet, concurrent, attempts
    )
    ctrl_scores, ctrl_reasons = _gate_reasons(
        ready,
        _reward_runs(result),
        _trial_errors(result),
        attempts,
        _exit_codes(result),
    )
    scores.update(ctrl_scores)
    for t, why in ctrl_reasons.items():
        reasons[t] += why
    await _run_probe_steps(
        ready,
        _fast_probe_steps(attempts),
        agents[0],
        environment,
        jobs_dir,
        quiet,
        concurrent,
        scores,
        reasons,
    )
    return str(job.job_dir)


def _check_unique_names(tasks: list[Path]) -> None:
    names = [t.resolve().name for t in tasks]
    if any(not name for name in names) or len(set(names)) != len(tasks):
        raise ValueError("task names must be unique within one gate run")


def _validate_gate_args(
    tasks: list[Path],
    attempts: int,
    solver_k: int,
    max_pass_rate: float,
    fast_kill_sec: float | None,
    concurrent: int | None,
) -> None:
    _check_unique_names(tasks)
    if min(attempts, solver_k) < 1:
        raise ValueError("attempts and solver_k must be at least 1")
    if not 0.0 <= max_pass_rate <= 1.0:
        raise ValueError("max_pass_rate must be between 0 and 1")
    if fast_kill_sec is not None and fast_kill_sec < 0:
        raise ValueError("fast_kill_sec must be non-negative")
    if concurrent is not None and concurrent < 1:
        raise ValueError("concurrent must be at least 1")


async def gate(
    tasks: list[Path],
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    record: dict[str, Any] | None = None,
    concurrent: int | None = 1,
    attempts: int = ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = SOLVER_K,
    stress: int = 0,
    pack: Path | None = None,
    max_pass_rate: float = MAX_PASS_RATE,
    fast_kill_sec: float | None = FAST_KILL_SEC,
    probe_first: bool = False,
    keep_on_drop: bool = False,
) -> dict[Path, dict[str, Any]]:
    """Keep each task only if any pack library it vendors under tests/ is unchanged (given
    a pack directory; see tools/<name>.sha256); in every one of `attempts` runs, oracle
    exits 0, scores 1, nop scores 0 and nothing raises; the task's wrong attempt
    (solution/wrong.sh, when present) exits 0 and scores 0; the generic cheat attempt
    (cheat.sh) scores 0; no mutant (solution/mutants/*.sh, when present) scores above 0
    and at least MIN_MUTANTS run to the end; the alternate solution
    (solution/alternate.sh, when present) scores 1; and the reference solution scores 1
    on `stress` further runs. When a solver is given, run it sequentially up to `solver_k`
    times, early-stopping and dropping any task that passes 2/2 cleanly under
    `fast_kill_sec` seconds or exceeds `floor(solver_k * max_pass_rate)` passes. With
    `probe_first`, run the solver before mutants, alternate.sh, and stress so easy duds
    fail fast. With `keep_on_drop`, leave dropped task directories on disk instead of
    deleting them. Write generation.json for each kept task.
    """
    _validate_gate_args(
        tasks, attempts, solver_k, max_pass_rate, fast_kill_sec, concurrent
    )
    environment = EnvironmentConfig(type=env_type)
    scores: dict[Path, dict[str, Any]] = {t: {} for t in tasks}
    reasons: dict[Path, list[str]] = {t: _precheck_reasons(t, pack) for t in tasks}
    ready = [t for t in tasks if not reasons[t]]
    gate_job = await _run_controls(
        ready, environment, jobs_dir, quiet, concurrent, attempts, scores, reasons
    )
    heavy = _heavy_probe_steps(attempts, stress)
    oracle = AgentConfig(name="oracle")
    if not probe_first:
        await _run_probe_steps(
            ready, heavy, oracle, environment, jobs_dir, quiet, concurrent, scores, reasons
        )
    solved = (
        await _filter_by_solver(
            tasks,
            solver,
            solver_k,
            environment,
            jobs_dir,
            quiet,
            concurrent,
            scores,
            reasons,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
        )
        if solver
        else {}
    )
    if probe_first:
        await _run_probe_steps(
            ready, heavy, oracle, environment, jobs_dir, quiet, concurrent, scores, reasons
        )
    full_record = {
        **(record or {}),
        "gate_job": gate_job,
        "attempts": attempts,
        **solved,
    }
    return _apply_gate_verdicts(
        tasks, reasons, scores, full_record, keep_on_drop=keep_on_drop
    )
