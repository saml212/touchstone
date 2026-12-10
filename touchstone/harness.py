# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Run Harbor jobs and read what their trials showed."""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from harbor.models.environment_type import EnvironmentType
from harbor.models.job.config import JobConfig
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    ServiceVolumeConfig,
    TaskConfig,
)
from harbor.models.trial.result import TrialResult

from .backends import Backend, backend_name_for_env_type, load_backend
from .capacity import check_disk_floor
from .profiles import (
    DEFAULT_PROFILE,
    apply_profile_to_agents,
    apply_profile_to_env,
    get_profile,
)

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv"}
# Prefixes of the temporary directories that hold copies of tasks: the survey, author,
# harden, and triage templates, staged candidate tasks, and the gate's probe twins.
# agy_host forbids an agent from naming them.
STAGE_PREFIX = "stage-"
TEMP_TASK_PREFIXES = (
    "survey-",
    "author-",
    "harden-",
    "triage-",
    STAGE_PREFIX,
    "wrong-",
    "cheat-",
    "alternate-",
    "mutant-",
)
# Numeric grading helper the teacher copies into tests/ for a task with a numeric outcome.
SCIGRADE = Path(__file__).parent / "helpers" / "scigrade.py"
# Unprivileged runner the teacher copies into tests/ to run student code without root.
UNPRIV = Path(__file__).parent / "helpers" / "unpriv.sh"


def ensure_jobs_dir(jobs_dir: Path | None) -> Path:
    """Create and return the Harbor jobs directory (defaulting to ``jobs``)."""
    path = Path(jobs_dir or "jobs")
    path.mkdir(parents=True, exist_ok=True)
    return path


_mkdir = ensure_jobs_dir


def unique_dest(root: Path, name: str) -> Path:
    """Return `root / name` or the first unused `root / f'{name}-2' .. '-99'`."""
    candidates = (root / name, *(root / f"{name}-{i}" for i in range(2, 100)))
    dest = next((d for d in candidates if not d.exists()), None)
    if dest is None:
        raise ValueError(f"{root} already holds 99 tasks named {name}")
    return dest


_unique_dest = unique_dest


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink() and SKIP_DIRS.isdisjoint(p.relative_to(root).parts)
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


# A trial is identified by the task directory it ran on and the agent that ran.
Key = tuple[Path, str]


def trial_key(trial: TrialResult) -> Key:
    """Return ``(resolved_task_path, agent_name)`` identifying a Harbor trial."""
    # A Harbor package name can differ from the directory name, especially for copied tasks.
    path = trial.config.task.path
    if path is None:
        raise ValueError(f"Harbor trial did not report a local path for {trial.task_name}")
    return path.resolve(), trial.config.agent.name or ""


_trial_key = trial_key


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def trial_rewards(trial: Any) -> dict[str, float]:
    """Return all finite numeric keys from ``trial.verifier_result.rewards``."""
    verifier = getattr(trial, "verifier_result", None)
    values = getattr(verifier, "rewards", None) if verifier is not None else None
    if not isinstance(values, Mapping):
        return {}
    return {
        k: num
        for k, v in values.items()
        if isinstance(k, str) and k and (num := _finite_number(v)) is not None
    }


_trial_rewards = trial_rewards


def _trial_reward(trial: Any) -> float | None:
    return trial_rewards(trial).get("reward")


def _reward_runs(result: Any) -> dict[Key, list[float | None]]:
    runs: dict[Key, list[float | None]] = {}
    for trial in result.trial_results:
        runs.setdefault(_trial_key(trial), []).append(_trial_reward(trial))
    return runs


def _reward_metrics(result: Any) -> dict[Key, list[dict[str, float]]]:
    runs: dict[Key, list[dict[str, float]]] = {}
    for trial in result.trial_results:
        runs.setdefault(_trial_key(trial), []).append(trial_rewards(trial))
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


def _trial_errors(result: Any) -> dict[Key, str]:
    return {
        _trial_key(trial): trial.exception_info.exception_message
        for trial in result.trial_results
        if trial.exception_info
    }


def _failure_note(result: Any) -> str:
    """Name what the agent runs raised, for an error a reader can act on."""
    kinds = sorted(
        {t.exception_info.exception_type for t in result.trial_results if t.exception_info}
    )
    return f": the agent run raised {', '.join(kinds)}" if kinds else ""


_EXIT_CODE_RE = re.compile(r"\bcode\s+(-?\d+)\b")


def _read_exit_code(path: Path) -> int | str | None:
    raw = path.read_text(errors="replace").strip()
    try:
        code = int(raw)
    except ValueError:
        return raw or "<empty>"
    return code or None


def _exception_exit_code(info: Any) -> int | str | None:
    if info is None or getattr(info, "exception_type", None) != "NonZeroAgentExitCodeError":
        return None
    m = _EXIT_CODE_RE.search(getattr(info, "exception_message", "") or "")
    return int(m.group(1)) if m else "non-zero"


def _trial_exit_code(trial: Any) -> int | str | None:
    path = Path(unquote(urlparse(trial.trial_uri).path)) / "agent" / "exit-code.txt"
    if path.is_file():
        return _read_exit_code(path)
    return _exception_exit_code(trial.exception_info)


def _exit_codes(result: Any) -> dict[Key, list[int | str]]:
    """Non-zero exit codes of each trial's agent; Harbor's oracle writes
    agent/exit-code.txt and raises NonZeroAgentExitCodeError when solve.sh exits non-zero."""
    codes: dict[Key, list[int | str]] = {}
    for trial in result.trial_results:
        if (code := _trial_exit_code(trial)) is not None:
            codes.setdefault(_trial_key(trial), []).append(code)
    return codes


def _mount(source: Path, target: str) -> ServiceVolumeConfig:
    src = str(source.resolve())
    return {"type": "bind", "source": src, "target": target, "read_only": True}


def trial_dir_from_uri(uri: str | None) -> Path | None:
    """Resolve a local ``file://`` trial URI to an existing directory, or None."""
    if not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    path = Path(unquote(parsed.path))
    return path if path.is_dir() else None


def trial_mount_target(
    ref: Mapping[str, Any], idx: int, fallback: str, seen: set[str]
) -> str:
    """Compute a unique read-only mount target under ``/privileged/trials/``."""
    name = f"r{int(ref.get('round', idx)):02d}_{ref.get('trial_id') or fallback}"
    target = ref.get("target")
    prefix = (
        f"/privileged/trials/{target.strip()}"
        if isinstance(target, str) and target.strip()
        else "/privileged/trials"
    )
    candidate = f"{prefix}/{name}"
    if candidate in seen:
        candidate = f"{candidate}_{idx}"
    seen.add(candidate)
    return candidate


def prepare_trial_mounts(
    trial_refs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[ServiceVolumeConfig]]:
    """Build read-only ``/privileged/trials/...`` mounts for existing solver trial dirs."""
    entries: list[dict[str, Any]] = []
    mounts: list[ServiceVolumeConfig] = []
    seen_targets: set[str] = set()
    for idx, ref in enumerate(trial_refs, 1):
        raw_dir = ref.get("trial_dir")
        tdir = Path(raw_dir) if raw_dir else trial_dir_from_uri(ref.get("trial_uri"))
        mounted_path: str | None = None
        if tdir is not None and tdir.is_dir():
            mounted_path = trial_mount_target(ref, idx, tdir.name, seen_targets)
            mounts.append(_mount(tdir, mounted_path))
        entries.append({**ref, "mounted_path": mounted_path})
    return entries, mounts


def _job_name() -> str:
    return f"{datetime.now():%Y-%m-%d__%H-%M-%S}-{uuid.uuid4().hex[:6]}"


@dataclass(frozen=True)
class Harness:
    """Where Harbor jobs run and how: the settings every phase of one command shares."""

    env_type: Any
    jobs_dir: Path | None
    quiet: bool
    concurrent: int | None = None
    backend: Backend | None = None
    profile: str = DEFAULT_PROFILE

    def active_backend(self) -> Backend:
        """Return the configured execution backend, resolving it on demand if needed."""
        if self.backend is not None:
            return self.backend
        return load_backend(backend_name_for_env_type(self.env_type))

    async def run(
        self,
        tasks: list[Path],
        agents: list[AgentConfig],
        attempts: int = 1,
        mounts: list[ServiceVolumeConfig] | None = None,
        *,
        profile_env: bool = False,
    ) -> tuple[Path, Any]:
        """Run agents on tasks through the active backend; return job_dir and result."""
        env_cfg_type = self.env_type or EnvironmentType.DOCKER
        active_profile = get_profile(self.profile)
        eff_agents = apply_profile_to_agents(agents, active_profile)
        base_env = EnvironmentConfig(
            type=env_cfg_type, **({"mounts": mounts} if mounts else {})
        )
        eff_env = apply_profile_to_env(
            base_env, active_profile, eff_agents, force_wrap=profile_env
        )
        jobs_dir = ensure_jobs_dir(self.jobs_dir)
        await check_disk_floor(jobs_dir)
        config = JobConfig(
            job_name=_job_name(),
            quiet=self.quiet,
            jobs_dir=jobs_dir,
            agents=eff_agents,
            environment=eff_env,
            tasks=[TaskConfig(path=t) for t in tasks],
            n_samples=attempts,
            **({"n_concurrent_trials": self.concurrent} if self.concurrent else {}),
        )
        return await self.active_backend().run(config)


@dataclass(frozen=True)
class Runs:
    """What one job's trials showed, each keyed by task directory and agent."""

    rewards: dict[Key, list[float | None]]
    errors: dict[Key, str]
    exit_codes: dict[Key, list[int | str]]
    metrics: dict[Key, list[dict[str, float]]] = field(default_factory=dict)

    @classmethod
    def of(cls, result: Any) -> Runs:
        return cls(
            _reward_runs(result),
            _trial_errors(result),
            _exit_codes(result),
            _reward_metrics(result),
        )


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
    agent: AgentConfig,
    material: Path | None,
    harness: Harness,
    addenda: list[str],
    extra_mounts: list[ServiceVolumeConfig] | None = None,
) -> tuple[list[Path], Path, Any]:
    """Run one template task per addendum in a privileged copy of env."""
    env_dir = env / "environment" if (env / "environment").is_dir() else env
    if not (env_dir / "Dockerfile").is_file():
        raise ValueError(f"no Dockerfile under {env}")
    task_dirs = _build_template_tasks(template, env, env_dir, harness.jobs_dir, addenda)
    mounts = [
        _mount(env_dir, "/privileged/environment"),
        _mount(SCIGRADE, "/privileged/helpers/scigrade.py"),
        _mount(UNPRIV, "/privileged/helpers/unpriv.sh"),
    ]
    if material is not None:
        mounts.append(_mount(material, "/privileged/material"))
    if extra_mounts:
        mounts.extend(extra_mounts)
    job_dir, result = await harness.run(task_dirs, [agent], mounts=mounts)
    outs = [
        Path(job_dir) / trial.trial_name / "artifacts" / "out" for trial in result.trial_results
    ]
    return outs, job_dir, result
