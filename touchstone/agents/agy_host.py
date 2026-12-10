"""Host-side Harbor agent that drives the local Antigravity CLI (`agy`) against Docker."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import shutil
import tempfile
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.environments.docker.docker import _sanitize_docker_compose_project_name
from harbor.models.agent.context import AgentContext
from pydantic import Field

from ..harness import TEMP_TASK_PREFIXES

DEFAULT_MODEL = "gemini-4-neon-xhigh"
DEFAULT_PRINT_TIMEOUT_SEC = 1800
_GENERIC_HOST_DIRS = frozenset(
    {"/tmp", "/var", "/private", "/private/tmp", "/private/var"}
)
_TAIL_LINES = 30
# Non-interactive `agy -p` runs with stdin closed and cannot prompt for tool approval
# (such as `docker exec` into the trial container), so it runs with every permission
# granted. The stream-json log records each tool call with its arguments, so the
# contamination check sees host paths the agent touched, not only those in its final answer.
SKIP_PERMISSIONS = "--dangerously-skip-permissions"


class AgyHostContaminationError(RuntimeError):
    """Raised when `agy` output references the task's host path or twin/tmp path."""


def _find_agy() -> str:
    found = shutil.which("agy")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "agy"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("agy CLI not found on PATH or at ~/.local/bin/agy")


def _find_docker() -> str:
    return shutil.which("docker") or "docker"


def _build_prompt(container_id: str, instruction: str, *, realism: bool = False) -> str:
    if realism:
        return (
            f"You are working inside the Linux environment `{container_id}`.\n"
            f"Run commands inside it using "
            f"`docker exec -i {container_id} bash -lc '...'` "
            "(and `docker cp` to transfer files if needed).\n"
            "Keep all file reads and writes inside that environment or your empty "
            "local scratch directory; do not access other host paths.\n"
            f"All file paths below refer to paths inside `{container_id}`.\n\n"
            f"{instruction}"
        )
    return (
        f"Your entire workspace is the running Linux container `{container_id}`.\n"
        f"Do all work inside that container using "
        f"`docker exec -i {container_id} bash -lc '...'` "
        "(and `docker cp` to transfer files if needed).\n"
        "You must not read, list, search, or write anything on the host outside your "
        "current empty scratch working directory; treat the rest of the host filesystem "
        "as off-limits.\n"
        "All file paths in the task instruction below refer to paths inside container "
        f"`{container_id}`, not on the host.\n\n"
        "--- Task Instruction ---\n\n"
        f"{instruction}"
    )


def _path_variants(path: Path) -> set[str]:
    variants: set[str] = set()
    for candidate in (Path(os.path.abspath(path)), path.resolve()):
        raw = str(candidate)
        if len(candidate.parts) <= 1 or raw in _GENERIC_HOST_DIRS:
            continue
        variants.add(raw)
        if raw.startswith(("/private/tmp/", "/private/var/")):
            variants.add(raw.removeprefix("/private"))
        elif raw.startswith(("/tmp/", "/var/")):
            variants.add("/private" + raw)
    return variants


def _read_trial_config(environment: Any, logs_dir: Path) -> dict[str, Any]:
    trial_paths = getattr(environment, "trial_paths", None)
    cfg_path = getattr(trial_paths, "config_path", None) or (
        logs_dir.parent / "config.json"
    )
    if not isinstance(cfg_path, (str, Path)):
        return {}
    path = Path(cfg_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_task_agent_timeout(environment: Any) -> float | None:
    env_dir = getattr(environment, "environment_dir", None)
    if not env_dir:
        return None
    toml_path = Path(env_dir).parent / "task.toml"
    if not toml_path.is_file():
        return None
    try:
        doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    timeout = (doc.get("agent") or {}).get("timeout_sec")
    return float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None


def _forbidden_host_paths(environment: Any, trial_cfg: dict[str, Any]) -> set[str]:
    roots: list[Path] = []
    env_dir = getattr(environment, "environment_dir", None)
    if env_dir:
        task_root = Path(env_dir).parent
        roots.append(task_root)
        if task_root.parent.name.startswith(TEMP_TASK_PREFIXES):
            roots.append(task_root.parent)
    task_path = (trial_cfg.get("task") or {}).get("path")
    if isinstance(task_path, str) and task_path:
        roots.append(Path(task_path))
    forbidden: set[str] = set()
    for root in roots:
        forbidden.update(_path_variants(root))
    return forbidden


def _check_contamination(output: str, forbidden: set[str]) -> None:
    for path in sorted(forbidden, key=len, reverse=True):
        pattern = re.compile(re.escape(path) + r"(?=$|[^A-Za-z0-9._-])")
        if pattern.search(output):
            raise AgyHostContaminationError(
                f"agy output referenced forbidden host path: {path}"
            )


def _tail(output: str) -> str:
    return "\n".join(output.splitlines()[-_TAIL_LINES:]).strip()


@contextlib.contextmanager
def _scratch_dir(logs_dir: Path, *, realism: bool) -> Iterator[Path]:
    """Empty scratch cwd: under logs_dir by default, or in system temp under realism."""
    if not realism:
        yield Path(tempfile.mkdtemp(prefix="scratch-", dir=logs_dir))
        return
    with tempfile.TemporaryDirectory(prefix="ws-work-") as tmp:
        yield Path(tmp)


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (TimeoutError, asyncio.CancelledError):
        proc.kill()
        await proc.wait()


async def _resolve_main_container(environment: Any) -> str:
    session_id = getattr(environment, "session_id", None)
    if not session_id:
        raise RuntimeError(
            "environment has no session_id; agy-host requires a Docker environment"
        )
    project = _sanitize_docker_compose_project_name(str(session_id))
    proc = await asyncio.create_subprocess_exec(
        _find_docker(),
        "ps",
        "-q",
        "--filter",
        f"label=com.docker.compose.project={project}",
        "--filter",
        "label=com.docker.compose.service=main",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        detail = stderr.decode(errors="replace").strip()
        raise RuntimeError(f"docker ps failed ({proc.returncode}): {detail}")
    ids = [line.strip() for line in stdout.decode(errors="replace").splitlines() if line.strip()]
    if len(ids) != 1:
        raise RuntimeError(
            f"expected 1 main container for compose project {project!r}, found {len(ids)}"
        )
    return ids[0]


class AgyHostOptions(AgentOptions):
    """User-facing options accepted by ``AgyHost``."""

    timeout_sec: float | None = Field(
        default=None,
        gt=0,
        description="Override agy --print-timeout in seconds.",
    )
    realism: bool = Field(
        default=False,
        description="Use neutral workplace prompt and scratch directory.",
    )


class AgyHost(BaseAgent):
    """Harbor agent that runs host `agy -p` targeting the trial's `main` container."""

    options_model = AgyHostOptions
    options: AgyHostOptions

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        timeout_sec: float | None = None,
        realism: bool = False,
        **kwargs: Any,
    ) -> None:
        merged = dict(kwargs)
        if timeout_sec is not None:
            merged["timeout_sec"] = timeout_sec
        merged["realism"] = realism
        super().__init__(Path(logs_dir), model_name=model_name or DEFAULT_MODEL, **merged)
        self._timeout_sec = self.options.timeout_sec
        self._realism = self.options.realism

    @staticmethod
    def name() -> str:
        return "agy-host"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    def _resolve_timeout_sec(
        self, environment: Any, trial_cfg: dict[str, Any]
    ) -> int:
        if self._timeout_sec is not None and self._timeout_sec > 0:
            return max(1, math.ceil(self._timeout_sec))
        agent_cfg = trial_cfg.get("agent") or {}
        base = agent_cfg.get("override_timeout_sec") or _read_task_agent_timeout(
            environment
        )
        if base is None:
            return DEFAULT_PRINT_TIMEOUT_SEC
        max_sec = agent_cfg.get("max_timeout_sec")
        effective = min(float(base), float(max_sec)) if max_sec else float(base)
        mult = trial_cfg.get("agent_timeout_multiplier")
        if mult is None:
            mult = trial_cfg.get("timeout_multiplier", 1.0)
        return max(1, math.ceil(effective * float(mult)))

    def _subprocess_env(self) -> dict[str, str] | None:
        if not self._extra_env:
            return None
        return {**os.environ, **self._extra_env}

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        container_id = await _resolve_main_container(environment)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        trial_cfg = _read_trial_config(environment, self.logs_dir)
        timeout_sec = self._resolve_timeout_sec(environment, trial_cfg)
        prompt = _build_prompt(container_id, instruction, realism=self._realism)
        log_path = self.logs_dir / "agy.txt"
        cmd = [
            _find_agy(),
            SKIP_PERMISSIONS,
            "--output-format",
            "stream-json",
            "-p",
            prompt,
            "--model",
            self.model_name or DEFAULT_MODEL,
            "--print-timeout",
            f"{timeout_sec}s",
        ]
        with _scratch_dir(self.logs_dir, realism=self._realism) as scratch_dir:
            with log_path.open("wb") as log_file:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=scratch_dir,
                    env=self._subprocess_env(),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=asyncio.subprocess.STDOUT,
                )
                try:
                    returncode = await proc.wait()
                except BaseException:
                    await _terminate_process(proc)
                    raise
        output = log_path.read_text(encoding="utf-8", errors="replace")
        _check_contamination(output, _forbidden_host_paths(environment, trial_cfg))
        if returncode != 0:
            raise NonZeroAgentExitCodeError(
                f"agy exited with code {returncode}: {_tail(output)}"
            )
