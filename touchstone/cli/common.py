# SPDX-License-Identifier: Apache-2.0
"""Shared CLI option types, console, and solver resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from rich.console import Console
from typer import Option

from .. import policy
from ..agents import agent_config
from ..backends import Backend, HarborBackend, backend_name_for_env_type, load_backend
from ..settings import Settings

console = Console()

EnvOption = Annotated[
    Path | None,
    Option(
        "-e",
        "--env",
        help="Task or environment directory (default: pack's environment/ when --pack is set).",
    ),
]
AgentOption = Annotated[
    str,
    Option("-a", "--agent", help="Harbor agent name, alias, or module.path:ClassName."),
]
ModelOption = Annotated[
    str | None,
    Option("-m", "--model", help="Model for the agent."),
]
FromOption = Annotated[
    Path | None,
    Option("--from", help="Privileged material, mounted read-only for the teacher only."),
]
BackendOption = Annotated[
    str | None,
    Option(
        "--backend",
        metavar="NAME",
        help=(
            "Execution backend (local, ssh, or a Harbor env type such as ec2, modal, podman). "
            "Overrides TOUCHSTONE_BACKEND and touchstone.toml."
        ),
    ),
]
EnvTypeOption = Annotated[
    EnvironmentType | None,
    Option(
        "--env-type",
        metavar="TYPE",
        help=(
            "Harbor environment type alias for --backend "
            "(docker maps to local; other types select that Harbor backend)."
        ),
    ),
]
JobsDirOption = Annotated[
    Path | None,
    Option("--jobs-dir", help="Directory for job results (default: jobs)."),
]
QuietOption = Annotated[
    bool,
    Option("-q", "--quiet", help="Suppress trial progress."),
]
ConcurrentOption = Annotated[
    int | None,
    Option("--n-concurrent", min=1, help="Trials to run at once in each phase."),
]
AttemptsOption = Annotated[
    int,
    Option("--attempts", min=1, help="Times the gate runs each control."),
]
SolverAgent = Annotated[
    str,
    Option(
        "--solver-agent",
        help="Agent for the cheap-solver filter (name, alias, or module.path:ClassName).",
    ),
]
SolverModel = Annotated[
    str | None,
    Option("--solver-model", help="Model for the cheap-solver filter."),
]
SolverK = Annotated[
    int,
    Option("--solver-k", min=1, help="Solver runs per task; passing all drops it."),
]
NoSolver = Annotated[
    bool,
    Option("--no-solver", help="Skip the cheap-solver filter (no model calls)."),
]
Stress = Annotated[
    int,
    Option("--stress", min=0, help="Extra reference-solution runs a task must all pass (0 skips)."),
]
PackOption = Annotated[
    Path | None,
    Option("--pack", help="Pack directory (optional environment/, survey.md, author.md, tools/)."),
]
FailedDirOption = Annotated[
    Path | None,
    Option("--failed-dir", help="Move failed task directories here instead of deleting them."),
]
MinMutantsOption = Annotated[
    int,
    Option("--min-mutants", min=0, help="Minimum killed mutants required (non-default recorded)."),
]


def resolve_backend_name(
    backend: str | None, env_type: EnvironmentType | None
) -> str | None:
    """Resolve --backend / --env-type flags into a backend name override (or None)."""
    if backend is not None and env_type is not None:
        raise ValueError("Pass either --backend or --env-type, not both.")
    if backend is not None:
        return backend
    return backend_name_for_env_type(env_type)


def prepare_backend(
    backend: str | None,
    env_type: EnvironmentType | None,
    *,
    settings: Settings | None = None,
) -> Backend:
    """Load the active execution backend and run its preflight check once."""
    name = resolve_backend_name(backend, env_type)
    active = load_backend(name, settings=settings)
    try:
        active.preflight()
    except SystemExit as exc:
        msg = str(exc).strip() or f"Backend {active.name!r} preflight failed"
        raise RuntimeError(msg) from None
    return active


def effective_env_type(
    backend: Backend, env_type: EnvironmentType | None
) -> EnvironmentType:
    """Harbor EnvironmentType matching the resolved backend for stage API calls."""
    if env_type is not None:
        return env_type
    if isinstance(backend, HarborBackend):
        return backend.env_type
    return EnvironmentType.DOCKER


def resolve_solver(skip: bool, agent: str, model: str | None) -> AgentConfig | None:
    if skip:
        return None
    resolved_model = (
        policy.SOLVER.model_name
        if model is None and agent == policy.SOLVER.name
        else (model or None)
    )
    return agent_config(agent, resolved_model)
