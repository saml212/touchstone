# SPDX-License-Identifier: Apache-2.0
"""Shared CLI option types, console, and solver resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from rich.console import Console
from typer import Option

from ..agents import agent_config
from ..backends import Backend, HarborBackend, backend_name_for_env_type, load_backend
from ..ledger import LedgerStore, open_ledger
from ..settings import Settings, load_settings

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
    str | None,
    Option(
        "--solver-agent",
        help=(
            "Agent for the cheap-solver filter (name, alias, or module.path:ClassName). "
            "Overrides TOUCHSTONE_SOLVER_AGENT, [gate].solver_agent, and policy.SOLVER."
        ),
    ),
]
SolverModel = Annotated[
    str | None,
    Option(
        "--solver-model",
        help=(
            "Model for the cheap-solver filter. "
            "Overrides TOUCHSTONE_SOLVER_MODEL, [gate].solver_model, and policy.SOLVER."
        ),
    ),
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
LedgerOption = Annotated[
    str | None,
    Option(
        "--ledger",
        metavar="URL",
        help=(
            "Task ledger URL (sqlite:///..., s3://bucket/prefix, or off). "
            "Overrides TOUCHSTONE_LEDGER and touchstone.toml "
            "(default: sqlite:///.touchstone/ledger.db)."
        ),
    ),
]
NoLedgerOption = Annotated[
    bool,
    Option("--no-ledger", help="Disable the task ledger for this run."),
]


def resolve_ledger_override(ledger: str | None, no_ledger: bool) -> str | None:
    """Resolve --ledger / --no-ledger flags into a ledger URL override (or None)."""
    if no_ledger and ledger is not None:
        raise ValueError("Pass either --ledger or --no-ledger, not both.")
    return "off" if no_ledger else ledger


def open_settings_ledger(settings: Settings) -> LedgerStore | None:
    """Open the ledger configured in ``settings`` (or None when URL is 'off')."""
    return open_ledger(
        settings.ledger.url,
        aws_region=settings.ledger.aws_region,
        aws_profile=settings.ledger.aws_profile,
        endpoint_url=settings.ledger.endpoint_url,
    )


def load_cli_settings(
    *,
    backend: str | None = None,
    env_type: EnvironmentType | None = None,
    ledger: str | None = None,
    no_ledger: bool = False,
    solver_agent: str | None = None,
    solver_model: str | None = None,
) -> Settings:
    """Resolve Touchstone settings from CLI backend/env_type, ledger, and solver flags."""
    return load_settings(
        backend=resolve_backend_name(backend, env_type),
        ledger=resolve_ledger_override(ledger, no_ledger),
        solver_agent=solver_agent,
        solver_model=solver_model,
    )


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


def resolve_solver(
    skip: bool,
    agent: str | None,
    model: str | None,
    *,
    settings: Settings | None = None,
) -> AgentConfig | None:
    if skip:
        return None
    gate_cfg = (
        settings.gate
        if settings is not None
        else load_settings(solver_agent=agent, solver_model=model).gate
    )
    return agent_config(gate_cfg.solver_agent, gate_cfg.solver_model)
