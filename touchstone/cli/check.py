"""CLI command: `touchstone check` (backend smoke trial + optional credential preflight)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any

from harbor.cli.utils import run_async
from harbor.models.trial.config import AgentConfig
from pydantic import ValidationError
from rich.markup import escape as _escape_markup
from typer import Option

from ..agents import agent_config
from ..backends.check import run_backend_check, select_backend
from ..conditions import parse_targets
from . import app
from . import common as _cli
from . import output as _out
from .common import console

_CHECK_BACKEND = Annotated[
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
_CHECK_AGENT = Annotated[
    str | None,
    Option(
        "-a",
        "--agent",
        help="Optional agent to validate credentials for (name, alias, or module.path:ClassName).",
    ),
]
_CHECK_TARGET = Annotated[
    list[str] | None,
    Option(
        "-t",
        "--target",
        metavar="SPEC",
        help=(
            "Optional target solver spec to validate credentials for (repeatable; "
            "e.g. a=codex:<model>?reasoning_effort=xhigh)."
        ),
    ),
]
_CHECK_SOLVER_AGENT = Annotated[
    str | None,
    Option(
        "--solver-agent",
        help="Optional solver agent to validate credentials for.",
    ),
]
_CHECK_HOST = Annotated[
    str | None,
    Option(
        "--host",
        help="SSH host override (implies --backend ssh).",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_CHECK_DOCKER_HOST = Annotated[
    str | None,
    Option(
        "--docker-host",
        help="Remote DOCKER_HOST with --host.",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_CHECK_IDENTITY = Annotated[
    str | None,
    Option(
        "-i",
        "--identity",
        help="SSH private key path with --host.",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]
_NO_BACKEND = Annotated[
    bool,
    Option(
        "--no-backend",
        help="Validate agent credentials only and skip the backend smoke trial.",
        rich_help_panel=_cli.ADVANCED_PANEL,
    ),
]


def _author_agent(agent: str | None, model: str | None) -> list[tuple[str, AgentConfig]]:
    cleaned_agent = agent.strip() if agent else ""
    cleaned_model = model.strip() if model and model.strip() else None
    if not cleaned_agent:
        if cleaned_model:
            raise ValueError("--model requires --agent")
        return []
    return [("agent", agent_config(cleaned_agent, cleaned_model))]


def _solver_agent(
    solver_agent: str | None, solver_model: str | None
) -> list[tuple[str, AgentConfig]]:
    has_agent = bool(solver_agent and solver_agent.strip())
    has_model = bool(solver_model and solver_model.strip())
    if not has_agent and not has_model:
        return []
    cfg = _cli.resolve_solver(False, solver_agent, solver_model)
    return [("solver", cfg)] if cfg is not None else []


def _collect_check_agents(
    *,
    agent: str | None,
    model: str | None,
    target: list[str] | None,
    solver_agent: str | None,
    solver_model: str | None,
    triage_agent: str | None,
    triage_model: str | None,
) -> list[tuple[str, AgentConfig]]:
    agents = _author_agent(agent, model)
    if target:
        for spec in parse_targets(target):
            agents.append((f"target '{spec.alias}'", spec.agent_config()))
    agents.extend(_solver_agent(solver_agent, solver_model))
    triage = _cli.resolve_triage(triage_agent, triage_model)
    if triage is not None:
        agents.append(("triage", triage))
    return agents


def _format_agent_summary(agents: Sequence[tuple[str, AgentConfig]]) -> str:
    parts: list[str] = []
    for role, cfg in agents:
        ref = cfg.name or cfg.import_path or "agent"
        spec = f"{ref}:{cfg.model_name}" if cfg.model_name else ref
        parts.append(f"{role} ({spec})")
    return ", ".join(parts)


def _agent_records(agents: Sequence[tuple[str, AgentConfig]]) -> list[dict[str, Any]]:
    return [
        {
            "role": role,
            "agent": cfg.name or cfg.import_path or "agent",
            "model": cfg.model_name,
        }
        for role, cfg in agents
    ]


def _check_credentials(
    agents: Sequence[tuple[str, AgentConfig]], *, no_backend: bool, as_json: bool = False
) -> None:
    if no_backend and not agents:
        raise ValueError(
            "Pass at least one agent (--agent, --target, --solver-agent, or --triage-agent) "
            "with --no-backend."
        )
    if not agents:
        return
    _cli.preflight_agent_credentials(agents)
    if not as_json:
        summary = _escape_markup(_format_agent_summary(agents))
        console.print(f"[blue]Credentials OK:[/blue] {summary}", soft_wrap=True)


def _check_backend(
    backend: str | None,
    env_type: _cli.EnvTypeOption,
    *,
    host: str | None,
    docker_host: str | None,
    identity: str | None,
    as_json: bool = False,
) -> dict[str, Any]:
    backend_name = _cli.resolve_backend_name(backend, env_type)
    active = select_backend(
        backend_name,
        host=host,
        docker_host=docker_host,
        identity=identity,
    )
    arch, reward = run_async(run_backend_check(active))
    if not as_json:
        console.print(
            f"[blue]OK:[/blue] backend={_escape_markup(active.name)} "
            f"arch={_escape_markup(arch)} oracle_reward={reward:g}",
            soft_wrap=True,
        )
    return {"name": active.name, "arch": arch, "oracle_reward": reward}


def _fail_check(code: str, message: str, next_command: str, *, as_json: bool) -> None:
    if as_json:
        _out.fail(code, message, next_command, 1, as_json=True)
    console.print(f"[red]Error: {_escape_markup(message)}[/red]")
    raise SystemExit(1) from None


@app.command(short_help="Verify execution backend and optional agent credentials.")
def check(
    backend: _CHECK_BACKEND = None,
    agent: _CHECK_AGENT = None,
    model: _cli.ModelOption = None,
    target: _CHECK_TARGET = None,
    solver_agent: _CHECK_SOLVER_AGENT = None,
    solver_model: _cli.SolverModel = None,
    triage_agent: _cli.TriageAgent = None,
    triage_model: _cli.TriageModel = None,
    env_type: _cli.EnvTypeOption = None,
    host: _CHECK_HOST = None,
    docker_host: _CHECK_DOCKER_HOST = None,
    identity: _CHECK_IDENTITY = None,
    no_backend: _NO_BACKEND = False,
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one JSON object to stdout; logs go to stderr."),
    ] = False,
) -> None:
    """Verify agent credentials (when given) and run a minimal oracle smoke trial on the backend."""
    try:
        agents = _collect_check_agents(
            agent=agent,
            model=model,
            target=target,
            solver_agent=solver_agent,
            solver_model=solver_model,
            triage_agent=triage_agent,
            triage_model=triage_model,
        )
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        _fail_check("validation_error", str(e), "touchstone check --help", as_json=as_json)
        return
    try:
        _check_credentials(agents, no_backend=no_backend, as_json=as_json)
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        code = "validation_error" if no_backend and not agents else "missing_credentials"
        _fail_check(code, str(e), "touchstone init --questions --json", as_json=as_json)
        return
    backend_info: dict[str, Any] | None = None
    if not no_backend:
        try:
            backend_info = _check_backend(
                backend,
                env_type,
                host=host,
                docker_host=docker_host,
                identity=identity,
                as_json=as_json,
            )
        except (OSError, ValueError, RuntimeError, ValidationError) as e:
            _fail_check(
                "backend_error", str(e), "touchstone init --questions --json", as_json=as_json
            )
            return
    if as_json:
        _out.emit(
            {
                "ok": True,
                "credentials_ok": True if agents else None,
                "agents": _agent_records(agents),
                "backend": backend_info,
            }
        )
