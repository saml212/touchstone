# SPDX-License-Identifier: Apache-2.0
"""Shared CLI option types, console, and solver resolution."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from rich.console import Console
from typer import Option

from ..agents import (
    agent_config,
    check_agents_credentials,
    validate_timeout_sec,
)
from ..agents import (
    resolve_triage as resolve_triage,
)
from ..backends import (
    Backend,
    HarborBackend,
    load_backend,
    resolve_backend_name,
)
from ..harden import validate_harden_rounds as validate_harden_rounds
from ..ledger import LedgerStore, open_ledger
from ..policy import MAX_HARDEN_ROUNDS
from ..profiles import DEFAULT_PROFILE, get_profile
from ..scout import validate_scout_options as validate_scout_options
from ..settings import Settings, load_settings

console = Console()

ADVANCED_PANEL = "Advanced"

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
OptionalAgentOption = Annotated[
    str | None,
    Option(
        "-a",
        "--agent",
        help=(
            "Authoring agent name, alias, or module.path:ClassName "
            "(shorthand for one writer; mutually exclusive with --author)."
        ),
    ),
]
AuthorOption = Annotated[
    list[str] | None,
    Option(
        "--author",
        metavar="SPEC",
        help=(
            "Task writer (repeatable): [ALIAS=]agent[:model][?k=v&...][*N] "
            "(*N caps concurrent runs of that writer; mutually exclusive with -a/-m)."
        ),
    ),
]
ModelOption = Annotated[
    str | None,
    Option("-m", "--model", help="Model for the agent."),
]
FromOption = Annotated[
    Path | None,
    Option(
        "--from",
        help="Privileged material, mounted read-only for the teacher only.",
        rich_help_panel=ADVANCED_PANEL,
    ),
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
        rich_help_panel=ADVANCED_PANEL,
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
        rich_help_panel=ADVANCED_PANEL,
    ),
]
JobsDirOption = Annotated[
    Path | None,
    Option(
        "--jobs-dir",
        help="Directory for job results (default: jobs).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
QuietOption = Annotated[
    bool,
    Option("-q", "--quiet", help="Suppress trial progress.", rich_help_panel=ADVANCED_PANEL),
]
ConcurrentOption = Annotated[
    int | None,
    Option(
        "--n-concurrent",
        min=1,
        help="Trials to run at once in each phase.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
GateConcurrentOption = Annotated[
    int,
    Option(
        "--n-concurrent",
        min=1,
        help="Trials to run at once in each gate phase (default: 1).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
AttemptsOption = Annotated[
    int,
    Option(
        "--attempts",
        min=1,
        help="Times the gate runs each control.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
SolverAgent = Annotated[
    str | None,
    Option(
        "--solver-agent",
        help=(
            "Agent for the solver filter (name, alias, or module.path:ClassName). "
            "Required unless --no-solver."
        ),
    ),
]
SolverModel = Annotated[
    str | None,
    Option("--solver-model", help="Model for the solver filter."),
]
TriageAgent = Annotated[
    str | None,
    Option(
        "--triage-agent",
        help="Agent for post-solver trajectory triage (name, alias, or module.path:ClassName).",
    ),
]
TriageModel = Annotated[
    str | None,
    Option("--triage-model", help="Model for post-solver trajectory triage."),
]
RequireZeroAuditOption = Annotated[
    bool,
    Option(
        "--require-zero-audit/--no-require-zero-audit",
        help=(
            "Fail closed on 0/k solver passes unless trajectory triage certifies them "
            "(default: True)."
        ),
        rich_help_panel=ADVANCED_PANEL,
    ),
]
SolverK = Annotated[
    int,
    Option(
        "--solver-k",
        min=1,
        help="Maximum sequential solver runs per task (early-stops once pass bar is exceeded).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
MaxPassRate = Annotated[
    float,
    Option(
        "--max-pass-rate",
        min=0.0,
        max=1.0,
        help="Drop a task when solver passes exceed floor(solver_k * rate).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
FastKillSec = Annotated[
    float,
    Option(
        "--fast-kill-sec",
        min=0.0,
        help="Drop on 2/2 clean passes each faster than this many seconds (0 disables).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
NoSolver = Annotated[
    bool,
    Option("--no-solver", help="Skip the solver filter (no model calls)."),
]
Stress = Annotated[
    int,
    Option(
        "--stress",
        min=0,
        help="Extra reference-solution runs a task must all pass (0 skips).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
PackOption = Annotated[
    Path | None,
    Option(
        "--pack",
        help="Pack directory (optional environment/, survey.md, author.md, tools/, lint/).",
    ),
]
ProbeFirstOption = Annotated[
    bool,
    Option(
        "--probe-first",
        help=(
            "Run controls, wrong.sh, cheat.sh, and the solver before mutants, "
            "alternate.sh, and stress."
        ),
        rich_help_panel=ADVANCED_PANEL,
    ),
]
KeepOnDropOption = Annotated[
    bool,
    Option(
        "--keep-on-drop",
        help="Keep dropped task directories on disk instead of deleting them.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
FailedDirOption = Annotated[
    Path | None,
    Option(
        "--failed-dir",
        help="Move failed task directories here instead of deleting them.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
MinMutantsOption = Annotated[
    int,
    Option(
        "--min-mutants",
        min=0,
        help="Minimum killed mutants required (non-default recorded).",
        rich_help_panel=ADVANCED_PANEL,
    ),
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
        rich_help_panel=ADVANCED_PANEL,
    ),
]
NoLedgerOption = Annotated[
    bool,
    Option(
        "--no-ledger",
        help="Disable the task ledger for this run.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
SkipCredCheckOption = Annotated[
    bool,
    Option(
        "--skip-cred-check",
        help="Skip startup agent credential preflight.",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
ProfileOption = Annotated[
    str,
    Option(
        "--profile",
        help=(
            "Evaluation profile: default, realism, temptation, policy-compliance, "
            "or path to a custom .toml profile."
        ),
    ),
]
SurveyFileOption = Annotated[
    Path | None,
    Option(
        "--survey",
        help="A survey.json from an earlier run to reuse instead of surveying again.",
    ),
]
MaxWordsOption = Annotated[
    int,
    Option(
        "--max-words",
        min=1,
        help="Maximum words in instruction.md (non-default recorded).",
        rich_help_panel=ADVANCED_PANEL,
    ),
]
AuthorTimeoutOption = Annotated[
    float | None,
    Option(
        "--author-timeout",
        metavar="SEC",
        help=(
            "Override the authoring agent timeout in seconds "
            "(default: template timeout in prompts/author/task.toml)."
        ),
        rich_help_panel=ADVANCED_PANEL,
    ),
]
HardenRoundsOption = Annotated[
    int,
    Option(
        "--harden-rounds",
        min=0,
        max=MAX_HARDEN_ROUNDS,
        help=(
            "Automated repair/deepening rounds per failing task after triage "
            f"(0 disables; max {MAX_HARDEN_ROUNDS}; requires --triage-agent)."
        ),
        rich_help_panel=ADVANCED_PANEL,
    ),
]
ScoutOption = Annotated[
    list[str] | None,
    Option(
        "--scout",
        metavar="SPEC",
        help=(
            "Scout model run once per round before full measurement (repeatable): "
            "ALIAS=agent:model or agent:model, with optional ?k=v&... options "
            "(requires --triage-agent)."
        ),
        rich_help_panel=ADVANCED_PANEL,
    ),
]
TargetOption = Annotated[
    list[str],
    Option(
        "-t",
        "--target",
        metavar="SPEC",
        help=(
            "Target solver model (repeatable): ALIAS=agent:model or agent:model, "
            "with optional ?k=v&... agent options "
            "(e.g. a=codex:<model>?reasoning_effort=xhigh)."
        ),
    ),
]


def validate_author_timeout(timeout_sec: float | None) -> float | None:
    """Validate an optional ``--author-timeout`` value in seconds."""
    return validate_timeout_sec(timeout_sec, label="--author-timeout")


def resolve_profile(name: str | None) -> str:
    """Validate and normalize ``--profile`` (built-in name or resolved .toml path)."""
    return get_profile(name).spec if name is not None else DEFAULT_PROFILE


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
) -> Settings:
    """Resolve Touchstone settings from CLI backend/env_type and ledger flags."""
    return load_settings(
        backend=resolve_backend_name(backend, env_type),
        ledger=resolve_ledger_override(ledger, no_ledger),
    )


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


def validate_drop_disposition(failed_dir: Path | None, keep_on_drop: bool) -> None:
    """Reject passing both --keep-on-drop and --failed-dir."""
    if keep_on_drop and failed_dir is not None:
        raise ValueError("Pass either --keep-on-drop or --failed-dir, not both.")


def preflight_agent_credentials(
    agents: Sequence[tuple[str, AgentConfig]], *, skip: bool = False
) -> None:
    """Validate credentials for configured agents before any Harbor job runs."""
    if agents and not skip:
        check_agents_credentials(agents)


def resolve_solver(
    skip: bool,
    agent: str | None,
    model: str | None,
) -> AgentConfig | None:
    if skip:
        return None
    if not agent or not agent.strip():
        raise ValueError("pass --solver-agent (and --solver-model), or pass --no-solver")
    cfg = agent_config(agent.strip(), model.strip() if model and model.strip() else None)
    if not cfg.model_name and cfg.import_path is None:
        raise ValueError(
            f"--solver-agent {agent.strip()} requires --solver-model (or pass --no-solver)"
        )
    return cfg
