# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generate and gate CLI commands for Touchstone.
"""CLI commands: `touchstone generate` and `touchstone gate`."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated, Any

from harbor.cli.utils import run_async
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from pydantic import ValidationError
from rich.console import Console
from typer import Argument, Option

from .. import author as _author
from .. import fence as _fence
from .. import gate as _gate
from .. import policy
from .. import survey as _survey
from ..agents import agent_config
from ..harness import material_hashes
from ..packs import load_pack, resolve_env
from . import app

console = Console()


def _report(verdicts: dict[Path, dict[str, Any]]) -> None:
    for task, v in verdicts.items():
        if v["kept"]:
            console.print(f"[blue]Kept:[/blue] {task}")
        else:
            console.print(
                f"[red]Dropped:[/red] {task.name}: {v['reason']} (job: {v['job']})"
            )
    if not any(v["kept"] for v in verdicts.values()):
        raise SystemExit(1)


SolverAgent = Annotated[
    str, Option("--solver-agent", help="Agent for the cheap-solver filter.")
]
SolverModel = Annotated[
    str | None, Option("--solver-model", help="Model for the cheap-solver filter.")
]
SolverK = Annotated[
    int,
    Option("--solver-k", min=1, help="Solver runs per task; passing all drops it."),
]
Stress = Annotated[
    int,
    Option(
        "--stress",
        min=0,
        help="Extra reference-solution runs a task must all pass (0 skips).",
    ),
]
NoSolver = Annotated[
    bool,
    Option("--no-solver", help="Skip the cheap-solver filter (no model calls)."),
]


def _solver(skip: bool, agent: str, model: str | None) -> AgentConfig | None:
    if skip:
        return None
    resolved_model = (
        policy.SOLVER.model_name
        if model is None and agent == policy.SOLVER.name
        else (model or None)
    )
    return agent_config(agent, resolved_model)


RULE_LABEL = "Rule (for your test; see when it may appear in instruction.md)"
REQUEST_LABEL = "Assigned request (all that instruction.md says about the job)"
EVIDENCE_LABEL = "Evidence (where the student finds the rest; check it is there)"
LABELS = {"request": REQUEST_LABEL, "rule": RULE_LABEL, "evidence": EVIDENCE_LABEL}


def _addendum(job: dict[str, Any], shape: str, internals: list[str]) -> str:
    lines = [f"Assigned job: {job['name']}: {job['description']}"]
    for key, label in LABELS.items():
        value = job.get(key)
        if isinstance(value, str) and value.strip():
            lines.append(f"{label}: {value.strip()}")
    lines += [f"Shape: {shape}", f"Internals: {', '.join(internals) or 'none'}"]
    return "\n".join(lines)


def _build_addenda(plan: dict[str, Any], n: int | None) -> list[str]:
    jobs, internals, shape = plan["jobs"], plan["internals"], plan["shape"]
    count = n or len(jobs)
    return [_addendum(job, shape, internals) for job in (jobs * count)[:count]]


def _collect_and_fence_one(
    one: Path, out: Path, src: Path | None, internals: list[str], is_service: bool
) -> Path | None:
    task = None
    try:
        (task,) = _author.collect([one], out, src)
        _fence.fence(task, internals, is_service)
        return task
    except ValueError as e:
        if task is not None:
            shutil.rmtree(task)
        console.print(f"[red]Dropped:[/red] {one.name}: {e}")
        return None


def _collect_and_fence(
    produced: list[Path],
    out: Path,
    src: Path | None,
    internals: list[str],
    is_service: bool,
) -> list[Path]:
    tasks = [
        task
        for one in produced
        if (task := _collect_and_fence_one(one, out, src, internals, is_service)) is not None
    ]
    if not tasks:
        raise SystemExit(1)
    return tasks


async def _run_generate(
    env: Path | None,
    out: Path,
    agent: str,
    model: str | None,
    src: Path | None,
    n: int | None,
    env_type: EnvironmentType,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    attempts: int = policy.ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = policy.SOLVER_K,
    survey_file: Path | None = None,
    stress: int = policy.STRESS,
    pack: Path | None = None,
) -> None:
    loaded_pack = load_pack(pack) if pack is not None else None
    resolved_env = resolve_env(env, loaded_pack)
    pack_kw = {"pack": pack} if pack is not None else {}
    if survey_file is not None:
        plan, survey_job = _survey.load_survey(survey_file), survey_file
    else:
        plan, survey_job = await _survey.survey(
            resolved_env, agent, model, src, env_type, jobs_dir, quiet, **pack_kw
        )
    addenda = _build_addenda(plan, n)
    produced, author_job = await _author.author(
        resolved_env, agent, model, src, addenda, env_type, jobs_dir, quiet, concurrent, **pack_kw
    )
    if not produced:
        console.print(f"[red]No task written (job: {author_job})[/red]")
        raise SystemExit(1)
    tasks = _collect_and_fence(
        produced, out, src, plan["internals"], plan["shape"] == "service"
    )
    record = {
        "environment": resolved_env.resolve().name,
        "material": material_hashes(src),
        "agent": agent,
        "model": model,
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
        **({"pack": loaded_pack.root.name} if loaded_pack is not None else {}),
    }
    _report(
        await _gate.gate(
            tasks,
            env_type,
            jobs_dir,
            quiet,
            record,
            concurrent,
            attempts,
            solver,
            solver_k,
            stress,
            **pack_kw,
        )
    )


@app.command()
def generate(
    out: Annotated[Path, Option("-o", "--out", help="Directory to write kept tasks.")],
    agent: Annotated[str, Option("-a", "--agent", help="Agent that authors the task.")],
    env: Annotated[
        Path | None,
        Option(
            "-e",
            "--env",
            help="Task or environment directory (default: pack's environment/ when --pack is set).",
        ),
    ] = None,
    model: Annotated[
        str | None, Option("-m", "--model", help="Model for the agent.")
    ] = None,
    src: Annotated[
        Path | None,
        Option(
            "--from",
            help="Privileged material, mounted read-only for the teacher only.",
        ),
    ] = None,
    n: Annotated[
        int | None,
        Option(
            "-n", help="Tasks to author, one per surveyed job (default: every job)."
        ),
    ] = None,
    env_type: Annotated[
        EnvironmentType, Option("--env-type", help="Environment type for the runs.")
    ] = EnvironmentType.DOCKER,
    jobs_dir: Annotated[
        Path | None,
        Option("--jobs-dir", help="Directory for job results (default: jobs)."),
    ] = None,
    quiet: Annotated[
        bool, Option("-q", "--quiet", help="Suppress trial progress.")
    ] = False,
    concurrent: Annotated[
        int | None,
        Option("--n-concurrent", min=1, help="Trials to run at once in each phase."),
    ] = None,
    attempts: Annotated[
        int,
        Option("--attempts", min=1, help="Times the gate runs each control."),
    ] = policy.ATTEMPTS,
    solver_agent: SolverAgent = policy.SOLVER.name or "",
    solver_model: SolverModel = None,
    solver_k: SolverK = policy.SOLVER_K,
    no_solver: NoSolver = False,
    stress: Stress = policy.STRESS,
    survey_file: Annotated[
        Path | None,
        Option(
            "--survey",
            help="A survey.json from an earlier run to reuse instead of surveying again.",
        ),
    ] = None,
    pack: Annotated[
        Path | None,
        Option(
            "--pack",
            help="Pack directory (optional environment/, survey.md, author.md, tools/).",
        ),
    ] = None,
) -> None:
    """Survey ENV, author one task per job in a privileged copy of it, fence, then gate."""
    try:
        run_async(
            _run_generate(
                env,
                out,
                agent,
                model,
                src,
                n,
                env_type,
                jobs_dir,
                quiet,
                concurrent,
                attempts,
                _solver(no_solver, solver_agent, solver_model),
                solver_k,
                survey_file,
                stress,
                pack,
            )
        )
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1) from None


@app.command()
def gate(
    tasks: Annotated[list[Path], Argument(help="Task directories to check.")],
    env_type: Annotated[
        EnvironmentType, Option("--env-type", help="Environment type for the runs.")
    ] = EnvironmentType.DOCKER,
    jobs_dir: Annotated[
        Path | None,
        Option("--jobs-dir", help="Directory for job results (default: jobs)."),
    ] = None,
    quiet: Annotated[
        bool, Option("-q", "--quiet", help="Suppress trial progress.")
    ] = False,
    attempts: Annotated[
        int,
        Option("--attempts", min=1, help="Times the gate runs each control."),
    ] = policy.ATTEMPTS,
    solver_agent: SolverAgent = policy.SOLVER.name or "",
    solver_model: SolverModel = None,
    solver_k: SolverK = policy.SOLVER_K,
    no_solver: NoSolver = False,
    stress: Stress = policy.STRESS,
    pack: Annotated[
        Path | None,
        Option("--pack", help="Pack directory; tests/ copies of its tools/ libraries must match."),
    ] = None,
) -> None:
    """Keep each task only if, in every run, oracle scores 1, nop scores 0, the wrong
    attempt and every mutant exit 0 and score 0, the generic cheat scores 0, the
    alternate solution scores 1, the reference solution passes the stress runs, and the
    cheap solver does not pass it on every run; delete the rest."""
    solver = _solver(no_solver, solver_agent, solver_model)
    try:
        _report(
            run_async(
                _gate.gate(
                    tasks,
                    env_type,
                    jobs_dir,
                    quiet,
                    attempts=attempts,
                    solver=solver,
                    solver_k=solver_k,
                    stress=stress,
                    pack=pack,
                )
            )
        )
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1) from None
