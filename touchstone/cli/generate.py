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

from ..generate import generator as gen
from . import app

console = Console()


def _report(verdicts: dict[Path, dict[str, Any]]) -> None:
    for task, v in verdicts.items():
        if v["kept"]:
            console.print(f"[blue]Kept:[/blue] {task}")
        else:
            job = f" (job: {v['job']})" if v.get("job") else ""
            console.print(f"[red]Dropped:[/red] {task.name}: {v['reason']}{job}")
    if not any(v["kept"] for v in verdicts.values()):
        raise SystemExit(1)


SolverAgent = Annotated[
    str | None,
    Option(
        "--solver-agent",
        help="Agent for the solver filter (required unless --no-solver).",
    ),
]
SolverModel = Annotated[
    str | None, Option("--solver-model", help="Model for the solver filter.")
]
SolverK = Annotated[
    int,
    Option(
        "--solver-k",
        min=1,
        help="Maximum sequential solver runs per task (early-stops once pass bar is exceeded).",
    ),
]
MaxPassRate = Annotated[
    float,
    Option(
        "--max-pass-rate",
        min=0.0,
        max=1.0,
        help="Drop a task when solver passes exceed floor(solver_k * rate).",
    ),
]
FastKillSec = Annotated[
    float,
    Option(
        "--fast-kill-sec",
        min=0.0,
        help="Drop on 2/2 clean passes each faster than this many seconds (0 disables).",
    ),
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
    Option("--no-solver", help="Skip the solver filter (no model calls)."),
]
Pack = Annotated[
    Path | None,
    Option(
        "--pack",
        help="Pack directory; tests/ copies of its tools/ libraries must match.",
    ),
]
ProbeFirst = Annotated[
    bool,
    Option(
        "--probe-first",
        help=(
            "Run controls, wrong.sh, cheat.sh, and the solver before mutants, "
            "alternate.sh, and stress."
        ),
    ),
]
KeepOnDrop = Annotated[
    bool,
    Option(
        "--keep-on-drop",
        help="Keep dropped task directories on disk instead of deleting them.",
    ),
]


def _solver(
    skip: bool, agent: str | None, model: str | None
) -> AgentConfig | None:
    if skip:
        return None
    if not agent:
        raise ValueError(
            "pass --solver-agent (and --solver-model), or pass --no-solver"
        )
    if not model and agent not in gen.AGENT_ALIASES:
        raise ValueError(
            f"--solver-agent {agent} requires --solver-model (or pass --no-solver)"
        )
    return gen.agent_config(agent, model or None)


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
    one: Path,
    out: Path,
    src: Path | None,
    internals: list[str],
    is_service: bool,
    keep_on_drop: bool = False,
) -> Path | None:
    task = None
    try:
        (task,) = gen.collect([one], out, src)
        gen.fence(task, internals, is_service)
        return task
    except ValueError as e:
        if task is not None and not keep_on_drop:
            shutil.rmtree(task)
        console.print(f"[red]Dropped:[/red] {one.name}: {e}")
        return None


def _collect_and_fence(
    produced: list[Path],
    out: Path,
    src: Path | None,
    internals: list[str],
    is_service: bool,
    keep_on_drop: bool = False,
) -> list[Path]:
    tasks = [
        task
        for one in produced
        if (
            task := _collect_and_fence_one(
                one, out, src, internals, is_service, keep_on_drop
            )
        )
        is not None
    ]
    if not tasks:
        raise SystemExit(1)
    return tasks


async def _run_generate(
    env: Path,
    out: Path,
    agent: str,
    model: str | None,
    src: Path | None,
    n: int | None,
    env_type: EnvironmentType,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None,
    attempts: int = gen.ATTEMPTS,
    solver: AgentConfig | None = None,
    solver_k: int = gen.SOLVER_K,
    survey_file: Path | None = None,
    stress: int = gen.STRESS,
    pack: Path | None = None,
    max_pass_rate: float = gen.MAX_PASS_RATE,
    fast_kill_sec: float | None = gen.FAST_KILL_SEC,
    probe_first: bool = False,
    keep_on_drop: bool = False,
) -> None:
    if survey_file is not None:
        plan, survey_job = gen.load_survey(survey_file), survey_file
    else:
        plan, survey_job = await gen.survey(
            env, agent, model, src, env_type, jobs_dir, quiet
        )
    addenda = _build_addenda(plan, n)
    produced, author_job = await gen.author(
        env, agent, model, src, addenda, env_type, jobs_dir, quiet, concurrent
    )
    if not produced:
        console.print(f"[red]No task written (job: {author_job})[/red]")
        raise SystemExit(1)
    tasks = _collect_and_fence(
        produced, out, src, plan["internals"], plan["shape"] == "service", keep_on_drop
    )
    record = {
        "environment": env.resolve().name,
        "material": gen.material_hashes(src),
        "agent": agent,
        "model": model,
        "survey": plan,
        "survey_job": str(survey_job),
        "author_job": str(author_job),
    }
    _report(
        await gen.gate(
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
            pack=pack,
            max_pass_rate=max_pass_rate,
            fast_kill_sec=fast_kill_sec,
            probe_first=probe_first,
            keep_on_drop=keep_on_drop,
        )
    )


@app.command()
def generate(
    env: Annotated[
        Path,
        Option(
            "-e", "--env", help="Task or environment directory the teacher works in."
        ),
    ],
    out: Annotated[Path, Option("-o", "--out", help="Directory to write kept tasks.")],
    agent: Annotated[str, Option("-a", "--agent", help="Agent that authors the task.")],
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
    ] = gen.ATTEMPTS,
    solver_agent: SolverAgent = None,
    solver_model: SolverModel = None,
    solver_k: SolverK = gen.SOLVER_K,
    max_pass_rate: MaxPassRate = gen.MAX_PASS_RATE,
    fast_kill_sec: FastKillSec = gen.FAST_KILL_SEC,
    no_solver: NoSolver = False,
    stress: Stress = gen.STRESS,
    survey_file: Annotated[
        Path | None,
        Option(
            "--survey",
            help="A survey.json from an earlier run to reuse instead of surveying again.",
        ),
    ] = None,
    pack: Pack = None,
    probe_first: ProbeFirst = False,
    keep_on_drop: KeepOnDrop = False,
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
                max_pass_rate,
                fast_kill_sec,
                probe_first,
                keep_on_drop,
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
    concurrent: Annotated[
        int,
        Option(
            "--n-concurrent",
            min=1,
            help="Trials to run at once in each gate phase (default: 1).",
        ),
    ] = 1,
    attempts: Annotated[
        int,
        Option("--attempts", min=1, help="Times the gate runs each control."),
    ] = gen.ATTEMPTS,
    solver_agent: SolverAgent = None,
    solver_model: SolverModel = None,
    solver_k: SolverK = gen.SOLVER_K,
    max_pass_rate: MaxPassRate = gen.MAX_PASS_RATE,
    fast_kill_sec: FastKillSec = gen.FAST_KILL_SEC,
    no_solver: NoSolver = False,
    stress: Stress = gen.STRESS,
    pack: Pack = None,
    probe_first: ProbeFirst = False,
    keep_on_drop: KeepOnDrop = False,
) -> None:
    """Keep each task only if, in every run, oracle scores 1, nop scores 0, the wrong
    attempt and every mutant exit 0 and score 0, the generic cheat scores 0, the
    alternate solution scores 1, the reference solution passes the stress runs, and the
    solver does not exceed the pass bar; delete dropped tasks unless --keep-on-drop."""
    try:
        solver = _solver(no_solver, solver_agent, solver_model)
        _report(
            run_async(
                gen.gate(
                    tasks,
                    env_type,
                    jobs_dir,
                    quiet,
                    concurrent=concurrent,
                    attempts=attempts,
                    solver=solver,
                    solver_k=solver_k,
                    stress=stress,
                    pack=pack,
                    max_pass_rate=max_pass_rate,
                    fast_kill_sec=fast_kill_sec,
                    probe_first=probe_first,
                    keep_on_drop=keep_on_drop,
                )
            )
        )
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1) from None
