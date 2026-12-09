# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""Fake tasks, trials and Harbor jobs shared by the pipeline tests."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock


def _env(tmp_path: Path) -> Path:
    env = tmp_path / "shop" / "environment"
    env.mkdir(parents=True)
    (env / "Dockerfile").write_text("FROM python:3.13\n")
    return tmp_path / "shop"


HOURS = "metadata = { expert_time_estimate_hours = 4 }\n"


ART = 'artifacts = [{ source = "/tmp/state.json", service = "svc" }]\n' + HOURS


def _task(root: Path, name: str, **files: str) -> Path:
    task = root / name
    for rel, text in {
        "instruction.md": "do it",
        "task.toml": 'schema_version = "1.4"\n' + ART,
        "environment/Dockerfile": "FROM python:3.13\n",
        "tests/test.sh": "cat /tmp/state.json; echo 1 > /logs/verifier/reward.txt\n",
        "solution/solve.sh": "true\n",
        **files,
    }.items():
        (task / rel).parent.mkdir(parents=True, exist_ok=True)
        (task / rel).write_text(text)
    return task


def _trial(
    task: str | Path, agent: str, reward: float | None, error: str | None = None,
    *, task_name: str | None = None, trial_dir: Path | None = None,
):
    path = Path(task)
    trial_name = f"{path.name}__{agent}"
    return NS(
        task_name=task_name or path.name,
        trial_name=trial_name,
        trial_uri=(trial_dir or Path("/nonexistent-trials") / trial_name).as_uri(),
        config=NS(task=NS(path=path), agent=NS(name=agent)),
        verifier_result=None if reward is None else NS(rewards={"reward": reward}),
        exception_info=None if error is None else NS(exception_message=error),
    )


def _job(tmp_path: Path, trials):
    """A fake Harbor job whose run returns `trials` once per requested attempt."""
    job = NS(job_dir=tmp_path / "jobs" / "j", run=AsyncMock())

    async def make(config):
        job.run.return_value = NS(trial_results=list(trials) * config.n_samples)
        return job

    return AsyncMock(side_effect=make), job


def _solver_create(tmp_path, controls, solver_runs, seen):
    """A fake Job.create: the oracle/nop job returns `controls`; the solver job
    returns one trial per reward in solver_runs[task name]."""

    async def create(config):
        seen.append(config)
        agent = config.agents[0]
        if agent.name in ("oracle", "nop"):
            trials = controls * config.n_samples
        else:
            trials = [
                _trial(t.path, agent.name, r)
                for t in config.tasks
                for r in solver_runs[t.path.name]
            ]
        job_dir = tmp_path / "jobs" / agent.name
        return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

    return create


def _survey_json(**over):
    return json.dumps(
        {
            "shape": "service",
            "internals": ["/opt/sys/src", "/opt/sys/data"],
            "jobs": [{"name": f"job-{i}", "description": f"do {i}"} for i in range(5)],
            **over,
        }
    )


def _probe_create(tmp_path, controls, twin_reward, seen):
    """A fake Job.create: `controls` for jobs on the tasks themselves; for a job on
    copies, twin_reward(copy name) as the oracle's reward (None leaves the copy unrun)."""

    async def create(config):
        first = config.tasks[0].path
        kind = first.parent.name.split("-")[0] if first.parent != tmp_path else "plain"
        seen.append((kind, config))
        if kind == "plain":
            results = list(controls)
        else:
            results = [
                _trial(t.path, "oracle", reward)
                for t in config.tasks
                if (reward := twin_reward(t.path.name)) is not None
            ]
        return NS(
            job_dir=tmp_path / "jobs" / kind,
            run=AsyncMock(return_value=NS(trial_results=results * config.n_samples)),
        )

    return create


def _battery(n: int = 10, **more: str) -> dict[str, str]:
    files = {f"solution/mutants/{i:02d}-m.sh": f"echo wrong {i}\n" for i in range(1, n + 1)}
    return {**files, "solution/alternate.sh": "echo another way\ntrue\n", **more}


def _alias_solver_create(tmp_path, controls, rewards):
    """Like _solver_create, for a solver named only by import path (an alias)."""

    async def create(config):
        agent = config.agents[0]
        if agent.name in ("oracle", "nop"):
            trials = controls * config.n_samples
        else:
            trials = [_trial(t.path, agent.name, r) for t in config.tasks for r in rewards]
        job_dir = tmp_path / "jobs" / (agent.name or "solver")
        return NS(job_dir=job_dir, run=AsyncMock(return_value=NS(trial_results=trials)))

    return create
