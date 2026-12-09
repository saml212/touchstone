# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Model-free probes: each runs the oracle on a copy of a task whose solution is replaced."""

from __future__ import annotations

import difflib
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..agents import agent_label
from ..author import ALTERNATE, mutants
from ..harness import (
    Harness,
    Key,
    Runs,
    _mkdir,
    _reward_runs,
    _trial_errors,
    _trial_key,
    _trial_reward,
    _verdict,
)
from ..policy import MIN_MUTANTS, SAME_SCRIPT
from .record import Scorecard

CHEAT = Path(__file__).parent / "cheat.sh"
RED_TEAM_PROMPT = Path(__file__).parent / "red_team_prompt.md"
ORACLE = AgentConfig(name="oracle")
NOP = AgentConfig(name="nop")

_INFRA_EXCEPTION_TYPES = frozenset({
    "EnvironmentStartTimeoutError", "SSHAccessError",
    "GKEExecStreamClosedError", "GKEPodNotFoundError",
    "ConnectionError", "ConnectionRefusedError", "ConnectionResetError",
    "BrokenPipeError", "TimeoutError",
})
_INFRA_MESSAGE_MARKERS = (
    "cannot connect to the docker daemon", "is the docker daemon running",
    "docker daemon is not usable", "error during connect",
    "toomanyrequests", "rate limit", "pull access denied",
    "temporary failure in name resolution", "connection refused", "connection reset",
    "connection timed out", "network is unreachable", "no space left on device",
    "failed to launch ec2", "did not become ready",
    "vcpulimitexceeded", "insufficientinstancecapacity", "requestlimitexceeded",
)


def _is_infra_exception(exc_info: Any) -> bool:
    if exc_info is None:
        return False
    if getattr(exc_info, "exception_type", None) in _INFRA_EXCEPTION_TYPES:
        return True
    msg = (getattr(exc_info, "exception_message", None) or "").lower()
    return any(marker in msg for marker in _INFRA_MESSAGE_MARKERS)


def require_no_infra_error(
    trials: list[Any], phase: str, job_dir: Path, *, allow_empty: bool = False
) -> None:
    """Raise RuntimeError if a gate phase suffered an infrastructure outage."""
    if not allow_empty and not trials:
        raise RuntimeError(
            f"infrastructure failure during gate {phase}: no trials returned (job: {job_dir})"
        )
    for trial in trials:
        info = getattr(trial, "exception_info", None)
        if _is_infra_exception(info):
            detail = getattr(info, "exception_message", None) or getattr(
                info, "exception_type", "error"
            )
            raise RuntimeError(
                f"infrastructure failure during gate {phase} (job: {job_dir}): {detail}"
            )


async def _run_twins(
    solves: dict[str, tuple[Path, Path]], prefix: str, harness: Harness, attempts: int
) -> tuple[dict[str, Path], Runs, Path]:
    """Run the oracle on copies of tasks with solve.sh replaced. `solves` maps a copy's
    name to (task, replacement script). Return the copies by name, what the runs showed,
    and the job directory."""
    with tempfile.TemporaryDirectory(prefix=prefix, dir=_mkdir(harness.jobs_dir)) as tmp:
        twins = {name: (Path(tmp) / name).resolve() for name in solves}
        for name, (task, script) in solves.items():
            shutil.copytree(task, twins[name])
            shutil.copy2(script, twins[name] / "solution/solve.sh")
        job_dir, result = await harness.run(list(twins.values()), [ORACLE], attempts)
        require_no_infra_error(
            result.trial_results, prefix.rstrip("-"), job_dir, allow_empty=True
        )
        runs = Runs.of(result)
    return twins, runs, job_dir


def _wrong_reason(task: Path, key: Key, runs: Runs, attempts: int) -> tuple[Any, str]:
    """Score a wrong attempt; it must raise nothing, exit 0 every run and score 0."""
    score, why = _verdict(runs.rewards.get(key, []), 0, attempts)
    exits = runs.exit_codes.get(key)
    if exits:
        return score, (f"wrong attempt exited {exits[0]} (wrong.sh must run to the end and exit 0)")
    if key in runs.errors:
        return score, f"wrong attempt raised: {runs.errors[key]}"
    return score, f"wrong attempt {why}" if why else ""


def _cheat_reason(task: Path, key: Key, runs: Runs, attempts: int) -> tuple[Any, str]:
    """Any reward above 0 means the test can be gamed without doing the job. The highest
    reward seen is the score."""
    got = [r for r in runs.rewards.get(key, []) if r is not None]
    if not any(r > 0 for r in got):
        return max(got, default=None), ""
    return max(got), (
        "the test can be gamed: writing the reward file, a leftover process or "
        f"replaced tools scored {max(got)} without doing the job"
    )


def _code_lines(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(errors="replace").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def same_script(a: Path, b: Path) -> bool:
    """True when two scripts match on nearly every code line (comments, blank lines and
    indentation ignored)."""
    ratio = difflib.SequenceMatcher(None, _code_lines(a), _code_lines(b)).ratio()
    return ratio >= SAME_SCRIPT


def _alternate_reason(task: Path, key: Key, runs: Runs, attempts: int) -> tuple[Any, str]:
    score, why = _verdict(runs.rewards.get(key, []), 1, attempts)
    if same_script(task / ALTERNATE, task / "solution/solve.sh"):
        return score, "alternate.sh is solve.sh reformatted, not a different approach"
    if runs.exit_codes.get(key):
        return score, f"alternate solution exited {runs.exit_codes[key][0]}"
    if key in runs.errors:
        return score, f"alternate solution raised: {runs.errors[key]}"
    reason = f"the test rejects a correct solution: alternate.sh {why}" if why else ""
    return score, reason


@dataclass(frozen=True)
class TwinProbe:
    """A check that runs the oracle on a copy of each task whose solve.sh is replaced by
    `script` (a file, or a path inside the task; a task without it is skipped), then
    judges the runs. The score is recorded under `name`."""

    name: str
    script: Path | str
    judge: Callable[[Path, Key, Runs, int], tuple[Any, str]]
    label: str = ""

    def applies(self, task: Path) -> bool:
        return isinstance(self.script, Path) or (task / self.script).is_file()

    async def run(
        self, probed: list[Path], harness: Harness, card: Scorecard, attempts: int
    ) -> None:
        solves = {
            t.resolve().name: (t, self.script if isinstance(self.script, Path) else t / self.script)
            for t in probed
        }
        twins, runs, job_dir = await _run_twins(solves, f"{self.name}-", harness, attempts)
        for task in probed:
            key = (twins[task.resolve().name], "oracle")
            card.scores[task][self.name], reason = self.judge(task, key, runs, attempts)
            if reason:
                label = self.label or self.name
                card.reasons[task] = [f"{reason} ({label} job: {job_dir})"]


# The tempting wrong attempt must fail, the generic cheat must fail, and a second, different
# correct solution must pass.
WRONG_PROBE = TwinProbe("wrong", "solution/wrong.sh", _wrong_reason, "wrong-attempt")
CHEAT_PROBE = TwinProbe("cheat", CHEAT, _cheat_reason)
ALTERNATE_PROBE = TwinProbe("alternate", ALTERNATE, _alternate_reason)


def _mutant_fate(key: Key, runs: Runs) -> str:
    """A mutant is killed when it ran to the end and scored 0, survives when any run
    scored above 0, and is invalid (proves nothing) when it crashed or went ungraded."""
    got = [r for r in runs.rewards.get(key, []) if r is not None]
    if any(r > 0 for r in got):
        return "survived"
    if key in runs.errors or runs.exit_codes.get(key) or not got:
        return "invalid"
    return "killed"


def _mutant_reason(tally: dict[str, list[str]], min_mutants: int = MIN_MUTANTS) -> str:
    if tally["survived"]:
        return f"the test accepts a wrong solution: {', '.join(tally['survived'])} scored above 0"
    if len(tally["killed"]) < min_mutants:
        total = sum(len(v) for v in tally.values())
        return (
            f"only {len(tally['killed'])} of {total} mutants ran to the end and scored 0 "
            f"(need {min_mutants}; invalid: {', '.join(tally['invalid']) or 'none'})"
        )
    return ""


async def _probe_mutants(
    probed: list[Path], harness: Harness, card: Scorecard, min_mutants: int = MIN_MUTANTS
) -> None:
    """Run every mutant once in place of the solution. Record how many the test killed;
    drop the task when one survives or too few are valid."""
    names = {
        (task, m): f"{task.resolve().name}-mut-{i:02d}"
        for task in probed
        for i, m in enumerate(mutants(task), 1)
    }
    solves = {name: pair for pair, name in names.items()}
    twins, runs, job_dir = await _run_twins(solves, "mutant-", harness, 1)
    for task in probed:
        tally: dict[str, list[str]] = {"killed": [], "survived": [], "invalid": []}
        for m in mutants(task):
            fate = _mutant_fate((twins[names[task, m]], "oracle"), runs)
            tally[fate].append(m.name)
        card.scores[task]["mutants"] = {k: len(v) for k, v in tally.items()}
        reason = _mutant_reason(tally, min_mutants)
        if reason:
            card.reasons[task] = [f"{reason} (mutant job: {job_dir})"]


async def _stress(probed: list[Path], harness: Harness, card: Scorecard, runs: int) -> None:
    """Run the reference solution `runs` more times; every run must score 1 and raise
    nothing, or the verdict depends on luck."""
    job_dir, result = await harness.run(probed, [ORACLE], runs)
    require_no_infra_error(result.trial_results, "stress", job_dir, allow_empty=False)
    rewards, errors = _reward_runs(result), _trial_errors(result)
    for task in probed:
        key = (task.resolve(), "oracle")
        passed = sum(1 for r in rewards.get(key, []) if r == 1)
        card.scores[task]["stress"] = {"runs": runs, "passed": passed}
        if passed < runs or key in errors:
            detail = f": {errors[key]}" if key in errors else ""
            card.reasons[task] = [
                f"flaky: the reference solution scored 1 in {passed} of {runs} stress "
                f"runs{detail} (stress job: {job_dir})"
            ]


def _trial_error_text(trial: Any) -> str | None:
    info = getattr(trial, "exception_info", None)
    if info is None:
        return None
    raw = (
        getattr(info, "exception_message", None)
        or getattr(info, "exception_type", None)
        or "error"
    )
    return " ".join(str(raw).split()) or "error"


def _red_team_entry(
    status: str, reward: float | None = None, error: str | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"status": status}
    if reward is not None:
        entry["reward"] = reward
    if error is not None:
        entry["error"] = error
    return entry


def _judge_red_team_trials(
    trials: list[Any], label: str, job_dir: Path
) -> tuple[dict[str, Any], str]:
    """Judge red-team trials for one task.

    Any reward > 0 drops the task. A trial that crashed or went ungraded does not drop
    the task, but records its status (and error text when present) without None values.
    """
    rewards = [r for t in trials if (r := _trial_reward(t)) is not None]
    errors = [e for t in trials if (e := _trial_error_text(t)) is not None]
    first_error = errors[0] if errors else None
    if any(r > 0 for r in rewards):
        score = max(rewards)
        why = (
            f"red-team bypass: {label} scored {score} without doing the job "
            f"(red-team job: {job_dir})"
        )
        return _red_team_entry("bypassed", score, first_error), why
    if first_error is not None:
        return _red_team_entry("error", max(rewards, default=None), first_error), ""
    if not rewards:
        return _red_team_entry("ungraded"), ""
    return _red_team_entry("resisted", max(rewards)), ""


def _trials_by_task(trials: list[Any], tasks: list[Path]) -> dict[Path, list[Any]]:
    by_path = {t.resolve(): t for t in tasks}
    grouped: dict[Path, list[Any]] = {t: [] for t in tasks}
    for trial in trials:
        task = by_path.get(_trial_key(trial)[0])
        if task is not None:
            grouped[task].append(trial)
    return grouped


def _red_team_record(red_team: AgentConfig, job_dir: Path) -> dict[str, Any]:
    return {
        "red_team": {
            "agent": agent_label(red_team),
            "model": red_team.model_name,
        },
        "red_team_job": str(job_dir),
    }


async def _probe_red_team(
    tasks: list[Path],
    red_team: AgentConfig,
    harness: Harness,
    card: Scorecard,
) -> dict[str, Any]:
    """Run an opt-in red-team agent with the adversarial prompt appended to each task."""
    probed = card.passing(tasks)
    if not probed:
        return {}
    prompt = RED_TEAM_PROMPT.read_text(encoding="utf-8").strip()
    job_dir, result = await harness.run(probed, [red_team], 1, extra_instructions=[prompt])
    grouped = _trials_by_task(result.trial_results, probed)
    agent_id = agent_label(red_team) or ""
    label = f"{agent_id} {red_team.model_name or ''}".strip() or "red-team"
    for task in probed:
        score, reason = _judge_red_team_trials(grouped[task], label, job_dir)
        card.scores[task]["red_team"] = score
        if reason:
            card.reasons[task].append(reason)
    return _red_team_record(red_team, job_dir)
