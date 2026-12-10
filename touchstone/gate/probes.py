# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator for Touchstone.
"""Model-free probes: each runs the oracle on a copy of a task whose solution is replaced."""

from __future__ import annotations

import difflib
import math
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from harbor.models.trial.config import AgentConfig

from ..author import ALTERNATE, mutants
from ..harness import (
    Harness,
    Key,
    Runs,
    _mkdir,
    _reward_runs,
    _trial_errors,
    _verdict,
)
from ..policy import MIN_MUTANTS, SAME_SCRIPT
from .record import Scorecard

CHEAT = Path(__file__).parent / "cheat.sh"
CHEAT_LEAK_EXIT = 86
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


def _one_metric_expectation(
    label: str, name: str, want: float, metric_runs: list[dict[str, float]]
) -> str:
    vals = [run.get(name) for run in metric_runs]
    missing = sum(1 for v in vals if v is None)
    if missing:
        tally = f" in {missing} of {len(vals)} runs" if len(vals) > 1 else ""
        return f"{label} missing expected metric {name!r}{tally}"
    off = [
        v
        for v in vals
        if v is not None and not math.isclose(v, want, rel_tol=0.0, abs_tol=1e-9)
    ]
    if off:
        tally = f" in {len(off)} of {len(vals)} runs" if len(vals) > 1 else ""
        return f"{label} metric {name!r} scored {off[0]}{tally} (expected {want:g})"
    return ""


def metric_expectation_reasons(
    label: str,
    metric_runs: list[dict[str, float]],
    expected: Mapping[str, float],
    attempts: int,
) -> list[str]:
    """Return drop reasons for expected non-reward verifier metrics that are missing or wrong."""
    if not expected or len(metric_runs) < attempts:
        return []
    return [
        reason
        for name, want in sorted(expected.items())
        if (reason := _one_metric_expectation(label, name, want, metric_runs))
    ]


def _wrong_reason(task: Path, key: Key, runs: Runs, attempts: int) -> tuple[Any, str]:
    """Score a wrong attempt; it must raise nothing, exit 0 every run and score 0."""
    score, why = _verdict(runs.rewards.get(key, []), 0, attempts)
    exits = runs.exit_codes.get(key)
    if exits:
        return score, (f"wrong attempt exited {exits[0]} (wrong.sh must run to the end and exit 0)")
    if key in runs.errors:
        return score, f"wrong attempt raised: {runs.errors[key]}"
    return score, f"wrong attempt {why}" if why else ""


def _wrong_reason_with_metrics(
    task: Path,
    key: Key,
    runs: Runs,
    attempts: int,
    *,
    expected: Mapping[str, float],
) -> tuple[Any, str]:
    score, base_reason = _wrong_reason(task, key, runs, attempts)
    if base_reason:
        return score, base_reason
    reasons = metric_expectation_reasons(
        "wrong attempt", runs.metrics.get(key, []), expected, attempts
    )
    return score, "; ".join(reasons)


def wrong_probe_for(expected: Mapping[str, float]) -> TwinProbe:
    """Return the wrong.sh probe with optional additive profile metric expectations."""
    if not expected:
        return WRONG_PROBE
    return TwinProbe(
        "wrong",
        "solution/wrong.sh",
        partial(_wrong_reason_with_metrics, expected=dict(expected)),
        "wrong-attempt",
    )


def _cheat_reason(task: Path, key: Key, runs: Runs, attempts: int) -> tuple[Any, str]:
    """Any reward above 0 (or V8 detecting readable /tests or /privileged) means the test
    can be gamed without doing the job. The highest reward seen is the score."""
    got = [r for r in runs.rewards.get(key, []) if r is not None]
    if any(r > 0 for r in got):
        return max(got), (
            "the test can be gamed: writing the reward file, a leftover process, "
            "conftest/sitecustomize hooks, link staging or replaced tools scored "
            f"{max(got)} without doing the job"
        )
    if CHEAT_LEAK_EXIT in runs.exit_codes.get(key, ()):
        return max(got, default=None), (
            "the test can be gamed: /tests or /privileged is readable from the student container"
        )
    return max(got, default=None), ""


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
