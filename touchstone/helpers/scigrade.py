# SPDX-License-Identifier: Apache-2.0
"""Numeric checks for a task's test. Standard library only.

Copy this file next to tests/test.sh and import it from the test's own process. Typical use:

    import scigrade as sg
    report = sg.Report()
    report.close("mass drift", sg.conservation_drift(masses), 0.0, atol=1e-10)
    report.at_least("observed order", sg.convergence_order(steps, errors), 1.8)
    report.at_most("rms vs reference", sg.rms(got, reference), 3e-4)
    report.finish()   # writes metrics.json and the reward; 1 only if every check passed

Set each tolerance from measurement, never by guess: run the reference solution several
times, pass the measured values to band(), and use the half-width it returns.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

REWARD = "/logs/verifier/reward.txt"
METRICS = "/logs/verifier/metrics.json"


def _finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def close(got: float, want: float, rtol: float = 0.0, atol: float = 0.0) -> bool:
    """|got - want| <= atol + rtol * |want|. NaN, infinity and non-numbers never pass."""
    return _finite(got, want) and abs(got - want) <= atol + rtol * abs(want)


def rms(got: Sequence[float], reference: Sequence[float]) -> float:
    """Root mean square difference of two tables of the same length (inf if they differ
    in length, are empty, or hold a non-finite value)."""
    if len(got) != len(reference) or not got or not _finite(*got, *reference):
        return math.inf
    n = len(got)
    return math.sqrt(sum((got[i] - reference[i]) ** 2 for i in range(n)) / n)


def relative_rms(got: Sequence[float], reference: Sequence[float]) -> float:
    """rms(got, reference) divided by the root mean square of the reference."""
    scale = rms(reference, [0.0] * len(reference))
    return rms(got, reference) / scale if scale > 0 and math.isfinite(scale) else math.inf


def convergence_order(steps: Sequence[float], errors: Sequence[float]) -> float:
    """Observed order of accuracy: the least-squares slope of log(error) against
    log(step) over at least two resolutions. NaN when it cannot be measured (fewer than
    two points, a non-positive step or error, or equal steps)."""
    if len(steps) != len(errors) or len(steps) < 2 or not _finite(*steps, *errors):
        return math.nan
    if min(*steps, *errors) <= 0:
        return math.nan
    xs, ys = [math.log(h) for h in steps], [math.log(e) for e in errors]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = sum((x - mx) ** 2 for x in xs)
    if spread == 0:
        return math.nan
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / spread


def conservation_drift(values: Sequence[float]) -> float:
    """Largest departure of a conserved quantity from its first value, relative to that
    value (absolute when the first value is 0). inf for an empty or non-finite series."""
    if not values or not _finite(*values):
        return math.inf
    first = values[0]
    worst = max(abs(v - first) for v in values)
    return worst / abs(first) if first != 0 else worst


def band(
    samples: Sequence[float], widen: float = 10.0, floor: float = 0.0
) -> tuple[float, float]:
    """A tolerance band from repeated reference runs: (centre, half-width). The half-width
    is `widen` times the largest departure from the mean, and never below `floor` (use a
    floor for a deterministic reference, whose measured spread is 0)."""
    if not samples or not _finite(*samples):
        raise ValueError("band() needs at least one finite reference sample")
    centre = sum(samples) / len(samples)
    spread = max(abs(s - centre) for s in samples)
    return centre, max(widen * spread, floor)


def all_distinct(values: Sequence[float], rtol: float = 1e-9) -> bool:
    """Guard against hard-coded output: results computed for different inputs the test
    chose must all differ (by more than rtol relative to the larger of each pair)."""
    if len(values) < 2 or not _finite(*values):
        return False
    return all(
        abs(a - b) > rtol * max(abs(a), abs(b))
        for i, a in enumerate(values)
        for b in values[i + 1 :]
    )


class Report:
    """Collects named checks, then writes them and the reward in finish().

    Does not pre-write reward 0 on creation: if a capture is missing or the grader crashes
    before finish(), no reward file is written so Harbor records a verifier error instead
    of silently scoring 0.
    """

    def __init__(self, reward: str = REWARD, metrics: str = METRICS) -> None:
        self.reward, self.metrics = Path(reward), Path(metrics)
        self.checks: list[dict[str, object]] = []

    def _add(self, name: str, got: float, ok: bool, **rule: float) -> bool:
        shown = got if _finite(got) else repr(got)
        self.checks.append({"name": name, "got": shown, "ok": bool(ok), **rule})
        return bool(ok)

    def close(
        self, name: str, got: float, want: float, rtol: float = 0.0, atol: float = 0.0
    ) -> bool:
        ok = close(got, want, rtol, atol)
        return self._add(name, got, ok, want=want, rtol=rtol, atol=atol)

    def at_most(self, name: str, got: float, bound: float) -> bool:
        return self._add(name, got, _finite(got) and got <= bound, at_most=bound)

    def at_least(self, name: str, got: float, bound: float) -> bool:
        return self._add(name, got, _finite(got) and got >= bound, at_least=bound)

    def true(self, name: str, ok: bool) -> bool:
        return self._add(name, float(bool(ok)), bool(ok))

    def finish(self) -> int:
        """Write metrics.json and the reward: 1 only with at least one check and none
        failed. Returns the reward."""
        passed = bool(self.checks) and all(c["ok"] for c in self.checks)
        self.metrics.parent.mkdir(parents=True, exist_ok=True)
        self.reward.parent.mkdir(parents=True, exist_ok=True)
        self.metrics.write_text(json.dumps({"checks": self.checks}, indent=1))
        self.reward.write_text("1\n" if passed else "0\n")
        return int(passed)
