# SPDX-License-Identifier: Apache-2.0
"""Numeric and multi-family grading checks for a task's test. Standard library only.

Copy this file next to tests/test.sh and import it from the test's own process. Typical use:

    import scigrade as sg
    report = sg.Report()
    report.close("mass drift", sg.conservation_drift(masses), 0.0, atol=1e-10)
    report.at_least("observed order", sg.convergence_order(steps, errors), 1.8)
    report.at_most("rms vs reference", sg.rms(got, reference), 3e-4)
    report.finish()   # writes metrics.json and the reward; 1 only if every check passed

For multi-family all-continue grading and deterministic seed sweeps, use CheckCollector
and seed_sweep_pass_rate() so every check family runs and reports margins before finish().

Set each tolerance from measurement, never by guess: run the reference solution several
times, pass the measured values to band(), and use the half-width it returns.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REWARD = "/logs/verifier/reward.txt"
METRICS = "/logs/verifier/metrics.json"


def _finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _finite_number(*values: float) -> bool:
    return all(
        not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
        for v in values
    )


def _shown(value: float) -> float | str:
    return value if _finite_number(value) else repr(value)


def _require_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{context} must be bool, got {type(value).__name__}")
    return value


def _require_bound(bound: float, tol: float) -> None:
    if not _finite_number(bound):
        raise ValueError(f"threshold bound must be finite, got {bound!r}")
    if not _finite_number(tol) or tol < 0.0:
        raise ValueError(f"tolerance margin must be finite and >= 0, got {tol!r}")


def _require_rate_bounds(min_rate: float, tol: float) -> None:
    if not _finite_number(min_rate) or not 0.0 <= min_rate <= 1.0:
        raise ValueError(f"min_rate must be finite and within [0, 1], got {min_rate!r}")
    _require_bound(min_rate, tol)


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


def _eval_one_seed(item: Any, check: Callable[[Any], bool] | None) -> bool:
    raw = item if check is None else check(item)
    return _require_bool(raw, "seed sweep outcome")


def _run_seed_sweep(
    seeds_or_outcomes: Iterable[Any],
    check: Callable[[Any], bool] | None = None,
) -> tuple[int, int, float]:
    if isinstance(seeds_or_outcomes, (set, frozenset, Mapping, str, bytes)):
        raise TypeError(
            "seed_sweep_pass_rate() requires an ordered sequence or iterable of seeds/outcomes"
        )
    items = list(seeds_or_outcomes)
    if not items:
        raise ValueError("seed_sweep_pass_rate() needs at least one seed or outcome")
    passed = sum(int(_eval_one_seed(item, check)) for item in items)
    total = len(items)
    return passed, total, passed / total


def seed_sweep_pass_rate(
    seeds_or_outcomes: Iterable[Any],
    check: Callable[[Any], bool] | None = None,
) -> float:
    """Deterministic pass rate in [0.0, 1.0] across an ordered sweep of seeds or booleans.

    Pass either an ordered sequence of boolean outcomes (``check=None``) or an ordered
    sequence of seeds together with ``check(seed) -> bool``. Rejects unordered sets,
    mappings, strings, empty inputs, and non-bool outcomes so seed lotteries and
    truthiness bugs fail loudly.
    """
    _, _, rate = _run_seed_sweep(seeds_or_outcomes, check)
    return rate


def _format_check_line(entry: Mapping[str, object]) -> str:
    status = "PASS" if entry["ok"] else "FAIL"
    family = entry.get("family", "default")
    parts = [f"{status} [{family}] {entry['name']}"]
    if "got" in entry:
        parts.append(f"got={entry['got']}")
    if entry.get("margin") is not None:
        parts.append(f"margin={entry['margin']}")
    if entry.get("error"):
        parts.append(f"error={entry['error']}")
    elif entry.get("detail"):
        parts.append(str(entry["detail"]))
    return " | ".join(parts)


class CheckCollector:
    """All-continue multi-family check collector.

    Runs and records every check without aborting on the first failure, tracks signed
    threshold margins (positive = headroom, negative = shortfall), groups pass/fail
    counts by family, and writes metrics.json and reward.txt only in finish().
    """

    def __init__(self, reward: str = REWARD, metrics: str = METRICS) -> None:
        self.reward = Path(reward)
        self.metrics = Path(metrics)
        self.checks: list[dict[str, object]] = []

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(bool(c["ok"]) for c in self.checks)

    @property
    def failures(self) -> list[dict[str, object]]:
        return [c for c in self.checks if not c["ok"]]

    def _record(
        self,
        name: str,
        ok: bool,
        *,
        family: str = "default",
        detail: str = "",
        extra: Mapping[str, object] | None = None,
    ) -> bool:
        entry: dict[str, object] = {"name": name, "family": family, "ok": bool(ok)}
        if extra:
            entry.update(extra)
        if detail:
            entry["detail"] = detail
        self.checks.append(entry)
        return bool(ok)

    def check(
        self, name: str, ok: bool, *, family: str = "default", detail: str = ""
    ) -> bool:
        """Record a strict boolean check without aborting downstream checks."""
        checked = _require_bool(ok, f"check {name!r}")
        return self._record(name, checked, family=family, detail=detail)

    def true(
        self, name: str, ok: bool, *, family: str = "default", detail: str = ""
    ) -> bool:
        """Record a boolean check (Report-compatible alias)."""
        return self._record(name, bool(ok), family=family, detail=detail)

    def at_most(
        self,
        name: str,
        got: float,
        bound: float,
        *,
        tol: float = 0.0,
        family: str = "default",
        detail: str = "",
    ) -> bool:
        """Require got <= bound + tol; records signed margin (bound + tol) - got."""
        _require_bound(bound, tol)
        limit = bound + tol
        finite = _finite_number(got)
        ok = finite and got <= limit
        extra: dict[str, object] = {
            "got": _shown(got),
            "at_most": bound,
            "margin": (limit - got) if finite else None,
        }
        if tol > 0.0:
            extra["tol"] = tol
        return self._record(name, ok, family=family, detail=detail, extra=extra)

    def at_least(
        self,
        name: str,
        got: float,
        bound: float,
        *,
        tol: float = 0.0,
        family: str = "default",
        detail: str = "",
    ) -> bool:
        """Require got >= bound - tol; records signed margin got - (bound - tol)."""
        _require_bound(bound, tol)
        limit = bound - tol
        finite = _finite_number(got)
        ok = finite and got >= limit
        extra: dict[str, object] = {
            "got": _shown(got),
            "at_least": bound,
            "margin": (got - limit) if finite else None,
        }
        if tol > 0.0:
            extra["tol"] = tol
        return self._record(name, ok, family=family, detail=detail, extra=extra)

    def close(
        self,
        name: str,
        got: float,
        want: float,
        rtol: float = 0.0,
        atol: float = 0.0,
        *,
        family: str = "default",
        detail: str = "",
    ) -> bool:
        """Require |got - want| <= atol + rtol * |want|; records signed headroom margin."""
        _require_bound(want, atol)
        _require_bound(want, rtol)
        tol = atol + rtol * abs(want)
        finite = _finite_number(got)
        ok = finite and abs(got - want) <= tol
        extra: dict[str, object] = {
            "got": _shown(got),
            "want": want,
            "rtol": rtol,
            "atol": atol,
            "margin": (tol - abs(got - want)) if finite else None,
        }
        return self._record(name, ok, family=family, detail=detail, extra=extra)

    def seed_sweep(
        self,
        name: str,
        seeds_or_outcomes: Iterable[Any],
        check: Callable[[Any], bool] | None = None,
        *,
        min_rate: float = 1.0,
        tol: float = 0.0,
        family: str = "default",
        detail: str = "",
    ) -> bool:
        """Evaluate an ordered seed sweep and require pass_rate >= min_rate - tol."""
        _require_rate_bounds(min_rate, tol)
        passed_seeds, total_seeds, rate = _run_seed_sweep(seeds_or_outcomes, check)
        limit = min_rate - tol
        ok = rate >= limit
        extra: dict[str, object] = {
            "got": rate,
            "at_least": min_rate,
            "margin": rate - limit,
            "passed_seeds": passed_seeds,
            "total_seeds": total_seeds,
        }
        if tol > 0.0:
            extra["tol"] = tol
        return self._record(name, ok, family=family, detail=detail, extra=extra)

    def run(
        self,
        name: str,
        fn: Callable[[], bool | None],
        *,
        family: str = "default",
    ) -> bool:
        """Run a check callable without stopping on Exception; None or True passes."""
        try:
            result = fn()
        except Exception as exc:
            return self._record(
                name,
                False,
                family=family,
                extra={"error": f"{type(exc).__name__}: {exc}"},
            )
        if result is None:
            return self._record(name, True, family=family)
        ok = _require_bool(result, f"run({name!r}) return value")
        return self._record(name, ok, family=family)

    def families(self) -> dict[str, dict[str, int | bool]]:
        """Deterministic per-family pass/fail counts in first-seen family order."""
        grouped: dict[str, dict[str, int | bool]] = {}
        for entry in self.checks:
            fam = str(entry.get("family", "default"))
            bucket = grouped.setdefault(fam, {"passed": 0, "failed": 0, "total": 0, "ok": True})
            bucket["total"] = int(bucket["total"]) + 1
            if entry["ok"]:
                bucket["passed"] = int(bucket["passed"]) + 1
            else:
                bucket["failed"] = int(bucket["failed"]) + 1
                bucket["ok"] = False
        return grouped

    def summary(self) -> str:
        """Format an all-continue plain-text report with per-family totals."""
        lines = [_format_check_line(entry) for entry in self.checks]
        for fam, counts in self.families().items():
            status = "PASS" if counts["ok"] else "FAIL"
            lines.append(f"FAMILY {status} [{fam}] {counts['passed']}/{counts['total']}")
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["ok"])
        overall = "PASS" if self.passed else "FAIL"
        lines.append(f"OVERALL {overall} {passed}/{total}")
        return "\n".join(lines)

    def finish(self) -> int:
        """Write metrics.json and reward.txt: 1 only with >= 1 check and zero failures."""
        passed = self.passed
        payload = {
            "passed": passed,
            "total": len(self.checks),
            "failed": len(self.failures),
            "families": self.families(),
            "checks": self.checks,
        }
        self.metrics.parent.mkdir(parents=True, exist_ok=True)
        self.reward.parent.mkdir(parents=True, exist_ok=True)
        self.metrics.write_text(json.dumps(payload, indent=1))
        self.reward.write_text("1\n" if passed else "0\n")
        return int(passed)
