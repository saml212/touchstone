import ast
import json
import math
import sys
from pathlib import Path

import pytest

from touchstone.helpers import scigrade as sg


def test_close_uses_relative_and_absolute_tolerance_and_rejects_non_finite():
    assert sg.close(1.001, 1.0, rtol=1e-3 + 1e-12)
    assert not sg.close(1.002, 1.0, rtol=1e-3)
    assert sg.close(1e-12, 0.0, atol=1e-11) and not sg.close(1e-10, 0.0, atol=1e-11)
    assert not sg.close(math.nan, 1.0, rtol=1.0)
    assert not sg.close(math.inf, math.inf, atol=1.0)
    assert not sg.close("1.0", 1.0, atol=1.0)


def test_rms_and_relative_rms_against_a_reference_table():
    assert sg.rms([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert sg.rms([0.0, 0.0], [3.0, 4.0]) == pytest.approx(math.sqrt(12.5))
    assert sg.relative_rms([1.1, 2.2], [1.0, 2.0]) == pytest.approx(0.1)
    for bad in ([], [1.0], [1.0, math.nan]):
        assert sg.rms(bad, [1.0, 2.0]) == math.inf
    assert sg.relative_rms([0.0, 0.0], [0.0, 0.0]) == math.inf


@pytest.mark.parametrize("order", [1.0, 2.0, 4.0])
def test_convergence_order_recovers_the_slope(order):
    steps = [0.1, 0.05, 0.025, 0.0125]
    errors = [3.0 * h**order for h in steps]
    assert sg.convergence_order(steps, errors) == pytest.approx(order)


def test_convergence_order_is_nan_when_it_cannot_be_measured():
    for steps, errors in (
        ([0.1], [1e-2]),
        ([0.1, 0.1], [1e-2, 1e-3]),
        ([0.1, 0.05], [1e-2, 0.0]),
        ([0.1, -0.05], [1e-2, 1e-3]),
        ([0.1, 0.05], [1e-2]),
    ):
        assert math.isnan(sg.convergence_order(steps, errors))


def test_conservation_drift_is_relative_to_the_first_value():
    assert sg.conservation_drift([10.0, 10.0, 10.0]) == 0.0
    assert sg.conservation_drift([10.0, 10.5, 9.9]) == pytest.approx(0.05)
    assert sg.conservation_drift([0.0, 1e-9, -2e-9]) == pytest.approx(2e-9)
    assert sg.conservation_drift([]) == math.inf
    assert sg.conservation_drift([1.0, math.nan]) == math.inf


def test_band_widens_the_measured_spread_and_keeps_a_floor():
    centre, half = sg.band([1.0, 1.002, 0.998])
    assert centre == pytest.approx(1.0) and half == pytest.approx(0.02)
    assert sg.band([2.0, 2.0, 2.0], floor=1e-9) == (2.0, 1e-9)
    assert sg.band([1.0, 1.1], widen=3.0)[1] == pytest.approx(0.15)
    with pytest.raises(ValueError):
        sg.band([])


def test_all_distinct_catches_hard_coded_output():
    assert sg.all_distinct([0.5, 0.25, 0.125])
    assert not sg.all_distinct([0.5, 0.5, 0.125])
    assert not sg.all_distinct([0.5])
    assert not sg.all_distinct([0.5, math.nan])


def test_report_writes_no_reward_before_finish_and_one_only_when_every_check_passes(tmp_path):
    reward, metrics = tmp_path / "v" / "reward.txt", tmp_path / "v" / "metrics.json"
    report = sg.Report(str(reward), str(metrics))
    assert not reward.exists()  # a missing capture or crash before finish() is a verifier error
    assert report.close("energy", 1.0005, 1.0, rtol=1e-3)
    assert report.at_most("drift", 2e-12, 1e-10)
    assert report.at_least("order", 1.97, 1.8)
    assert report.true("responds to input", sg.all_distinct([1.0, 2.0]))
    assert not reward.exists()
    assert report.finish() == 1 and reward.read_text() == "1\n"
    checks = json.loads(metrics.read_text())["checks"]
    assert [c["name"] for c in checks] == ["energy", "drift", "order", "responds to input"]
    assert checks[0] == {
        "name": "energy", "got": 1.0005, "ok": True, "want": 1.0, "rtol": 1e-3, "atol": 0.0
    }


def test_report_leaves_no_reward_on_missing_capture_before_finish(tmp_path):
    reward, metrics = tmp_path / "v" / "reward.txt", tmp_path / "v" / "metrics.json"
    sg.Report(str(reward), str(metrics))
    with pytest.raises(FileNotFoundError):
        (tmp_path / "missing-snapshot.json").read_text()
    assert not reward.exists()
    assert not metrics.exists()


def test_report_scores_zero_on_a_failed_check_a_nan_or_no_checks(tmp_path):
    def report():
        return sg.Report(str(tmp_path / "reward.txt"), str(tmp_path / "metrics.json"))

    assert report().finish() == 0  # nothing checked is not a pass
    failed = report()
    failed.at_least("order", 0.9, 1.8)
    failed.close("ok", 1.0, 1.0)
    assert failed.finish() == 0
    nan = report()
    assert not nan.at_most("drift", math.nan, 1.0)
    assert nan.finish() == 0
    assert json.loads((tmp_path / "metrics.json").read_text())["checks"][0]["got"] == "nan"
    assert (tmp_path / "reward.txt").read_text() == "0\n"


def test_helper_needs_only_the_standard_library():
    assert sg.__file__ is not None
    tree = ast.parse(Path(sg.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "scigrade.py must not use relative imports"
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported
    assert imported <= (sys.stdlib_module_names | {"__future__"})


def test_seed_sweep_pass_rate_aggregates_deterministically_and_validates_inputs():
    seen: list[int] = []

    def check_seed(seed: int) -> bool:
        seen.append(seed)
        return seed % 2 == 0

    rate = sg.seed_sweep_pass_rate([11, 22, 33, 44, 55], check_seed)
    assert seen == [11, 22, 33, 44, 55]
    assert rate == pytest.approx(0.4)
    assert sg.seed_sweep_pass_rate(s < 3 for s in range(4)) == pytest.approx(0.75)
    assert sg.seed_sweep_pass_rate([True, True, True]) == 1.0
    assert sg.seed_sweep_pass_rate([False, False]) == 0.0

    with pytest.raises(ValueError, match="at least one"):
        sg.seed_sweep_pass_rate([])
    with pytest.raises(ValueError, match="at least one"):
        sg.seed_sweep_pass_rate([], check_seed)

    for unordered in ({1, 2, 3}, frozenset({1, 2}), {"a": True}, "101", b"101"):
        with pytest.raises(TypeError, match="ordered"):
            sg.seed_sweep_pass_rate(unordered)

    for bad in ([1, 0, 1], [1.0, 0.0], [math.nan], ["true"], [None]):
        with pytest.raises(TypeError, match="must be bool"):
            sg.seed_sweep_pass_rate(bad)

    with pytest.raises(TypeError, match="must be bool"):
        sg.seed_sweep_pass_rate([1, 2], lambda s: float(s))


def test_check_collector_runs_all_families_records_margins_and_finishes_cleanly(tmp_path):
    reward, metrics = tmp_path / "v" / "reward.txt", tmp_path / "v" / "metrics.json"
    collector = sg.CheckCollector(str(reward), str(metrics))
    assert not reward.exists() and not metrics.exists()
    assert not collector.passed

    assert collector.at_most("drift", 1.5e-4, 2.0e-4, family="physics")
    assert collector.at_least("order", 1.795, 1.8, tol=0.01, family="physics")
    assert collector.close("energy", 1.0004, 1.0, rtol=1e-3, family="physics")
    assert collector.seed_sweep(
        "hash_seeds",
        [101, 102, 103, 104, 105],
        lambda s: s != 103,
        min_rate=0.8,
        family="determinism",
    )
    assert collector.seed_sweep(
        "noisy_seeds",
        [True, True, False],
        min_rate=0.67,
        tol=0.01,
        family="determinism",
    )
    assert collector.check("schema_valid", True, family="io", detail="all keys present")
    assert collector.true("nonempty", [1, 2], family="io")
    assert collector.run("assert_helper", lambda: None, family="io")
    assert not reward.exists() and not metrics.exists()

    assert collector.passed
    assert collector.failures == []
    assert collector.checks[0]["margin"] == pytest.approx(5.0e-5)
    assert collector.checks[1]["margin"] == pytest.approx(0.005)
    assert collector.checks[1]["tol"] == 0.01
    assert collector.checks[2]["margin"] == pytest.approx(6.0e-4)
    assert collector.checks[3]["got"] == pytest.approx(0.8)
    assert collector.checks[3]["margin"] == pytest.approx(0.0)
    assert collector.checks[3]["passed_seeds"] == 4
    assert collector.checks[3]["total_seeds"] == 5
    assert collector.checks[4]["got"] == pytest.approx(2 / 3)
    assert collector.checks[4]["margin"] == pytest.approx((2 / 3) - 0.66)
    assert collector.checks[4]["tol"] == 0.01

    fams = collector.families()
    assert list(fams.keys()) == ["physics", "determinism", "io"]
    assert fams["physics"] == {"passed": 3, "failed": 0, "total": 3, "ok": True}
    assert fams["determinism"] == {"passed": 2, "failed": 0, "total": 2, "ok": True}
    assert fams["io"] == {"passed": 3, "failed": 0, "total": 3, "ok": True}

    text = collector.summary()
    assert "PASS [physics] drift" in text
    assert "FAMILY PASS [determinism] 2/2" in text
    assert "OVERALL PASS 8/8" in text

    assert collector.finish() == 1
    assert reward.read_text() == "1\n"
    saved = json.loads(metrics.read_text())
    assert saved["passed"] is True
    assert saved["total"] == 8
    assert saved["failed"] == 0
    assert saved["families"] == fams
    assert len(saved["checks"]) == 8


def test_check_collector_continues_past_failures_and_exceptions_and_fails_closed(tmp_path):
    reward, metrics = tmp_path / "reward.txt", tmp_path / "metrics.json"

    empty = sg.CheckCollector(str(reward), str(metrics))
    assert empty.finish() == 0
    assert reward.read_text() == "0\n"

    collector = sg.CheckCollector(str(tmp_path / "r2.txt"), str(tmp_path / "m2.json"))
    ran_after_failure = False

    def exploding() -> None:
        raise AssertionError("family A exploded")

    def downstream() -> bool:
        nonlocal ran_after_failure
        ran_after_failure = True
        return True

    assert not collector.run("boom", exploding, family="fam_a")
    assert not collector.at_most("latency", 12.5, 10.0, tol=0.5, family="fam_a")
    assert not collector.close("flux", 1.05, 1.0, rtol=0.01, atol=0.01, family="fam_a")
    assert not collector.at_least("nan_metric", math.nan, 0.5, family="fam_b")
    assert not collector.at_least("inf_metric", math.inf, 0.5, family="fam_b")
    assert not collector.at_most("bool_metric", True, 2.0, family="fam_b")
    assert not collector.seed_sweep(
        "seeds", [True, False, False, False], min_rate=0.75, family="fam_c"
    )
    assert collector.run("downstream_ok", downstream, family="fam_d")
    assert ran_after_failure

    assert not collector.passed
    assert [c["name"] for c in collector.failures] == [
        "boom",
        "latency",
        "flux",
        "nan_metric",
        "inf_metric",
        "bool_metric",
        "seeds",
    ]
    assert len(collector.failures) == 7
    assert collector.checks[0]["error"] == "AssertionError: family A exploded"
    assert collector.checks[1]["margin"] == pytest.approx(-2.0)
    assert collector.checks[1]["tol"] == 0.5
    assert collector.checks[2]["margin"] == pytest.approx(-0.03)
    assert collector.checks[3]["got"] == "nan" and collector.checks[3]["margin"] is None
    assert collector.checks[4]["got"] == "inf" and collector.checks[4]["margin"] is None
    assert collector.checks[5]["got"] == "True" and collector.checks[5]["margin"] is None
    assert collector.checks[6]["margin"] == pytest.approx(-0.5)

    fams = collector.families()
    assert fams["fam_a"] == {"passed": 0, "failed": 3, "total": 3, "ok": False}
    assert fams["fam_b"] == {"passed": 0, "failed": 3, "total": 3, "ok": False}
    assert fams["fam_c"] == {"passed": 0, "failed": 1, "total": 1, "ok": False}
    assert fams["fam_d"] == {"passed": 1, "failed": 0, "total": 1, "ok": True}

    summary = collector.summary()
    assert "FAIL [fam_a] boom | error=AssertionError: family A exploded" in summary
    assert "FAMILY PASS [fam_d] 1/1" in summary
    assert "OVERALL FAIL 1/8" in summary

    assert collector.finish() == 0
    assert (tmp_path / "r2.txt").read_text() == "0\n"
    saved = json.loads((tmp_path / "m2.json").read_text())
    assert saved["passed"] is False and saved["failed"] == 7 and saved["total"] == 8


def test_check_collector_rejects_invalid_thresholds_and_return_types(tmp_path):
    collector = sg.CheckCollector(str(tmp_path / "r.txt"), str(tmp_path / "m.json"))

    with pytest.raises(TypeError, match="must be bool"):
        collector.check("bad", "yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be bool"):
        collector.run("bad_ret", lambda: 1)  # type: ignore[arg-type, return-value]
    with pytest.raises(SystemExit):
        collector.run("sys_exit", lambda: (_ for _ in ()).throw(SystemExit(2)))

    for bad_bound in (math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError, match="threshold bound"):
            collector.at_most("x", 1.0, bad_bound)
    for bad_tol in (-1e-6, math.nan, math.inf):
        with pytest.raises(ValueError, match="tolerance margin"):
            collector.at_least("x", 1.0, 0.5, tol=bad_tol)
    for bad_rate in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="min_rate"):
            collector.seed_sweep("s", [True], min_rate=bad_rate)
    with pytest.raises(ValueError, match="tolerance margin"):
        collector.close("c", 1.0, 1.0, atol=-0.1)
    assert not (tmp_path / "r.txt").exists()
