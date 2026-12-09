import json
import math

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
    source = (sg.__file__ and open(sg.__file__).read()) or ""
    imports = [ln.split()[1].split(".")[0] for ln in source.splitlines()
               if ln.startswith(("import ", "from "))]
    assert set(imports) <= {"__future__", "json", "math", "collections", "pathlib"}
