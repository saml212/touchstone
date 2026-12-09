import json
import math

import pytest

from touchstone.generate import human_time as ht


def _fixture_task(root):
    (root / "solution").mkdir(parents=True)
    (root / "solution" / "lib").mkdir()
    (root / "tests").mkdir()
    (root / "environment").mkdir()
    (root / "task.toml").write_text(
        '[metadata]\nexpert_time_estimate_hours = 2\n\n[agent]\ntimeout_sec = 900.0\n'
    )
    (root / "instruction.md").write_text("Fix the broken parser so all inputs parse.\n")
    (root / "solution" / "solve.sh").write_text(
        "#!/bin/bash\n# comment\n\nset -e\npython3 /solution/fix.py\ncp -r lib /out\n"
    )
    (root / "solution" / "fix.py").write_text("# c\nimport os\n\nprint(os.name)\n")
    (root / "solution" / "lib" / "util.py").write_text("x = 1\ny = 2\n")
    (root / "solution" / "wrong.sh").write_text("echo never used\n")
    (root / "tests" / "test_a.py").write_text(
        "def test_one():\n    assert 1\n    assert 2\n\n\ndef test_two():\n    assert 3\n"
    )
    (root / "environment" / "docker-compose.yaml").write_text(
        "services:\n  main:\n    build: .\n  db:\n    image: x\n  # c\n"
        "  cache:\n    image: y\nvolumes:\n  data:\n"
    )
    return root


def test_static_features(tmp_path):
    f = ht.static_features(_fixture_task(tmp_path))
    # solve.sh (6 lines, 3 commands) + fix.py (4, 2) + lib/util.py (2, 2); wrong.sh is not used
    assert f["sol_lines"] == 12
    assert f["sol_cmd_lines"] == 7
    assert f["instr_words"] == 8
    assert f["n_test_funcs"] == 2
    assert f["n_asserts"] == 3
    assert f["n_services"] == 3
    assert f["agent_timeout_sec"] == 900.0


def test_no_compose_means_one_service(tmp_path):
    root = _fixture_task(tmp_path)
    (root / "environment" / "docker-compose.yaml").unlink()
    assert ht.static_features(root)["n_services"] == 1


def test_counts_pgops_and_scicomp_pack_check_calls(tmp_path):
    pg = _fixture_task(tmp_path / "pg")
    (pg / "tests" / "test_a.py").unlink()
    # Vendored library code must not inflate the task's assert or test counts.
    (pg / "tests" / "pgops_grade.py").write_text(
        "class Finding(str):\n    pass\n\ndef diff_data():\n    return [Finding('x')]\n"
    )
    (pg / "tests" / "grade.py").write_text(
        "import pgops_grade as g\n"
        "def bad(msg):\n"
        "    return msg\n"
        "# g.diff_data() in a comment should not count\n"
        "diffs = []\n"
        "diffs += g.diff_slo(shop)\n"
        "diffs += g.diff_shop(shop)\n"
        "diffs += g.diff_data(model, pri)\n"
        "diffs += g.diff_cross(pri, rep)\n"
        "diffs += g.diff_published(model, shop, pri)\n"
        "diffs += g.diff_catalog(base, pri)\n"
        "diffs.append(g.Finding('missing row', 'data'))\n"
        "bad('stale marker')\n"
        "f.close()\n"
        "os.close(fd)\n"
    )
    assert ht.static_features(pg)["n_asserts"] == 8

    sci = _fixture_task(tmp_path / "sci")
    (sci / "tests" / "test_a.py").unlink()
    (sci / "tests" / "scigrade.py").write_text(
        "def close(a, b):\n    return a == b\n"
    )
    (sci / "tests" / "scicomp_grade.py").write_text(
        "def check_run(m, ref):\n    return []\n"
    )
    (sci / "tests" / "grade_sim.py").write_text(
        "import scigrade as sg\n"
        "import scicomp_grade as scg\n"
        "rep = sg.Report()\n"
        "rep.close('energy', got, want, rtol=1e-6)\n"
        "rep.at_most('drift', drift, 0.2)\n"
        "rep.at_least('order', order, 1.8)\n"
        "rep.true('built', ok)\n"
        "errs = scg.grade(deck, ref)\n"
        "errs += scg.check_run(m, ref)\n"
        "errs += scg.check_rank_invariance(by_np, ref)\n"
        "errs += scg.check_extras(deck, ref, 1)\n"
        "errs += scg.check_trace(deck, ref)\n"
        "errs += scg.virial_check(deck)\n"
        "fh.close()\n"
    )
    f_sci = ht.static_features(sci)
    assert f_sci["n_asserts"] == 10
    assert f_sci["n_test_funcs"] == 0


def _trial(job, name, task, reward, secs, exc=None):
    d = job / name
    d.mkdir(parents=True)
    result = {
        "task_name": task,
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": {"exception_type": exc} if exc else None,
        "agent_execution": {
            "started_at": "2026-12-05T00:00:00Z",
            "finished_at": f"2026-12-05T00:{secs // 60:02d}:{secs % 60:02d}Z",
        },
    }
    (d / "result.json").write_text(json.dumps(result))


def test_run_features(tmp_path):
    _trial(tmp_path, "a__1", "t1", 1.0, 120)
    _trial(tmp_path, "a__2", "t1", 0.0, 600)
    _trial(tmp_path, "a__3", "t1", None, 60, exc="CancelledError")
    _trial(tmp_path, "b__1", "t2", 0.0, 300)
    got = ht.run_features(tmp_path)
    assert got["t1"] == {
        "n_trials": 2,
        "pass_rate": 0.5,
        "mean_sec_solved": 120,
        "mean_sec_all": 360,
    }
    assert got["t2"]["mean_sec_solved"] is None
    assert got["t2"]["mean_sec_all"] == 300


def test_estimate_matches_frozen_model():
    feats = {"sol_cmd_lines": 100, "n_asserts": 10}
    z = ht.INTERCEPT + sum(c * math.log1p(feats[n]) for n, c in ht.COEFS.items())
    hours, low, high = ht.estimate_hours(feats)
    assert hours == pytest.approx(math.exp(z))
    assert high / hours == pytest.approx(ht.LOO_P80_FACTOR)
    assert hours / low == pytest.approx(ht.LOO_P80_FACTOR)


def test_estimate_grows_with_solution_size():
    small = ht.estimate_hours({"sol_cmd_lines": 10, "n_asserts": 5})[0]
    large = ht.estimate_hours({"sol_cmd_lines": 1000, "n_asserts": 5})[0]
    assert large > small


def test_estimate_empty_features_is_finite():
    hours, low, high = ht.estimate_hours({})
    assert 0 < low < hours < high
