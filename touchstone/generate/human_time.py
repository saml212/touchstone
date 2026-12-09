"""Human-time estimator for benchmark tasks, calibrated on Terminal-Bench 4.1.

Stdlib only. See HUMAN_TIME_METHOD.md for the method and its limits.

Three pieces:
  * ``static_features(task_dir)``  - measured from a Harbor task directory.
  * ``run_features(job_dir)``      - measured from Harbor trial ``result.json`` files.
  * ``estimate_hours(features)``   - frozen log-linear model -> (hours, low, high).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- frozen fit
FIT_DATE = "2026-12-04"
REFERENCE_SET = "Terminal-Bench 4.1.0, 66 tasks; labels = authors' expert_time_estimate_hours"
MODEL_NAME = "static-only OLS: log(hours) ~ log1p(sol_cmd_lines) + log1p(n_asserts)"
# log(hours) = INTERCEPT + sum(COEFS[name] * transformed feature)
INTERCEPT = -1.8720055469817711
# Each feature enters as log1p(value). Run features are NOT in the frozen model:
# they did not improve leave-one-out error (see HUMAN_TIME_METHOD.md).
COEFS: dict[str, float] = {"sol_cmd_lines": 0.4951746238948702, "n_asserts": 0.1619534566269038}
# Leave-one-out multiplicative error of the frozen model on the reference set.
LOO_MEDIAN_FACTOR = 1.6557
LOO_P80_FACTOR = 2.4224
LOO_WITHIN_2X = 0.6515
LOO_SPEARMAN = 0.639
BASELINE_LOO_MEDIAN_FACTOR = 1.88  # geometric-mean baseline, same protocol
# Band half-width in log space (the LOO 80th percentile of |log error|).
BAND_LOG = math.log(LOO_P80_FACTOR)
BASELINE_HOURS = 4.3028  # geometric mean of the reference labels

CODE_EXT = {
    ".sh", ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".rs", ".go", ".rb", ".pl", ".bats",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".sql", ".lean", ".v", ".sage", ".scala", ".rq",
    ".diff", ".patch", ".html", ".css", ".yaml", ".yml", ".toml", ".nml",
}
COMMENT_PREFIXES = ("#", "//", "--", "(*", "/*", "*")
VENDORED_LIBS = frozenset({"pgops_grade.py", "scicomp_grade.py", "scigrade.py"})
_TEST_DEF = re.compile(
    r"^\s*(?:async\s+)?def\s+(?:test|check)\w*\s*\(|^\s*@test\b|\b(?:it|test)\(\s*['\"]"
)
_DEF_OR_CLASS = re.compile(r"^\s*(?:async\s+)?(?:def|class)\b")
_ASSERT = re.compile(
    r"^\s*assert\b|\bexpect\(|\bassert_\w+\("
    r"|\.(?:at_most|at_least|true)\("
    r"|\bclose\(\s*(?:['\"]|[^)\s][^)]*,)"
    r"|\b(?:check_run|check_rank_invariance|check_extras|check_trace|virial_check)\("
    r"|\b(?:scg|scicomp_grade)\.grade\("
    r"|\bdiff_(?:data|catalog|facts|shop|published|cross|slo)\("
    r"|\b(?:Finding|bad)\("
)
_SERVICE = re.compile(r"^  ([A-Za-z0-9_.-]+):\s*(?:#.*)?$")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _code_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in CODE_EXT)


def _mentioned(path: Path, root: Path, text: str) -> bool:
    return any(part in text for part in (path.name, *path.relative_to(root).parent.parts))


def _solution_files(sol_dir: Path) -> list[Path]:
    """solve.sh plus code files it names (transitively), matched by file name
    or by the name of a directory under solution/ that the text mentions."""
    entry = sol_dir / "solve.sh"
    if not entry.is_file():
        return []
    code = _code_files(sol_dir)
    seen = {entry}
    queue = [entry]
    while queue:
        text = _read(queue.pop())
        for p in code:
            if p not in seen and _mentioned(p, sol_dir, text):
                seen.add(p)
                queue.append(p)
    return sorted(seen)


def _is_command_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith(COMMENT_PREFIXES)


def _agent_timeout(task_dir: Path) -> float:
    toml = task_dir / "task.toml"
    if not toml.is_file():
        return 0.0
    section = ""
    for line in _read(toml).splitlines():
        s = line.strip()
        if s.startswith("["):
            section = s
        elif section == "[agent]":
            m = re.match(r"timeout_sec\s*=\s*([0-9.]+)", s)
            if m:
                return float(m.group(1))
    return 0.0


def _service_names(text: str) -> set[str]:
    names: set[str] = set()
    in_services = False
    for line in text.splitlines():
        if line[:1].strip():  # a top-level key
            in_services = line.startswith("services:")
            continue
        m = _SERVICE.match(line)
        if in_services and m:
            names.add(m.group(1))
    return names


def _count_services(env_dir: Path) -> int:
    names: set[str] = {"main"}
    for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml"):
        path = env_dir / name
        if path.is_file():
            names |= _service_names(_read(path))
    return len(names)


def _is_assert_line(line: str) -> bool:
    return (
        _is_command_line(line)
        and not _DEF_OR_CLASS.match(line)
        and bool(_ASSERT.search(line))
    )


def _count_tests(tests_dir: Path) -> tuple[int, int]:
    n_tests = n_asserts = 0
    for f in _code_files(tests_dir):
        if f.name in VENDORED_LIBS:
            continue
        for line in _read(f).splitlines():
            n_tests += bool(_TEST_DEF.search(line))
            n_asserts += _is_assert_line(line)
    return n_tests, n_asserts


def static_features(task_dir: str | Path) -> dict[str, float]:
    """Static features of one Harbor task directory."""
    task_dir = Path(task_dir)
    sol_lines = cmd_lines = 0
    for f in _solution_files(task_dir / "solution"):
        lines = _read(f).splitlines()
        sol_lines += len(lines)
        cmd_lines += sum(_is_command_line(x) for x in lines)
    n_tests, n_asserts = _count_tests(task_dir / "tests")
    instr = task_dir / "instruction.md"
    return {
        "sol_lines": sol_lines,
        "sol_cmd_lines": cmd_lines,
        "instr_words": len(_read(instr).split()) if instr.is_file() else 0,
        "n_test_funcs": n_tests,
        "n_asserts": n_asserts,
        "n_services": _count_services(task_dir / "environment"),
        "agent_timeout_sec": _agent_timeout(task_dir),
    }


# ------------------------------------------------------------------ run data
def _seconds(block: dict | None) -> float | None:
    if not block or not block.get("started_at") or not block.get("finished_at"):
        return None

    def parse(x: str) -> datetime:
        return datetime.fromisoformat(x.replace("Z", "+00:00"))

    return (parse(block["finished_at"]) - parse(block["started_at"])).total_seconds()


def _trial(result: dict) -> tuple[bool, float | None] | None:
    """(solved, agent seconds) for one trial, or None if it should be ignored."""
    exc = (result.get("exception_info") or {}).get("exception_type")
    if exc == "CancelledError":
        return None  # job was stopped, the agent did not finish: not evidence
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    return (reward is not None and reward >= 1.0), _seconds(result.get("agent_execution"))


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def run_features(job_dir: str | Path) -> dict[str, dict[str, float | None]]:
    """Per-task run features from a Harbor job directory.

    Returns {task_name: {n_trials, pass_rate, mean_sec_solved, mean_sec_all}}.
    ``mean_sec_solved`` is None when no trial solved the task.
    """
    by_task: dict[str, list[tuple[bool, float | None]]] = {}
    for path in sorted(Path(job_dir).glob("*/result.json")):
        result = json.loads(_read(path))
        trial = _trial(result)
        if trial is not None and "task_name" in result:
            by_task.setdefault(result["task_name"], []).append(trial)
    out: dict[str, dict[str, float | None]] = {}
    for task, trials in by_task.items():
        solved = [s for ok, s in trials if ok and s is not None]
        every = [s for _, s in trials if s is not None]
        out[task] = {
            "n_trials": len(trials),
            "pass_rate": sum(ok for ok, _ in trials) / len(trials),
            "mean_sec_solved": _mean(solved),
            "mean_sec_all": _mean(every),
        }
    return out


# ------------------------------------------------------------------ estimate
def _transform(name: str, features: dict[str, float | None]) -> float:
    """Feature transforms used by the frozen model. Unsolved tasks fall back
    to mean seconds over all runs for ``log_sec``."""
    if name == "log_sec":
        sec = features.get("mean_sec_solved") or features.get("mean_sec_all") or 0.0
        return math.log1p(sec)
    if name == "pass_rate":
        return float(features.get("pass_rate") or 0.0)
    return math.log1p(float(features.get(name) or 0.0))


def estimate_hours(features: dict[str, float | None]) -> tuple[float, float, float]:
    """(hours, low, high): point estimate and the leave-one-out 80% band."""
    z = INTERCEPT + sum(c * _transform(n, features) for n, c in COEFS.items())
    return math.exp(z), math.exp(z - BAND_LOG), math.exp(z + BAND_LOG)
