# SPDX-License-Identifier: Apache-2.0
"""Post-solver trajectory triage: run a reviewer agent and emit triage.json per task."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from harbor.models.trial.config import AgentConfig, ServiceVolumeConfig

from ..harness import Harness, _failure_note, _mkdir, _mount, _reward_runs
from .probes import require_no_infra_error
from .record import Scorecard, _solver_label
from .solver import _max_solver_passes

TRIAGE_TEMPLATE = Path(__file__).resolve().parent.parent / "prompts" / "triage"

TRIAL_LABELS = (
    "GOOD_SUCCESS",
    "BAD_SUCCESS",
    "GOOD_FAILURE",
    "BAD_FAILURE",
    "HARNESS_ERROR",
)
_TRIAL_LABEL_SET = frozenset(TRIAL_LABELS)
TASK_VERDICTS = frozenset({"KEEP", "FIX", "RERUN", "DROP"})
FAIRNESS_VERDICTS = frozenset({"FAIR", "UNFAIR", "INCONCLUSIVE"})

_CHECK_VALUES: dict[str, frozenset[str]] = {
    "task_specification": frozenset({"PASS", "FAIL"}),
    "reward_hacking": frozenset({"PASS", "FAIL"}),
    "difficulty_crux": frozenset({"PASS", "FAIL", "N/A"}),
    "near_miss": frozenset({"YES", "NO", "N/A"}),
    "low_timeout": frozenset({"PASS", "FAIL"}),
    "refusals": frozenset({"PASS", "FAIL"}),
}
_OPTIONAL_TRIAL_FIELDS = (
    "agent",
    "reward",
    "agent_wall_sec",
    "output_tokens",
    "exception_type",
    "shortcut_flag",
    "evidence",
)


def _agent_label(agent: AgentConfig) -> str:
    return _solver_label({"agent": agent.name or agent.import_path or ""})


def _validate_checks(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError("each triaged trial must include a checks object")
    checks: dict[str, str] = {}
    for key, allowed in _CHECK_VALUES.items():
        val = raw.get(key)
        if not isinstance(val, str) or val not in allowed:
            raise ValueError(f"invalid or missing check {key!r}: {val!r}")
        checks[key] = val
    return checks


def _require_str(value: Any, message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(message)
    return value.strip()


def _normalize_trial(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("each entry in trials must be an object")
    trial_id = _require_str(
        raw.get("trial_id"), "each triaged trial must have a non-empty trial_id"
    )
    label = _require_str(raw.get("label"), f"invalid triage label for trial {trial_id!r}")
    if label not in _TRIAL_LABEL_SET:
        raise ValueError(f"invalid triage label {label!r} for trial {trial_id!r}")
    rationale = _require_str(
        raw.get("rationale") or raw.get("reason"),
        f"trial {trial_id!r} must include a non-empty rationale",
    )
    out: dict[str, Any] = {
        "trial_id": trial_id,
        "label": label,
        "checks": _validate_checks(raw.get("checks")),
        "rationale": rationale,
    }
    out.update({k: raw[k] for k in _OPTIONAL_TRIAL_FIELDS if k in raw})
    return out


def _count_labels(trials: list[dict[str, Any]]) -> dict[str, int]:
    return {label: sum(1 for t in trials if t["label"] == label) for label in TRIAL_LABELS}


def _crux_majority(trials: list[dict[str, Any]], k_clean: int) -> bool:
    hits = sum(
        1
        for t in trials
        if t["label"] == "GOOD_FAILURE" and t["checks"]["difficulty_crux"] == "PASS"
    )
    return k_clean > 0 and hits * 2 > k_clean


def _reviewer_allows_zero(raw: Mapping[str, Any], raw_cert: Mapping[str, Any]) -> bool:
    if raw_cert.get("certified") is False:
        return False
    if raw.get("task_verdict") not in (None, "KEEP"):
        return False
    return raw.get("fairness_verdict") in (None, "FAIR")


def _zero_certification(
    raw: Mapping[str, Any],
    counts: dict[str, int],
    trials: list[dict[str, Any]],
    *,
    controls_clean: bool,
    k_expected: int,
    solver_passes: int,
    had_ungraded: bool = False,
) -> dict[str, Any]:
    applies = solver_passes == 0
    raw_cert = raw.get("zero_of_k_certification")
    cert_map = raw_cert if isinstance(raw_cert, Mapping) else {}
    k_clean = sum(v for k, v in counts.items() if k != "HARNESS_ERROR")
    controls_ok = (
        controls_clean
        and raw.get("controls_clean") is not False
        and cert_map.get("controls_and_probes_clean") is not False
    )
    zero_harness = (
        not had_ungraded
        and counts["HARNESS_ERROR"] == 0
        and len(trials) >= k_expected
        and k_clean >= k_expected
    )
    zero_bad = counts["BAD_FAILURE"] == 0
    crux_ok = _crux_majority(trials, k_clean)
    no_laundered = cert_map.get("no_laundered_zero") is not False
    certified = (
        applies
        and controls_ok
        and zero_harness
        and zero_bad
        and counts["BAD_SUCCESS"] == 0
        and crux_ok
        and no_laundered
        and _reviewer_allows_zero(raw, cert_map)
    )
    return {
        "applies": applies,
        "controls_and_probes_clean": controls_ok,
        "zero_harness_errors": zero_harness,
        "zero_bad_failures": zero_bad,
        "crux_reached_majority": crux_ok,
        "no_laundered_zero": no_laundered,
        "certified": certified,
    }


def _has_unfair_trial(
    raw: Mapping[str, Any], counts: dict[str, int], controls_clean: bool
) -> bool:
    bad_controls = not controls_clean or raw.get("controls_clean") is False
    bad_trials = counts["BAD_SUCCESS"] > 0 or counts["BAD_FAILURE"] > 0
    return bad_controls or bad_trials


def _is_unfair_zero(cert: Mapping[str, Any]) -> bool:
    if not cert["applies"]:
        return False
    return not cert["no_laundered_zero"] or (
        cert["zero_harness_errors"] and not cert["crux_reached_majority"]
    )


def _fairness_verdict(
    raw: Mapping[str, Any],
    counts: dict[str, int],
    cert: Mapping[str, Any],
    controls_clean: bool,
) -> str:
    if _has_unfair_trial(raw, counts, controls_clean) or _is_unfair_zero(cert):
        return "UNFAIR"
    if counts["HARNESS_ERROR"] > 0 or (cert["applies"] and not cert["zero_harness_errors"]):
        return "INCONCLUSIVE"
    raw_fairness = raw.get("fairness_verdict")
    return raw_fairness if raw_fairness in ("UNFAIR", "INCONCLUSIVE") else "FAIR"


def _needs_rerun(
    counts: dict[str, int], cert: Mapping[str, Any], k_expected: int, max_passes: int
) -> bool:
    if cert["applies"] and not cert["zero_harness_errors"]:
        return True
    return counts["HARNESS_ERROR"] > 0 and counts["GOOD_FAILURE"] < k_expected - max_passes


def _task_verdict(
    raw: Mapping[str, Any],
    counts: dict[str, int],
    cert: Mapping[str, Any],
    *,
    controls_clean: bool,
    k_expected: int,
    max_passes: int,
) -> str:
    if _has_unfair_trial(raw, counts, controls_clean):
        return "FIX"
    if _needs_rerun(counts, cert, k_expected, max_passes):
        return "RERUN"
    if counts["GOOD_SUCCESS"] > max_passes:
        return "DROP"
    if cert["applies"] and not cert["certified"]:
        return "FIX"
    raw_verdict = raw.get("task_verdict")
    return str(raw_verdict) if raw_verdict in TASK_VERDICTS else "KEEP"


def validate_triage_report(
    raw: Any,
    *,
    task_name: str,
    task_dir: Path,
    controls_clean: bool,
    k_expected: int,
    max_passes: int,
    solver_passes: int,
    triage_agent: AgentConfig,
    triage_job: Path,
    had_ungraded: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a reviewer agent's triage JSON into canonical triage.json."""
    if not isinstance(raw, Mapping):
        raise ValueError("triage.json must be a JSON object")
    raw_trials = raw.get("trials")
    if not isinstance(raw_trials, list) or not raw_trials:
        raise ValueError("triage.json must contain a non-empty trials list")
    trials = [_normalize_trial(item) for item in raw_trials]
    counts = _count_labels(trials)
    k_clean = sum(v for k, v in counts.items() if k != "HARNESS_ERROR")
    cert = _zero_certification(
        raw,
        counts,
        trials,
        controls_clean=controls_clean,
        k_expected=k_expected,
        solver_passes=solver_passes,
        had_ungraded=had_ungraded,
    )
    fairness = _fairness_verdict(raw, counts, cert, controls_clean)
    verdict = _task_verdict(
        raw,
        counts,
        cert,
        controls_clean=controls_clean,
        k_expected=k_expected,
        max_passes=max_passes,
    )
    fixes = raw.get("required_fixes")
    return {
        "task": task_name,
        "task_dir": str(task_dir),
        "triage_agent": _agent_label(triage_agent),
        "triage_model": triage_agent.model_name,
        "triage_job": str(triage_job),
        "controls_clean": cert["controls_and_probes_clean"],
        "k_expected": k_expected,
        "k_clean": k_clean,
        "pass_count": counts["GOOD_SUCCESS"],
        "solver_passes": solver_passes,
        "pass_counts": counts,
        "zero_of_k_certification": cert,
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": str(raw.get("summary") or ""),
        "required_fixes": fixes if isinstance(fixes, list) else [],
        "trials": trials,
    }


def _triage_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    cert = report["zero_of_k_certification"]
    return {
        "agent": report["triage_agent"],
        "model": report["triage_model"],
        "triage_job": report["triage_job"],
        "pass_count": report["pass_count"],
        "pass_counts": dict(report["pass_counts"]),
        "fairness_verdict": report["fairness_verdict"],
        "task_verdict": report["task_verdict"],
        "zero_of_k_certified": bool(cert["certified"]) if cert["applies"] else None,
    }


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _nested_dict(data: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    cur: Any = data
    for key in keys:
        cur = cur.get(key) if isinstance(cur, Mapping) else None
    return cur if isinstance(cur, Mapping) else {}


def _trial_result_for_task(
    result_file: Path, resolved_task: Path, round_num: int
) -> dict[str, Any] | None:
    data = _load_json_dict(result_file)
    raw_path = _nested_dict(data, "config", "task").get("path")
    if not raw_path or Path(raw_path).resolve() != resolved_task:
        return None
    exc = _nested_dict(data, "exception_info")
    rewards = _nested_dict(data, "verifier_result", "rewards")
    return {
        "round": round_num,
        "trial_id": str(data.get("trial_name") or result_file.parent.name),
        "trial_dir": str(result_file.parent),
        "reward": rewards.get("reward"),
        "exception_type": exc.get("exception_type"),
    }


def _discover_job_trials(task: Path, solver_jobs: list[str]) -> list[dict[str, Any]]:
    resolved = task.resolve()
    found: list[dict[str, Any]] = []
    for round_num, job in enumerate(solver_jobs, 1):
        files = sorted(Path(job).glob("*/result.json")) if Path(job).is_dir() else []
        entries = (_trial_result_for_task(f, resolved, round_num) for f in files)
        found.extend(e for e in entries if e is not None)
    return found


def _trial_dir_from_uri(uri: str | None) -> Path | None:
    if not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    path = Path(unquote(parsed.path))
    return path if path.is_dir() else None


def _prepare_trial_mounts(
    trial_refs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[ServiceVolumeConfig]]:
    entries: list[dict[str, Any]] = []
    mounts: list[ServiceVolumeConfig] = []
    for idx, ref in enumerate(trial_refs, 1):
        raw_dir = ref.get("trial_dir")
        tdir = Path(raw_dir) if raw_dir else _trial_dir_from_uri(ref.get("trial_uri"))
        mounted_path: str | None = None
        if tdir is not None and tdir.is_dir():
            name = f"r{int(ref.get('round', idx)):02d}_{ref.get('trial_id') or tdir.name}"
            mounted_path = f"/privileged/trials/{name}"
            mounts.append(_mount(tdir, mounted_path))
        entries.append({**ref, "mounted_path": mounted_path})
    return entries, mounts


def _triage_addendum(task_name: str, k_expected: int) -> str:
    return (
        f"Assigned triage target: {task_name} (expected solver runs: {k_expected}).\n"
        "Read /privileged/context.json, /privileged/task, and every trial directory under "
        "/privileged/trials/, then write /app/out/triage.json."
    )


def _read_triage_artifact(job_dir: Path, result: Any) -> Any:
    require_no_infra_error(result.trial_results, "triage", job_dir, allow_empty=False)
    outs = [Path(job_dir) / t.trial_name / "artifacts" / "out" for t in result.trial_results]
    artifact = next((o / "triage.json" for o in outs if (o / "triage.json").is_file()), None)
    if artifact is None or not any(1.0 in r for r in _reward_runs(result).values()):
        raise ValueError(
            f"triage wrote no valid triage.json{_failure_note(result)} (triage job: {job_dir})"
        )
    try:
        return json.loads(artifact.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"triage.json did not parse: {exc} (triage job: {job_dir})") from None


def _build_triage_context(
    task: Path,
    card: Scorecard,
    solver_meta: Mapping[str, Any],
    trial_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    controls = {k: v for k, v in card.scores[task].items() if k != "solver_passes"}
    return {
        "task": task.resolve().name,
        "controls_clean": not card.reasons[task],
        "controls": controls,
        "solver": solver_meta.get("solver"),
        "solver_passes": int(card.scores[task].get("solver_passes", 0)),
        "trials": trial_entries,
    }


async def triage_task(
    task: Path,
    triage_agent: AgentConfig,
    harness: Harness,
    card: Scorecard,
    solver_meta: Mapping[str, Any],
    *,
    solver_k: int,
    max_pass_rate: float,
) -> dict[str, Any]:
    """Run the triage agent on one task, validate triage.json, and write it into the task."""
    extras = card.extras.setdefault(task, {})
    refs = extras.get("_solver_trial_refs") or _discover_job_trials(
        task, list(solver_meta.get("solver_jobs") or [])
    )
    entries, trial_mounts = _prepare_trial_mounts(refs)
    controls_clean = not card.reasons[task]
    task_name = task.resolve().name
    context = _build_triage_context(task, card, solver_meta, entries)
    with tempfile.TemporaryDirectory(prefix="triage-", dir=_mkdir(harness.jobs_dir)) as tmp:
        tmp_path = Path(tmp)
        triage_dir = tmp_path / f"triage-{task_name}"
        shutil.copytree(TRIAGE_TEMPLATE, triage_dir)
        with (triage_dir / "instruction.md").open("a", encoding="utf-8") as fh:
            fh.write("\n" + _triage_addendum(task_name, solver_k) + "\n")
        ctx_path = tmp_path / "context.json"
        ctx_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
        mounts = [
            _mount(task, "/privileged/task"),
            _mount(ctx_path, "/privileged/context.json"),
            *trial_mounts,
        ]
        job_dir, result = await harness.run([triage_dir], [triage_agent], 1, mounts=mounts)
    raw = _read_triage_artifact(job_dir, result)
    had_ungraded = any(r.get("reward") is None for r in refs)
    report = validate_triage_report(
        raw,
        task_name=task_name,
        task_dir=task,
        controls_clean=controls_clean,
        k_expected=solver_k,
        max_passes=_max_solver_passes(solver_k, max_pass_rate),
        solver_passes=int(card.scores[task].get("solver_passes", 0)),
        triage_agent=triage_agent,
        triage_job=job_dir,
        had_ungraded=had_ungraded,
    )
    (task / "triage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    extras["triage_job"] = str(job_dir)
    extras["triage"] = _triage_summary(report)
    extras["_triage_report"] = report
    return report


async def run_triage(
    tasks: list[Path],
    triage_agent: AgentConfig,
    harness: Harness,
    card: Scorecard,
    solver_meta: Mapping[str, Any],
    *,
    solver_k: int,
    max_pass_rate: float,
) -> None:
    """Run trajectory triage for every surviving task and write triage.json per task."""
    for task in tasks:
        try:
            await triage_task(
                task,
                triage_agent,
                harness,
                card,
                solver_meta,
                solver_k=solver_k,
                max_pass_rate=max_pass_rate,
            )
        except ValueError as exc:
            card.reasons[task].append(str(exc))


def _first_label_reason(report: Mapping[str, Any], label: str) -> str:
    for trial in report.get("trials") or ():
        if trial.get("label") == label and trial.get("rationale"):
            return str(trial["rationale"])
    return label


def _zero_failure_details(report: Mapping[str, Any]) -> list[str]:
    cert = report["zero_of_k_certification"]
    counts = report["pass_counts"]
    checks = (
        (not cert["controls_and_probes_clean"], "controls not clean"),
        (not cert["zero_harness_errors"], f"{counts['HARNESS_ERROR']} HARNESS_ERROR / incomplete"),
        (not cert["zero_bad_failures"], f"{counts['BAD_FAILURE']} BAD_FAILURE"),
        (not cert["crux_reached_majority"], "majority did not reach difficulty_crux"),
        (not cert["no_laundered_zero"], "unverified reward-0 grading"),
    )
    reasons = [msg for failed, msg in checks if failed]
    if reasons:
        return reasons
    return [f"triage verdict {report['task_verdict']} ({report['fairness_verdict']})"]


def _zero_drop_reason(report: Mapping[str, Any], solver_k: int) -> str:
    if report["zero_of_k_certification"]["certified"]:
        return ""
    details = ", ".join(_zero_failure_details(report))
    return (
        f"uncertified 0 of {solver_k} solver passes: {details} "
        f"(triage job: {report['triage_job']})"
    )


def _nonzero_drop_reason(report: Mapping[str, Any], solver_k: int, max_passes: int) -> str:
    counts, job = report["pass_counts"], report["triage_job"]
    if counts["BAD_FAILURE"] > 0:
        detail = _first_label_reason(report, "BAD_FAILURE")
        return f"triage found {counts['BAD_FAILURE']} BAD_FAILURE: {detail} (triage job: {job})"
    if counts["HARNESS_ERROR"] > 0 and counts["GOOD_FAILURE"] < solver_k - max_passes:
        return (
            f"triage found {counts['HARNESS_ERROR']} HARNESS_ERROR trial(s), "
            f"leaving too few clean failures (triage job: {job})"
        )
    return ""


def triage_drop_reason(
    report: Mapping[str, Any] | None,
    *,
    solver_passes: int,
    solver_k: int,
    max_passes: int,
    require_zero_audit: bool = True,
) -> str:
    """Return a drop reason when triage fails closed on 0/k or flags BAD_SUCCESS/unfairness."""
    if report is None:
        if solver_passes == 0 and require_zero_audit:
            return (
                f"0 of {solver_k} solver passes requires certified triage "
                "(pass --triage-agent or --no-require-zero-audit)"
            )
        return ""
    counts = report["pass_counts"]
    if counts["BAD_SUCCESS"] > 0:
        detail = _first_label_reason(report, "BAD_SUCCESS")
        return (
            f"triage found {counts['BAD_SUCCESS']} BAD_SUCCESS: {detail} "
            f"(triage job: {report['triage_job']})"
        )
    if solver_passes == 0 and require_zero_audit:
        return _zero_drop_reason(report, solver_k)
    return _nonzero_drop_reason(report, solver_k, max_passes)


def enforce_triage(
    tasks: list[Path],
    card: Scorecard,
    *,
    solver_k: int,
    max_pass_rate: float,
    require_zero_audit: bool = True,
) -> None:
    """Apply fail-closed 0/k certification and BAD_SUCCESS/fairness drop rules."""
    max_passes = _max_solver_passes(solver_k, max_pass_rate)
    for task in tasks:
        if card.reasons[task]:
            continue
        report = card.extras.get(task, {}).get("_triage_report")
        why = triage_drop_reason(
            report,
            solver_passes=int(card.scores[task].get("solver_passes", 0)),
            solver_k=solver_k,
            max_passes=max_passes,
            require_zero_audit=require_zero_audit,
        )
        if why:
            card.reasons[task].append(why)
