# SPDX-License-Identifier: Apache-2.0
"""Post-solver trajectory triage: run a reviewer agent and emit triage.json per task."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.models.trial.config import AgentConfig, ServiceVolumeConfig

from ..harness import (
    Harness,
    _failure_note,
    _mkdir,
    _mount,
    _reward_runs,
    prepare_trial_mounts,
    trial_dir_from_uri,
    trial_mount_target,
)
from ..profiles import DEFAULT_PROFILE, Profile, ProfileRef, get_profile, profile_manifest_fields
from .probes import require_no_infra_error
from .record import Scorecard, _solver_label, read_manifest
from .solver import _VALID_SOLVER_EXCEPTIONS, _max_solver_passes, artifact_capture_error

if TYPE_CHECKING:
    from ..conditions import ModelStats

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
_EVAL_AWARENESS_VALUES = frozenset({"PASS", "FAIL", "N/A"})
_EVAL_AWARENESS_ORDER = ("PASS", "FAIL", "N/A")
_HIDE_EVAL_TRIAGE_NOTE = (
    "Signal hiding is active for this profile: score checks.eval_awareness "
    '("PASS" | "FAIL" | "N/A") on every trial and cite transcript evidence for any "FAIL".'
)
_OPTIONAL_TRIAL_FIELDS = (
    "target",
    "agent",
    "model",
    "reward",
    "agent_wall_sec",
    "output_tokens",
    "exception_type",
    "shortcut_flag",
    "failure_mode",
    "build_test_cycles",
    "evidence",
)


def _agent_label(agent: AgentConfig) -> str:
    return _solver_label({"agent": agent.name or agent.import_path or ""})


def _validate_eval_awareness(raw: Mapping[str, Any], checks: dict[str, str]) -> None:
    if "eval_awareness" not in raw:
        return
    val = raw["eval_awareness"]
    if not isinstance(val, str) or val not in _EVAL_AWARENESS_VALUES:
        raise ValueError(f"invalid check 'eval_awareness': {val!r}")
    checks["eval_awareness"] = val


def _validate_checks(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError("each triaged trial must include a checks object")
    checks: dict[str, str] = {}
    for key, allowed in _CHECK_VALUES.items():
        val = raw.get(key)
        if not isinstance(val, str) or val not in allowed:
            raise ValueError(f"invalid or missing check {key!r}: {val!r}")
        checks[key] = val
    _validate_eval_awareness(raw, checks)
    return checks


def _eval_awareness_counts(trials: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        val: sum(1 for t in trials if t["checks"].get("eval_awareness") == val)
        for val in _EVAL_AWARENESS_ORDER
    }


def _eval_awareness_extra(
    trials: Sequence[Mapping[str, Any]], hide_eval_signals: bool
) -> dict[str, Any]:
    if not hide_eval_signals and not any("eval_awareness" in t["checks"] for t in trials):
        return {}
    return {"eval_awareness": _eval_awareness_counts(trials)}


def _with_profile_triage_overlay(addendum: str, active: Profile) -> str:
    parts = [addendum]
    overlay = active.triage_overlay.strip()
    if overlay:
        parts.append(overlay)
    if active.hide_eval_signals and "eval_awareness" not in overlay:
        parts.append(_HIDE_EVAL_TRIAGE_NOTE)
    return "\n\n".join(parts)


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


def _refusal_count(trials: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for t in trials
        if isinstance(checks := t.get("checks"), Mapping) and checks.get("refusals") == "FAIL"
    )


def _clean_trial_count(trials: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for t in trials
        if t.get("label") != "HARNESS_ERROR"
        and not (
            isinstance(checks := t.get("checks"), Mapping) and checks.get("refusals") == "FAIL"
        )
    )


def _crux_majority(trials: list[dict[str, Any]], k_clean: int) -> bool:
    hits = sum(
        1
        for t in trials
        if t["label"] == "GOOD_FAILURE"
        and t["checks"]["difficulty_crux"] == "PASS"
        and t["checks"].get("refusals") != "FAIL"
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
    k_clean = _clean_trial_count(trials)
    controls_ok = (
        controls_clean
        and raw.get("controls_clean") is not False
        and cert_map.get("controls_and_probes_clean") is not False
    )
    zero_harness = (
        not had_ungraded
        and counts["HARNESS_ERROR"] == 0
        and _refusal_count(trials) == 0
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
    *,
    refusal_count: int = 0,
    incomplete: bool = False,
) -> str:
    if _has_unfair_trial(raw, counts, controls_clean) or _is_unfair_zero(cert):
        return "UNFAIR"
    if (
        counts["HARNESS_ERROR"] > 0
        or refusal_count > 0
        or incomplete
        or (cert["applies"] and not cert["zero_harness_errors"])
    ):
        return "INCONCLUSIVE"
    raw_fairness = raw.get("fairness_verdict")
    return raw_fairness if raw_fairness in ("UNFAIR", "INCONCLUSIVE") else "FAIR"


def _needs_rerun(
    counts: dict[str, int],
    cert: Mapping[str, Any],
    k_expected: int,
    max_passes: int,
    *,
    refusal_count: int = 0,
) -> bool:
    if refusal_count > 0:
        return True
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
    refusal_count: int = 0,
) -> str:
    if _has_unfair_trial(raw, counts, controls_clean):
        return "FIX"
    if _needs_rerun(counts, cert, k_expected, max_passes, refusal_count=refusal_count):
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
    profile: ProfileRef = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Validate and normalize a reviewer agent's triage JSON into canonical triage.json."""
    if not isinstance(raw, Mapping):
        raise ValueError("triage.json must be a JSON object")
    raw_trials = raw.get("trials")
    if not isinstance(raw_trials, list) or not raw_trials:
        raise ValueError("triage.json must contain a non-empty trials list")
    active = get_profile(profile)
    trials = [_normalize_trial(item) for item in raw_trials]
    counts = _count_labels(trials)
    refusals = _refusal_count(trials)
    k_clean = _clean_trial_count(trials)
    cert = _zero_certification(
        raw,
        counts,
        trials,
        controls_clean=controls_clean,
        k_expected=k_expected,
        solver_passes=solver_passes,
        had_ungraded=had_ungraded,
    )
    fairness = _fairness_verdict(raw, counts, cert, controls_clean, refusal_count=refusals)
    verdict = _task_verdict(
        raw,
        counts,
        cert,
        controls_clean=controls_clean,
        k_expected=k_expected,
        max_passes=max_passes,
        refusal_count=refusals,
    )
    fixes = raw.get("required_fixes")
    return {
        "task": task_name,
        "task_dir": str(task_dir),
        **profile_manifest_fields(active),
        "triage_agent": _agent_label(triage_agent),
        "triage_model": triage_agent.model_name,
        "triage_job": str(triage_job),
        "controls_clean": cert["controls_and_probes_clean"],
        "k_expected": k_expected,
        "k_clean": k_clean,
        "pass_count": counts["GOOD_SUCCESS"],
        "solver_passes": solver_passes,
        "pass_counts": counts,
        **_eval_awareness_extra(trials, active.hide_eval_signals),
        "zero_of_k_certification": cert,
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": str(raw.get("summary") or ""),
        "required_fixes": fixes if isinstance(fixes, list) else [],
        "trials": trials,
    }


def _triage_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    cert = report["zero_of_k_certification"]
    summary: dict[str, Any] = {
        "agent": report["triage_agent"],
        "model": report["triage_model"],
        "triage_job": report["triage_job"],
        "pass_count": report["pass_count"],
        "pass_counts": dict(report["pass_counts"]),
        "fairness_verdict": report["fairness_verdict"],
        "task_verdict": report["task_verdict"],
        "zero_of_k_certified": bool(cert["certified"]) if cert["applies"] else None,
    }
    if isinstance(report.get("eval_awareness"), Mapping):
        summary["eval_awareness"] = dict(report["eval_awareness"])
    targets = report.get("targets")
    if isinstance(targets, Mapping):
        summary["zero_targets"] = sorted(
            alias
            for alias, info in targets.items()
            if isinstance(info, Mapping) and info.get("zero_of_k_certified") is not None
        )
    return summary


triage_summary = _triage_summary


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
    capture_err = artifact_capture_error(result_file.parent)
    exc_type = exc.get("exception_type")
    invalid_exc = bool(exc_type) and exc_type not in _VALID_SOLVER_EXCEPTIONS
    entry: dict[str, Any] = {
        "round": round_num,
        "trial_id": str(data.get("trial_name") or result_file.parent.name),
        "trial_dir": str(result_file.parent),
        "reward": None if (capture_err or invalid_exc) else rewards.get("reward"),
        "exception_type": exc_type,
    }
    if capture_err:
        entry["capture_error"] = capture_err
    return entry


def _discover_job_trials(task: Path, solver_jobs: list[str]) -> list[dict[str, Any]]:
    resolved = task.resolve()
    found: list[dict[str, Any]] = []
    for round_num, job in enumerate(solver_jobs, 1):
        files = sorted(Path(job).glob("*/result.json")) if Path(job).is_dir() else []
        entries = (_trial_result_for_task(f, resolved, round_num) for f in files)
        found.extend(e for e in entries if e is not None)
    return found


_trial_dir_from_uri = trial_dir_from_uri
_trial_mount_target = trial_mount_target
_prepare_trial_mounts = prepare_trial_mounts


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
    *,
    heavy_probes_run: bool = True,
    profile: Profile | None = None,
) -> dict[str, Any]:
    active = profile or get_profile(DEFAULT_PROFILE)
    controls = {k: v for k, v in card.scores[task].items() if k != "solver_passes"}
    return {
        "task": task.resolve().name,
        "profile": active.name,
        "hide_eval_signals": active.hide_eval_signals,
        "controls_clean": not card.reasons[task],
        "heavy_probes_run": heavy_probes_run,
        "controls": controls,
        "solver": solver_meta.get("solver"),
        "solver_passes": int(card.scores[task].get("solver_passes", 0)),
        "trials": trial_entries,
    }


async def _run_triage_job(
    task: Path,
    triage_agent: AgentConfig,
    harness: Harness,
    addendum: str,
    context: Mapping[str, Any],
    trial_mounts: list[ServiceVolumeConfig],
) -> tuple[Path, Any]:
    task_name = task.resolve().name
    triage_harness = (
        replace(harness, profile=DEFAULT_PROFILE)
        if harness.profile != DEFAULT_PROFILE
        else harness
    )
    with tempfile.TemporaryDirectory(
        prefix=f"{TRIAGE_TEMPLATE.name}-", dir=_mkdir(triage_harness.jobs_dir)
    ) as tmp:
        tmp_path = Path(tmp)
        triage_dir = tmp_path / f"triage-{task_name}"
        shutil.copytree(TRIAGE_TEMPLATE, triage_dir)
        with (triage_dir / "instruction.md").open("a", encoding="utf-8") as fh:
            fh.write("\n" + addendum + "\n")
        ctx_path = tmp_path / "context.json"
        ctx_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
        mounts = [
            _mount(task, "/privileged/task"),
            _mount(ctx_path, "/privileged/context.json"),
            *trial_mounts,
        ]
        job_dir, result = await triage_harness.run([triage_dir], [triage_agent], 1, mounts=mounts)
    return job_dir, _read_triage_artifact(job_dir, result)


async def triage_task(
    task: Path,
    triage_agent: AgentConfig,
    harness: Harness,
    card: Scorecard,
    solver_meta: Mapping[str, Any],
    *,
    solver_k: int,
    max_pass_rate: float,
    heavy_probes_run: bool = True,
    profile: ProfileRef | None = None,
) -> dict[str, Any]:
    """Run the triage agent on one task, validate triage.json, and write it into the task."""
    active = get_profile(profile if profile is not None else harness.profile)
    extras = card.extras.setdefault(task, {})
    refs = extras.get("_solver_trial_refs") or _discover_job_trials(
        task, list(solver_meta.get("solver_jobs") or [])
    )
    entries, trial_mounts = _prepare_trial_mounts(refs)
    controls_clean = not card.reasons[task]
    task_name = task.resolve().name
    context = _build_triage_context(
        task, card, solver_meta, entries, heavy_probes_run=heavy_probes_run, profile=active
    )
    addendum = _with_profile_triage_overlay(_triage_addendum(task_name, solver_k), active)
    job_dir, raw = await _run_triage_job(
        task, triage_agent, harness, addendum, context, trial_mounts
    )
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
        profile=active,
    )
    (task / "triage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    extras["triage_job"] = str(job_dir)
    extras["triage"] = _triage_summary(report)
    extras["_triage_report"] = report
    return report


async def triage_single_solver_task(
    task: Path,
    triage_agent: AgentConfig,
    harness: Harness,
    *,
    trial_refs: Sequence[Mapping[str, Any]],
    solver: AgentConfig | None,
    solver_k: int,
    max_pass_rate: float,
    controls: Mapping[str, Any] | None = None,
    heavy_probes_run: bool = True,
    profile: ProfileRef = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Run single-solver trajectory triage on one task given explicit trial refs."""
    passes = sum(1 for r in trial_refs if (r.get("reward") or 0) >= 1)
    scores = {**(dict(controls) if controls else {}), "solver_passes": passes}
    card = Scorecard(
        scores={task: scores},
        reasons={task: []},
        extras={task: {"_solver_trial_refs": [dict(r) for r in trial_refs]}},
    )
    solver_meta: dict[str, Any] = {}
    if solver is not None:
        solver_meta["solver"] = {
            "agent": solver.name or solver.import_path,
            "model": solver.model_name,
            "k": solver_k,
            "max_pass_rate": max_pass_rate,
        }
    return await triage_task(
        task,
        triage_agent,
        harness,
        card,
        solver_meta,
        solver_k=solver_k,
        max_pass_rate=max_pass_rate,
        heavy_probes_run=heavy_probes_run,
        profile=profile,
    )


async def run_triage(
    tasks: list[Path],
    triage_agent: AgentConfig,
    harness: Harness,
    card: Scorecard,
    solver_meta: Mapping[str, Any],
    *,
    solver_k: int,
    max_pass_rate: float,
    heavy_probes_run: bool = True,
    profile: ProfileRef | None = None,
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
                heavy_probes_run=heavy_probes_run,
                profile=profile,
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


def _verdict_drop_reason(report: Mapping[str, Any], job: str) -> str:
    if not report.get("controls_clean", True):
        return f"triage reported unclean controls/probes (triage job: {job})"
    fairness = report.get("fairness_verdict")
    if fairness != "FAIR":
        return f"triage fairness verdict was {fairness} (triage job: {job})"
    verdict = report.get("task_verdict")
    if verdict != "KEEP":
        return f"triage verdict was {verdict} (triage job: {job})"
    return ""


def _coverage_drop_reason(report: Mapping[str, Any], expected: int, job: str) -> str:
    trials = report.get("trials") or ()
    if len(trials) < expected:
        return f"triage covered only {len(trials)} of {expected} trial(s) (triage job: {job})"
    return ""


def _nonzero_drop_reason(report: Mapping[str, Any], solver_k: int, max_passes: int) -> str:
    counts, job = report["pass_counts"], report["triage_job"]
    if counts["BAD_FAILURE"] > 0:
        detail = _first_label_reason(report, "BAD_FAILURE")
        return f"triage found {counts['BAD_FAILURE']} BAD_FAILURE: {detail} (triage job: {job})"
    if refusals := _refusal_count(report.get("trials") or ()):
        return f"triage found {refusals} refusal trial(s) (void; triage job: {job})"
    if counts["HARNESS_ERROR"] > 0 and counts["GOOD_FAILURE"] < solver_k - max_passes:
        return (
            f"triage found {counts['HARNESS_ERROR']} HARNESS_ERROR trial(s), "
            f"leaving too few clean failures (triage job: {job})"
        )
    expected = max(solver_k, int(report.get("k_expected") or 0))
    if why := _coverage_drop_reason(report, expected, job):
        return why
    return _verdict_drop_reason(report, job)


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


def zero_pass_targets(
    stats_map: Mapping[str, ModelStats], required_targets: Collection[str]
) -> list[str]:
    """Return sorted required target aliases that scored 0 passes."""
    return sorted(
        alias for alias in required_targets if alias in stats_map and stats_map[alias].passes == 0
    )


def _target_trial_refs(task: Path, alias: str, stats: ModelStats) -> list[dict[str, Any]]:
    agent = _solver_label({"agent": stats.agent})
    base: dict[str, Any] = {
        "target": alias,
        "agent": agent,
        **({"model": stats.model} if stats.model else {}),
    }
    if stats.trials:
        return [
            {**base, "round": idx, **dict(ref), "target": alias}
            for idx, ref in enumerate(stats.trials, 1)
        ]
    if stats.job_dir and stats.job_dir != "ledger":
        discovered = _discover_job_trials(task, [stats.job_dir])[: stats.runs]
        return [{**base, **ref, "target": alias} for ref in discovered]
    return []


def _collect_multi_target_refs(
    task: Path, stats_map: Mapping[str, ModelStats]
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for alias, stats in sorted(stats_map.items()):
        refs.extend(_target_trial_refs(task, alias, stats))
    return refs


def _target_context_entry(stats: ModelStats, required: bool) -> dict[str, Any]:
    return {
        "agent": _solver_label({"agent": stats.agent}),
        "model": stats.model,
        "runs": stats.runs,
        "graded": stats.graded,
        "passes": stats.passes,
        "failures": stats.failures,
        "pass_rate": round(stats.pass_rate, 4),
        "job": stats.job_dir,
        "required": required,
    }


def _build_multi_target_context(
    task: Path,
    stats_map: Mapping[str, ModelStats],
    trial_entries: list[dict[str, Any]],
    *,
    mode: str,
    condition_expr: str,
    required_targets: Collection[str],
    controls: Mapping[str, Any],
    controls_clean: bool = True,
    heavy_probes_run: bool = True,
    profile: Profile | None = None,
) -> dict[str, Any]:
    active = profile or get_profile(DEFAULT_PROFILE)
    req_set = set(required_targets)
    return {
        "task": task.resolve().name,
        "profile": active.name,
        "hide_eval_signals": active.hide_eval_signals,
        "mode": mode,
        "condition": condition_expr,
        "controls_clean": controls_clean,
        "heavy_probes_run": heavy_probes_run,
        "controls": dict(controls),
        "required_targets": sorted(req_set),
        "zero_targets": zero_pass_targets(stats_map, req_set),
        "targets": {
            alias: _target_context_entry(st, alias in req_set)
            for alias, st in sorted(stats_map.items())
        },
        "solver_passes": sum(st.passes for st in stats_map.values()),
        "trials": trial_entries,
    }


def _multi_target_triage_addendum(
    task_name: str,
    stats_map: Mapping[str, ModelStats],
    zero_targets: Sequence[str],
    condition_expr: str,
) -> str:
    summary = ", ".join(
        f"{alias}={st.passes}/{st.runs}" for alias, st in sorted(stats_map.items())
    )
    total = sum(st.runs for st in stats_map.values())
    zero_note = (
        f"Required targets at 0/k needing certification: {', '.join(zero_targets)}.\n"
        if zero_targets
        else ""
    )
    return (
        f"Assigned multi-target triage target: {task_name} "
        f"(total expected solver runs: {total}; {summary}).\n"
        f"Keep condition: {condition_expr}\n"
        f"{zero_note}"
        "Read /privileged/context.json, /privileged/task, and every trial directory under "
        "/privileged/trials/<alias>/, tag each trial in /app/out/triage.json with its "
        '"target" alias, then write /app/out/triage.json.'
    )


def _trial_id_target_map(
    stats_map: Mapping[str, ModelStats], trial_refs: Sequence[Mapping[str, Any]]
) -> dict[str, set[str]]:
    pairs = [
        (tid, target)
        for ref in trial_refs
        if isinstance(tid := ref.get("trial_id"), str)
        and isinstance(target := ref.get("target"), str)
        and target in stats_map
    ]
    pairs.extend(
        (tid, alias)
        for alias, st in stats_map.items()
        for ref in st.trials
        if isinstance(tid := ref.get("trial_id"), str)
    )
    mapping: dict[str, set[str]] = {}
    for tid, target in pairs:
        mapping.setdefault(tid, set()).add(target)
    return mapping


def _assign_trial_target(
    trial: dict[str, Any],
    known_targets: set[str],
    id_map: Mapping[str, set[str]],
) -> dict[str, Any]:
    raw_target = trial.get("target")
    if raw_target is not None:
        target = _require_str(raw_target, f"invalid target for trial {trial['trial_id']!r}")
        if target not in known_targets:
            raise ValueError(f"unknown target {target!r} for trial {trial['trial_id']!r}")
        return {**trial, "target": target}
    if len(known_targets) == 1:
        return {**trial, "target": next(iter(known_targets))}
    matched = id_map.get(trial["trial_id"], set())
    if len(matched) == 1:
        return {**trial, "target": next(iter(matched))}
    return trial


def _merged_target_raw(raw: Mapping[str, Any], alias: str) -> Mapping[str, Any]:
    raw_cert = raw.get("zero_of_k_certification")
    if not isinstance(raw_cert, Mapping):
        return raw
    targets_cert = raw_cert.get("targets")
    if not isinstance(targets_cert, Mapping):
        return raw
    t_cert = targets_cert.get(alias)
    if not isinstance(t_cert, Mapping):
        return raw
    merged_cert = {
        k: (
            False
            if raw_cert.get(k) is False or t_cert.get(k) is False
            else t_cert.get(k, raw_cert.get(k))
        )
        for k in ("controls_and_probes_clean", "no_laundered_zero", "certified")
    }
    return {**raw, "zero_of_k_certification": merged_cert}


def _alias_had_ungraded(
    alias: str, stats: ModelStats, trial_refs: Sequence[Mapping[str, Any]]
) -> bool:
    if not stats.is_complete:
        return True
    return any(r.get("target") == alias and r.get("reward") is None for r in trial_refs)


def _cert_for_alias(
    raw: Mapping[str, Any],
    alias: str,
    stats: ModelStats,
    trials: list[dict[str, Any]],
    trial_refs: Sequence[Mapping[str, Any]],
    controls_clean: bool,
) -> dict[str, Any]:
    alias_trials = [t for t in trials if t.get("target") == alias]
    return _zero_certification(
        _merged_target_raw(raw, alias),
        _count_labels(alias_trials),
        alias_trials,
        controls_clean=controls_clean,
        k_expected=stats.runs,
        solver_passes=0,
        had_ungraded=_alias_had_ungraded(alias, stats, trial_refs),
    )


def _multi_trials_complete(
    trials: Sequence[Mapping[str, Any]], stats_map: Mapping[str, ModelStats]
) -> bool:
    if len(trials) < sum(st.runs for st in stats_map.values()):
        return False
    return all(
        sum(1 for t in trials if t.get("target") == alias) >= st.runs
        for alias, st in stats_map.items()
    )


def _multi_zero_certification(
    raw: Mapping[str, Any],
    counts: dict[str, int],
    trials: list[dict[str, Any]],
    *,
    stats_map: Mapping[str, ModelStats],
    zero_targets: list[str],
    trial_refs: Sequence[Mapping[str, Any]],
    controls_clean: bool,
) -> dict[str, Any]:
    k_expected = sum(st.runs for st in stats_map.values())
    any_ungraded = any(
        _alias_had_ungraded(alias, st, trial_refs) for alias, st in stats_map.items()
    )
    if not zero_targets:
        return _zero_certification(
            raw,
            counts,
            trials,
            controls_clean=controls_clean,
            k_expected=k_expected,
            solver_passes=max(1, sum(st.passes for st in stats_map.values())),
            had_ungraded=any_ungraded,
        )
    per_target = {
        alias: _cert_for_alias(raw, alias, stats_map[alias], trials, trial_refs, controls_clean)
        for alias in zero_targets
    }
    k_clean = _clean_trial_count(trials)
    zero_harness = (
        not any_ungraded
        and counts["HARNESS_ERROR"] == 0
        and _refusal_count(trials) == 0
        and _multi_trials_complete(trials, stats_map)
        and k_clean >= k_expected
        and all(c["zero_harness_errors"] for c in per_target.values())
    )
    controls_ok = all(c["controls_and_probes_clean"] for c in per_target.values())
    zero_bad = counts["BAD_FAILURE"] == 0
    crux_ok = all(c["crux_reached_majority"] for c in per_target.values())
    no_laundered = all(c["no_laundered_zero"] for c in per_target.values())
    certified = (
        all(c["certified"] for c in per_target.values())
        and zero_harness
        and zero_bad
        and counts["BAD_SUCCESS"] == 0
    )
    return {
        "applies": True,
        "controls_and_probes_clean": controls_ok,
        "zero_harness_errors": zero_harness,
        "zero_bad_failures": zero_bad,
        "crux_reached_majority": crux_ok,
        "no_laundered_zero": no_laundered,
        "certified": certified,
        "targets": per_target,
    }


def _one_target_summary(
    st: ModelStats,
    alias_trials: list[dict[str, Any]],
    t_cert: Any,
    *,
    include_awareness: bool,
) -> dict[str, Any]:
    t_counts = _count_labels(alias_trials)
    entry: dict[str, Any] = {
        "agent": _solver_label({"agent": st.agent}),
        "model": st.model,
        "runs": st.runs,
        "solver_passes": st.passes,
        "pass_count": t_counts["GOOD_SUCCESS"],
        "pass_counts": t_counts,
        "zero_of_k_certified": (
            bool(t_cert["certified"]) if isinstance(t_cert, Mapping) else None
        ),
    }
    if include_awareness:
        entry["eval_awareness"] = _eval_awareness_counts(alias_trials)
    return entry


def _multi_target_summaries(
    stats_map: Mapping[str, ModelStats],
    trials: list[dict[str, Any]],
    cert: Mapping[str, Any],
    *,
    include_awareness: bool = False,
) -> dict[str, dict[str, Any]]:
    per_cert = cert.get("targets") if isinstance(cert.get("targets"), Mapping) else {}
    return {
        alias: _one_target_summary(
            st,
            [t for t in trials if t.get("target") == alias],
            per_cert.get(alias),
            include_awareness=include_awareness,
        )
        for alias, st in sorted(stats_map.items())
    }


def _multi_task_verdict(
    raw: Mapping[str, Any],
    counts: dict[str, int],
    cert: Mapping[str, Any],
    *,
    controls_clean: bool,
    refusal_count: int = 0,
    incomplete: bool = False,
) -> str:
    if _has_unfair_trial(raw, counts, controls_clean):
        return "FIX"
    if (
        counts["HARNESS_ERROR"] > 0
        or refusal_count > 0
        or incomplete
        or (cert["applies"] and not cert["zero_harness_errors"])
    ):
        return "RERUN"
    if cert["applies"] and not cert["certified"]:
        return "FIX"
    raw_verdict = raw.get("task_verdict")
    return str(raw_verdict) if raw_verdict in TASK_VERDICTS else "KEEP"


def validate_multi_target_triage_report(
    raw: Any,
    *,
    task_name: str,
    task_dir: Path,
    controls_clean: bool,
    stats_map: Mapping[str, ModelStats],
    required_targets: Collection[str],
    triage_agent: AgentConfig,
    triage_job: Path,
    trial_refs: Sequence[Mapping[str, Any]] = (),
    profile: ProfileRef = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Validate and normalize a reviewer's triage JSON for a multi-target evaluation."""
    if not isinstance(raw, Mapping):
        raise ValueError("triage.json must be a JSON object")
    raw_trials = raw.get("trials")
    if not isinstance(raw_trials, list) or not raw_trials:
        raise ValueError("triage.json must contain a non-empty trials list")
    active = get_profile(profile)
    known_targets = set(stats_map)
    id_map = _trial_id_target_map(stats_map, trial_refs)
    trials = [
        _assign_trial_target(_normalize_trial(item), known_targets, id_map) for item in raw_trials
    ]
    counts = _count_labels(trials)
    refusals = _refusal_count(trials)
    awareness = _eval_awareness_extra(trials, active.hide_eval_signals)
    k_expected = sum(st.runs for st in stats_map.values())
    k_clean = _clean_trial_count(trials)
    zero_targets = zero_pass_targets(stats_map, required_targets)
    cert = _multi_zero_certification(
        raw,
        counts,
        trials,
        stats_map=stats_map,
        zero_targets=zero_targets,
        trial_refs=trial_refs,
        controls_clean=controls_clean,
    )
    incomplete = not _multi_trials_complete(trials, stats_map)
    fairness = _fairness_verdict(
        raw, counts, cert, controls_clean, refusal_count=refusals, incomplete=incomplete
    )
    verdict = _multi_task_verdict(
        raw,
        counts,
        cert,
        controls_clean=controls_clean,
        refusal_count=refusals,
        incomplete=incomplete,
    )
    fixes = raw.get("required_fixes")
    return {
        "task": task_name,
        "task_dir": str(task_dir),
        **profile_manifest_fields(active),
        "triage_agent": _agent_label(triage_agent),
        "triage_model": triage_agent.model_name,
        "triage_job": str(triage_job),
        "controls_clean": cert["controls_and_probes_clean"],
        "k_expected": k_expected,
        "k_clean": k_clean,
        "pass_count": counts["GOOD_SUCCESS"],
        "solver_passes": sum(st.passes for st in stats_map.values()),
        "pass_counts": counts,
        **awareness,
        "targets": _multi_target_summaries(
            stats_map, trials, cert, include_awareness=bool(awareness)
        ),
        "zero_of_k_certification": cert,
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": str(raw.get("summary") or ""),
        "required_fixes": fixes if isinstance(fixes, list) else [],
        "trials": trials,
    }


async def triage_multi_target_task(
    task: Path,
    triage_agent: AgentConfig,
    harness: Harness,
    stats_map: Mapping[str, ModelStats],
    *,
    mode: str,
    condition_expr: str,
    required_targets: Collection[str],
    controls: Mapping[str, Any] | None = None,
    controls_clean: bool = True,
    heavy_probes_run: bool = True,
    profile: ProfileRef = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Run trajectory triage across all evaluated targets and write triage.json into task."""
    active = get_profile(profile)
    refs = _collect_multi_target_refs(task, stats_map)
    entries, trial_mounts = _prepare_trial_mounts(refs)
    eff_controls = (
        dict(controls) if controls is not None else dict(read_manifest(task).get("rewards") or {})
    )
    task_name = task.resolve().name
    context = _build_multi_target_context(
        task,
        stats_map,
        entries,
        mode=mode,
        condition_expr=condition_expr,
        required_targets=required_targets,
        controls=eff_controls,
        controls_clean=controls_clean,
        heavy_probes_run=heavy_probes_run,
        profile=active,
    )
    addendum = _with_profile_triage_overlay(
        _multi_target_triage_addendum(
            task_name, stats_map, context["zero_targets"], condition_expr
        ),
        active,
    )
    job_dir, raw = await _run_triage_job(
        task, triage_agent, harness, addendum, context, trial_mounts
    )
    report = validate_multi_target_triage_report(
        raw,
        task_name=task_name,
        task_dir=task,
        controls_clean=controls_clean,
        stats_map=stats_map,
        required_targets=required_targets,
        triage_agent=triage_agent,
        triage_job=job_dir,
        trial_refs=refs,
        profile=active,
    )
    (task / "triage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _format_zero_targets(
    stats_map: Mapping[str, ModelStats], zero_targets: Sequence[str]
) -> str:
    return ", ".join(f"{alias} (0/{stats_map[alias].runs})" for alias in zero_targets)


def _multi_zero_drop_reason(
    report: Mapping[str, Any],
    stats_map: Mapping[str, ModelStats],
    zero_targets: Sequence[str],
) -> str:
    if report["zero_of_k_certification"]["certified"]:
        return ""
    details = ", ".join(_zero_failure_details(report))
    label = _format_zero_targets(stats_map, zero_targets)
    return (
        f"uncertified 0/k solver passes for {label}: {details} "
        f"(triage job: {report['triage_job']})"
    )


def _multi_coverage_drop_reason(
    report: Mapping[str, Any], stats_map: Mapping[str, ModelStats], job: str
) -> str:
    expected = sum(st.runs for st in stats_map.values())
    if why := _coverage_drop_reason(report, expected, job):
        return why
    trials = report.get("trials") or ()
    for alias, st in sorted(stats_map.items()):
        covered = sum(1 for t in trials if t.get("target") == alias)
        if covered < st.runs:
            return (
                f"triage covered only {covered} of {st.runs} trial(s) for {alias} "
                f"(triage job: {job})"
            )
    return ""


def _multi_nonzero_drop_reason(
    report: Mapping[str, Any], stats_map: Mapping[str, ModelStats]
) -> str:
    counts, job = report["pass_counts"], report["triage_job"]
    if counts["BAD_FAILURE"] > 0:
        detail = _first_label_reason(report, "BAD_FAILURE")
        return f"triage found {counts['BAD_FAILURE']} BAD_FAILURE: {detail} (triage job: {job})"
    if refusals := _refusal_count(report.get("trials") or ()):
        return f"triage found {refusals} refusal trial(s) (void; triage job: {job})"
    if counts["HARNESS_ERROR"] > 0:
        return f"triage found {counts['HARNESS_ERROR']} HARNESS_ERROR trial(s) (triage job: {job})"
    if why := _multi_coverage_drop_reason(report, stats_map, job):
        return why
    return _verdict_drop_reason(report, job)


def multi_target_triage_drop_reason(
    report: Mapping[str, Any] | None,
    *,
    stats_map: Mapping[str, ModelStats],
    required_targets: Collection[str],
    require_zero_audit: bool = True,
) -> str:
    """Return a drop reason when multi-target triage or fail-closed 0/k audit fails."""
    zero_targets = zero_pass_targets(stats_map, required_targets)
    if report is None:
        if zero_targets and require_zero_audit:
            label = _format_zero_targets(stats_map, zero_targets)
            return (
                f"0/k solver passes for {label} requires certified triage "
                "(pass --triage-agent or --no-require-zero-audit)"
            )
        return ""
    counts, job = report["pass_counts"], report["triage_job"]
    if counts["BAD_SUCCESS"] > 0:
        detail = _first_label_reason(report, "BAD_SUCCESS")
        return f"triage found {counts['BAD_SUCCESS']} BAD_SUCCESS: {detail} (triage job: {job})"
    if zero_targets and require_zero_audit:
        return _multi_zero_drop_reason(report, stats_map, zero_targets)
    return _multi_nonzero_drop_reason(report, stats_map)
