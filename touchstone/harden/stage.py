"""Standalone harden stage: revise a triaged task from solver transcripts."""

from __future__ import annotations

import json
import shutil
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from harbor.models.trial.config import ServiceVolumeConfig

from ..agents import agent_config, validate_timeout_sec
from ..author import _apply_pack, _incomplete, collect
from ..backends import Backend
from ..fence import fence
from ..harness import Harness, _mkdir, _mount, _run_template, prepare_trial_mounts
from ..policy import MAX_WORDS, MIN_MUTANTS
from ..profiles import DEFAULT_PROFILE, get_profile
from .scaffold import ScaffoldDeepenError, anti_scaffold_reason
from .trials import discover_harden_trials, read_json_object

HARDEN_TEMPLATE = Path(__file__).resolve().parent.parent / "prompts" / "harden"
HardenMode = Literal["auto", "fix", "deepen"]
ResolvedHardenMode = Literal["fix", "deepen"]
_STALE_FENCE_FILES = ("tests/Dockerfile", "generation.json", "triage.json")


def load_triage_report(
    prior_task: Path, triage_report: Mapping[str, Any] | Path | None = None
) -> tuple[dict[str, Any], Path | None]:
    """Load and validate a triage report dict (and its source Path when file-backed)."""
    if isinstance(triage_report, Mapping):
        return dict(triage_report), None
    path = triage_report if isinstance(triage_report, Path) else (prior_task / "triage.json")
    if not path.is_file():
        raise ValueError(f"no triage.json found at {path}; run triage first or pass --triage")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"triage.json does not parse ({path}): {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"triage.json must be a JSON object: {path}")
    return parsed, path.resolve()


def _triage_pass_counts(triage_report: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = triage_report.get("pass_counts")
    return raw if isinstance(raw, Mapping) else {}


def _has_bad_triage_trial(triage_report: Mapping[str, Any]) -> bool:
    counts = _triage_pass_counts(triage_report)
    return int(counts.get("BAD_FAILURE") or 0) > 0 or int(counts.get("BAD_SUCCESS") or 0) > 0


def _infer_auto_harden_mode(triage_report: Mapping[str, Any]) -> ResolvedHardenMode:
    verdict = str(triage_report.get("task_verdict") or "").upper()
    fairness = str(triage_report.get("fairness_verdict") or "").upper()
    has_bad = _has_bad_triage_trial(triage_report)
    if verdict == "RERUN" or (fairness == "INCONCLUSIVE" and not has_bad):
        raise ValueError(
            "triage verdict is RERUN/INCONCLUSIVE (harness or infra error); "
            "rerun solver trials instead of hardening"
        )
    if verdict == "FIX" or fairness == "UNFAIR" or has_bad:
        return "fix"
    good_success = int(_triage_pass_counts(triage_report).get("GOOD_SUCCESS") or 0)
    if verdict == "DROP" or good_success > 0:
        return "deepen"
    raise ValueError(
        "cannot infer harden mode from triage verdict KEEP with no defects or passes; "
        "pass --mode fix or --mode deepen explicitly"
    )


def resolve_harden_mode(
    triage_report: Mapping[str, Any], mode: HardenMode = "auto"
) -> ResolvedHardenMode:
    """Resolve ``auto``/``fix``/``deepen`` against ``triage.json``."""
    if mode in ("fix", "deepen"):
        return mode
    if mode != "auto":
        raise ValueError(f"invalid harden mode {mode!r}; expected 'auto', 'fix', or 'deepen'")
    return _infer_auto_harden_mode(triage_report)


def _infer_service_from_toml(prior_task: Path) -> bool:
    toml_path = prior_task / "task.toml"
    if not toml_path.is_file():
        return False
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    verifier = cfg.get("verifier") or {}
    artifacts = cfg.get("artifacts") or []
    return bool(
        verifier.get("collect")
        or any(isinstance(a, dict) and a.get("service") not in (None, "main") for a in artifacts)
    )


def infer_fence_params(
    prior_task: Path,
    *,
    internals: list[str] | None = None,
    service: bool | None = None,
) -> tuple[list[str], bool]:
    """Infer ``(internals, service)`` for re-fencing a revised task."""
    manifest = read_json_object(prior_task / "generation.json")
    survey = manifest.get("survey") if isinstance(manifest.get("survey"), Mapping) else {}
    inferred_internals = [str(p) for p in survey.get("internals") or [] if isinstance(p, str)]
    inferred_service = (
        survey.get("shape") == "service"
        if isinstance(survey.get("shape"), str)
        else _infer_service_from_toml(prior_task)
    )
    return (
        list(internals) if internals is not None else inferred_internals,
        bool(service) if service is not None else inferred_service,
    )


def harden_addendum(
    prior_task: Path,
    mode: ResolvedHardenMode,
    triage_report: Mapping[str, Any],
    trial_entries: Sequence[Mapping[str, Any]],
    *,
    internals: list[str],
    service: bool,
    round_num: int = 1,
    extra: str = "",
) -> str:
    """Build the instruction addendum passed to the harden prompt template."""
    shape = "service" if service else "code"
    verdict = str(triage_report.get("task_verdict") or "unknown")
    fairness = str(triage_report.get("fairness_verdict") or "unknown")
    mounted = [str(e["mounted_path"]) for e in trial_entries if e.get("mounted_path")]
    lines = [
        f"Harden mode: {mode}",
        f"Round: {round_num}",
        f"Prior task: {prior_task.resolve().name}",
        f"Shape: {shape}",
        f"Internals: {', '.join(internals) or 'none'}",
        f"Triage verdict: {verdict} (fairness: {fairness})",
        f"Mounted trials: {', '.join(mounted) or 'none'}",
    ]
    if isinstance(summary := triage_report.get("summary"), str) and summary.strip():
        lines.append(f"Triage summary: {summary.strip()}")
    if extra.strip():
        lines.append(extra.strip())
    return "\n".join(lines)


def harden_reason(mode: ResolvedHardenMode, triage_report: Mapping[str, Any]) -> str:
    """Build a short lineage reason string describing why a harden round ran."""
    verdict = str(triage_report.get("task_verdict") or mode.upper())
    summary = str(triage_report.get("summary") or "").strip()
    return f"{mode}: {verdict} - {summary}" if summary else f"{mode}: {verdict}"


def build_hardening_lineage(
    prior_manifest: Mapping[str, Any],
    *,
    prior_task: Path,
    mode: ResolvedHardenMode,
    reason: str,
    triage_report: Mapping[str, Any],
    harden_job: Path,
) -> dict[str, Any]:
    """Build the ``hardening`` lineage object recorded in ``generation.json``."""
    prev = prior_manifest.get("hardening")
    prev_map = prev if isinstance(prev, Mapping) else {}
    prior_triage_jobs = list(prev_map.get("prior_triage_jobs") or [])
    if isinstance(t_job := triage_report.get("triage_job"), str) and t_job:
        prior_triage_jobs.append(t_job)
    return {
        "rounds": int(prev_map.get("rounds") or 0) + 1,
        "modes": [*list(prev_map.get("modes") or []), mode],
        "reasons": [*list(prev_map.get("reasons") or []), reason],
        "prior_triage_jobs": prior_triage_jobs,
        "harden_jobs": [*list(prev_map.get("harden_jobs") or []), str(harden_job)],
        "prior_tasks": [*list(prev_map.get("prior_tasks") or []), prior_task.resolve().name],
    }


def _incomplete_harden(task: Path, min_mutants: int = MIN_MUTANTS) -> str:
    """Why a hardened draft cannot be collected/fenced, or "" when complete and unfenced."""
    if why := _incomplete(task, min_mutants):
        return why
    stale = [f for f in _STALE_FENCE_FILES if (task / f).exists()]
    if stale:
        return f"must be unfenced (remove {', '.join(stale)})"
    return ""


def collect_and_fence_hardened(
    draft: Path,
    out: Path,
    material: Path | None,
    *,
    internals: list[str],
    service: bool,
    max_words: int = MAX_WORDS,
    profile: str = DEFAULT_PROFILE,
) -> Path:
    """Collect one hardened draft into ``out`` and re-fence it, cleaning up on fence error."""
    (collected,) = collect([draft], out, material)
    try:
        fence(collected, internals, service, max_words=max_words, profile=profile)
    except ValueError:
        shutil.rmtree(collected, ignore_errors=True)
        raise
    return collected


def _harden_mounts(
    prior_task: Path,
    triage_data: Mapping[str, Any],
    triage_path: Path | None,
    trial_mounts: list[ServiceVolumeConfig],
    pack_mounts: list[ServiceVolumeConfig],
    ctx_dir: Path,
) -> list[ServiceVolumeConfig]:
    if triage_path is None:
        triage_file = ctx_dir / "triage.json"
        triage_file.write_text(json.dumps(triage_data, indent=2) + "\n", encoding="utf-8")
    else:
        triage_file = triage_path
    mounts: list[ServiceVolumeConfig] = [
        _mount(prior_task, "/privileged/prior_task"),
        _mount(triage_file, "/privileged/triage.json"),
    ]
    if trial_mounts:
        mounts.extend(trial_mounts)
    else:
        empty_trials = ctx_dir / "trials"
        empty_trials.mkdir()
        mounts.append(_mount(empty_trials, "/privileged/trials"))
    mounts.extend(pack_mounts)
    return mounts


def _filter_hardened_drafts(outs: list[Path], min_mutants: int) -> list[Path]:
    written = [p for out in outs if out.is_dir() for p in sorted(out.iterdir()) if p.is_dir()]
    produced: list[Path] = []
    for task in written:
        why = _incomplete_harden(task, min_mutants)
        if why:
            print(f"Skipped {task.name}: {why}")
        else:
            produced.append(task)
    return produced


def _validate_harden_inputs(
    prior_task: Path,
    min_mutants: int,
    round_num: int,
    max_words: int,
    timeout_sec: float | None,
) -> float | None:
    if not prior_task.is_dir():
        raise ValueError(f"prior task directory not found: {prior_task}")
    if min_mutants < 0:
        raise ValueError("min_mutants must be at least 0")
    if round_num < 1:
        raise ValueError("round_num must be at least 1")
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    return validate_timeout_sec(timeout_sec, label="timeout_sec")


async def harden(
    prior_task: Path,
    env: Path | None,
    agent: str,
    model: str | None,
    material: Path | None,
    env_type: Any,
    jobs_dir: Path | None,
    quiet: bool,
    concurrent: int | None = None,
    *,
    mode: HardenMode = "auto",
    triage_report: Mapping[str, Any] | Path | None = None,
    trial_refs: Sequence[Mapping[str, Any]] | None = None,
    trial_dirs: Sequence[Path] | None = None,
    out: Path | None = None,
    internals: list[str] | None = None,
    service: bool | None = None,
    round_num: int = 1,
    extra_addendum: str = "",
    pack: Path | None = None,
    min_mutants: int = MIN_MUTANTS,
    max_words: int = MAX_WORDS,
    backend: Backend | None = None,
    profile: str = DEFAULT_PROFILE,
    timeout_sec: float | None = None,
    agent_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[Path], Path]:
    """Run the harden template to repair or deepen ``prior_task`` from triage and trials.

    Mounts ``/privileged/prior_task``, ``/privileged/triage.json``, and
    ``/privileged/trials/`` read-only, refuses difficulty-deepening on tiny synthetic
    wrappers (while allowing fairness ``fix`` repair), rejects incomplete or fenced
    drafts, and collects + re-fences revised tasks when ``out`` is provided.
    """
    effective_timeout = _validate_harden_inputs(
        prior_task, min_mutants, round_num, max_words, timeout_sec
    )
    triage_data, triage_path = load_triage_report(prior_task, triage_report)
    resolved_mode = resolve_harden_mode(triage_data, mode)
    if resolved_mode == "deepen" and (why := anti_scaffold_reason(prior_task, env)):
        raise ScaffoldDeepenError(why)

    eff_env = env if env is not None else prior_task
    eff_internals, eff_service = infer_fence_params(
        prior_task, internals=internals, service=service
    )
    refs = discover_harden_trials(
        prior_task, triage_data, trial_refs=trial_refs, trial_dirs=trial_dirs
    )
    trial_entries, trial_mounts = prepare_trial_mounts(refs)
    active_profile = get_profile(profile)
    base_addendum = harden_addendum(
        prior_task,
        resolved_mode,
        triage_data,
        trial_entries,
        internals=eff_internals,
        service=eff_service,
        round_num=round_num,
        extra=extra_addendum,
    )
    effective_addenda, pack_mounts = _apply_pack(
        [base_addendum], pack, active_profile.author_overlay
    )
    harness = Harness(env_type, jobs_dir, quiet, concurrent, backend=backend)
    with tempfile.TemporaryDirectory(prefix="harden-ctx-", dir=_mkdir(jobs_dir)) as ctx_tmp:
        mounts = _harden_mounts(
            prior_task, triage_data, triage_path, trial_mounts, pack_mounts, Path(ctx_tmp)
        )
        outs, job_dir, _ = await _run_template(
            HARDEN_TEMPLATE,
            eff_env,
            agent_config(
                agent,
                model,
                kwargs=agent_kwargs or None,
                override_timeout_sec=effective_timeout,
            ),
            material,
            harness,
            effective_addenda,
            extra_mounts=mounts,
        )
    produced = _filter_hardened_drafts(outs, min_mutants)
    if out is not None:
        produced = [
            collect_and_fence_hardened(
                draft,
                out,
                material,
                internals=eff_internals,
                service=eff_service,
                max_words=max_words,
                profile=profile,
            )
            for draft in produced
        ]
    return produced, job_dir
