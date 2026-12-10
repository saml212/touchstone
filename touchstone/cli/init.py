"""CLI command: `touchstone init` (agent-first setup questions, answers, and terminal prompts)."""

from __future__ import annotations

import json
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from typer import Option

from .. import policy
from ..agents import resolve_triage
from ..agents.harnesses import (
    DOCKER_BACKENDS,
    DetectedEnvironment,
    ResolvedModel,
    WhichFn,
    choose_harness_for_model,
    describe_account,
    detect_backend,
    detect_environment,
)
from ..capacity import AgentLimit, parse_agent_limits
from ..conditions import Condition, TargetSpec, _split_target_query, parse_band, parse_target
from ..modes.engine import validate_engine_options
from ..modes.report import discover_source_tasks
from ..packs import load_pack
from ..profiles import DEFAULT_PROFILE, get_profile, profile_names
from ..runfile import (
    DEFAULT_CONCURRENT,
    RUNFILE_NAME,
    RunPlan,
    is_secret_key,
    opt_bool,
    opt_concurrent,
    opt_float,
    opt_int,
    opt_str,
    reject_secret_keys,
    write_run_file,
)
from . import app
from . import output as _out

DEFAULT_BENCHMARK_OUT = "./bench"
DEFAULT_FACTORY_OUT = "./bank"
DEFAULT_BENCHMARK_BANDS = ["0.0-0.34"]
DEFAULT_FACTORY_WHEN = "overall_band(0.0, 0.34)"
DEFAULT_BENCHMARK_COUNT = 10

_BACKEND_CHOICES = ["local", "ssh", "ec2", "modal", "daytona", "podman", "<harbor env type>", None]
_GoalResult = tuple[
    Literal["benchmark", "factory"], int | None, tuple[str, ...], str | None, Condition | None
]


@dataclass(frozen=True)
class QuestionSpec:
    """Single source of truth for one setup question."""

    id: str
    question: str
    allowed: Any
    recommended: Any
    ask_person: bool
    required: bool = False
    group: Literal["core", "advanced"] = "core"
    only_for: Literal["benchmark", "factory"] | None = None
    value_type: Literal["str", "int", "float", "bool", "list", "map"] = "str"

    def to_dict(self) -> dict[str, Any]:
        doc = {k: v for k, v in asdict(self).items() if k != "value_type"}
        if doc["only_for"] is None:
            doc.pop("only_for")
        return doc


@dataclass(frozen=True)
class AnswerIssue:
    """One missing or invalid answer with allowed values and a concrete fix."""

    id: str
    message: str
    allowed: Any
    fix: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _q(
    qid: str,
    question: str,
    allowed: Any,
    recommended: Any,
    *,
    ask_person: bool = False,
    required: bool = False,
    group: Literal["core", "advanced"] = "core",
    only_for: Literal["benchmark", "factory"] | None = None,
    value_type: Literal["str", "int", "float", "bool", "list", "map"] = "str",
) -> QuestionSpec:
    return QuestionSpec(
        qid, question, allowed, recommended, ask_person, required, group, only_for, value_type
    )


QUESTION_SPECS: tuple[QuestionSpec, ...] = (
    _q(
        "mode",
        "What is your goal: build a fixed-size benchmark or run a continuous task factory?",
        ["benchmark", "factory"], "benchmark", ask_person=True, required=True,
    ),
    _q(
        "env",
        "Which Docker environment directory should tasks be built from "
        "(empty if curating from_tasks or using a pack with environment/)?",
        "path to directory containing Dockerfile (or environment/Dockerfile), or null",
        None, ask_person=True,
    ),
    _q(
        "targets",
        "Which models should tasks be tested against? "
        "Name models (e.g. claude-opus-5-5, gpt-6.2-astra) or [alias=]harness:model specs.",
        "non-empty list of model names or [alias=]harness:model[?k=v] specs",
        None, ask_person=True, required=True, value_type="list",
    ),
    _q(
        "count", "How many kept tasks do you want in the benchmark?",
        "integer >= 1", DEFAULT_BENCHMARK_COUNT,
        ask_person=True, only_for="benchmark", value_type="int",
    ),
    _q(
        "bands",
        "What pass-rate band should kept benchmark tasks fall in? "
        "Use MIN-MAX (overall) or ALIAS=MIN-MAX (per model).",
        "non-empty list of MIN-MAX or ALIAS=MIN-MAX with 0.0 <= MIN <= MAX <= 1.0",
        DEFAULT_BENCHMARK_BANDS, ask_person=True, only_for="benchmark", value_type="list",
    ),
    _q(
        "when",
        "What keep condition should the factory use (e.g. 'fails(a, 3) and fails(b, 3)')?",
        "keep-condition expression over target aliases",
        DEFAULT_FACTORY_WHEN, ask_person=True, only_for="factory",
    ),
    _q(
        "max_tasks",
        "Spending cap: maximum candidate tasks to author or curate (empty for no cap)?",
        "integer >= 1, or null", None, ask_person=True, value_type="int",
    ),
    _q(
        "max_kept",
        "Factory cap: maximum new tasks to add to the bank (empty for no cap)?",
        "integer >= 1, or null", None, ask_person=True, only_for="factory", value_type="int",
    ),
    _q(
        "max_minutes", "Time limit in minutes (empty for no time limit)?",
        "number > 0, or null", None, ask_person=True, value_type="float",
    ),
    _q(
        "out", "Output directory for kept tasks, reports, and run state (./bench or ./bank).",
        "directory path", DEFAULT_BENCHMARK_OUT,
    ),
    _q(
        "author",
        "Model (or harness:model) that explores, writes, and hardens tasks "
        "('auto' reuses the first target model).",
        "model name, harness:model spec, 'auto', or 'none' (with from_tasks)", "auto",
    ),
    _q(
        "triage",
        "Model (or harness:model) that reviews solver runs "
        "('auto' reuses the writer or first target when needed).",
        "model name, harness:model spec, 'auto', or 'none'", "auto",
    ),
    _q(
        "concurrent", "Maximum Harbor trials to run at once across writing, gating, and solving.",
        "integer >= 1 or 'auto'", DEFAULT_CONCURRENT, value_type="int",
    ),
    _q(
        "profile", "Evaluation profile (standard or a profile that hides test cues).",
        [*profile_names(), "<path/to/profile.toml>"], DEFAULT_PROFILE,
    ),
    _q(
        "harden_rounds",
        "Study solver transcripts and revise a task up to this many rounds; "
        "the loop stops early when a task stops improving (0 disables).",
        f"integer 0..{policy.MAX_HARDEN_ROUNDS}",
        policy.MAX_HARDEN_ROUNDS,
        value_type="int",
    ),
    _q(
        "solver_k", "How many solver attempts to run per target model on each task.",
        "integer >= 1", policy.SOLVER_K, group="advanced", value_type="int",
    ),
    _q(
        "probe_first",
        "Run fast gate checks before solvers and save slower probes for survivors?",
        [False, True], False, group="advanced", value_type="bool",
    ),
    _q(
        "short_circuit",
        "Test targets one round at a time and stop early once the keep rule is decided?",
        [False, True], False, group="advanced", value_type="bool",
    ),
    _q(
        "fast_kill_sec",
        "Drop a task early if a model passes 2 of 2 clean runs faster than this many seconds "
        "(null or 0 disables).",
        "number >= 0, or null", None, group="advanced", value_type="float",
    ),
    _q(
        "require_zero_audit",
        "Require triage review whenever a keep rule can accept 0-pass tasks?",
        [True, False], True, group="advanced", value_type="bool",
    ),
    _q(
        "from_tasks", "Existing Harbor task directories to curate instead of writing new tasks.",
        "list of existing task/dataset directories (mutually exclusive with env)",
        [], group="advanced", value_type="list",
    ),
    _q(
        "pack",
        "Optional domain pack directory (environment/, survey.md, author.md, tools/, lint/).",
        "path to pack directory, or null", None, group="advanced",
    ),
    _q(
        "survey_file",
        "Optional survey.json from an earlier run to reuse instead of exploring again.",
        "path to survey.json, or null", None, group="advanced",
    ),
    _q(
        "src", "Optional private reference directory mounted read-only for the task writer only.",
        "directory path, or null", None, group="advanced",
    ),
    _q(
        "author_concurrency",
        "Optional cap on how many task-writing runs can run at once (null uses concurrent).",
        "integer >= 1, or null", None, group="advanced", value_type="int",
    ),
    _q(
        "author_timeout", "Optional timeout override in seconds for task-writing runs.",
        "number > 0, or null", None, group="advanced", value_type="float",
    ),
    _q(
        "harness_overrides",
        "Optional harness overrides by role or target (e.g. {'a': 'terminus-2'}).",
        "mapping of role ('author', 'triage') or target alias/model to harness name",
        {}, group="advanced", value_type="map",
    ),
    _q(
        "failed_dir", "Optional directory to move dropped tasks into instead of deleting them.",
        "directory path, or null", None, group="advanced",
    ),
    _q(
        "keep_on_drop", "Keep dropped task directories on disk instead of deleting them?",
        [False, True], False, group="advanced", value_type="bool",
    ),
    _q(
        "backend", "Where to run containers (null uses touchstone.toml or local Docker).",
        _BACKEND_CHOICES, None, group="advanced",
    ),
    _q(
        "ledger",
        "Optional cache/ledger URL to skip repeated work (sqlite:///..., s3://..., or 'off'; "
        "null uses default).",
        "sqlite:///... | s3://... | off | null", None, group="advanced",
    ),
    _q(
        "jobs_dir", "Optional directory for Harbor job logs and artifacts (null uses ./jobs).",
        "directory path, or null", None, group="advanced",
    ),
    _q(
        "scouts",
        "Run one quick attempt per scout model each harden round before full evaluation; "
        "defaults to one attempt by each target model when harden_rounds is above 0.",
        "list of model names or [alias=]harness:model[?k=v] specs, 'auto', or 'none'",
        "auto",
        group="advanced",
        value_type="list",
    ),
    _q(
        "agent_limits",
        "Optional per-agent or per-model concurrency caps (e.g. ['claude-code=2']).",
        "list of agent[:model]=N strings",
        [], group="advanced", value_type="list",
    ),
)

_QUESTION_BY_ID: dict[str, QuestionSpec] = {q.id: q for q in QUESTION_SPECS}


def _has_triage_agent(detected: DetectedEnvironment) -> bool:
    backend = detected.backend.name
    return any(
        h.credentials_present and (h.backends == "any" or backend in DOCKER_BACKENDS)
        for h in detected.harnesses
    )


def _effective_prompt_harden(has_triage: bool, harden_rounds: Any) -> int:
    if isinstance(harden_rounds, int) and not isinstance(harden_rounds, bool):
        return harden_rounds
    return policy.MAX_HARDEN_ROUNDS if has_triage else 0


def _recommended_value(
    spec: QuestionSpec, *, has_triage: bool, mode: str = "benchmark", harden_rounds: Any = None
) -> Any:
    if spec.id == "out" and mode == "factory":
        return DEFAULT_FACTORY_OUT
    if spec.id == "harden_rounds":
        return policy.MAX_HARDEN_ROUNDS if has_triage else 0
    if spec.id == "scouts":
        return "auto" if _effective_prompt_harden(has_triage, harden_rounds) > 0 else []
    return spec.recommended


def _question_dict(spec: QuestionSpec, *, has_triage: bool) -> dict[str, Any]:
    doc = spec.to_dict()
    doc["recommended"] = _recommended_value(spec, has_triage=has_triage)
    return doc


def build_questions(detected: DetectedEnvironment | None = None) -> dict[str, Any]:
    """Return the full questions payload including detected backend and harnesses."""
    env_info = detect_environment() if detected is None else detected
    has_triage = _has_triage_agent(env_info)
    return {
        "ok": True,
        "run_file_default": RUNFILE_NAME,
        "detected": env_info.to_dict(),
        "questions": [_question_dict(q, has_triage=has_triage) for q in QUESTION_SPECS],
        "next_command": "touchstone init --answers - --json",
    }


def _issue(
    issues: list[AnswerIssue], field_id: str, message: str, fix: str, *, allowed: Any = None
) -> None:
    spec = _QUESTION_BY_ID.get(field_id)
    eff_allowed = spec.allowed if allowed is None and spec is not None else allowed
    issues.append(AnswerIssue(id=field_id, message=message, allowed=eff_allowed, fix=fix))


def _checked(
    raw: Mapping[str, Any],
    key: str,
    reader: Callable[[Mapping[str, Any], str], Any],
    issues: list[AnswerIssue],
    fix: str,
    default: Any = None,
) -> Any:
    if raw.get(key) in (None, ""):
        return default
    try:
        return reader(raw, key)
    except ValueError as exc:
        _issue(issues, key, str(exc), fix)
        return default


def _check_nested_secrets(key: str, val: Any, issues: list[AnswerIssue]) -> None:
    try:
        reject_secret_keys(val, prefix=key)
    except ValueError as exc:
        _issue(
            issues, key, str(exc),
            "Remove any secret or token keys and use environment variables instead.",
            allowed="never store secrets in files",
        )


def _check_secret_and_unknown_keys(raw: Mapping[str, Any], issues: list[AnswerIssue]) -> None:
    for raw_key, val in raw.items():
        key = str(raw_key)
        if is_secret_key(key):
            _issue(
                issues, key, f"Credential key {key!r} cannot be stored in answers or run files.",
                "Remove this key and export credentials in your environment instead.",
                allowed="never store secrets in files",
            )
            continue
        if key not in _QUESTION_BY_ID:
            _issue(
                issues, key, f"Unknown answer key {key!r}.",
                f"Remove {key!r} or use a known question id.", allowed=sorted(_QUESTION_BY_ID),
            )
            continue
        _check_nested_secrets(key, val, issues)


def _read_overrides(raw: Mapping[str, Any], issues: list[AnswerIssue]) -> dict[str, str]:
    val = raw.get("harness_overrides")
    if val in (None, ""):
        return {}
    if not isinstance(val, Mapping):
        _issue(
            issues, "harness_overrides",
            "harness_overrides must be a mapping of alias/role to harness name.",
            "Pass a JSON object such as {'a': 'terminus-2'} or omit harness_overrides.",
        )
        return {}
    out: dict[str, str] = {}
    for k, v in val.items():
        if not isinstance(v, str) or not v.strip():
            _issue(
                issues, "harness_overrides",
                f"Harness override for {k!r} must be a non-empty string.",
                f"Set harness_overrides[{k!r}] to a harness name like 'terminus-2'.",
            )
        else:
            out[str(k).strip()] = v.strip()
    return out


def _unpack_model_mapping(
    item: Mapping[str, Any],
) -> tuple[str | None, str, str | None, dict[str, Any]]:
    model = str(item.get("model") or "").strip()
    harness = str(item.get("harness") or item.get("agent") or "").strip() or None
    alias = str(item.get("alias") or "").strip() or None
    raw_kw = item.get("kwargs")
    if raw_kw is not None and not isinstance(raw_kw, Mapping):
        raise ValueError("Model entry 'kwargs' must be an object.")
    if not model and not harness:
        raise ValueError("Model entry requires 'model' (or 'harness').")
    return alias, model or str(harness), harness, dict(raw_kw or {})


def _unpack_model_item(item: Any) -> tuple[str | None, str, str | None, dict[str, Any]]:
    if isinstance(item, Mapping):
        return _unpack_model_mapping(item)
    if not isinstance(item, str) or not item.strip():
        raise ValueError("Model entry must be a non-empty string or object.")
    head, kwargs = _split_target_query(item)
    if "=" not in head:
        return None, head, None, kwargs
    alias, rest = (part.strip() for part in head.split("=", 1))
    if not alias or not rest:
        raise ValueError(f"Invalid model spec {item!r}.")
    return alias, rest, None, kwargs


def _build_target_spec(alias: str | None, resolved: ResolvedModel) -> TargetSpec:
    spec_str = f"{alias}={resolved.agent}" if alias else resolved.agent
    if resolved.model:
        spec_str = f"{spec_str}:{resolved.model}"
    parsed = parse_target(spec_str)
    return TargetSpec(parsed.alias, parsed.agent, parsed.model, dict(resolved.kwargs))


def _resolve_one_target(
    item: Any,
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[TargetSpec, ResolvedModel]:
    alias, raw_model, inline_harness, kwargs = _unpack_model_item(item)
    alias_ov = overrides.get(alias) if alias else None
    override = inline_harness or alias_ov or overrides.get(raw_model)
    resolved = choose_harness_for_model(
        raw_model, detected, override_harness=override, kwargs=kwargs or None,
        environ=environ, home=home, which=which,
    )
    return _build_target_spec(alias, resolved), resolved


def _choice_dict(role: str, alias: str | None, res: ResolvedModel) -> dict[str, Any]:
    return {
        "role": role,
        "alias": alias,
        "harness": res.agent,
        "model": res.model,
        "reason": res.reason,
        "account": res.account,
    }


def _resolve_model_list(
    raw: Mapping[str, Any],
    key: str,
    role: str,
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    issues: list[AnswerIssue],
    *,
    required: bool,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[tuple[TargetSpec, ...], list[dict[str, Any]]]:
    items = raw.get(key)
    if items in (None, "", []) and not required:
        return (), []
    if isinstance(items, str):
        items = [s.strip() for s in items.split(",") if s.strip()]
    if not isinstance(items, list) or (required and not items):
        _issue(
            issues, key,
            f"At least one {role} model is required." if required else f"{key} must be a list.",
            f"Set {key} to a list of models, e.g. ['claude-opus-5-5', 'gpt-6.2-astra'].",
        )
        return (), []
    return _resolve_model_entries(
        items, key, role, overrides, detected, issues, environ=environ, home=home, which=which
    )


def _resolve_model_entries(
    items: Sequence[Any],
    key: str,
    role: str,
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    issues: list[AnswerIssue],
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[tuple[TargetSpec, ...], list[dict[str, Any]]]:
    specs: list[TargetSpec] = []
    choices: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(items):
        try:
            spec, resolved = _resolve_one_target(
                item, overrides, detected, environ=environ, home=home, which=which
            )
        except ValueError as exc:
            _issue(
                issues, key, f"{key}[{idx}]: {exc}",
                "Use a model with credentials present, or set an explicit harness override.",
            )
            continue
        if spec.alias in seen:
            _issue(
                issues, key, f"Duplicate {role} alias {spec.alias!r}.",
                f"Give each {role} a distinct alias (for example a=..., b=...).",
            )
            continue
        seen.add(spec.alias)
        specs.append(spec)
        choices.append(_choice_dict(role, spec.alias, resolved))
    return tuple(specs), choices


def _resolve_agent_limits(
    raw: Mapping[str, Any], issues: list[AnswerIssue]
) -> tuple[AgentLimit, ...]:
    val = raw.get("agent_limits")
    if val in (None, "", []):
        return ()
    if isinstance(val, str):
        val = [s.strip() for s in val.split(",") if s.strip()]
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        _issue(
            issues, "agent_limits", "agent_limits must be a list of agent[:model]=N strings.",
            "Set agent_limits to e.g. ['claude-code=2'] or [].",
        )
        return ()
    try:
        return parse_agent_limits(val)
    except ValueError as exc:
        _issue(issues, "agent_limits", str(exc), "Use agent[:model]=N with N >= 1.")
        return ()


def _has_dockerfile(env_dir: Path) -> bool:
    return (env_dir / "Dockerfile").is_file() or (env_dir / "environment" / "Dockerfile").is_file()


def _validate_pack_env(pack_path: Path, env_path: Path | None, issues: list[AnswerIssue]) -> None:
    try:
        loaded = load_pack(pack_path)
    except ValueError as exc:
        _issue(issues, "pack", str(exc), "Set pack to an existing pack directory or null.")
        return
    has_pack_env = loaded.environment is not None and (loaded.environment / "Dockerfile").is_file()
    if env_path is None and not has_pack_env:
        _issue(
            issues, "env", f"No env given and pack {pack_path} has no environment/Dockerfile.",
            "Provide env or use a pack that includes environment/Dockerfile.",
        )


def _validate_env_and_pack(
    env_path: Path | None, pack_path: Path | None, issues: list[AnswerIssue]
) -> None:
    if env_path is not None and not (env_path.is_dir() and _has_dockerfile(env_path)):
        _issue(
            issues, "env", f"Environment directory {env_path} does not exist or has no Dockerfile.",
            "Set env to a directory containing a Dockerfile (or environment/Dockerfile).",
        )
    if pack_path is not None:
        _validate_pack_env(pack_path, env_path, issues)
    elif env_path is None:
        _issue(
            issues, "env",
            "An environment directory (env), a pack with environment/, or from_tasks is required.",
            "Set env to a directory containing a Dockerfile, or set from_tasks.",
        )


def _validate_from_tasks_dirs(
    from_tasks: tuple[Path, ...],
    env_path: Path | None,
    survey_path: Path | None,
    src_path: Path | None,
    issues: list[AnswerIssue],
) -> None:
    if env_path is not None:
        _issue(
            issues, "from_tasks", "Cannot set both from_tasks and env.", "Omit env or from_tasks."
        )
    if survey_path is not None:
        _issue(
            issues,
            "survey_file",
            "Cannot combine from_tasks with survey_file.",
            "Omit survey_file.",
        )
    if src_path is not None:
        _issue(issues, "src", "Cannot combine from_tasks with src.", "Omit src.")
    missing = [p for p in from_tasks if not p.is_dir()]
    if missing:
        _issue(
            issues, "from_tasks", f"from_tasks directory not found: {missing[0]}.",
            "Point from_tasks to existing Harbor task or dataset directories.",
        )
    elif not discover_source_tasks(from_tasks):
        _issue(
            issues, "from_tasks", "No Harbor tasks (containing task.toml) found under from_tasks.",
            "Point from_tasks to directories containing Harbor tasks.",
        )


def _read_path_list(
    raw: Mapping[str, Any], key: str, issues: list[AnswerIssue]
) -> tuple[Path, ...]:
    val = raw.get(key)
    if val in (None, "", []):
        return ()
    if isinstance(val, str):
        val = [s.strip() for s in val.split(",") if s.strip()]
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        _issue(
            issues, key, f"{key} must be a list of directory paths.",
            f"Pass a list of paths for {key}.",
        )
        return ()
    return tuple(Path(x.strip()) for x in val)


def _opt_path_ans(raw: Mapping[str, Any], key: str, issues: list[AnswerIssue]) -> Path | None:
    val = _checked(raw, key, opt_str, issues, f"Set {key} to a path or null.")
    return Path(val) if val else None


def _resolve_sources(
    raw: Mapping[str, Any], issues: list[AnswerIssue]
) -> tuple[Path | None, tuple[Path, ...], Path | None, Path | None, Path | None]:
    env_path = _opt_path_ans(raw, "env", issues)
    from_tasks = _read_path_list(raw, "from_tasks", issues)
    pack_path = _opt_path_ans(raw, "pack", issues)
    survey_path = _opt_path_ans(raw, "survey_file", issues)
    src_path = _opt_path_ans(raw, "src", issues)
    if from_tasks:
        _validate_from_tasks_dirs(from_tasks, env_path, survey_path, src_path, issues)
    else:
        _validate_env_and_pack(env_path, pack_path, issues)
    return env_path, from_tasks, pack_path, survey_path, src_path


def _normalize_band_list(raw: Mapping[str, Any], issues: list[AnswerIssue]) -> tuple[str, ...]:
    raw_bands = raw.get("bands")
    if raw_bands in (None, ""):
        return tuple(DEFAULT_BENCHMARK_BANDS)
    if isinstance(raw_bands, str):
        raw_bands = [s.strip() for s in raw_bands.split(",") if s.strip()]
    if isinstance(raw_bands, list) and raw_bands and all(
        isinstance(b, str) and b.strip() for b in raw_bands
    ):
        return tuple(b.strip() for b in raw_bands)
    _issue(
        issues, "bands", "bands must be a non-empty list of MIN-MAX or ALIAS=MIN-MAX strings.",
        "Set bands to e.g. ['0.0-0.34'].",
    )
    return ()


def _parse_band_list(
    bands: tuple[str, ...], aliases: set[str], issues: list[AnswerIssue]
) -> Condition | None:
    if not bands or not aliases:
        return None
    parsed = []
    for raw_b in bands:
        try:
            parsed.append(parse_band(raw_b, aliases))
        except ValueError as exc:
            _issue(issues, "bands", str(exc), "Use MIN-MAX or ALIAS=MIN-MAX with known aliases.")
    return Condition.from_bands(parsed, aliases) if len(parsed) == len(bands) else None


def _resolve_benchmark_goal(
    raw: Mapping[str, Any], aliases: set[str], issues: list[AnswerIssue]
) -> _GoalResult:
    count = _checked(
        raw, "count", lambda d, k: opt_int(d, k, min_val=1), issues,
        "Set count to an integer >= 1.", DEFAULT_BENCHMARK_COUNT,
    )
    if raw.get("max_kept") not in (None, ""):
        _issue(
            issues, "max_kept", "max_kept is only valid in factory mode.",
            "Use count for benchmark mode and omit max_kept.",
        )
    bands = _normalize_band_list(raw, issues)
    return "benchmark", count, bands, None, _parse_band_list(bands, aliases, issues)


def _resolve_factory_goal(
    raw: Mapping[str, Any], aliases: set[str], issues: list[AnswerIssue]
) -> _GoalResult:
    if raw.get("count") not in (None, ""):
        _issue(
            issues, "count", "count is only valid in benchmark mode.",
            "Use max_kept in factory mode and omit count.",
        )
    when = _checked(raw, "when", opt_str, issues, "Set when to a condition expression.") or (
        DEFAULT_FACTORY_WHEN
    )
    if not aliases:
        return "factory", None, (), when, None
    try:
        cond = Condition.parse(when, aliases)
    except ValueError as exc:
        _issue(
            issues, "when", str(exc),
            f"Write a valid condition for {sorted(aliases)}, e.g. {DEFAULT_FACTORY_WHEN!r}.",
        )
        return "factory", None, (), when, None
    return "factory", None, (), when, cond


def _resolve_mode_and_goal(
    raw: Mapping[str, Any], targets: tuple[TargetSpec, ...], issues: list[AnswerIssue]
) -> _GoalResult:
    raw_mode = raw.get("mode", "benchmark")
    if not isinstance(raw_mode, str) or raw_mode.strip() not in {"benchmark", "factory"}:
        _issue(
            issues, "mode", f"Invalid mode {raw_mode!r}.", "Set mode to 'benchmark' or 'factory'."
        )
        mode: Literal["benchmark", "factory"] = "benchmark"
    else:
        mode = "benchmark" if raw_mode.strip() == "benchmark" else "factory"
    aliases = {t.alias for t in targets}
    return (
        _resolve_benchmark_goal(raw, aliases, issues)
        if mode == "benchmark"
        else _resolve_factory_goal(raw, aliases, issues)
    )


def _is_auto(val: Any) -> bool:
    return val in (None, "") or (isinstance(val, str) and val.strip().lower() == "auto")


def _is_none(val: Any) -> bool:
    return val is False or (isinstance(val, str) and val.strip().lower() == "none")


def _resolve_explicit_role(
    role: Literal["author", "triage"],
    val: Any,
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    issues: list[AnswerIssue],
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    try:
        _, raw_model, inline, kwargs = _unpack_model_item(val)
        override = inline or overrides.get(role) or overrides.get(raw_model)
        res = choose_harness_for_model(
            raw_model, detected, override_harness=override, kwargs=kwargs or None,
            environ=environ, home=home, which=which,
        )
    except ValueError as exc:
        _issue(
            issues, role, str(exc),
            f"Set {role} to a model with credentials present, or set {role} to 'auto'.",
        )
        return None, None, None
    return res.agent, res.model, _choice_dict(role, None, res)


def _can_triage(agent: str | None, model: str | None) -> bool:
    if not agent or agent in {"oracle", "nop"}:
        return False
    try:
        return resolve_triage(agent, model) is not None
    except ValueError:
        return False


def _first_triage_target(targets: Sequence[TargetSpec]) -> tuple[str | None, str | None]:
    for spec in targets:
        if _can_triage(spec.agent, spec.model):
            return spec.agent, spec.model
    return None, None


def _is_scouts_none(val: Any) -> bool:
    if val is False or val == []:
        return True
    if isinstance(val, str):
        return val.strip().lower() == "none"
    return isinstance(val, list) and len(val) == 1 and str(val[0]).strip().lower() == "none"


def _is_scouts_auto(val: Any) -> bool:
    if val in (None, ""):
        return True
    if isinstance(val, str):
        return val.strip().lower() == "auto"
    return isinstance(val, list) and len(val) == 1 and str(val[0]).strip().lower() == "auto"


def _default_target_scouts(
    targets: tuple[TargetSpec, ...],
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[tuple[TargetSpec, ...], list[dict[str, Any]]]:
    choices: list[dict[str, Any]] = []
    for spec in targets:
        acct, _ = describe_account(spec.agent, spec.model, environ=environ, home=home, which=which)
        choices.append(
            {
                "role": "scout",
                "alias": spec.alias,
                "harness": spec.agent,
                "model": spec.model,
                "reason": (
                    "Defaulted scout to target model "
                    "(one attempt per round while harden_rounds > 0)."
                ),
                "account": acct,
            }
        )
    return targets, choices


def _resolve_scouts(
    raw: Mapping[str, Any],
    targets: tuple[TargetSpec, ...],
    harden_rounds: int,
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    issues: list[AnswerIssue],
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[tuple[TargetSpec, ...], list[dict[str, Any]]]:
    val = raw.get("scouts")
    if _is_scouts_none(val):
        return (), []
    if _is_scouts_auto(val):
        if harden_rounds > 0 and targets:
            return _default_target_scouts(targets, environ=environ, home=home, which=which)
        return (), []
    return _resolve_model_list(
        raw, "scouts", "scout", overrides, detected, issues,
        required=False, environ=environ, home=home, which=which,
    )


def _preresolve_explicit_role(
    role: Literal["author", "triage"],
    raw: Mapping[str, Any],
    overrides: Mapping[str, str],
    detected: DetectedEnvironment,
    issues: list[AnswerIssue],
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    val = raw.get(role)
    if _is_auto(val) or _is_none(val):
        return None, None, None
    return _resolve_explicit_role(
        role, val, overrides, detected, issues, environ=environ, home=home, which=which
    )


def _has_auto_triage(
    raw: Mapping[str, Any],
    exp_author: tuple[str | None, str | None],
    exp_triage: tuple[str | None, str | None],
    targets: tuple[TargetSpec, ...],
) -> bool:
    if _is_none(raw.get("triage")):
        return False
    if not _is_auto(raw.get("triage")):
        return _can_triage(*exp_triage)
    return _can_triage(*exp_author) or _first_triage_target(targets)[0] is not None


def _default_harden_rounds(
    raw: Mapping[str, Any],
    exp_author: tuple[str | None, str | None],
    exp_triage: tuple[str | None, str | None],
    targets: tuple[TargetSpec, ...],
) -> int:
    if _is_none(raw.get("author")):
        return 0
    author_ok = bool(targets) if _is_auto(raw.get("author")) else bool(exp_author[0])
    if not author_ok or not _has_auto_triage(raw, exp_author, exp_triage, targets):
        return 0
    return policy.MAX_HARDEN_ROUNDS


def _finalize_role(
    role: Literal["author", "triage"],
    raw: Mapping[str, Any],
    explicit: tuple[str | None, str | None, dict[str, Any] | None],
    *,
    required: bool,
    fallback: tuple[str | None, str | None],
    auto_reason: str,
    missing_msg: str,
    issues: list[AnswerIssue],
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    val = raw.get(role)
    if _is_auto(val):
        if not required or not fallback[0]:
            return None, None, None
        acct, _ = describe_account(
            fallback[0], fallback[1], environ=environ, home=home, which=which
        )
        return fallback[0], fallback[1], {
            "role": role, "alias": None, "harness": fallback[0],
            "model": fallback[1], "reason": auto_reason, "account": acct,
        }
    if _is_none(val):
        if required:
            _issue(issues, role, missing_msg, f"Set {role} to 'auto' or a signed-in model.")
        return None, None, None
    return explicit


def _validate_profile_answer(raw: Mapping[str, Any], issues: list[AnswerIssue]) -> str:
    prof = _checked(raw, "profile", opt_str, issues, "Set profile to a valid profile name.") or (
        DEFAULT_PROFILE
    )
    try:
        return get_profile(prof).spec
    except (OSError, ValueError) as exc:
        _issue(
            issues, "profile", str(exc),
            f"Choose one of {list(profile_names())} or a valid .toml profile path.",
        )
        return DEFAULT_PROFILE


def _effective_detected(
    detected: DetectedEnvironment | None,
    backend_override: str | None,
    *,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
    cwd: Path | None,
) -> DetectedEnvironment:
    if detected is None:
        return detect_environment(
            backend=backend_override, environ=environ, home=home, which=which, cwd=cwd
        )
    if backend_override and detected.backend.name != backend_override:
        return DetectedEnvironment(
            backend=detect_backend(backend=backend_override, environ=environ, cwd=cwd),
            harnesses=detected.harnesses,
        )
    return detected


def _read_gate_settings(
    raw: Mapping[str, Any], issues: list[AnswerIssue], *, default_harden: int = 0
) -> dict[str, Any]:
    keep_on_drop = _checked(
        raw, "keep_on_drop", opt_bool, issues, "Set keep_on_drop to boolean.", False
    )
    failed_dir = _opt_path_ans(raw, "failed_dir", issues)
    if keep_on_drop and failed_dir is not None:
        _issue(
            issues, "failed_dir", "Cannot set both keep_on_drop and failed_dir.",
            "Set keep_on_drop to false or omit failed_dir.",
        )
    return {
        "concurrent": _checked(
            raw, "concurrent", opt_concurrent, issues,
            "Set concurrent >= 1 or 'auto'.", DEFAULT_CONCURRENT,
        ),
        "solver_k": _checked(
            raw, "solver_k", lambda d, k: opt_int(d, k, min_val=1), issues,
            "Set solver_k >= 1.", policy.SOLVER_K,
        ),
        "harden_rounds": _checked(
            raw, "harden_rounds",
            lambda d, k: opt_int(d, k, min_val=0, max_val=policy.MAX_HARDEN_ROUNDS), issues,
            f"Set harden_rounds to 0..{policy.MAX_HARDEN_ROUNDS}.", default_harden,
        ),
        "max_tasks": _checked(
            raw, "max_tasks", lambda d, k: opt_int(d, k, min_val=1), issues, "Set max_tasks >= 1."
        ),
        "max_minutes": _checked(
            raw, "max_minutes", lambda d, k: opt_float(d, k, min_val=0.0, strict=True), issues,
            "Set max_minutes > 0.",
        ),
        "author_concurrency": _checked(
            raw, "author_concurrency", lambda d, k: opt_int(d, k, min_val=1), issues,
            "Set author_concurrency >= 1.",
        ),
        "author_timeout": _checked(
            raw, "author_timeout", lambda d, k: opt_float(d, k, min_val=0.0, strict=True), issues,
            "Set author_timeout > 0.",
        ),
        "fast_kill_sec": _checked(
            raw, "fast_kill_sec", lambda d, k: opt_float(d, k, min_val=0.0), issues,
            "Set fast_kill_sec >= 0.",
        ),
        "probe_first": _checked(
            raw, "probe_first", opt_bool, issues, "Set probe_first to boolean.", False
        ),
        "short_circuit": _checked(
            raw, "short_circuit", opt_bool, issues, "Set short_circuit to boolean.", False
        ),
        "require_zero_audit": _checked(
            raw, "require_zero_audit", lambda d, k: opt_bool(d, k, default=True), issues,
            "Set require_zero_audit to boolean.", True,
        ),
        "keep_on_drop": keep_on_drop,
        "failed_dir": failed_dir,
    }


def _finalize_plan(
    plan: RunPlan,
    choices: list[dict[str, Any]],
    issues: list[AnswerIssue],
) -> tuple[RunPlan | None, list[dict[str, Any]], list[AnswerIssue]]:
    try:
        validate_engine_options(plan.engine_options())
    except ValueError as exc:
        field_id = "from_tasks" if plan.from_tasks else "out"
        _issue(issues, field_id, str(exc), "Adjust conflicting paths.")
        return None, choices, issues
    return plan, choices, []


def _resolve_author_and_triage(
    raw: Mapping[str, Any],
    *,
    exp_author: tuple[str | None, str | None, dict[str, Any] | None],
    exp_triage: tuple[str | None, str | None, dict[str, Any] | None],
    from_tasks: tuple[Path, ...],
    targets: tuple[TargetSpec, ...],
    scouts: tuple[TargetSpec, ...],
    cond: Condition | None,
    gate: Mapping[str, Any],
    issues: list[AnswerIssue],
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> tuple[str | None, str | None, str | None, str | None, list[dict[str, Any]]]:
    first_pair = (targets[0].agent, targets[0].model) if targets else (None, None)
    author_reason = f"Reused target '{targets[0].alias}' as default author." if targets else ""
    author_agent, author_model, author_choice = _finalize_role(
        "author", raw, exp_author, required=(not from_tasks) or gate["harden_rounds"] > 0,
        fallback=first_pair, auto_reason=author_reason,
        missing_msg="Author model is required when authoring new tasks or when harden_rounds > 0.",
        issues=issues, environ=environ, home=home, which=which,
    )
    zero_needed = bool(
        gate["require_zero_audit"] and cond and cond.zero_pass_targets(gate["solver_k"])
    )
    triage_fallback = (
        (author_agent, author_model)
        if _can_triage(author_agent, author_model)
        else _first_triage_target(targets)
    )
    triage_required = gate["harden_rounds"] > 0 or zero_needed or bool(scouts)
    triage_agent, triage_model, triage_choice = _finalize_role(
        "triage", raw, exp_triage, required=triage_required,
        fallback=triage_fallback,
        auto_reason="Auto-enabled triage because 0/k audit, hardening, or scouting requires it.",
        missing_msg=(
            "Triage is required when the keep rule can accept 0/k passes, "
            "harden_rounds > 0, or scouts are set."
        ),
        issues=issues, environ=environ, home=home, which=which,
    )
    extra = [c for c in (author_choice, triage_choice) if c is not None]
    return author_agent, author_model, triage_agent, triage_model, extra


def resolve_answers(
    raw: Mapping[str, Any],
    *,
    detected: DetectedEnvironment | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    which: WhichFn | None = None,
    cwd: Path | None = None,
) -> tuple[RunPlan | None, list[dict[str, Any]], list[AnswerIssue]]:
    """Validate all answers together and return ``(plan, harness_choices, issues)``."""
    issues: list[AnswerIssue] = []
    if not isinstance(raw, Mapping):
        _issue(issues, "answers", "Answers must be a JSON object or TOML table.", "Pass a mapping.")
        return None, [], issues
    _check_secret_and_unknown_keys(raw, issues)

    backend_override = _checked(raw, "backend", opt_str, issues, "Set backend to a string or null.")
    env_info = _effective_detected(
        detected, backend_override, environ=environ, home=home, which=which, cwd=cwd
    )
    overrides = _read_overrides(raw, issues)
    env_path, from_tasks, pack_path, survey_path, src_path = _resolve_sources(raw, issues)
    targets, choices = _resolve_model_list(
        raw, "targets", "target", overrides, env_info, issues,
        required=True, environ=environ, home=home, which=which,
    )
    exp_author = _preresolve_explicit_role(
        "author", raw, overrides, env_info, issues, environ=environ, home=home, which=which
    )
    exp_triage = _preresolve_explicit_role(
        "triage", raw, overrides, env_info, issues, environ=environ, home=home, which=which
    )
    default_harden = _default_harden_rounds(
        raw, (exp_author[0], exp_author[1]), (exp_triage[0], exp_triage[1]), targets
    )
    agent_limits = _resolve_agent_limits(raw, issues)
    mode, count, bands, when, cond = _resolve_mode_and_goal(raw, targets, issues)
    gate = _read_gate_settings(raw, issues, default_harden=default_harden)
    scouts, scout_choices = _resolve_scouts(
        raw, targets, gate["harden_rounds"], overrides, env_info, issues,
        environ=environ, home=home, which=which,
    )
    choices.extend(scout_choices)
    max_kept = (
        _checked(
            raw, "max_kept", lambda d, k: opt_int(d, k, min_val=1), issues, "Set max_kept >= 1."
        )
        if mode == "factory"
        else None
    )
    profile = _validate_profile_answer(raw, issues)
    out_default = DEFAULT_BENCHMARK_OUT if mode == "benchmark" else DEFAULT_FACTORY_OUT
    out_str = _checked(raw, "out", opt_str, issues, "Set out to a directory path.") or out_default
    ledger = _checked(raw, "ledger", opt_str, issues, "Set ledger to a URL, 'off', or null.")
    jobs_dir = _opt_path_ans(raw, "jobs_dir", issues)

    a_agent, a_model, t_agent, t_model, role_choices = _resolve_author_and_triage(
        raw, exp_author=exp_author, exp_triage=exp_triage, from_tasks=from_tasks, targets=targets,
        scouts=scouts, cond=cond, gate=gate, issues=issues,
        environ=environ, home=home, which=which,
    )
    choices.extend(role_choices)
    if issues:
        return None, choices, issues

    plan = RunPlan(
        mode=mode, out=Path(out_str), targets=targets, scouts=scouts, agent_limits=agent_limits,
        env=env_path, from_tasks=from_tasks, pack=pack_path, survey_file=survey_path,
        src=src_path, profile=profile, count=count if mode == "benchmark" else None,
        bands=bands if mode == "benchmark" else (), when=when if mode == "factory" else None,
        author_agent=a_agent, author_model=a_model, triage_agent=t_agent, triage_model=t_model,
        max_kept=max_kept, backend=backend_override, ledger=ledger, jobs_dir=jobs_dir, **gate,
    )
    return _finalize_plan(plan, choices, issues)


def _parse_answers_text(text: str, source: str) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Answers input ({source}) is empty.")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            parsed = tomllib.loads(cleaned)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(
                f"Answers input ({source}) is neither valid JSON nor TOML: {exc}"
            ) from None
    if not isinstance(parsed, dict):
        raise ValueError(f"Answers input ({source}) must be a JSON object or TOML table.")
    return parsed


def _stdin_is_tty() -> bool:
    return bool(sys.stdin.isatty())


def _load_answers_source(answers_arg: str) -> dict[str, Any]:
    if answers_arg == "-":
        if _stdin_is_tty():
            raise ValueError(
                "No answers piped on stdin ('-' requires piped input, not an interactive terminal)."
                " Pipe JSON/TOML to stdin or pass a file path."
            )
        return _parse_answers_text(sys.stdin.read(), "stdin")
    path = Path(answers_arg)
    if not path.is_file():
        raise FileNotFoundError(f"Answers file not found: {path}")
    return _parse_answers_text(path.read_text(encoding="utf-8"), str(path))


def _is_interactive_terminal() -> bool:
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def _try_cast(text: str, cast: Callable[[str], Any]) -> Any:
    try:
        return cast(text)
    except ValueError:
        return text


def _parse_terminal_bool(text: str) -> Any:
    low = text.lower()
    if low in {"y", "yes", "true", "1"}:
        return True
    return False if low in {"n", "no", "false", "0"} else text


def _parse_terminal_map(text: str) -> Any:
    if text.startswith("{"):
        return _try_cast(text, json.loads)
    pairs: dict[str, str] = {}
    for seg in text.split(","):
        if not seg.strip():
            continue
        if "=" not in seg:
            return text
        k, v = seg.split("=", 1)
        pairs[k.strip()] = v.strip()
    return pairs


_TERMINAL_PARSERS: dict[str, Callable[[str], Any]] = {
    "list": lambda t: [s.strip() for s in t.split(",") if s.strip()],
    "int": lambda t: _try_cast(t, int),
    "float": lambda t: _try_cast(t, float),
    "bool": _parse_terminal_bool,
    "map": _parse_terminal_map,
    "str": lambda t: t,
}


def _format_default(
    spec: QuestionSpec, mode: str, *, has_triage: bool = True, harden_rounds: Any = None
) -> str:
    rec = _recommended_value(
        spec, has_triage=has_triage, mode=mode, harden_rounds=harden_rounds
    )
    if rec in (None, [], {}):
        return "none"
    if isinstance(rec, bool):
        return "yes" if rec else "no"
    if isinstance(rec, list):
        return ", ".join(str(x) for x in rec)
    return str(rec)


def _prompt_group(
    specs: Sequence[QuestionSpec],
    answers: dict[str, Any],
    prompt_fn: Callable[[str], str],
    *,
    has_triage: bool = True,
) -> None:
    for spec in specs:
        mode = str(answers.get("mode") or "benchmark")
        if spec.only_for is not None and spec.only_for != mode:
            continue
        default_str = _format_default(
            spec, mode, has_triage=has_triage, harden_rounds=answers.get("harden_rounds")
        )
        raw_line = prompt_fn(f"{spec.question} [{default_str}]: ").strip()
        if raw_line:
            answers[spec.id] = _TERMINAL_PARSERS[spec.value_type](raw_line)


def collect_terminal_answers(
    detected: DetectedEnvironment, *, prompt_fn: Callable[[str], str] | None = None
) -> dict[str, Any]:
    """Prompt a terminal user using the same question specs and return an answers dict."""
    ask = input if prompt_fn is None else prompt_fn
    b = detected.backend
    size = f" ({b.size})" if b.size else ""
    ready = [h.name for h in detected.harnesses if h.credentials_present]
    has_triage = _has_triage_agent(detected)
    sys.stderr.write(
        f"Detected backend: {b.name}{size}\n"
        f"Ready harnesses: {', '.join(ready) if ready else 'none'}\n"
    )
    sys.stderr.flush()
    answers: dict[str, Any] = {}
    core_specs = [q for q in QUESTION_SPECS if q.group == "core"]
    adv_specs = [q for q in QUESTION_SPECS if q.group == "advanced"]
    _prompt_group(core_specs, answers, ask, has_triage=has_triage)
    if ask("Configure advanced options? [y/N]: ").strip().lower() in {"y", "yes"}:
        _prompt_group(adv_specs, answers, ask, has_triage=has_triage)
    return answers


def _harness_status_label(entry: Mapping[str, Any]) -> str:
    if entry["credentials_present"]:
        return "ready"
    return "installed" if entry["installed"] else "absent"


def _harness_plain_line(entry: Mapping[str, Any]) -> str:
    label = _harness_status_label(entry)
    detail = " ".join(p for p in (entry.get("missing"), entry.get("setup_step")) if p)
    suffix = f" ({detail})" if detail else ""
    return f"  - {entry['name']}: {label}{suffix}\n"


def _print_questions_plain(payload: Mapping[str, Any]) -> None:
    det = payload["detected"]
    b = det["backend"]
    sys.stdout.write(f"Backend: {b['name']} ({b['size'] or b['detail']})\nHarnesses:\n")
    for h in det["harnesses"]:
        sys.stdout.write(_harness_plain_line(h))
    sys.stdout.write("\nQuestions (ask person first):\n")
    for q in payload["questions"]:
        tag = "ask_person" if q["ask_person"] else "default_ok"
        sys.stdout.write(f"  - {q['id']} [{tag}] (default: {q['recommended']}): {q['question']}\n")
    sys.stdout.write(f"\nNext: {payload['next_command']}\n")
    sys.stdout.flush()


def _print_written_plain(
    out_path: Path, choices: Sequence[Mapping[str, Any]], next_command: str
) -> None:
    sys.stdout.write(f"Wrote {out_path}\n")
    for ch in choices:
        label = f"{ch['role']} ({ch['alias']})" if ch.get("alias") else str(ch["role"])
        model = f":{ch['model']}" if ch.get("model") else ""
        sys.stdout.write(f"  - {label}: {ch['harness']}{model} - {ch['reason']}\n")
    sys.stdout.write(f"Next: {next_command}\n")
    sys.stdout.flush()


def _obtain_answers(
    answers: str | None, detected: DetectedEnvironment, *, as_json: bool
) -> dict[str, Any]:
    if answers is not None:
        try:
            return _load_answers_source(answers)
        except (OSError, ValueError) as exc:
            _out.fail(
                "invalid_answers", str(exc), "touchstone init --questions --json",
                1, as_json=as_json,
            )
    if as_json or not _is_interactive_terminal():
        _out.fail(
            "no_tty",
            "Interactive setup requires a terminal; use --questions and --answers instead.",
            "touchstone init --questions --json", 2, as_json=as_json,
        )
    try:
        return collect_terminal_answers(detected)
    except (EOFError, KeyboardInterrupt):
        _out.fail(
            "interrupted",
            "Setup cancelled before completion.",
            "touchstone init",
            1,
            as_json=False,
        )


def _emit_init_result(
    plan: RunPlan, out_path: Path, choices: Sequence[Mapping[str, Any]], *, as_json: bool
) -> None:
    try:
        written = write_run_file(plan, out_path)
    except OSError as exc:
        _out.fail(
            "write_error",
            f"Could not write run file {out_path}: {exc}",
            f"touchstone init --answers - -o {RUNFILE_NAME} --json",
            1,
            as_json=as_json,
        )
    next_cmd = f"touchstone run {written} --dry-run --json"
    if as_json:
        try:
            plan_doc = plan.plan_summary(run_file=written)
        except (OSError, ValueError) as exc:
            _out.fail(
                "config_error", str(exc), "touchstone check --json", 1, as_json=True
            )
        _out.emit(
            {
                "ok": True,
                "run_file": str(written),
                "harness_choices": list(choices),
                "plan": plan_doc,
                "next_command": next_cmd,
            }
        )
    else:
        _print_written_plain(written, choices, next_cmd)


def _detect_or_fail(*, as_json: bool) -> DetectedEnvironment:
    try:
        return detect_environment()
    except (OSError, ValueError) as exc:
        _out.fail("config_error", str(exc), "touchstone check --json", 1, as_json=as_json)


@app.command(short_help="Inspect detected setup, answer questions, and write touchstone-run.toml.")
def init(
    questions: Annotated[
        bool,
        Option("--questions", help="Print detected setup and setup questions (pair with --json)."),
    ] = False,
    answers: Annotated[
        str | None,
        Option("--answers", metavar="FILE|-", help="Validate answers from FILE or '-' (stdin)."),
    ] = None,
    out: Annotated[
        Path,
        Option("-o", "--out", help="Path to write touchstone-run.toml."),
    ] = Path(RUNFILE_NAME),
    as_json: Annotated[
        bool,
        Option("--json", help="Emit one JSON object to stdout; logs go to stderr."),
    ] = False,
) -> None:
    """Create a validated touchstone-run.toml from JSON answers or terminal prompts."""
    if questions and answers is not None:
        _out.fail(
            "validation_error", "Pass either --questions or --answers, not both.",
            "touchstone init --questions --json", 1, as_json=as_json,
        )
    detected = _detect_or_fail(as_json=as_json)
    if questions:
        payload = build_questions(detected)
        if as_json:
            _out.emit(payload)
        else:
            _print_questions_plain(payload)
        return

    raw_answers = _obtain_answers(answers, detected, as_json=as_json)
    plan, choices, issues = resolve_answers(raw_answers, detected=detected)
    if issues or plan is None:
        _out.fail(
            "invalid_answers",
            f"Found {len(issues)} setup issue(s); fix all reported fields and retry.",
            "touchstone init --questions --json", 1,
            as_json=as_json, details=[i.to_dict() for i in issues],
        )
    _emit_init_result(plan, out, choices, as_json=as_json)
