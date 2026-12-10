"""Shared run file (`touchstone-run.toml`) schema, loader, writer, and plan summary."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import toml
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig

from . import policy
from .agents import agent_config, resolve_triage, validate_agent_options, validate_timeout_sec
from .agents.harnesses import WhichFn, describe_account
from .backends import resolve_backend_name
from .capacity import (
    DEFAULT_CONCURRENT,
    AgentLimit,
    ConcurrentSpec,
    parse_agent_limits,
    validate_agent_limits,
    validate_concurrent_option,
)
from .conditions import (
    Band,
    Condition,
    TargetSpec,
    parse_band,
    parse_target,
)
from .harden import validate_harden_rounds
from .modes.engine import EngineOptions
from .profiles import DEFAULT_PROFILE, get_profile
from .scout import validate_scout_options
from .settings import load_settings

RUNFILE_NAME = "touchstone-run.toml"
RUNFILE_VERSION = 1

_SECRET_KEY_PARTS = (
    "api_key",
    "secret",
    "password",
    "passwd",
    "token",
    "auth_json",
    "credential",
)
_TOP_KEYS = frozenset(
    {
        "version",
        "mode",
        "env",
        "out",
        "from_tasks",
        "pack",
        "survey_file",
        "src",
        "profile",
        "concurrent",
        "agent_limits",
        "count",
        "bands",
        "condition",
        "author",
        "targets",
        "scouts",
        "triage",
        "limits",
        "gate",
        "runtime",
    }
)
_SECTION_KEYS: dict[str, frozenset[str]] = {
    "author": frozenset({"agent", "model", "timeout_sec", "concurrency"}),
    "target": frozenset({"alias", "agent", "model", "kwargs"}),
    "triage": frozenset({"agent", "model", "require_zero_audit"}),
    "limits": frozenset({"max_tasks", "max_kept", "max_minutes"}),
    "gate": frozenset(
        {
            "solver_k",
            "harden_rounds",
            "probe_first",
            "short_circuit",
            "fast_kill_sec",
            "attempts",
            "stress",
            "min_mutants",
            "max_words",
            "keep_on_drop",
            "failed_dir",
        }
    ),
    "runtime": frozenset({"backend", "env_type", "ledger", "jobs_dir", "quiet"}),
}


def is_secret_key(key: str) -> bool:
    """Return True when a config/answer key name looks like a credential or secret."""
    lowered = key.strip().lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def _check_secret_entry(key: str, value: Any, prefix: str) -> None:
    full = f"{prefix}.{key}" if prefix else key
    if is_secret_key(key):
        raise ValueError(
            f"Credential key {full!r} is not allowed in a run file; "
            "set credentials in your environment instead."
        )
    reject_secret_keys(value, prefix=full)


def reject_secret_keys(data: Any, *, prefix: str = "") -> None:
    """Recursively reject credential-like keys so secrets are never stored in files."""
    if isinstance(data, list):
        for idx, item in enumerate(data):
            reject_secret_keys(item, prefix=f"{prefix}[{idx}]")
    elif isinstance(data, Mapping):
        for raw_key, value in data.items():
            _check_secret_entry(str(raw_key), value, prefix)


def _check_keys(table: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(f"Unknown key(s) in {label}: {joined}.")


def _table(data: Mapping[str, Any], key: str) -> dict[str, Any]:
    raw = data.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{key}] must be a TOML table.")
    _check_keys(raw, _SECTION_KEYS[key], f"[{key}]")
    return dict(raw)


def opt_str(data: Mapping[str, Any], key: str, label: str = "") -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        loc = f"{label}.{key}" if label else key
        raise ValueError(f"{loc} must be a non-empty string.")
    return val.strip()


def _opt_path(data: Mapping[str, Any], key: str, label: str = "") -> Path | None:
    raw = opt_str(data, key, label)
    return Path(raw) if raw is not None else None


def _int_in_bounds(val: int, min_val: int, max_val: int | None) -> bool:
    return val >= min_val and (max_val is None or val <= max_val)


def opt_int(
    data: Mapping[str, Any],
    key: str,
    *,
    min_val: int = 1,
    max_val: int | None = None,
    default: int | None = None,
    label: str = "",
) -> int | None:
    val = data.get(key)
    if val is None:
        return default
    loc = f"{label}.{key}" if label else key
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{loc} must be an integer >= {min_val}.")
    if not _int_in_bounds(val, min_val, max_val):
        bound = f"{min_val}..{max_val}" if max_val is not None else f">= {min_val}"
        raise ValueError(f"{loc} must be an integer {bound}.")
    return val


def _int_or(
    data: Mapping[str, Any],
    key: str,
    default: int,
    *,
    min_val: int = 0,
    label: str = "",
) -> int:
    val = opt_int(data, key, min_val=min_val, default=default, label=label)
    return default if val is None else val


def opt_float(
    data: Mapping[str, Any],
    key: str,
    *,
    min_val: float = 0.0,
    strict: bool = False,
    label: str = "",
) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    loc = f"{label}.{key}" if label else key
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{loc} must be a number.")
    num = float(val)
    bad = not math.isfinite(num) or (num <= min_val if strict else num < min_val)
    if bad:
        op = ">" if strict else ">="
        raise ValueError(f"{loc} must be a finite number {op} {min_val:g}.")
    return num


def opt_bool(
    data: Mapping[str, Any], key: str, *, default: bool = False, label: str = ""
) -> bool:
    val = data.get(key)
    if val is None:
        return default
    loc = f"{label}.{key}" if label else key
    if not isinstance(val, bool):
        raise ValueError(f"{loc} must be a boolean.")
    return val


def _str_list(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = data.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"{key} must be a list of non-empty strings.")
    return tuple(x.strip() for x in raw)


def opt_concurrent(
    data: Mapping[str, Any], key: str = "concurrent", default: ConcurrentSpec = DEFAULT_CONCURRENT
) -> ConcurrentSpec:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() == "auto":
        return "auto"
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{key} must be an integer >= 1 or 'auto'.")
    return val


def _parse_env_type(raw: str | None) -> EnvironmentType | None:
    if raw is None:
        return None
    try:
        return EnvironmentType(raw)
    except ValueError:
        valid = ", ".join(e.value for e in EnvironmentType)
        raise ValueError(f"Unknown runtime.env_type {raw!r}. Allowed: {valid}.") from None


def _parse_target_table(entry: Mapping[str, Any], label: str) -> TargetSpec:
    _check_keys(entry, _SECTION_KEYS["target"], label)
    agent = opt_str(entry, "agent", label)
    if agent is None:
        raise ValueError(f"{label}.agent is required.")
    model = opt_str(entry, "model", label)
    alias = opt_str(entry, "alias", label)
    raw_kwargs = entry.get("kwargs")
    if raw_kwargs is not None and not isinstance(raw_kwargs, Mapping):
        raise ValueError(f"{label}.kwargs must be a table.")
    kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, Mapping) else {}
    spec_str = f"{alias}={agent}" if alias else agent
    if model:
        spec_str = f"{spec_str}:{model}"
    parsed = parse_target(spec_str)
    if kwargs:
        validate_agent_options(agent_config(parsed.agent, parsed.model, kwargs=kwargs))
    return TargetSpec(alias=parsed.alias, agent=parsed.agent, model=parsed.model, kwargs=kwargs)


def _parse_target_item(item: Any, label: str) -> TargetSpec:
    if isinstance(item, str):
        return parse_target(item)
    if isinstance(item, Mapping):
        return _parse_target_table(item, label)
    raise ValueError(f"{label} must be a table or target spec string.")


def _dedupe_specs(specs: list[TargetSpec], key: str) -> tuple[TargetSpec, ...]:
    seen: set[str] = set()
    for spec in specs:
        if spec.alias in seen:
            raise ValueError(f"Duplicate alias {spec.alias!r} in {key}.")
        seen.add(spec.alias)
    return tuple(specs)


def _parse_target_list(raw: Any, key: str, *, required: bool) -> tuple[TargetSpec, ...]:
    if raw is None:
        if required:
            raise ValueError(f"{key} is required and must list at least one target.")
        return ()
    if not isinstance(raw, list) or (required and not raw):
        raise ValueError(f"{key} must be a non-empty list.")
    specs = [_parse_target_item(item, f"{key}[{idx}]") for idx, item in enumerate(raw)]
    return _dedupe_specs(specs, key)


def _format_pct(rate: float) -> str:
    pct = round(rate * 100)
    return f"{pct}%"


def _describe_band(band: Band) -> str:
    lo, hi = _format_pct(band.low), _format_pct(band.high)
    if band.alias is None:
        return f"overall pass rate is {lo} to {hi}"
    return f"model '{band.alias}' pass rate is {lo} to {hi}"


def _spec_to_dict(spec: TargetSpec) -> dict[str, Any]:
    out: dict[str, Any] = {"alias": spec.alias, "agent": spec.agent}
    if spec.model:
        out["model"] = spec.model
    if spec.kwargs:
        out["kwargs"] = dict(spec.kwargs)
    return out


def _drop_none(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if v is not None}


@dataclass(frozen=True)
class RunPlan:
    """Validated Touchstone run plan loaded from or written to ``touchstone-run.toml``."""

    mode: Literal["benchmark", "factory"]
    out: Path
    targets: tuple[TargetSpec, ...]
    env: Path | None = None
    from_tasks: tuple[Path, ...] = ()
    pack: Path | None = None
    survey_file: Path | None = None
    src: Path | None = None
    profile: str = DEFAULT_PROFILE
    concurrent: ConcurrentSpec = DEFAULT_CONCURRENT
    agent_limits: tuple[AgentLimit, ...] = ()
    count: int | None = None
    bands: tuple[str, ...] = ()
    when: str | None = None
    author_agent: str | None = None
    author_model: str | None = None
    author_timeout: float | None = None
    author_concurrency: int | None = None
    triage_agent: str | None = None
    triage_model: str | None = None
    require_zero_audit: bool = True
    max_tasks: int | None = None
    max_kept: int | None = None
    max_minutes: float | None = None
    solver_k: int = policy.SOLVER_K
    harden_rounds: int = policy.HARDEN_ROUNDS
    probe_first: bool = False
    short_circuit: bool = False
    fast_kill_sec: float | None = None
    attempts: int = policy.ATTEMPTS
    stress: int = policy.STRESS
    min_mutants: int = policy.MIN_MUTANTS
    max_words: int = policy.MAX_WORDS
    keep_on_drop: bool = False
    failed_dir: Path | None = None
    backend: str | None = None
    env_type: EnvironmentType | None = None
    ledger: str | None = None
    jobs_dir: Path | None = None
    quiet: bool = False
    scouts: tuple[TargetSpec, ...] = ()

    @property
    def run_dir(self) -> Path:
        """Per-run metadata directory (shared with ``touchstone.runs``)."""
        return self.out / ".touchstone"

    @property
    def condition(self) -> Condition:
        """Compiled keep condition from ``bands`` (benchmark) or ``when`` (factory)."""
        aliases = {t.alias for t in self.targets}
        if self.mode == "benchmark":
            if self.bands:
                parsed = [parse_band(raw, aliases) for raw in self.bands]
                return Condition.from_bands(parsed, aliases)
            if self.when:
                return Condition.parse(self.when, aliases)
            raise ValueError("Benchmark run plan requires at least one band.")
        if self.when:
            return Condition.parse(self.when, aliases)
        if self.bands:
            parsed = [parse_band(raw, aliases) for raw in self.bands]
            return Condition.from_bands(parsed, aliases)
        raise ValueError("Factory run plan requires a keep condition.")

    def triage_config(self) -> AgentConfig | None:
        return resolve_triage(self.triage_agent, self.triage_model)

    def engine_options(self) -> EngineOptions:
        """Translate this run plan into the exact ``EngineOptions`` the engine runs."""
        active_profile = get_profile(self.profile).spec
        return EngineOptions(
            mode=self.mode,
            env=self.env,
            out=self.out,
            agent=self.author_agent,
            model=self.author_model,
            from_tasks=self.from_tasks,
            targets=self.targets,
            scouts=self.scouts,
            condition=self.condition,
            evaluate_all_targets=self.mode == "benchmark",
            target_kept=self.count if self.mode == "benchmark" else None,
            max_kept=self.max_kept if self.mode == "factory" else None,
            max_tasks=self.max_tasks,
            max_minutes=self.max_minutes,
            src=self.src,
            pack=self.pack,
            survey_file=self.survey_file,
            env_type=self.env_type,
            jobs_dir=self.jobs_dir,
            quiet=self.quiet,
            concurrent=self.concurrent,
            concurrent_explicit=(
                isinstance(self.concurrent, int) and self.concurrent != DEFAULT_CONCURRENT
            ),
            agent_limits=self.agent_limits,
            author_concurrency=self.author_concurrency,
            author_timeout=self.author_timeout,
            attempts=self.attempts,
            solver_k=self.solver_k,
            stress=self.stress,
            min_mutants=self.min_mutants,
            max_words=self.max_words,
            failed_dir=self.failed_dir,
            keep_on_drop=self.keep_on_drop,
            probe_first=self.probe_first,
            short_circuit=self.short_circuit,
            fast_kill_sec=self.fast_kill_sec,
            profile=active_profile,
            triage=self.triage_config(),
            require_zero_audit=self.require_zero_audit,
            harden_rounds=self.harden_rounds,
        )

    def _audit_suffix(self, cond: Condition) -> str:
        if not cond.zero_pass_targets(self.solver_k):
            return ""
        if self.require_zero_audit:
            return "; 0/k passes require certified triage"
        return "; uncertified 0/k passes allowed"

    def _keep_rule_base(self, cond: Condition, audit: str) -> str:
        if self.mode == "benchmark":
            aliases = {t.alias for t in self.targets}
            clauses = (
                " and ".join(_describe_band(parse_band(b, aliases)) for b in self.bands)
                if self.bands
                else cond.expression
            )
            return (
                f"Keep {self.count} benchmark task(s) where {clauses} "
                f"({self.solver_k} runs per model{audit})."
            )
        cap = f" (up to {self.max_kept} new)" if self.max_kept is not None else " continuously"
        return (
            f"Bank factory tasks{cap} matching: {cond.expression} "
            f"(at least {self.solver_k} runs per model{audit})."
        )

    def describe_keep_rule(self) -> str:
        """Describe the keep rule, audit policy, and hardening in plain English."""
        cond = self.condition
        parts = [self._keep_rule_base(cond, self._audit_suffix(cond))]
        if self.harden_rounds > 0:
            parts.append(
                f"Up to {self.harden_rounds} hardening round(s) on repairable/easy tasks."
            )
        if self.scouts:
            parts.append(f"Scout with {len(self.scouts)} model(s) before full target evaluation.")
        if self.profile != DEFAULT_PROFILE:
            parts.append(f"Profile: {self.profile}.")
        return " ".join(parts)

    def _writer_entries(
        self, environ: Mapping[str, str] | None, home: Path | None, which: WhichFn | None
    ) -> list[dict[str, Any]]:
        if not self.author_agent:
            return []
        account, present = describe_account(
            self.author_agent, self.author_model, environ=environ, home=home, which=which
        )
        return [
            {
                "role": "author",
                "harness": self.author_agent,
                "model": self.author_model,
                "account": account,
                "credentials_present": present,
                "concurrency": self.author_concurrency or self.concurrent,
                "timeout_sec": self.author_timeout,
            }
        ]

    def _solver_entries(
        self, environ: Mapping[str, str] | None, home: Path | None, which: WhichFn | None
    ) -> list[dict[str, Any]]:
        min_runs = self.condition.min_runs(self.solver_k)
        rows: list[dict[str, Any]] = []
        for target in self.targets:
            account, present = describe_account(
                target.agent, target.model, environ=environ, home=home, which=which
            )
            runs = (
                max(self.solver_k, min_runs.get(target.alias, 0))
                if self.mode == "benchmark"
                else min_runs.get(target.alias, 0)
            )
            rows.append(
                {
                    "alias": target.alias,
                    "harness": target.agent,
                    "model": target.model,
                    "kwargs": dict(target.kwargs),
                    "runs_per_task": runs,
                    "account": account,
                    "credentials_present": present,
                }
            )
        return rows

    def _scout_entries(
        self, environ: Mapping[str, str] | None, home: Path | None, which: WhichFn | None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for scout in self.scouts:
            account, present = describe_account(
                scout.agent, scout.model, environ=environ, home=home, which=which
            )
            rows.append(
                {
                    "alias": scout.alias,
                    "harness": scout.agent,
                    "model": scout.model,
                    "kwargs": dict(scout.kwargs),
                    "account": account,
                    "credentials_present": present,
                }
            )
        return rows

    def _triage_entry(
        self, environ: Mapping[str, str] | None, home: Path | None, which: WhichFn | None
    ) -> dict[str, Any] | None:
        if not self.triage_agent:
            return None
        account, present = describe_account(
            self.triage_agent, self.triage_model, environ=environ, home=home, which=which
        )
        return {
            "harness": self.triage_agent,
            "model": self.triage_model,
            "account": account,
            "credentials_present": present,
            "require_zero_audit": self.require_zero_audit,
        }

    def _source_summary(self) -> dict[str, Any]:
        if self.from_tasks:
            kind = "from_tasks"
        elif self.pack and not self.env:
            kind = "pack"
        else:
            kind = "env"
        return {
            "kind": kind,
            "env": _path_str(self.env),
            "pack": _path_str(self.pack),
            "from_tasks": [str(p) for p in self.from_tasks],
            "survey_file": _path_str(self.survey_file),
            "src": _path_str(self.src),
        }

    def _gate_summary(self) -> dict[str, Any]:
        return {
            "solver_k": self.solver_k,
            "harden_rounds": self.harden_rounds,
            "probe_first": self.probe_first,
            "short_circuit": self.short_circuit,
            "fast_kill_sec": self.fast_kill_sec,
            "attempts": self.attempts,
            "stress": self.stress,
            "min_mutants": self.min_mutants,
            "max_words": self.max_words,
            "keep_on_drop": self.keep_on_drop,
            "failed_dir": _path_str(self.failed_dir),
        }

    def plan_summary(
        self,
        *,
        run_file: Path | str | None = None,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
        which: WhichFn | None = None,
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        """Build the structured dry-run plan without touching Docker or starting jobs."""
        settings = load_settings(
            backend=resolve_backend_name(self.backend, self.env_type),
            ledger=self.ledger,
            env=environ,
            cwd=cwd,
        )
        return {
            "run_file": str(run_file) if run_file is not None else RUNFILE_NAME,
            "mode": self.mode,
            "source": self._source_summary(),
            "out": str(self.out),
            "run_dir": str(self.run_dir),
            "profile": self.profile,
            "backend": settings.backend,
            "ledger": settings.ledger.url,
            "concurrent": self.concurrent,
            "agent_limits": [f"{lim.label}={lim.limit}" for lim in self.agent_limits],
            "writers": self._writer_entries(environ, home, which),
            "solvers": self._solver_entries(environ, home, which),
            "triage": self._triage_entry(environ, home, which),
            "keep_rule": {
                "expression": self.condition.expression,
                "plain": self.describe_keep_rule(),
            },
            "limits": {
                "target_kept": self.count if self.mode == "benchmark" else None,
                "max_kept": self.max_kept if self.mode == "factory" else None,
                "max_tasks": self.max_tasks,
                "max_minutes": self.max_minutes,
            },
            "gate": self._gate_summary(),
            "scouts": self._scout_entries(environ, home, which),
        }

    def _optional_sections(self) -> dict[str, Any]:
        sections: dict[str, Any] = {}
        author_tbl = _drop_none(
            {
                "agent": self.author_agent,
                "model": self.author_model,
                "timeout_sec": self.author_timeout,
                "concurrency": self.author_concurrency,
            }
        )
        if author_tbl:
            sections["author"] = author_tbl
        limits_tbl = _drop_none(
            {
                "max_tasks": self.max_tasks,
                "max_kept": self.max_kept if self.mode == "factory" else None,
                "max_minutes": self.max_minutes,
            }
        )
        if limits_tbl:
            sections["limits"] = limits_tbl
        runtime_tbl = _drop_none(
            {
                "backend": self.backend,
                "env_type": self.env_type.value if self.env_type is not None else None,
                "ledger": self.ledger,
                "jobs_dir": _path_str(self.jobs_dir),
                "quiet": True if self.quiet else None,
            }
        )
        if runtime_tbl:
            sections["runtime"] = runtime_tbl
        return sections

    def to_toml_dict(self) -> dict[str, Any]:
        """Serialize this plan to a clean, secret-free TOML mapping."""
        doc: dict[str, Any] = {"version": RUNFILE_VERSION, "mode": self.mode}
        doc.update(
            _drop_none(
                {
                    "env": _path_str(self.env),
                    "out": str(self.out),
                    "from_tasks": [str(p) for p in self.from_tasks] or None,
                    "pack": _path_str(self.pack),
                    "survey_file": _path_str(self.survey_file),
                    "src": _path_str(self.src),
                    "profile": self.profile,
                    "concurrent": self.concurrent,
                    "agent_limits": [f"{lim.label}={lim.limit}" for lim in self.agent_limits]
                    or None,
                    "count": self.count if self.mode == "benchmark" else None,
                    "bands": list(self.bands) or None,
                    "condition": self.when or None,
                }
            )
        )
        doc["targets"] = [_spec_to_dict(t) for t in self.targets]
        if self.scouts:
            doc["scouts"] = [_spec_to_dict(s) for s in self.scouts]
        doc["triage"] = _drop_none(
            {
                "agent": self.triage_agent,
                "model": self.triage_model,
                "require_zero_audit": self.require_zero_audit,
            }
        )
        doc["gate"] = _drop_none(self._gate_summary())
        doc.update(self._optional_sections())
        return doc


def _path_str(path: Path | None) -> str | None:
    return str(path) if path is not None else None


def _validate_benchmark_goal(
    count: int | None, bands: Sequence[str], when: str | None, max_kept: int | None
) -> None:
    if count is None:
        raise ValueError("Benchmark run file requires 'count' (>= 1).")
    if not bands and not when:
        raise ValueError("Benchmark run file requires 'bands' (or 'condition').")
    if max_kept is not None:
        raise ValueError("limits.max_kept is only valid in factory mode.")


def _validate_mode_goal(
    mode: str, count: int | None, bands: Sequence[str], when: str | None, max_kept: int | None
) -> None:
    if mode == "benchmark":
        _validate_benchmark_goal(count, bands, when, max_kept)
        return
    if count is not None:
        raise ValueError(
            "'count' is only valid in benchmark mode (use limits.max_kept in factory)."
        )
    if not when and not bands:
        raise ValueError("Factory run file requires 'condition'.")


def _validate_source_fields(plan: RunPlan) -> None:
    if not plan.from_tasks:
        if not plan.author_agent:
            raise ValueError("author.agent is required unless 'from_tasks' is set.")
        return
    if plan.env is not None:
        raise ValueError("Set either 'from_tasks' or 'env', not both.")
    if plan.survey_file is not None or plan.src is not None:
        raise ValueError("Cannot combine 'from_tasks' with 'survey_file' or 'src'.")
    if plan.author_model and not plan.author_agent:
        raise ValueError("author.model requires author.agent.")


def _validate_zero_audit(plan: RunPlan, cond: Condition, triage: AgentConfig | None) -> None:
    if not plan.require_zero_audit or triage is not None:
        return
    zero_targets = cond.zero_pass_targets(plan.solver_k)
    if not zero_targets:
        return
    models = ", ".join(zero_targets)
    raise ValueError(
        f"Keep condition {cond.expression!r} can accept 0/k passes for {models}; "
        "set [triage] agent/model or set triage.require_zero_audit = false."
    )


def _validate_plan_semantics(plan: RunPlan) -> None:
    _validate_mode_goal(plan.mode, plan.count, plan.bands, plan.when, plan.max_kept)
    validate_concurrent_option(plan.concurrent)
    validate_agent_limits(plan.agent_limits)
    resolve_backend_name(plan.backend, plan.env_type)
    validate_timeout_sec(plan.author_timeout, label="author.timeout_sec")
    if plan.keep_on_drop and plan.failed_dir is not None:
        raise ValueError("Set either gate.keep_on_drop or gate.failed_dir, not both.")
    _validate_source_fields(plan)
    triage = plan.triage_config()
    validate_harden_rounds(
        plan.harden_rounds, triage=triage, agent=plan.author_agent, require_agent=True
    )
    validate_scout_options(plan.scouts, triage=triage)
    get_profile(plan.profile)
    _validate_zero_audit(plan, plan.condition, triage)


def _parse_version(data: Mapping[str, Any]) -> None:
    ver = data.get("version", RUNFILE_VERSION)
    if isinstance(ver, bool) or ver != RUNFILE_VERSION:
        raise ValueError(f"Unsupported run file version {ver!r}; expected {RUNFILE_VERSION}.")


def _parse_mode(data: Mapping[str, Any]) -> Literal["benchmark", "factory"]:
    mode = opt_str(data, "mode")
    if mode not in {"benchmark", "factory"}:
        raise ValueError(f"Invalid mode {mode!r}; expected 'benchmark' or 'factory'.")
    return "benchmark" if mode == "benchmark" else "factory"


def _parse_plan_mapping(data: Mapping[str, Any]) -> RunPlan:
    reject_secret_keys(data)
    _check_keys(data, _TOP_KEYS, "run file")
    _parse_version(data)
    mode = _parse_mode(data)
    out = _opt_path(data, "out")
    if out is None:
        raise ValueError("Run file requires 'out'.")
    author = _table(data, "author")
    triage = _table(data, "triage")
    limits = _table(data, "limits")
    gate = _table(data, "gate")
    runtime = _table(data, "runtime")
    plan = RunPlan(
        mode=mode,
        out=out,
        targets=_parse_target_list(data.get("targets"), "targets", required=True),
        scouts=_parse_target_list(data.get("scouts"), "scouts", required=False),
        env=_opt_path(data, "env"),
        from_tasks=tuple(Path(p) for p in _str_list(data, "from_tasks")),
        pack=_opt_path(data, "pack"),
        survey_file=_opt_path(data, "survey_file"),
        src=_opt_path(data, "src"),
        profile=opt_str(data, "profile") or DEFAULT_PROFILE,
        concurrent=opt_concurrent(data),
        agent_limits=parse_agent_limits(_str_list(data, "agent_limits")),
        count=opt_int(data, "count", min_val=1),
        bands=_str_list(data, "bands"),
        when=opt_str(data, "condition"),
        author_agent=opt_str(author, "agent", "author"),
        author_model=opt_str(author, "model", "author"),
        author_timeout=opt_float(author, "timeout_sec", min_val=0.0, strict=True, label="author"),
        author_concurrency=opt_int(author, "concurrency", min_val=1, label="author"),
        triage_agent=opt_str(triage, "agent", "triage"),
        triage_model=opt_str(triage, "model", "triage"),
        require_zero_audit=opt_bool(triage, "require_zero_audit", default=True, label="triage"),
        max_tasks=opt_int(limits, "max_tasks", min_val=1, label="limits"),
        max_kept=opt_int(limits, "max_kept", min_val=1, label="limits"),
        max_minutes=opt_float(limits, "max_minutes", min_val=0.0, strict=True, label="limits"),
        solver_k=_int_or(gate, "solver_k", policy.SOLVER_K, min_val=1, label="gate"),
        harden_rounds=_int_or(gate, "harden_rounds", policy.HARDEN_ROUNDS, min_val=0, label="gate"),
        probe_first=opt_bool(gate, "probe_first", default=False, label="gate"),
        short_circuit=opt_bool(gate, "short_circuit", default=False, label="gate"),
        fast_kill_sec=opt_float(gate, "fast_kill_sec", min_val=0.0, label="gate"),
        attempts=_int_or(gate, "attempts", policy.ATTEMPTS, min_val=1, label="gate"),
        stress=_int_or(gate, "stress", policy.STRESS, min_val=0, label="gate"),
        min_mutants=_int_or(gate, "min_mutants", policy.MIN_MUTANTS, min_val=0, label="gate"),
        max_words=_int_or(gate, "max_words", policy.MAX_WORDS, min_val=1, label="gate"),
        keep_on_drop=opt_bool(gate, "keep_on_drop", default=False, label="gate"),
        failed_dir=_opt_path(gate, "failed_dir", "gate"),
        backend=opt_str(runtime, "backend", "runtime"),
        env_type=_parse_env_type(opt_str(runtime, "env_type", "runtime")),
        ledger=opt_str(runtime, "ledger", "runtime"),
        jobs_dir=_opt_path(runtime, "jobs_dir", "runtime"),
        quiet=opt_bool(runtime, "quiet", default=False, label="runtime"),
    )
    _validate_plan_semantics(plan)
    return plan


def load_run_file(path: Path | str) -> RunPlan:
    """Load and validate a ``touchstone-run.toml`` file into a ``RunPlan``."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Run file not found: {target}")
    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in {target}: {exc}") from None
    return _parse_plan_mapping(data)


def write_run_file(plan: RunPlan, path: Path | str = RUNFILE_NAME) -> Path:
    """Validate ``plan`` and write it as ``touchstone-run.toml``."""
    _validate_plan_semantics(plan)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(toml.dumps(plan.to_toml_dict()), encoding="utf-8")
    return target
