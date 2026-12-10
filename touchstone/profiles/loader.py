"""TOML loader and validator for custom evaluation profile files."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .audit import compile_audit_patterns

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

FORBIDDEN_THRESHOLD_KEYS: frozenset[str] = frozenset(
    {
        "attempts",
        "stress",
        "min_mutants",
        "max_words",
        "max_pass_rate",
        "fast_kill_sec",
        "solver_k",
        "min_agent_sec",
        "same_script",
        "require_zero_audit",
        "no_solver",
        "gate",
        "policy",
        "thresholds",
        "keep_rules",
        "solver",
    }
)

_TOP_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "extends",
        "hide_eval_signals",
        "hostname",
        "survey_overlay",
        "author_overlay",
        "triage_overlay",
        "extra_audit_patterns",
        "overlays",
        "audit",
        "metrics",
    }
)
_OVERLAY_KEYS: frozenset[str] = frozenset({"survey", "author", "triage"})
_AUDIT_KEYS: frozenset[str] = frozenset({"extra_patterns"})
_METRIC_SECTIONS: frozenset[str] = frozenset({"oracle", "wrong"})


def _combine_text(base: str, extra: str) -> str:
    parts = [p.strip() for p in (base, extra) if p and p.strip()]
    return "\n\n".join(parts)


def _check_allowed_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], section: str, path: Path
) -> None:
    for key in mapping:
        lower = str(key).lower()
        if lower in FORBIDDEN_THRESHOLD_KEYS:
            raise ValueError(
                f"Profile {path} cannot override gate threshold or policy setting {key!r}"
            )
        if key not in allowed:
            where = f"[{section}] in {path}" if section else f"profile {path}"
            raise ValueError(f"Unknown key {key!r} in {where}")


def _read_toml_file(path: Path) -> tuple[Path, dict[str, Any]]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"Profile file not found: {path}")
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Invalid profile TOML in {path}: {exc}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"Profile {path} must be a TOML table")
    _check_allowed_keys(raw, _TOP_KEYS, "", path)
    return resolved, raw


def _optional_table(raw: Mapping[str, Any], key: str, path: Path) -> Mapping[str, Any]:
    val = raw.get(key)
    if val is None:
        return {}
    if not isinstance(val, Mapping):
        raise ValueError(f"[{key}] in profile {path} must be a TOML table")
    return val


def _parse_name(raw: Mapping[str, Any], path: Path, builtins: Mapping[str, Any]) -> str:
    val = raw.get("name")
    if val is None:
        candidate = path.stem.strip().lower()
    elif isinstance(val, str):
        candidate = val.strip().lower()
    else:
        raise ValueError(f"Profile {path} 'name' must be a string")
    if not _NAME_RE.match(candidate):
        raise ValueError(
            f"Invalid profile name {candidate!r} in {path}: "
            "use lowercase letters, digits, '-' or '_'"
        )
    if candidate in builtins:
        raise ValueError(
            f"Custom profile name {candidate!r} in {path} conflicts with a built-in profile"
        )
    return candidate


def _parse_extends(raw: Mapping[str, Any], path: Path, builtins: Mapping[str, Any]) -> Any:
    val = raw.get("extends", "default")
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Profile {path} 'extends' must be a built-in profile name")
    key = val.strip().lower()
    if key not in builtins:
        valid = ", ".join(sorted(builtins))
        raise ValueError(
            f"Unknown base profile {val!r} in {path} 'extends'. Valid built-ins: {valid}."
        )
    return builtins[key]


def _parse_bool_or(raw: Mapping[str, Any], key: str, default: bool, path: Path) -> bool:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ValueError(f"Profile {path} {key!r} must be a boolean")
    return val


def _parse_str_or(raw: Mapping[str, Any], key: str, default: str, path: Path) -> str:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, str):
        raise ValueError(f"Profile {path} {key!r} must be a string")
    return val


def _parse_hostname(raw: Mapping[str, Any], default: str, path: Path) -> str:
    host = _parse_str_or(raw, "hostname", default, path).strip()
    if not host or not _HOSTNAME_RE.match(host):
        raise ValueError(f"Invalid hostname {host!r} in profile {path}")
    return host


def _overlay_value(
    raw: Mapping[str, Any], table: Mapping[str, Any], stage: str, path: Path
) -> str:
    top_key = f"{stage}_overlay"
    has_top, has_table = top_key in raw, stage in table
    if has_top and has_table:
        raise ValueError(
            f"Profile {path} sets both {top_key!r} and [overlays].{stage}; set only one"
        )
    val = raw[top_key] if has_top else table.get(stage, "")
    if not isinstance(val, str):
        raise ValueError(f"Overlay {stage!r} in profile {path} must be a string")
    return val


def _parse_overlays(raw: Mapping[str, Any], base: Any, path: Path) -> dict[str, str]:
    table = _optional_table(raw, "overlays", path)
    _check_allowed_keys(table, _OVERLAY_KEYS, "overlays", path)
    return {
        f"{stage}_overlay": _combine_text(
            getattr(base, f"{stage}_overlay"),
            _overlay_value(raw, table, stage, path),
        )
        for stage in ("survey", "author", "triage")
    }


def _require_nonempty_str(val: Any, message: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(message)
    return val


def _parse_pattern_table(item: Mapping[str, Any], path: Path) -> tuple[str, str]:
    _check_allowed_keys(item, frozenset({"label", "pattern"}), "audit.extra_patterns", path)
    pattern = _require_nonempty_str(
        item.get("pattern"), f"Audit pattern entry in profile {path} requires a non-empty pattern"
    )
    label = _require_nonempty_str(
        item.get("label", pattern),
        f"Audit pattern label in profile {path} must be a non-empty string",
    )
    return label.strip(), pattern


def _parse_one_pattern(item: Any, path: Path) -> tuple[str, str]:
    if isinstance(item, str):
        pattern = _require_nonempty_str(item, f"Empty audit pattern in profile {path}")
        return pattern, pattern
    if isinstance(item, Mapping):
        return _parse_pattern_table(item, path)
    raise ValueError(f"Audit pattern in profile {path} must be a string or {{label, pattern}}")


def _parse_audit_patterns(
    raw: Mapping[str, Any], base: Any, path: Path
) -> tuple[tuple[str, str], ...]:
    table = _optional_table(raw, "audit", path)
    _check_allowed_keys(table, _AUDIT_KEYS, "audit", path)
    has_top, has_table = "extra_audit_patterns" in raw, "extra_patterns" in table
    if has_top and has_table:
        raise ValueError(
            f"Profile {path} sets both 'extra_audit_patterns' and [audit].extra_patterns"
        )
    items = raw["extra_audit_patterns"] if has_top else table.get("extra_patterns", [])
    if not isinstance(items, list):
        raise ValueError(f"extra_patterns in profile {path} must be a list")
    parsed = tuple(_parse_one_pattern(item, path) for item in items)
    compile_audit_patterns(parsed)
    return (*base.extra_audit_patterns, *parsed)


def _finite_metric(value: Any, name: str, section: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"[metrics.{section}].{name} in profile {path} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"[metrics.{section}].{name} in profile {path} must be finite")
    return num


def _parse_metric_table(
    raw_map: Any, section: str, base_pairs: tuple[tuple[str, float], ...], path: Path
) -> tuple[tuple[str, float], ...]:
    if raw_map is None:
        return base_pairs
    if not isinstance(raw_map, Mapping):
        raise ValueError(f"[metrics.{section}] in profile {path} must be a TOML table")
    merged = dict(base_pairs)
    for raw_name, raw_val in raw_map.items():
        name = str(raw_name).strip()
        if not name or any(ch.isspace() for ch in name):
            raise ValueError(f"Invalid metric name {raw_name!r} in [metrics.{section}] ({path})")
        if name == "reward":
            raise ValueError(
                f"Profile {path} cannot override gate 'reward' keep rule in [metrics.{section}]"
            )
        merged[name] = _finite_metric(raw_val, name, section, path)
    return tuple(sorted(merged.items()))


def _parse_metrics(
    raw: Mapping[str, Any], base: Any, path: Path
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    table = _optional_table(raw, "metrics", path)
    _check_allowed_keys(table, _METRIC_SECTIONS, "metrics", path)
    oracle = _parse_metric_table(table.get("oracle"), "oracle", base.oracle_metrics, path)
    wrong = _parse_metric_table(table.get("wrong"), "wrong", base.wrong_metrics, path)
    return oracle, wrong


def load_profile_fields(
    path: Path,
    builtins: Mapping[str, Any],
    realism_signals: tuple[tuple[str, ...], tuple[str, ...]],
) -> dict[str, Any]:
    """Read and validate a custom profile TOML file into ``Profile`` constructor kwargs."""
    resolved, raw = _read_toml_file(path)
    base = _parse_extends(raw, path, builtins)
    hide = _parse_bool_or(raw, "hide_eval_signals", base.hide_eval_signals, path)
    oracle_metrics, wrong_metrics = _parse_metrics(raw, base, path)
    removed, residual = (
        (base.removed_signals or realism_signals[0], base.residual_signals or realism_signals[1])
        if hide
        else ((), ())
    )
    return {
        "name": _parse_name(raw, resolved, builtins),
        "description": _parse_str_or(raw, "description", base.description, path),
        "hide_eval_signals": hide,
        "hostname": _parse_hostname(raw, base.hostname, path),
        **_parse_overlays(raw, base, path),
        "extra_audit_patterns": _parse_audit_patterns(raw, base, path),
        "oracle_metrics": oracle_metrics,
        "wrong_metrics": wrong_metrics,
        "removed_signals": removed,
        "residual_signals": residual,
        "source": resolved,
    }
