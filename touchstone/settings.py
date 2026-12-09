"""Runtime location and solver-default settings for Touchstone.

Reads ``touchstone.toml`` from the current directory (or ``TOUCHSTONE_CONFIG``)
with three sections: ``[backend]``, ``[ledger]``, and ``[gate]`` (``solver_agent``
and ``solver_model`` only). Keep rules and numeric thresholds never come from
this file.

Precedence: explicit argument > ``TOUCHSTONE_*`` env > ``touchstone.toml`` > defaults.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import policy

DEFAULT_BACKEND = "local"
DEFAULT_LEDGER = "sqlite:///.touchstone/ledger.db"
CONFIG_FILENAME = "touchstone.toml"
ALLOWED_SECTIONS = frozenset({"backend", "ledger", "gate"})
ALLOWED_LEDGER_KEYS = frozenset({"url", "aws_region", "aws_profile", "endpoint_url"})
ALLOWED_GATE_KEYS = frozenset({"solver_agent", "solver_model"})


@dataclass(frozen=True)
class LedgerSettings:
    """Resolved ``[ledger]`` configuration."""

    url: str = DEFAULT_LEDGER
    aws_region: str | None = None
    aws_profile: str | None = None
    endpoint_url: str | None = None


@dataclass(frozen=True)
class GateSettings:
    """Resolved ``[gate]`` solver defaults (never numeric thresholds)."""

    solver_agent: str = policy.SOLVER.name or ""
    solver_model: str | None = policy.SOLVER.model_name


@dataclass(frozen=True)
class Settings:
    """Resolved backend, ledger, and gate solver settings."""

    backend: str = DEFAULT_BACKEND
    backend_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    ledger: LedgerSettings = field(default_factory=LedgerSettings)
    gate: GateSettings = field(default_factory=GateSettings)
    config_path: Path | None = None

    def options_for(self, name: str) -> dict[str, Any]:
        """Return a shallow copy of options configured for backend ``name``."""
        return dict(self.backend_options.get(name, {}))


def _resolve_config_path(
    config_path: Path | str | None,
    env: Mapping[str, str],
    cwd: Path,
) -> Path | None:
    if config_path is not None:
        path = Path(config_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Touchstone config not found: {path}")
        return path
    env_path = env.get("TOUCHSTONE_CONFIG", "").strip()
    if env_path:
        path = Path(env_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"TOUCHSTONE_CONFIG not found: {path}")
        return path
    candidate = cwd / CONFIG_FILENAME
    return candidate if candidate.is_file() else None


def _read_toml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(data) - ALLOWED_SECTIONS)
    if unknown:
        joined = ", ".join(f"[{name}]" for name in unknown)
        raise ValueError(
            f"Unsupported section(s) in {path}: {joined}. "
            "Only [backend], [ledger], and [gate] (solver defaults only) are allowed; "
            "keep rules and numeric thresholds are never configured in touchstone.toml."
        )
    return data


def _parse_active_backend(value: Any, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"[backend].active in {source} must be a non-empty string")
    return value.strip()


def _parse_backend_section(raw: Any, source: str) -> tuple[str | None, dict[str, dict[str, Any]]]:
    if raw is None:
        return None, {}
    if not isinstance(raw, dict):
        raise ValueError(f"[backend] in {source} must be a TOML table")
    active = _parse_active_backend(raw["active"], source) if "active" in raw else None
    options: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if key == "active":
            continue
        if not isinstance(value, dict):
            raise ValueError(
                f"Unknown key [backend].{key} in {source}; "
                "only 'active' and [backend.<name>] tables are allowed."
            )
        options[key] = dict(value)
    return active, options


def _optional_str(
    raw: Mapping[str, Any], key: str, source: str, *, section: str = "ledger"
) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"[{section}].{key} in {source} must be a non-empty string")
    return value.strip()


def _parse_gate_section(raw: Any, source: str) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise ValueError(f"[gate] in {source} must be a TOML table")
    unknown = sorted(set(raw) - ALLOWED_GATE_KEYS)
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(
            f"Unsupported key(s) in [gate] ({source}): {joined}. "
            "Only solver_agent and solver_model are allowed in [gate]; "
            "numeric thresholds belong in touchstone/policy.py or CLI flags."
        )
    return (
        _optional_str(raw, "solver_agent", source, section="gate"),
        _optional_str(raw, "solver_model", source, section="gate"),
    )


def _parse_ledger_section(raw: Any, source: str) -> LedgerSettings:
    if raw is None:
        return LedgerSettings()
    if not isinstance(raw, dict):
        raise ValueError(f"[ledger] in {source} must be a TOML table")
    unknown = sorted(set(raw) - ALLOWED_LEDGER_KEYS)
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(f"Unknown key(s) in [ledger] ({source}): {joined}")
    url = _optional_str(raw, "url", source) or DEFAULT_LEDGER
    return LedgerSettings(
        url=url,
        aws_region=_optional_str(raw, "aws_region", source),
        aws_profile=_optional_str(raw, "aws_profile", source),
        endpoint_url=_optional_str(raw, "endpoint_url", source),
    )


def _clean_opt(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _pick_first(*values: str | None, default: str) -> str:
    for value in values:
        if value is not None and value.strip():
            return value.strip()
    return default


def _resolve_solver_model(
    effective_agent: str,
    candidates: tuple[tuple[str | None, str | None], ...],
) -> str | None:
    for target_agent, model in candidates:
        if model is not None and (target_agent is None or target_agent == effective_agent):
            return model
    return None


def _resolve_gate_settings(
    *,
    flag_agent: str | None,
    flag_model: str | None,
    env_agent: str | None,
    env_model: str | None,
    file_agent: str | None,
    file_model: str | None,
) -> GateSettings:
    policy_agent = policy.SOLVER.name or ""
    policy_model = policy.SOLVER.model_name
    f_agent, f_model = _clean_opt(flag_agent), _clean_opt(flag_model)
    e_agent, e_model = _clean_opt(env_agent), _clean_opt(env_model)
    c_agent, c_model = _clean_opt(file_agent), _clean_opt(file_model)

    effective_agent = _pick_first(f_agent, e_agent, c_agent, default=policy_agent)
    env_target = e_agent or c_agent or policy_agent
    file_target = c_agent or policy_agent
    effective_model = _resolve_solver_model(
        effective_agent,
        (
            (None, f_model),
            (env_target, e_model),
            (file_target, c_model),
            (policy_agent, policy_model),
        ),
    )
    return GateSettings(solver_agent=effective_agent, solver_model=effective_model)


def load_settings(
    *,
    backend: str | None = None,
    ledger: str | None = None,
    solver_agent: str | None = None,
    solver_model: str | None = None,
    config_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> Settings:
    """Load Touchstone settings with flag > env > file > default precedence."""
    env_map = os.environ if env is None else env
    base_dir = Path.cwd() if cwd is None else Path(cwd)
    resolved_path = _resolve_config_path(config_path, env_map, base_dir)
    data = _read_toml(resolved_path)
    source = str(resolved_path) if resolved_path else CONFIG_FILENAME

    file_backend, backend_options = _parse_backend_section(data.get("backend"), source)
    file_ledger = _parse_ledger_section(data.get("ledger"), source)
    file_solver_agent, file_solver_model = _parse_gate_section(data.get("gate"), source)

    active_backend = _pick_first(
        backend,
        env_map.get("TOUCHSTONE_BACKEND"),
        file_backend,
        default=DEFAULT_BACKEND,
    )
    ledger_url = _pick_first(
        ledger,
        env_map.get("TOUCHSTONE_LEDGER"),
        file_ledger.url,
        default=DEFAULT_LEDGER,
    )
    gate_settings = _resolve_gate_settings(
        flag_agent=solver_agent,
        flag_model=solver_model,
        env_agent=env_map.get("TOUCHSTONE_SOLVER_AGENT"),
        env_model=env_map.get("TOUCHSTONE_SOLVER_MODEL"),
        file_agent=file_solver_agent,
        file_model=file_solver_model,
    )
    return Settings(
        backend=active_backend,
        backend_options=backend_options,
        ledger=LedgerSettings(
            url=ledger_url,
            aws_region=file_ledger.aws_region,
            aws_profile=file_ledger.aws_profile,
            endpoint_url=file_ledger.endpoint_url,
        ),
        gate=gate_settings,
        config_path=resolved_path,
    )
