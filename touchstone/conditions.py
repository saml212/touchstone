"""Target model specs, pass-rate bands, and keep-condition expressions."""

from __future__ import annotations

import ast
import itertools
import json
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import unquote

from harbor.models.trial.config import AgentConfig

from .agents import AGENT_ALIASES, agent_config, validate_agent_options

_ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_RESERVED_NAMES = frozenset(
    {
        "and",
        "or",
        "not",
        "true",
        "false",
        "none",
        "fails",
        "passes",
        "all_fail",
        "band",
        "overall_band",
        "rate",
        "overall_rate",
        "fail_count",
        "pass_count",
        "metric_rate",
        "metric_mean",
        "metric_count",
        "overall_metric_rate",
    }
)
_BOOL_FUNCS = frozenset({"fails", "passes", "all_fail", "band", "overall_band"})
_METRIC_FUNCS = frozenset({"metric_rate", "metric_mean", "metric_count"})
_NUM_FUNCS = frozenset(
    {
        "rate",
        "overall_rate",
        "fail_count",
        "pass_count",
        *_METRIC_FUNCS,
        "overall_metric_rate",
    }
)
_EPS = 1e-12


def _cmp_le(a: float, b: float) -> bool:
    return a <= b + _EPS


def _cmp_ge(a: float, b: float) -> bool:
    return a >= b - _EPS


def _cmp_eq(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=_EPS)


def _cmp_ne(a: float, b: float) -> bool:
    return not _cmp_eq(a, b)


_CMP_OPS: dict[type[ast.cmpop], Callable[[float, float], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: _cmp_le,
    ast.Gt: operator.gt,
    ast.GtE: _cmp_ge,
    ast.Eq: _cmp_eq,
    ast.NotEq: _cmp_ne,
}
_EXACT_ZERO_LIMIT = 4096
_Interval = tuple[float, float]
PartialVerdict = Literal["true", "false", "unknown"]


def _kleene_not(value: PartialVerdict) -> PartialVerdict:
    if value == "true":
        return "false"
    return "true" if value == "false" else "unknown"


def _kleene_and(values: Sequence[PartialVerdict]) -> PartialVerdict:
    if "false" in values:
        return "false"
    return "true" if all(v == "true" for v in values) else "unknown"


def _kleene_or(values: Sequence[PartialVerdict]) -> PartialVerdict:
    if "true" in values:
        return "true"
    return "false" if all(v == "false" for v in values) else "unknown"


def _iv_lt(a: _Interval, b: _Interval) -> PartialVerdict:
    if a[1] < b[0]:
        return "true"
    return "false" if a[0] >= b[1] else "unknown"


def _iv_le(a: _Interval, b: _Interval) -> PartialVerdict:
    if a[1] <= b[0] + _EPS:
        return "true"
    return "false" if a[0] > b[1] + _EPS else "unknown"


def _iv_gt(a: _Interval, b: _Interval) -> PartialVerdict:
    return _iv_lt(b, a)


def _iv_ge(a: _Interval, b: _Interval) -> PartialVerdict:
    if a[0] >= b[1] - _EPS:
        return "true"
    return "false" if a[1] < b[0] - _EPS else "unknown"


def _iv_eq(a: _Interval, b: _Interval) -> PartialVerdict:
    if max(a[1] - b[0], b[1] - a[0]) <= _EPS:
        return "true"
    if max(a[0] - b[1], b[0] - a[1]) > _EPS:
        return "false"
    return "unknown"


def _iv_ne(a: _Interval, b: _Interval) -> PartialVerdict:
    return _kleene_not(_iv_eq(a, b))


_INTERVAL_CMP_OPS: dict[type[ast.cmpop], Callable[[_Interval, _Interval], PartialVerdict]] = {
    ast.Lt: _iv_lt,
    ast.LtE: _iv_le,
    ast.Gt: _iv_gt,
    ast.GtE: _iv_ge,
    ast.Eq: _iv_eq,
    ast.NotEq: _iv_ne,
}


@dataclass(frozen=True)
class TargetSpec:
    """One target solver model evaluated in benchmark or factory mode."""

    alias: str
    agent: str
    model: str | None = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def agent_config(self) -> AgentConfig:
        return agent_config(self.agent, self.model, kwargs=self.kwargs or None)

    @property
    def label(self) -> str:
        return f"{self.agent}/{self.model}" if self.model else self.agent


@dataclass(frozen=True)
class ModelStats:
    """Measured clean solver outcomes for one target model on one task."""

    alias: str
    agent: str
    model: str | None
    runs: int
    graded: int
    passes: int
    failures: int
    job_dir: str = ""
    rewards: tuple[float, ...] = ()
    ledger_hit: bool = False
    metrics: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    trials: tuple[dict[str, Any], ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs > 0 else 0.0

    @property
    def is_complete(self) -> bool:
        return self.runs > 0 and self.graded == self.runs

    def metric_values(self, name: str) -> tuple[float, ...] | None:
        """Return finite per-trial values for ``name`` across all graded trials, or ``None``."""
        if self.graded <= 0:
            return None
        vals = self.metrics.get(name)
        if vals is None and name == "reward" and len(self.rewards) == self.graded:
            vals = self.rewards
        if vals is None or len(vals) != self.graded:
            return None
        if any(isinstance(v, bool) or not math.isfinite(v) for v in vals):
            return None
        return tuple(float(v) for v in vals)

    def metric_count(self, name: str) -> int | None:
        """Return count of graded trials with ``metric >= 1``, or ``None`` if absent."""
        vals = self.metric_values(name)
        return None if vals is None else sum(1 for v in vals if v >= 1)

    def metric_rate(self, name: str) -> float | None:
        """Return fraction of runs with ``metric >= 1``, or ``None`` if absent."""
        count = self.metric_count(name)
        return None if count is None or self.runs <= 0 else count / self.runs

    def metric_mean(self, name: str) -> float | None:
        """Return arithmetic mean of ``name`` across graded trials, or ``None`` if absent."""
        vals = self.metric_values(name)
        return None if vals is None else sum(vals) / len(vals)

    def metric_summaries(self) -> dict[str, dict[str, Any]]:
        """Per-metric ``{count, runs, rate, mean}`` summaries for non-``reward`` metrics."""
        out: dict[str, dict[str, Any]] = {}
        for name in sorted(self.metrics):
            if name == "reward" or (vals := self.metric_values(name)) is None:
                continue
            count = sum(1 for v in vals if v >= 1)
            n = len(vals)
            out[name] = {
                "count": count,
                "runs": n,
                "rate": round(count / n, 4),
                "mean": round(sum(vals) / n, 4),
            }
        return out

    def solve_rate_entry(self) -> dict[str, Any]:
        agent_label = next(
            (name for name, path in AGENT_ALIASES.items() if path == self.agent),
            self.agent,
        )
        entry: dict[str, Any] = {
            "agent": agent_label,
            "model": self.model or "",
            "passes": self.passes,
            "runs": self.runs,
        }
        if self.kwargs:
            entry["kwargs"] = dict(self.kwargs)
        if summaries := self.metric_summaries():
            entry["metrics"] = summaries
        return entry


@dataclass(frozen=True)
class Band:
    """Inclusive pass-rate band ``[low, high]`` overall or for one target alias."""

    low: float
    high: float
    alias: str | None = None


def _split_agent_model(spec: str) -> tuple[str, str | None]:
    parts = spec.split(":")
    if len(parts) == 1:
        return parts[0].strip(), None
    if "." in parts[0] and parts[1].isidentifier():
        agent = f"{parts[0].strip()}:{parts[1].strip()}"
        model = ":".join(parts[2:]).strip() if len(parts) > 2 else None
        return agent, model or None
    return parts[0].strip(), ":".join(parts[1:]).strip() or None


def _default_alias(agent: str, model: str | None) -> str:
    raw = model.rsplit("/", 1)[-1] if model else agent.rsplit(":", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"m_{cleaned}"
    return cleaned


def _validate_alias(alias: str) -> str:
    if not _ALIAS_RE.match(alias) or alias.lower() in _RESERVED_NAMES:
        raise ValueError(
            f"Invalid target alias {alias!r}: must start with a letter or '_', "
            "contain only letters, digits, '_', or '-', and not be a reserved keyword."
        )
    return alias


_PYTHON_LITERALS: dict[str, Any] = {"True": True, "False": False, "None": None}


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite numeric literal {token!r} is not allowed in target options.")


def _parse_kwarg_value(raw_val: str, key: str) -> Any:
    val = raw_val.strip()
    if not val:
        raise ValueError(f"Target option {key!r} requires a non-empty value.")
    if val in _PYTHON_LITERALS:
        return _PYTHON_LITERALS[val]
    try:
        return json.loads(val, parse_constant=_reject_json_constant)
    except json.JSONDecodeError:
        return val


def _parse_kwarg_item(item: str, raw: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ValueError(f"Invalid target option {item!r} in {raw!r}: expected key=value.")
    raw_key, raw_val = item.split("=", 1)
    key = unquote(raw_key).strip()
    if not key or not key.isidentifier():
        raise ValueError(f"Invalid target option name {key!r} in {raw!r}.")
    return key, _parse_kwarg_value(unquote(raw_val), key)


def _parse_target_query(query: str, raw: str) -> dict[str, Any]:
    if not query.strip():
        raise ValueError(f"Invalid target spec {raw!r}: empty query string after '?'.")
    parsed: dict[str, Any] = {}
    for segment in query.split("&"):
        if not segment.strip():
            raise ValueError(f"Invalid target spec {raw!r}: empty option in query string.")
        key, val = _parse_kwarg_item(segment, raw)
        if key in parsed:
            raise ValueError(f"Duplicate target option {key!r} in {raw!r}.")
        parsed[key] = val
    return parsed


def _split_target_query(raw: str) -> tuple[str, dict[str, Any]]:
    text = raw.strip()
    if not text:
        raise ValueError("Target spec cannot be empty.")
    head, sep, query = text.partition("?")
    if not sep:
        return head, {}
    return head.strip(), _parse_target_query(query, raw)


def _split_alias(head: str, raw: str) -> tuple[str | None, str]:
    if not head:
        raise ValueError(f"Invalid target spec {raw!r}: expected [alias=]agent[:model][?k=v].")
    if "=" not in head:
        return None, head
    alias, rest = (part.strip() for part in head.split("=", 1))
    if not alias or not rest:
        raise ValueError(f"Invalid target spec {raw!r}: expected [alias=]agent[:model][?k=v].")
    return alias, rest


# Harbor's built-in control agents take no model.
_MODELLESS_AGENTS = frozenset({"oracle", "nop"})


def parse_target(raw: str) -> TargetSpec:
    """Parse ``[alias=]agent[:model][?k=v&...]`` into a validated ``TargetSpec``."""
    head, kwargs = _split_target_query(raw)
    explicit_alias, rest = _split_alias(head, raw)
    agent, model = _split_agent_model(rest)
    if not agent:
        raise ValueError(f"Invalid target spec {raw!r}: agent name is missing.")
    cfg = agent_config(agent, model, kwargs=kwargs or None)
    if not cfg.model_name and cfg.import_path is None and agent not in _MODELLESS_AGENTS:
        raise ValueError(
            f"Target {raw!r} uses Harbor agent {agent!r} which requires a model "
            f"(e.g. {agent}:provider/model)."
        )
    validate_agent_options(cfg)
    alias = _validate_alias(explicit_alias or _default_alias(agent, model))
    return TargetSpec(alias=alias, agent=agent, model=model, kwargs=kwargs)


def parse_targets(raws: Sequence[str]) -> tuple[TargetSpec, ...]:
    """Parse one or more target model specs and ensure aliases are unique."""
    if not raws:
        raise ValueError("Pass at least one --target (e.g. --target opus=claude-code:model).")
    specs: list[TargetSpec] = []
    seen: set[str] = set()
    for raw in raws:
        spec = parse_target(raw)
        if spec.alias in seen:
            raise ValueError(f"Duplicate target alias {spec.alias!r}.")
        seen.add(spec.alias)
        specs.append(spec)
    return tuple(specs)


def parse_scouts(raws: Sequence[str] | None) -> tuple[TargetSpec, ...]:
    """Parse zero or more ``--scout`` model specs and ensure scout aliases are unique."""
    if not raws:
        return ()
    specs: list[TargetSpec] = []
    seen: set[str] = set()
    for raw in raws:
        spec = parse_target(raw)
        if spec.alias in seen:
            raise ValueError(f"Duplicate scout alias {spec.alias!r}.")
        seen.add(spec.alias)
        specs.append(spec)
    return tuple(specs)


def _parse_float_bound(raw: str, label: str) -> float:
    try:
        value = float(raw.strip())
    except ValueError:
        raise ValueError(f"Invalid pass-rate bound {raw!r} in {label!r}.") from None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Pass-rate bound {value} in {label!r} must be between 0 and 1.")
    return value


def _split_range(raw: str, label: str) -> tuple[str, str]:
    sep = ".." if ".." in raw else "-"
    parts = raw.split(sep)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"Invalid band {label!r}: expected MIN-MAX or ALIAS=MIN-MAX.")
    return parts[0], parts[1]


def parse_band(raw: str, valid_aliases: set[str]) -> Band:
    """Parse ``MIN-MAX``, ``MIN..MAX``, or ``ALIAS=MIN-MAX`` into a ``Band``."""
    text = raw.strip()
    alias: str | None = None
    range_part = text
    if "=" in text:
        alias, range_part = (part.strip() for part in text.split("=", 1))
        if alias not in valid_aliases:
            known = ", ".join(sorted(valid_aliases))
            raise ValueError(f"Unknown model alias {alias!r} in --band {raw!r} (known: {known}).")
    low_str, high_str = _split_range(range_part, raw)
    low, high = _parse_float_bound(low_str, raw), _parse_float_bound(high_str, raw)
    if low > high:
        raise ValueError(f"Invalid band {raw!r}: min ({low}) exceeds max ({high}).")
    return Band(low=low, high=high, alias=alias)


def _extract_alias(node: ast.expr, valid_aliases: set[str]) -> str:
    if isinstance(node, ast.Name):
        alias = node.id
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        alias = node.value
    else:
        raise ValueError("Model argument must be a target alias identifier or string.")
    if alias not in valid_aliases:
        known = ", ".join(sorted(valid_aliases))
        raise ValueError(f"Unknown target model {alias!r} in condition (known: {known}).")
    return alias


def _extract_pos_int(node: ast.expr, fn_name: str) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(
        node.value, bool
    ):
        if node.value >= 1:
            return node.value
    raise ValueError(f"{fn_name}() count must be a positive integer.")


def _extract_rate(node: ast.expr, fn_name: str) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        val = float(node.value)
        if math.isfinite(val) and 0.0 <= val <= 1.0:
            return val
    raise ValueError(f"{fn_name}() bounds must be numbers between 0 and 1.")


def _check_call_arity(name: str, args: list[ast.expr], allowed: tuple[int, ...]) -> None:
    if len(args) not in allowed:
        expected = " or ".join(str(n) for n in allowed)
        raise ValueError(f"{name}() expects {expected} argument(s), got {len(args)}.")


def _validate_band_call(
    name: str, args: list[ast.expr], valid_aliases: set[str], refs: set[str]
) -> None:
    if name == "overall_band" or len(args) == 2:
        _check_call_arity(name, args, (2,))
        low, high = _extract_rate(args[0], name), _extract_rate(args[1], name)
        refs.update(valid_aliases)
    else:
        _check_call_arity(name, args, (3,))
        refs.add(_extract_alias(args[0], valid_aliases))
        low, high = _extract_rate(args[1], name), _extract_rate(args[2], name)
    if low > high:
        raise ValueError(f"{name}() min ({low}) exceeds max ({high}).")


def _validate_bool_call(
    node: ast.Call, valid_aliases: set[str], refs: set[str], min_k: dict[str, int]
) -> None:
    if not isinstance(node.func, ast.Name) or node.keywords:
        raise ValueError("Condition calls must be simple functions without keyword arguments.")
    name, args = node.func.id, node.args
    if name not in _BOOL_FUNCS:
        raise ValueError(f"Unknown condition predicate {name!r}.")
    if name in ("fails", "passes"):
        _check_call_arity(name, args, (2,))
        alias = _extract_alias(args[0], valid_aliases)
        count = _extract_pos_int(args[1], name)
        refs.add(alias)
        min_k[alias] = max(min_k.get(alias, 0), count)
        return
    if name == "all_fail":
        _check_call_arity(name, args, (1, 2))
        alias = _extract_alias(args[0], valid_aliases)
        refs.add(alias)
        if len(args) == 2:
            min_k[alias] = max(min_k.get(alias, 0), _extract_pos_int(args[1], name))
        return
    _validate_band_call(name, args, valid_aliases, refs)


def _literal_float(node: ast.expr) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
        and math.isfinite(val := float(node.value))
    ):
        return val
    return None


def _const_number(node: ast.expr) -> float | None:
    if (val := _literal_float(node)) is not None:
        return val
    if not isinstance(node, ast.UnaryOp) or not isinstance(node.op, (ast.UAdd, ast.USub)):
        return None
    inner = _literal_float(node.operand)
    if inner is None:
        return None
    return -inner if isinstance(node.op, ast.USub) else inner


def _extract_metric_name(node: ast.expr, fn_name: str) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value
        if name and name == name.strip() and not any(ch.isspace() for ch in name):
            return name
    raise ValueError(f"{fn_name}() metric name must be a non-empty string without whitespace.")


def _add_metric_ref(metric_refs: dict[str, set[str]], alias: str, metric: str) -> None:
    metric_refs.setdefault(alias, set()).add(metric)


def _validate_metric_call(
    name: str,
    args: list[ast.expr],
    valid_aliases: set[str],
    refs: set[str],
    metric_refs: dict[str, set[str]],
) -> None:
    if name == "overall_metric_rate":
        _check_call_arity(name, args, (1,))
        metric = _extract_metric_name(args[0], name)
        refs.update(valid_aliases)
        for alias in valid_aliases:
            _add_metric_ref(metric_refs, alias, metric)
        return
    _check_call_arity(name, args, (2,))
    alias = _extract_alias(args[0], valid_aliases)
    metric = _extract_metric_name(args[1], name)
    refs.add(alias)
    _add_metric_ref(metric_refs, alias, metric)


def _validate_num_expr(
    node: ast.expr,
    valid_aliases: set[str],
    refs: set[str],
    metric_refs: dict[str, set[str]],
) -> None:
    if _const_number(node) is not None:
        return
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
        raise ValueError(
            "Comparison operands must be numbers or metric calls "
            "(rate, fail_count, metric_rate, metric_mean, metric_count)."
        )
    name, args = node.func.id, node.args
    if name not in _NUM_FUNCS:
        raise ValueError(f"Unknown metric function {name!r} in condition.")
    if name == "overall_rate":
        _check_call_arity(name, args, (0,))
        refs.update(valid_aliases)
        return
    if name in _METRIC_FUNCS or name == "overall_metric_rate":
        _validate_metric_call(name, args, valid_aliases, refs, metric_refs)
        return
    _check_call_arity(name, args, (1,))
    refs.add(_extract_alias(args[0], valid_aliases))


def _validate_compare(
    node: ast.Compare,
    valid_aliases: set[str],
    refs: set[str],
    metric_refs: dict[str, set[str]],
) -> None:
    for op in node.ops:
        if type(op) not in _CMP_OPS:
            raise ValueError(f"Unsupported comparison operator {type(op).__name__} in condition.")
    _validate_num_expr(node.left, valid_aliases, refs, metric_refs)
    for comp in node.comparators:
        _validate_num_expr(comp, valid_aliases, refs, metric_refs)


def _validate_bool_expr(
    node: ast.expr,
    valid_aliases: set[str],
    refs: set[str],
    min_k: dict[str, int],
    metric_refs: dict[str, set[str]],
) -> None:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        for value in node.values:
            _validate_bool_expr(value, valid_aliases, refs, min_k, metric_refs)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _validate_bool_expr(node.operand, valid_aliases, refs, min_k, metric_refs)
        return
    if isinstance(node, ast.Compare):
        _validate_compare(node, valid_aliases, refs, metric_refs)
        return
    if isinstance(node, ast.Call):
        _validate_bool_call(node, valid_aliases, refs, min_k)
        return
    raise ValueError(f"Unsupported syntax {type(node).__name__} in keep condition.")


def _mean_rate(stats: Mapping[str, ModelStats], aliases: frozenset[str]) -> float:
    return sum(stats[a].pass_rate for a in aliases) / len(aliases)


def _mean_metric_rate(
    stats: Mapping[str, ModelStats], aliases: frozenset[str], metric: str
) -> float:
    rates = [stats[a].metric_rate(metric) for a in aliases]
    assert all(r is not None for r in rates)
    return sum(r for r in rates if r is not None) / len(aliases)


def _eval_metric_call(
    name: str,
    args: list[ast.expr],
    stats: Mapping[str, ModelStats],
    all_aliases: frozenset[str],
) -> float:
    if name == "overall_metric_rate":
        return _mean_metric_rate(stats, all_aliases, str(args[0].value))  # type: ignore[attr-defined]
    st = stats[_call_alias(args[0])]
    metric = str(args[1].value)  # type: ignore[attr-defined]
    if name == "metric_rate":
        val = st.metric_rate(metric)
    elif name == "metric_mean":
        val = st.metric_mean(metric)
    else:
        cnt = st.metric_count(metric)
        val = None if cnt is None else float(cnt)
    assert val is not None
    return val


def _eval_num(
    node: ast.expr, stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> float:
    if (val := _const_number(node)) is not None:
        return val
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    name = node.func.id
    if name == "overall_rate":
        return _mean_rate(stats, all_aliases)
    if name in _METRIC_FUNCS or name == "overall_metric_rate":
        return _eval_metric_call(name, node.args, stats, all_aliases)
    st = stats[_call_alias(node.args[0])]
    if name == "rate":
        return st.pass_rate
    if name == "fail_count":
        return float(st.failures)
    return float(st.passes)


def _eval_band_call(
    name: str, args: list[ast.expr], stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> bool:
    if name == "overall_band" or len(args) == 2:
        rate = _mean_rate(stats, all_aliases)
        low, high = float(args[0].value), float(args[1].value)  # type: ignore[attr-defined]
    else:
        alias = args[0].id if isinstance(args[0], ast.Name) else str(args[0].value)  # type: ignore[attr-defined]
        rate = stats[alias].pass_rate
        low, high = float(args[1].value), float(args[2].value)  # type: ignore[attr-defined]
    return _cmp_ge(rate, low) and _cmp_le(rate, high)


def _eval_bool_call(
    node: ast.Call, stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> bool:
    """Evaluate predicate calls over each target's ``k`` measured runs:
    ``fails(m, n)`` = at least ``n`` failures out of ``k`` runs,
    ``passes(m, n)`` = at least ``n`` passes out of ``k`` runs,
    ``all_fail(m[, n])`` = 0 passes across all ``k`` runs (and at least ``n`` failures).
    """
    assert isinstance(node.func, ast.Name)
    name, args = node.func.id, node.args
    if name in ("band", "overall_band"):
        return _eval_band_call(name, args, stats, all_aliases)
    alias = args[0].id if isinstance(args[0], ast.Name) else str(args[0].value)  # type: ignore[attr-defined]
    st = stats[alias]
    if name == "fails":
        return st.failures >= int(args[1].value)  # type: ignore[attr-defined]
    if name == "passes":
        return st.passes >= int(args[1].value)  # type: ignore[attr-defined]
    needed = int(args[1].value) if len(args) == 2 else st.runs  # type: ignore[attr-defined]
    return st.passes == 0 and st.failures >= needed


def _eval_compare(
    node: ast.Compare, stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> bool:
    left = _eval_num(node.left, stats, all_aliases)
    for op, comp in zip(node.ops, node.comparators, strict=True):
        right = _eval_num(comp, stats, all_aliases)
        if not _CMP_OPS[type(op)](left, right):
            return False
        left = right
    return True


def _eval_bool(
    node: ast.expr, stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> bool:
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(_eval_bool(v, stats, all_aliases) for v in node.values)
        return any(_eval_bool(v, stats, all_aliases) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        return not _eval_bool(node.operand, stats, all_aliases)
    if isinstance(node, ast.Compare):
        return _eval_compare(node, stats, all_aliases)
    assert isinstance(node, ast.Call)
    return _eval_bool_call(node, stats, all_aliases)


def _call_alias(arg: ast.expr) -> str:
    return arg.id if isinstance(arg, ast.Name) else str(arg.value)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _TargetProgress:
    """Partial or complete graded counts and metrics for one target model."""

    passes: int
    failures: int
    graded: int
    runs: int | None
    metrics: Mapping[str, tuple[float, ...]] | None = None
    rewards: tuple[float, ...] = ()

    def remaining(self) -> int | None:
        return None if self.runs is None else max(0, self.runs - self.graded)

    def rate_interval(self) -> _Interval:
        if self.runs is None or self.runs <= 0:
            return (0.0, 1.0)
        rem = max(0, self.runs - self.graded)
        lo = min(1.0, max(0.0, self.passes / self.runs))
        hi = min(1.0, max(lo, (self.passes + rem) / self.runs))
        return (lo, hi)

    def count_interval(self, name: str) -> _Interval:
        base = self.failures if name == "fail_count" else self.passes
        rem = self.remaining()
        return (float(base), math.inf if rem is None else float(base + rem))

    def _metric_vals(self, name: str) -> tuple[float, ...] | None:
        if self.metrics is None or self.graded <= 0:
            return None
        vals = self.metrics.get(name)
        if vals is None and name == "reward" and len(self.rewards) == self.graded:
            vals = self.rewards
        return vals if vals is not None and len(vals) == self.graded else None

    def metric_count_interval(self, name: str) -> _Interval:
        if self.metrics is None:
            if name == "reward":
                return self.count_interval("pass_count")
            return (0.0, math.inf if self.runs is None else float(self.runs))
        rem = self.remaining()
        vals = self._metric_vals(name)
        count = sum(1 for v in (vals or ()) if v >= 1)
        return (float(count), math.inf if rem is None else float(count + rem))

    def metric_rate_interval(self, name: str) -> _Interval:
        if self.metrics is None:
            return self.rate_interval() if name == "reward" else (0.0, 1.0)
        if self.runs is None or self.runs <= 0 or self.graded <= 0:
            return (0.0, 1.0)
        rem = max(0, self.runs - self.graded)
        count = sum(1 for v in (self._metric_vals(name) or ()) if v >= 1)
        lo = min(1.0, max(0.0, count / self.runs))
        hi = min(1.0, max(lo, (count + rem) / self.runs))
        return (lo, hi)

    def metric_mean_interval(self, name: str) -> _Interval:
        if self.metrics is None or self.runs is None or self.runs <= 0 or self.graded < self.runs:
            return (-math.inf, math.inf)
        vals = self._metric_vals(name)
        if not vals:
            return (-math.inf, math.inf)
        mean = sum(vals) / len(vals)
        return (mean, mean)


def _target_progress(
    alias: str,
    stats: Mapping[str, ModelStats],
    planned_runs: Mapping[str, int] | None,
) -> _TargetProgress:
    planned = planned_runs.get(alias) if planned_runs is not None else None
    if planned is not None and planned < 1:
        raise ValueError(f"planned_runs for {alias!r} must be at least 1, got {planned}")
    st = stats.get(alias)
    if st is None:
        return _TargetProgress(0, 0, 0, planned, metrics={})
    total_k = st.runs if st.runs > 0 else None
    if planned is not None:
        total_k = planned if total_k is None else max(total_k, planned)
    return _TargetProgress(
        st.passes, st.failures, st.graded, total_k, metrics=st.metrics, rewards=st.rewards
    )


def _deepen_progress(
    alias: str,
    stats: Mapping[str, ModelStats],
    planned_runs: Mapping[str, int] | None,
) -> _TargetProgress:
    planned = planned_runs.get(alias) if planned_runs is not None else None
    st = stats.get(alias)
    if st is None:
        return _TargetProgress(0, 0, 0, planned, metrics={})
    total_k = st.runs if st.runs > 0 else planned
    if planned is not None and total_k is not None:
        total_k = max(total_k, planned)
    return _TargetProgress(
        0,
        st.failures,
        st.failures,
        total_k,
        metrics=None if st.metrics else {},
        rewards=st.rewards,
    )


def _progress_map(
    aliases: frozenset[str],
    stats: Mapping[str, ModelStats],
    planned_runs: Mapping[str, int] | None,
) -> dict[str, _TargetProgress]:
    return {alias: _target_progress(alias, stats, planned_runs) for alias in aliases}


def _partial_overall_rate(
    progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> _Interval:
    intervals = [progress[a].rate_interval() for a in all_aliases]
    n = len(intervals)
    return (sum(lo for lo, _ in intervals) / n, sum(hi for _, hi in intervals) / n)


def _partial_overall_metric_rate(
    progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str], metric: str
) -> _Interval:
    intervals = [progress[a].metric_rate_interval(metric) for a in all_aliases]
    n = len(intervals)
    return (sum(lo for lo, _ in intervals) / n, sum(hi for _, hi in intervals) / n)


def _partial_metric_call(
    name: str,
    args: list[ast.expr],
    progress: Mapping[str, _TargetProgress],
    all_aliases: frozenset[str],
) -> _Interval:
    if name == "overall_metric_rate":
        return _partial_overall_metric_rate(progress, all_aliases, str(args[0].value))  # type: ignore[attr-defined]
    prog = progress[_call_alias(args[0])]
    metric = str(args[1].value)  # type: ignore[attr-defined]
    if name == "metric_rate":
        return prog.metric_rate_interval(metric)
    if name == "metric_mean":
        return prog.metric_mean_interval(metric)
    return prog.metric_count_interval(metric)


def _partial_num(
    node: ast.expr, progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> _Interval:
    if (val := _const_number(node)) is not None:
        return (val, val)
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    name = node.func.id
    if name == "overall_rate":
        return _partial_overall_rate(progress, all_aliases)
    if name in _METRIC_FUNCS or name == "overall_metric_rate":
        return _partial_metric_call(name, node.args, progress, all_aliases)
    prog = progress[_call_alias(node.args[0])]
    if name == "rate":
        return prog.rate_interval()
    return prog.count_interval(name)


def _partial_band_call(
    name: str,
    args: list[ast.expr],
    progress: Mapping[str, _TargetProgress],
    all_aliases: frozenset[str],
) -> PartialVerdict:
    if name == "overall_band" or len(args) == 2:
        iv = _partial_overall_rate(progress, all_aliases)
        low, high = float(args[0].value), float(args[1].value)  # type: ignore[attr-defined]
    else:
        iv = progress[_call_alias(args[0])].rate_interval()
        low, high = float(args[1].value), float(args[2].value)  # type: ignore[attr-defined]
    return _kleene_and((_iv_ge(iv, (low, low)), _iv_le(iv, (high, high))))


def _partial_all_fail(prog: _TargetProgress, args: list[ast.expr]) -> PartialVerdict:
    if prog.passes > 0:
        return "false"
    rem = prog.remaining()
    if prog.runs is None or rem is None:
        return "unknown"
    needed = int(args[1].value) if len(args) == 2 else prog.runs  # type: ignore[attr-defined]
    if prog.failures + rem < needed:
        return "false"
    if rem == 0 and prog.failures >= needed:
        return "true"
    return "unknown"


def _partial_bool_call(
    node: ast.Call, progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> PartialVerdict:
    assert isinstance(node.func, ast.Name)
    name, args = node.func.id, node.args
    if name in ("band", "overall_band"):
        return _partial_band_call(name, args, progress, all_aliases)
    prog = progress[_call_alias(args[0])]
    if name == "fails":
        need = float(args[1].value)  # type: ignore[attr-defined]
        return _iv_ge(prog.count_interval("fail_count"), (need, need))
    if name == "passes":
        need = float(args[1].value)  # type: ignore[attr-defined]
        return _iv_ge(prog.count_interval("pass_count"), (need, need))
    return _partial_all_fail(prog, args)


def _partial_compare(
    node: ast.Compare, progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> PartialVerdict:
    left = _partial_num(node.left, progress, all_aliases)
    results: list[PartialVerdict] = []
    for op, comp in zip(node.ops, node.comparators, strict=True):
        right = _partial_num(comp, progress, all_aliases)
        results.append(_INTERVAL_CMP_OPS[type(op)](left, right))
        left = right
    return _kleene_and(results)


def _partial_bool(
    node: ast.expr, progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> PartialVerdict:
    if isinstance(node, ast.BoolOp):
        vals = [_partial_bool(v, progress, all_aliases) for v in node.values]
        return _kleene_and(vals) if isinstance(node.op, ast.And) else _kleene_or(vals)
    if isinstance(node, ast.UnaryOp):
        return _kleene_not(_partial_bool(node.operand, progress, all_aliases))
    if isinstance(node, ast.Compare):
        return _partial_compare(node, progress, all_aliases)
    assert isinstance(node, ast.Call)
    return _partial_bool_call(node, progress, all_aliases)


def _node_aliases(node: ast.expr, all_aliases: frozenset[str]) -> frozenset[str]:
    if _const_number(node) is not None:
        return frozenset()
    if isinstance(node, ast.Compare):
        parts = (node.left, *node.comparators)
        return frozenset().union(*(_node_aliases(part, all_aliases) for part in parts))
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    name = node.func.id
    if name in ("overall_band", "overall_rate", "overall_metric_rate") or (
        name == "band" and len(node.args) == 2
    ):
        return all_aliases
    return frozenset({_call_alias(node.args[0])})


def _relevant_bool(
    node: ast.expr, progress: Mapping[str, _TargetProgress], all_aliases: frozenset[str]
) -> tuple[PartialVerdict, frozenset[str]]:
    if isinstance(node, ast.BoolOp):
        children = [_relevant_bool(v, progress, all_aliases) for v in node.values]
        vals = [v for v, _ in children]
        verdict = _kleene_and(vals) if isinstance(node.op, ast.And) else _kleene_or(vals)
        if verdict != "unknown":
            return verdict, frozenset()
        return verdict, frozenset().union(*(r for v, r in children if v == "unknown"))
    if isinstance(node, ast.UnaryOp):
        verdict, rel = _relevant_bool(node.operand, progress, all_aliases)
        return _kleene_not(verdict), rel
    verdict = _partial_bool(node, progress, all_aliases)
    return verdict, (_node_aliases(node, all_aliases) if verdict == "unknown" else frozenset())


def _exact_accepts_zero(
    tree: ast.expr,
    zero_alias: str,
    runs: Mapping[str, int],
    others: tuple[str, ...],
    all_aliases: frozenset[str],
) -> bool:
    z_prog = _TargetProgress(0, runs[zero_alias], runs[zero_alias], runs[zero_alias])
    for combo in itertools.product(*(range(runs[a] + 1) for a in others)):
        progress = {
            zero_alias: z_prog,
            **{
                a: _TargetProgress(p, runs[a] - p, runs[a], runs[a])
                for a, p in zip(others, combo, strict=True)
            },
        }
        if _partial_bool(tree, progress, all_aliases) != "false":
            return True
    return False


def _format_metric_brief(st: ModelStats, name: str) -> str | None:
    cnt, rate, mean = st.metric_count(name), st.metric_rate(name), st.metric_mean(name)
    if cnt is None or rate is None or mean is None:
        return None
    if math.isclose(rate, mean, rel_tol=0.0, abs_tol=1e-4):
        return f"{name}={cnt}/{st.runs} ({rate:.2f})"
    return f"{name}={cnt}/{st.runs} ({rate:.2f}, mean={mean:.2f})"


def _format_target_summary(
    alias: str, st: ModelStats, metric_names: frozenset[str]
) -> str:
    base = f"{alias}={st.passes}/{st.runs} ({st.pass_rate:.2f})"
    extras = [
        text
        for name in sorted(metric_names)
        if name != "reward" and (text := _format_metric_brief(st, name)) is not None
    ]
    return f"{base} [{', '.join(extras)}]" if extras else base


def _format_stats(
    stats: Mapping[str, ModelStats],
    aliases: frozenset[str],
    required_metrics: Mapping[str, frozenset[str]] | None = None,
) -> str:
    req = required_metrics or {}
    return ", ".join(
        _format_target_summary(a, stats[a], req.get(a, frozenset()))
        for a in sorted(aliases)
        if a in stats
    )


def _missing_target_metric(
    alias: str,
    st: ModelStats | None,
    names: frozenset[str],
    *,
    require_present: bool,
) -> str | None:
    if st is None or st.graded <= 0:
        return f"missing metric {sorted(names)[0]!r} for {alias}" if require_present else None
    return next(
        (
            f"missing metric {name!r} for {alias}"
            for name in sorted(names)
            if st.metric_values(name) is None
        ),
        None,
    )


def _first_missing_metric(
    required_metrics: Mapping[str, frozenset[str]],
    stats: Mapping[str, ModelStats],
    *,
    require_present: bool,
) -> str | None:
    for alias in sorted(required_metrics):
        err = _missing_target_metric(
            alias,
            stats.get(alias),
            required_metrics[alias],
            require_present=require_present,
        )
        if err is not None:
            return err
    return None


def _band_to_clause(band: Band) -> str:
    if band.alias is None:
        return f"overall_band({band.low:g}, {band.high:g})"
    arg = band.alias if band.alias.isidentifier() else repr(band.alias)
    return f"band({arg}, {band.low:g}, {band.high:g})"


@dataclass(frozen=True)
class Condition:
    """Validated keep-condition expression shared by benchmark and factory modes."""

    expression: str
    _tree: ast.expr
    required_models: frozenset[str]
    _min_counts: Mapping[str, int]
    _all_aliases: frozenset[str]
    required_metrics: Mapping[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def parse(cls, expression: str, valid_aliases: set[str]) -> Condition:
        text = expression.strip()
        if not text:
            raise ValueError("Keep condition expression cannot be empty.")
        if not valid_aliases:
            raise ValueError("At least one target model is required for a keep condition.")
        try:
            parsed = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid condition syntax in {expression!r}: {exc.msg}") from None
        refs: set[str] = set()
        min_k: dict[str, int] = {}
        metric_refs: dict[str, set[str]] = {}
        _validate_bool_expr(parsed.body, valid_aliases, refs, min_k, metric_refs)
        return cls(
            expression=text,
            _tree=parsed.body,
            required_models=frozenset(refs),
            _min_counts=min_k,
            _all_aliases=frozenset(valid_aliases),
            required_metrics={alias: frozenset(names) for alias, names in metric_refs.items()},
        )

    @classmethod
    def from_bands(cls, bands: Sequence[Band], valid_aliases: set[str]) -> Condition:
        if not bands:
            raise ValueError(
                "Pass at least one --band (e.g. --band 0.0-0.5 or --band opus=0.0-0.34)."
            )
        expr = " and ".join(_band_to_clause(b) for b in bands)
        return cls.parse(expr, valid_aliases)

    def min_runs(self, default_k: int) -> dict[str, int]:
        """Required solver runs per required model alias."""
        if default_k < 1:
            raise ValueError("default_k must be at least 1")
        return {
            alias: max(default_k, self._min_counts.get(alias, 0))
            for alias in sorted(self.required_models)
        }

    def missing_metric_error(
        self, stats: Mapping[str, ModelStats], *, require_present: bool = True
    ) -> str | None:
        """Return a fail-closed reason if any referenced metric is absent from graded trials."""
        return _first_missing_metric(
            self.required_metrics, stats, require_present=require_present
        )

    def format_stats(self, stats: Mapping[str, ModelStats]) -> str:
        """Format measured pass rates and referenced non-``reward`` metrics for diagnostics."""
        return _format_stats(stats, self.required_models, self.required_metrics)

    def _accepts_zero_for(self, alias: str, runs: Mapping[str, int]) -> bool:
        progress = {
            a: _TargetProgress(0, runs[a], runs[a], runs[a])
            if a == alias
            else _TargetProgress(0, 0, 0, runs[a])
            for a in self.required_models
        }
        verdict = _partial_bool(self._tree, progress, self._all_aliases)
        if verdict != "unknown":
            return verdict == "true"
        others = tuple(a for a in sorted(self.required_models) if a != alias)
        if math.prod(runs[a] + 1 for a in others) > _EXACT_ZERO_LIMIT:
            return True
        return _exact_accepts_zero(self._tree, alias, runs, others, self._all_aliases)

    def zero_pass_targets(self, default_k: int) -> tuple[str, ...]:
        """Return sorted required target aliases that can satisfy this condition at 0/k passes."""
        runs = self.min_runs(default_k)
        return tuple(
            alias for alias in sorted(self.required_models) if self._accepts_zero_for(alias, runs)
        )

    def evaluate_partial(
        self,
        stats: Mapping[str, ModelStats],
        planned_runs: Mapping[str, int] | None = None,
    ) -> PartialVerdict:
        """Three-valued Kleene evaluation over partial per-target solver progress.

        Returns ``"true"`` if every possible completion satisfies the condition,
        ``"false"`` if no completion can satisfy it, and ``"unknown"`` otherwise.
        """
        progress = _progress_map(self.required_models, stats, planned_runs)
        if self.missing_metric_error(stats, require_present=False) is not None:
            return "false"
        return _partial_bool(self._tree, progress, self._all_aliases)

    def can_deepen_help(
        self,
        stats: Mapping[str, ModelStats],
        planned_runs: Mapping[str, int] | None = None,
    ) -> bool:
        """Return True when reducing passing targets' pass counts could satisfy this condition."""
        if not any(st.passes > 0 for st in stats.values()):
            return False
        if self.missing_metric_error(stats, require_present=False) is not None:
            return False
        progress = {
            alias: _deepen_progress(alias, stats, planned_runs) for alias in self.required_models
        }
        return _partial_bool(self._tree, progress, self._all_aliases) != "false"

    def relevant_targets(
        self,
        stats: Mapping[str, ModelStats],
        planned_runs: Mapping[str, int] | None = None,
    ) -> frozenset[str]:
        """Return target aliases whose remaining outcomes can still affect this condition."""
        progress = _progress_map(self.required_models, stats, planned_runs)
        if self.missing_metric_error(stats, require_present=False) is not None:
            return frozenset()
        _, relevant = _relevant_bool(self._tree, progress, self._all_aliases)
        return relevant

    def evaluate(self, stats: Mapping[str, ModelStats]) -> tuple[bool, str]:
        """Return ``(kept, reason)``; fails closed on incomplete models or missing metrics."""
        for alias in sorted(self.required_models):
            st = stats.get(alias)
            if st is None or not st.is_complete:
                return False, f"incomplete solver results for {alias}"
        if (missing := self.missing_metric_error(stats, require_present=True)) is not None:
            return False, missing
        if _eval_bool(self._tree, stats, self._all_aliases):
            return True, ""
        return False, f"condition not met ({self.expression}): {self.format_stats(stats)}"
