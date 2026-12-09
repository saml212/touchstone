"""Target model specs, pass-rate bands, and keep-condition expressions."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from harbor.models.trial.config import AgentConfig

from .agents import AGENT_ALIASES, agent_config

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
    }
)
_BOOL_FUNCS = frozenset({"fails", "passes", "all_fail", "band", "overall_band"})
_NUM_FUNCS = frozenset({"rate", "overall_rate", "fail_count", "pass_count"})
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


@dataclass(frozen=True)
class TargetSpec:
    """One target solver model evaluated in benchmark or factory mode."""

    alias: str
    agent: str
    model: str | None = None

    def agent_config(self) -> AgentConfig:
        return agent_config(self.agent, self.model)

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

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs > 0 else 0.0

    @property
    def is_complete(self) -> bool:
        return self.runs > 0 and self.graded == self.runs

    def solve_rate_entry(self) -> dict[str, Any]:
        agent_label = next(
            (name for name, path in AGENT_ALIASES.items() if path == self.agent),
            self.agent,
        )
        return {
            "agent": agent_label,
            "model": self.model or "",
            "passes": self.passes,
            "runs": self.runs,
        }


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


def _split_alias(raw: str) -> tuple[str | None, str]:
    text = raw.strip()
    if not text:
        raise ValueError("Target spec cannot be empty.")
    if "=" not in text:
        return None, text
    alias, rest = (part.strip() for part in text.split("=", 1))
    if not alias or not rest:
        raise ValueError(f"Invalid target spec {raw!r}: expected [alias=]agent[:model].")
    return alias, rest


# Harbor's built-in control agents take no model.
_MODELLESS_AGENTS = frozenset({"oracle", "nop"})


def parse_target(raw: str) -> TargetSpec:
    """Parse ``[alias=]agent[:model]`` into a validated ``TargetSpec``."""
    explicit_alias, rest = _split_alias(raw)
    agent, model = _split_agent_model(rest)
    if not agent:
        raise ValueError(f"Invalid target spec {raw!r}: agent name is missing.")
    cfg = agent_config(agent, model)
    if not cfg.model_name and cfg.import_path is None and agent not in _MODELLESS_AGENTS:
        raise ValueError(
            f"Target {raw!r} uses Harbor agent {agent!r} which requires a model "
            f"(e.g. {agent}:provider/model)."
        )
    alias = _validate_alias(explicit_alias or _default_alias(agent, model))
    return TargetSpec(alias=alias, agent=agent, model=model)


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


def _validate_num_expr(node: ast.expr, valid_aliases: set[str], refs: set[str]) -> None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
        raise ValueError("Comparison operands must be numbers or metric calls (rate, fail_count).")
    name, args = node.func.id, node.args
    if name not in _NUM_FUNCS:
        raise ValueError(f"Unknown metric function {name!r} in condition.")
    if name == "overall_rate":
        _check_call_arity(name, args, (0,))
        refs.update(valid_aliases)
        return
    _check_call_arity(name, args, (1,))
    refs.add(_extract_alias(args[0], valid_aliases))


def _validate_compare(node: ast.Compare, valid_aliases: set[str], refs: set[str]) -> None:
    for op in node.ops:
        if type(op) not in _CMP_OPS:
            raise ValueError(f"Unsupported comparison operator {type(op).__name__} in condition.")
    _validate_num_expr(node.left, valid_aliases, refs)
    for comp in node.comparators:
        _validate_num_expr(comp, valid_aliases, refs)


def _validate_bool_expr(
    node: ast.expr, valid_aliases: set[str], refs: set[str], min_k: dict[str, int]
) -> None:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        for value in node.values:
            _validate_bool_expr(value, valid_aliases, refs, min_k)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _validate_bool_expr(node.operand, valid_aliases, refs, min_k)
        return
    if isinstance(node, ast.Compare):
        _validate_compare(node, valid_aliases, refs)
        return
    if isinstance(node, ast.Call):
        _validate_bool_call(node, valid_aliases, refs, min_k)
        return
    raise ValueError(f"Unsupported syntax {type(node).__name__} in keep condition.")


def _mean_rate(stats: Mapping[str, ModelStats], aliases: frozenset[str]) -> float:
    return sum(stats[a].pass_rate for a in aliases) / len(aliases)


def _eval_num(
    node: ast.expr, stats: Mapping[str, ModelStats], all_aliases: frozenset[str]
) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)  # type: ignore[arg-type]
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    name = node.func.id
    if name == "overall_rate":
        return _mean_rate(stats, all_aliases)
    alias = node.args[0].id if isinstance(node.args[0], ast.Name) else str(node.args[0].value)  # type: ignore[attr-defined]
    st = stats[alias]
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


def _format_stats(stats: Mapping[str, ModelStats], aliases: frozenset[str]) -> str:
    return ", ".join(
        f"{a}={stats[a].passes}/{stats[a].runs} ({stats[a].pass_rate:.2f})"
        for a in sorted(aliases)
        if a in stats
    )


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
        _validate_bool_expr(parsed.body, valid_aliases, refs, min_k)
        return cls(
            expression=text,
            _tree=parsed.body,
            required_models=frozenset(refs),
            _min_counts=min_k,
            _all_aliases=frozenset(valid_aliases),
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

    def evaluate(self, stats: Mapping[str, ModelStats]) -> tuple[bool, str]:
        """Return ``(kept, reason)``; fails closed when any required model is incomplete."""
        for alias in sorted(self.required_models):
            st = stats.get(alias)
            if st is None or not st.is_complete:
                return False, f"incomplete solver results for {alias}"
        if _eval_bool(self._tree, stats, self._all_aliases):
            return True, ""
        summary = _format_stats(stats, self.required_models)
        return False, f"condition not met ({self.expression}): {summary}"
