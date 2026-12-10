"""Multi-writer specs, fair job sharing, per-writer concurrency caps, and stats."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from harbor.models.trial.config import AgentConfig

from .agents import agent_config
from .author import AuthorUnit, job_addendum
from .conditions import _RESERVED_NAMES, _default_alias, parse_target
from .gate.record import kwargs_signature
from .ledger.keys import canonical_job_key

DropKind = Literal["author", "fence", "gate", "condition", "triage"]


@dataclass(frozen=True)
class AuthorSpec:
    """One task writer configured via ``--author`` or ``-a``/``-m``."""

    alias: str
    agent: str
    model: str | None = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    concurrency: int | None = None

    def agent_config(self, *, override_timeout_sec: float | None = None) -> AgentConfig:
        return agent_config(
            self.agent,
            self.model,
            kwargs=self.kwargs or None,
            override_timeout_sec=override_timeout_sec,
        )

    @property
    def canonical_agent(self) -> str:
        cfg = self.agent_config()
        return cfg.name or cfg.import_path or self.agent

    @property
    def label(self) -> str:
        return f"{self.agent}/{self.model}" if self.model else self.agent

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.canonical_agent, self.model or "", kwargs_signature(self.kwargs))

    def to_record(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "alias": self.alias,
            "agent": self.agent,
            "model": self.model or "",
        }
        if self.kwargs:
            entry["kwargs"] = dict(self.kwargs)
        return entry


def _parse_concurrency(raw_count: str, raw_spec: str) -> int:
    if not raw_count or not raw_count.isascii() or not raw_count.isdigit():
        raise ValueError(
            f"Invalid author concurrency '*{raw_count}' in {raw_spec!r}: "
            "expected a positive integer (e.g. *2)."
        )
    value = int(raw_count)
    if value < 1:
        raise ValueError(
            f"Invalid author concurrency '*{raw_count}' in {raw_spec!r}: must be at least 1."
        )
    return value


def _split_query_concurrency(head: str, query: str, raw: str) -> tuple[str, int | None]:
    if "*" in head:
        raise ValueError(
            f"Invalid author spec {raw!r}: place '*N' concurrency at the end (after '?k=v')."
        )
    if "*" not in query:
        return f"{head}?{query}", None
    query_part, raw_count = query.rsplit("*", 1)
    return f"{head}?{query_part}", _parse_concurrency(raw_count, raw)


def _split_author_concurrency(raw: str) -> tuple[str, int | None]:
    text = raw.strip()
    if not text:
        raise ValueError("Author spec cannot be empty.")
    head, sep, query = text.partition("?")
    if sep:
        return _split_query_concurrency(head, query, raw)
    if "*" not in head:
        return text, None
    spec_part, raw_count = head.rsplit("*", 1)
    if "*" in spec_part:
        raise ValueError(f"Invalid author spec {raw!r}: multiple '*N' suffixes.")
    return spec_part.strip(), _parse_concurrency(raw_count, raw)


def parse_author(raw: str) -> AuthorSpec:
    """Parse ``[ALIAS=]agent[:model][?k=v&...][*N]`` into a validated ``AuthorSpec``."""
    target_raw, concurrency = _split_author_concurrency(raw)
    target = parse_target(target_raw)
    return AuthorSpec(
        alias=target.alias,
        agent=target.agent,
        model=target.model,
        kwargs=dict(target.kwargs),
        concurrency=concurrency,
    )


def _validate_spec_concurrency(spec: AuthorSpec) -> None:
    conc = spec.concurrency
    if conc is None:
        return
    if isinstance(conc, bool) or not isinstance(conc, int) or conc < 1:
        raise ValueError(f"Author {spec.alias!r} concurrency must be at least 1, got {conc!r}.")


def _dedupe_authors(specs: Sequence[AuthorSpec]) -> tuple[AuthorSpec, ...]:
    out: list[AuthorSpec] = []
    seen: set[str] = set()
    for spec in specs:
        _validate_spec_concurrency(spec)
        if spec.alias in seen:
            raise ValueError(f"Duplicate author alias {spec.alias!r}.")
        seen.add(spec.alias)
        out.append(spec)
    return tuple(out)


def parse_authors(raws: Sequence[str]) -> tuple[AuthorSpec, ...]:
    """Parse one or more ``--author`` specs and ensure aliases are unique."""
    if not raws:
        raise ValueError("Pass at least one --author (or -a/--agent).")
    return _dedupe_authors([parse_author(raw) for raw in raws])


def author_from_agent_model(agent: str, model: str | None = None) -> AuthorSpec:
    """Build one ``AuthorSpec`` from the legacy ``-a``/``-m`` shorthand."""
    cleaned_agent = agent.strip()
    if not cleaned_agent:
        raise ValueError("Agent name cannot be empty.")
    cleaned_model = model.strip() if model and model.strip() else None
    alias = _default_alias(cleaned_agent, cleaned_model)
    if alias.lower() in _RESERVED_NAMES:
        alias = f"w_{alias}"
    return AuthorSpec(alias=alias, agent=cleaned_agent, model=cleaned_model)


def _coerce_authors(authors: Sequence[str | AuthorSpec]) -> tuple[AuthorSpec, ...]:
    parsed = [
        item if isinstance(item, AuthorSpec) else parse_author(item) for item in authors
    ]
    return _dedupe_authors(parsed)


def _resolve_shorthand(
    agent: str | None,
    model: str | None,
    *,
    required: bool,
    missing_message: str,
) -> tuple[AuthorSpec, ...]:
    has_agent = bool(agent and agent.strip())
    has_model = bool(model and model.strip())
    if has_model and not has_agent:
        raise ValueError("--model requires -a/--agent.")
    if has_agent:
        assert agent is not None
        return (author_from_agent_model(agent, model),)
    if required:
        raise ValueError(missing_message)
    return ()


def resolve_authors(
    authors: Sequence[str | AuthorSpec] | None = None,
    agent: str | None = None,
    model: str | None = None,
    *,
    required: bool = True,
    missing_message: str = "Pass -a/--agent or --author.",
) -> tuple[AuthorSpec, ...]:
    """Resolve repeatable ``--author`` specs or legacy ``-a``/``-m`` shorthand."""
    has_shorthand = bool((agent and agent.strip()) or (model and model.strip()))
    if authors and has_shorthand:
        raise ValueError("Pass either --author or -a/--agent (-m/--model), not both.")
    if authors:
        return _coerce_authors(authors)
    return _resolve_shorthand(agent, model, required=required, missing_message=missing_message)


def _writer_from_mapping(raw: Mapping[str, Any]) -> AuthorSpec | None:
    agent = raw.get("agent")
    if not isinstance(agent, str) or not agent.strip():
        return None
    raw_model = raw.get("model")
    model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    raw_alias = raw.get("alias")
    alias = (
        raw_alias.strip()
        if isinstance(raw_alias, str) and raw_alias.strip()
        else _default_alias(agent.strip(), model)
    )
    raw_kwargs = raw.get("kwargs")
    kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, Mapping) else {}
    return AuthorSpec(alias=alias, agent=agent.strip(), model=model, kwargs=kwargs)


def writer_from_manifest(manifest: Mapping[str, Any]) -> AuthorSpec | None:
    """Extract a task's writer from ``generation.json``, falling back to ``agent``/``model``."""
    raw_writer = manifest.get("writer")
    if isinstance(raw_writer, Mapping) and (parsed := _writer_from_mapping(raw_writer)):
        return parsed
    raw_agent = manifest.get("agent")
    if isinstance(raw_agent, str) and raw_agent.strip():
        raw_model = manifest.get("model")
        model = raw_model if isinstance(raw_model, str) else None
        return author_from_agent_model(raw_agent, model)
    return None


def resolve_task_writer(
    manifest: Mapping[str, Any], writers: Sequence[AuthorSpec]
) -> AuthorSpec:
    """Match a task's recorded writer against ``writers``, else fall back to ``writers[0]``."""
    recorded = writer_from_manifest(manifest)
    if recorded is not None:
        match = next((s for s in writers if s.identity == recorded.identity), None)
        if match is not None:
            return match
        if not writers:
            return recorded
    if not writers:
        raise ValueError("No writer configured to harden this task.")
    return writers[0]


class WriterJobStream:
    """Fair round-robin stream sharing surveyed jobs across one or more writers."""

    def __init__(self, plan: Mapping[str, Any], writers: Sequence[AuthorSpec]) -> None:
        if not writers:
            raise ValueError("WriterJobStream requires at least one writer.")
        self._jobs: list[dict[str, Any]] = list(plan["jobs"])
        self._shape: str = str(plan["shape"])
        self._internals: list[str] = list(plan["internals"])
        self._writers: tuple[AuthorSpec, ...] = tuple(writers)
        self._counts: dict[tuple[tuple[str, ...], tuple[str, str, str]], int] = {}
        self._pending: deque[tuple[int, AuthorUnit, AuthorSpec]] = deque()
        self._seq: int = 0

    @property
    def job_count(self) -> int:
        return len(self._jobs)

    @property
    def unit_cycle_len(self) -> int:
        return len(self._jobs) * len(self._writers)

    def _writer_for_seq(self, seq: int) -> AuthorSpec:
        m, w = len(self._jobs), len(self._writers)
        cycle = seq // m
        period = w // math.gcd(m, w)
        return self._writers[(seq + cycle // period) % w]

    def _generate_next(self) -> tuple[int, AuthorUnit, AuthorSpec]:
        seq = self._seq
        self._seq += 1
        job = self._jobs[seq % len(self._jobs)]
        writer = self._writer_for_seq(seq)
        key = (canonical_job_key(job), writer.identity)
        occ = self._counts.get(key, 0)
        self._counts[key] = occ + 1
        unit = AuthorUnit(job, occ, job_addendum(job, self._shape, self._internals))
        return seq, unit, writer

    def _pop_ready(
        self, can_start: Callable[[AuthorSpec], bool] | None
    ) -> tuple[int, AuthorUnit, AuthorSpec] | None:
        if not self._pending:
            return None
        if can_start is None:
            return self._pending.popleft()
        for idx, item in enumerate(self._pending):
            if can_start(item[2]):
                del self._pending[idx]
                return item
        return None

    def _next_or_buffered(self) -> tuple[int, AuthorUnit, AuthorSpec]:
        return self._pending.popleft() if self._pending else self._generate_next()

    def _scan_ready(
        self, can_start: Callable[[AuthorSpec], bool], max_skip: int
    ) -> tuple[int, AuthorUnit, AuthorSpec]:
        while True:
            item = self._generate_next()
            if can_start(item[2]):
                return item
            self._pending.append(item)
            if len(self._pending) > max_skip:
                return self._pending.popleft()

    def next_unit(
        self,
        can_start: Callable[[AuthorSpec], bool] | None = None,
        *,
        max_skip: int = 0,
    ) -> tuple[int, AuthorUnit, AuthorSpec]:
        if (ready := self._pop_ready(can_start)) is not None:
            return ready
        if can_start is None or max_skip <= 0 or len(self._pending) >= max_skip:
            return self._next_or_buffered()
        return self._scan_ready(can_start, max_skip)


def assign_writer_units(
    plan: Mapping[str, Any], writers: Sequence[AuthorSpec], n: int | None
) -> list[tuple[AuthorUnit, AuthorSpec]]:
    """Assign ``n`` (or ``len(plan['jobs'])``) surveyed jobs fairly across ``writers``."""
    count = n or len(plan["jobs"])
    stream = WriterJobStream(plan, writers)
    return [(unit, writer) for _, unit, writer in (stream.next_unit() for _ in range(count))]


class WriterPool:
    """Per-writer concurrency caps (``*N``) always acquired before ``SlotPool``."""

    def __init__(self, writers: Sequence[AuthorSpec]) -> None:
        self._caps: dict[str, int] = {
            w.alias: w.concurrency for w in writers if w.concurrency is not None
        }
        self._active: dict[str, int] = {alias: 0 for alias in self._caps}
        self._cond = asyncio.Condition()

    def has_capacity(self, writer: AuthorSpec) -> bool:
        cap = self._caps.get(writer.alias)
        return cap is None or self._active[writer.alias] < cap

    def max_skip(self) -> int:
        if not self._caps:
            return 0
        return max(1, max(self._caps.values()) - 1)

    @contextlib.asynccontextmanager
    async def acquire(self, writer: AuthorSpec | None) -> AsyncIterator[None]:
        if writer is None or writer.alias not in self._caps:
            yield
            return
        alias = writer.alias
        cap = self._caps[alias]
        async with self._cond:
            while self._active[alias] >= cap:
                await self._cond.wait()
            self._active[alias] += 1
        try:
            yield
        finally:
            async with self._cond:
                self._active[alias] -= 1
                self._cond.notify_all()


@dataclass
class _WriterCounts:
    attempted: int = 0
    kept: int = 0
    dropped_author: int = 0
    dropped_fence: int = 0
    dropped_gate: int = 0
    dropped_condition: int = 0
    dropped_triage: int = 0

    def to_dict(self) -> dict[str, int]:
        dropped = (
            self.dropped_author
            + self.dropped_fence
            + self.dropped_gate
            + self.dropped_condition
            + self.dropped_triage
        )
        return {
            "attempted": self.attempted,
            "kept": self.kept,
            "dropped": dropped,
            "dropped_author": self.dropped_author,
            "dropped_fence": self.dropped_fence,
            "dropped_gate": self.dropped_gate,
            "dropped_condition": self.dropped_condition,
            "dropped_triage": self.dropped_triage,
        }


class WriterTracker:
    """Per-writer attempted, kept, and dropped counters for one run."""

    def __init__(self, writers: Sequence[AuthorSpec] = ()) -> None:
        self._counts: dict[str, _WriterCounts] = {w.alias: _WriterCounts() for w in writers}

    def _entry(self, writer: AuthorSpec | str | None) -> _WriterCounts | None:
        if writer is None:
            return None
        alias = writer.alias if isinstance(writer, AuthorSpec) else writer.strip()
        if not alias:
            return None
        return self._counts.setdefault(alias, _WriterCounts())

    def record_attempt(self, writer: AuthorSpec | str | None) -> None:
        if (entry := self._entry(writer)) is not None:
            entry.attempted += 1

    def record_kept(self, writer: AuthorSpec | str | None) -> None:
        if (entry := self._entry(writer)) is not None:
            entry.kept += 1

    def record_drop(self, writer: AuthorSpec | str | None, kind: DropKind) -> None:
        if (entry := self._entry(writer)) is None:
            return
        attr = f"dropped_{kind}"
        setattr(entry, attr, getattr(entry, attr) + 1)

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {alias: counts.to_dict() for alias, counts in self._counts.items()}


def format_writer_summary_line(writer_stats: Mapping[str, Mapping[str, int]]) -> str:
    """Format a compact one-line per-writer kept/dropped summary for CLI output."""
    if not writer_stats:
        return ""
    parts = [
        f"{alias} kept={int(stats.get('kept', 0))} dropped={int(stats.get('dropped', 0))}"
        for alias, stats in writer_stats.items()
    ]
    return "Writers: " + ", ".join(parts)
