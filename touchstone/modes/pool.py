"""FIFO weighted async slot pool with live resizing, per-agent limits, and disk gating."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from ..capacity import (
    AgentLimit,
    DiskGate,
    LimitKey,
    active_disk_gate,
    canonical_agent_name,
    validate_agent_limits,
)


@dataclass
class _Waiter:
    requested: int
    keys: tuple[LimitKey, ...]


class SlotPool:
    """Bounds concurrent Harbor trials globally and per agent/model without deadlock."""

    def __init__(
        self,
        capacity: int,
        *,
        limits: Sequence[AgentLimit] = (),
        disk_gate: DiskGate | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("SlotPool capacity must be at least 1.")
        validated = validate_agent_limits(limits)
        self.capacity = capacity
        self._in_use = 0
        self._limits: dict[LimitKey, int] = {item.key: item.limit for item in validated}
        self._limit_in_use: dict[LimitKey, int] = {item.key: 0 for item in validated}
        self._disk_gate = disk_gate
        self._cond = asyncio.Condition()
        self._waiters: list[_Waiter] = []

    @property
    def in_use(self) -> int:
        """Number of trial slots currently held by running jobs."""
        return self._in_use

    def _matching_keys(self, agent: str | None, model: str | None) -> tuple[LimitKey, ...]:
        canon = canonical_agent_name(agent)
        if not canon or not self._limits:
            return ()
        keys: list[LimitKey] = []
        if (canon, None) in self._limits:
            keys.append((canon, None))
        clean_model = model.strip() if model and model.strip() else None
        if clean_model is not None and (canon, clean_model) in self._limits:
            keys.append((canon, clean_model))
        return tuple(keys)

    def _effective_weight(self, requested: int, keys: tuple[LimitKey, ...]) -> int:
        cap = self.capacity
        for key in keys:
            cap = min(cap, self._limits[key])
        return max(1, min(requested, cap))

    def _blocking_limits(self, waiter: _Waiter, weight: int) -> set[LimitKey]:
        return {k for k in waiter.keys if self._limit_in_use[k] + weight > self._limits[k]}

    def _blocked_by_earlier(self, waiter: _Waiter) -> bool:
        for earlier in self._waiters:
            if earlier is waiter:
                return False
            earlier_weight = self._effective_weight(earlier.requested, earlier.keys)
            blocked = self._blocking_limits(earlier, earlier_weight)
            if not blocked or blocked.intersection(waiter.keys):
                return True
        return False

    def _can_acquire(self, waiter: _Waiter) -> int | None:
        weight = self._effective_weight(waiter.requested, waiter.keys)
        if self._in_use + weight > self.capacity:
            return None
        if self._blocking_limits(waiter, weight):
            return None
        if self._blocked_by_earlier(waiter):
            return None
        return weight

    def _claim(self, weight: int, keys: tuple[LimitKey, ...]) -> None:
        self._in_use += weight
        for key in keys:
            self._limit_in_use[key] += weight

    def _release(self, weight: int, keys: tuple[LimitKey, ...]) -> None:
        self._in_use -= weight
        for key in keys:
            self._limit_in_use[key] -= weight

    async def resize(self, capacity: int) -> int:
        """Update pool capacity safely while jobs hold slots; return previous capacity."""
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("SlotPool capacity must be at least 1.")
        async with self._cond:
            previous = self.capacity
            self.capacity = capacity
            self._cond.notify_all()
            return previous

    def _limit_label(self, key: LimitKey) -> str:
        agent, model = key
        return f"{agent}:{model}" if model else agent

    def would_wait(
        self,
        slots: int = 1,
        *,
        agent: str | None = None,
        model: str | None = None,
    ) -> bool:
        """Return True when acquiring slots would currently block on capacity or limits."""
        probe = _Waiter(max(1, slots), self._matching_keys(agent, model))
        return self._can_acquire(probe) is None

    def waiting_summary(self) -> dict[str, Any]:
        """Snapshot of waiters by resource (slot, limit, disk) for live status reporting."""
        waiting_slots = 0
        waiting_limits: dict[str, int] = {}
        for waiter in self._waiters:
            weight = self._effective_weight(waiter.requested, waiter.keys)
            blocked = self._blocking_limits(waiter, weight)
            if not blocked:
                waiting_slots += 1
                continue
            for key in blocked:
                label = self._limit_label(key)
                waiting_limits[label] = waiting_limits.get(label, 0) + 1
        return {
            "capacity": self.capacity,
            "in_use": self._in_use,
            "waiting_slots": waiting_slots,
            "waiting_limits": waiting_limits,
            "waiting_disk": bool(self._disk_gate and self._disk_gate.is_waiting),
        }

    @contextlib.asynccontextmanager
    async def acquire(
        self,
        slots: int = 1,
        *,
        agent: str | None = None,
        model: str | None = None,
    ) -> AsyncIterator[int]:
        """Acquire up to ``slots`` trial slots respecting global and per-agent limits."""
        if self._disk_gate is not None:
            await self._disk_gate.wait_if_low()
        waiter = _Waiter(max(1, slots), self._matching_keys(agent, model))
        async with self._cond:
            self._waiters.append(waiter)
            try:
                while (granted := self._can_acquire(waiter)) is None:
                    await self._cond.wait()
                self._claim(granted, waiter.keys)
            finally:
                self._waiters.remove(waiter)
                self._cond.notify_all()
        try:
            if self._disk_gate is not None:
                await self._disk_gate.wait_if_low()
            with active_disk_gate(self._disk_gate):
                yield granted
        finally:
            async with self._cond:
                self._release(granted, waiter.keys)
                self._cond.notify_all()
