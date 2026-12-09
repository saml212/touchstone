"""FIFO weighted async slot pool bounding total concurrent Harbor trials."""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator


class SlotPool:
    """Bounds total concurrent Harbor trials across authoring, gating, and target solvers."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("SlotPool capacity must be at least 1.")
        self.capacity = capacity
        self._available = capacity
        self._cond = asyncio.Condition()
        self._waiters: deque[object] = deque()

    def _can_acquire(self, token: object, weight: int) -> bool:
        return bool(self._waiters) and self._waiters[0] is token and self._available >= weight

    @contextlib.asynccontextmanager
    async def acquire(self, slots: int = 1) -> AsyncIterator[int]:
        """Acquire ``min(slots, capacity)`` trial slots in FIFO order and release on exit."""
        weight = max(1, min(slots, self.capacity))
        token = object()
        async with self._cond:
            self._waiters.append(token)
            try:
                while not self._can_acquire(token, weight):
                    await self._cond.wait()
                self._available -= weight
            finally:
                self._waiters.remove(token)
                self._cond.notify_all()
        try:
            yield weight
        finally:
            async with self._cond:
                self._available += weight
                self._cond.notify_all()
