"""Unit tests for SlotPool: FIFO weighting, live resize, per-agent limits, and disk gating."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from touchstone.capacity import AgentLimit, DiskGate, parse_agent_limits
from touchstone.modes.pool import SlotPool


class TestSlotPoolBasicsAndResize:
    @pytest.mark.asyncio
    async def test_rejects_invalid_capacity_and_resize(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            SlotPool(0)
        with pytest.raises(ValueError, match="at least 1"):
            SlotPool(True)  # type: ignore[arg-type]
        pool = SlotPool(2)
        with pytest.raises(ValueError, match="at least 1"):
            await pool.resize(0)
        with pytest.raises(ValueError, match="at least 1"):
            await pool.resize(False)  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_fifo_preserves_order_for_heavy_waiter(self) -> None:
        pool = SlotPool(3)
        order: list[str] = []
        holder_ready = asyncio.Event()
        release_holder = asyncio.Event()

        async def holder() -> None:
            async with pool.acquire(2) as g:
                assert g == 2
                holder_ready.set()
                await release_holder.wait()

        async def waiter(label: str, slots: int) -> None:
            async with pool.acquire(slots) as g:
                order.append(f"{label}:{g}")

        t_hold = asyncio.create_task(holder())
        await holder_ready.wait()
        t_big = asyncio.create_task(waiter("big", 3))
        await asyncio.sleep(0.01)
        t_small = asyncio.create_task(waiter("small", 1))
        await asyncio.sleep(0.01)
        assert order == []
        release_holder.set()
        await asyncio.gather(t_hold, t_big, t_small)
        assert order == ["big:3", "small:1"]
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_resize_down_while_jobs_hold_slots_is_safe(self) -> None:
        pool = SlotPool(4)
        entered = [asyncio.Event() for _ in range(4)]
        release = [asyncio.Event() for _ in range(4)]
        fifth_started = asyncio.Event()

        async def hold(idx: int) -> None:
            async with pool.acquire(1):
                entered[idx].set()
                await release[idx].wait()

        async def fifth() -> None:
            async with pool.acquire(1):
                fifth_started.set()

        holders = [asyncio.create_task(hold(i)) for i in range(4)]
        await asyncio.gather(*(ev.wait() for ev in entered))
        assert pool.in_use == 4

        prev = await pool.resize(2)
        assert prev == 4 and pool.capacity == 2 and pool.in_use == 4

        t5 = asyncio.create_task(fifth())
        await asyncio.sleep(0.02)
        assert not fifth_started.is_set()

        # Releasing 2 of 4 leaves 2 in use (still at new capacity 2) -> 5th still waits.
        release[0].set()
        release[1].set()
        await asyncio.gather(holders[0], holders[1])
        await asyncio.sleep(0.02)
        assert pool.in_use == 2
        assert not fifth_started.is_set()

        # Releasing 3rd drops in_use to 1 (< 2) -> 5th acquires immediately.
        release[2].set()
        await holders[2]
        await asyncio.wait_for(fifth_started.wait(), timeout=1.0)
        release[3].set()
        await asyncio.gather(holders[3], t5)
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_resize_up_wakes_waiting_jobs_immediately(self) -> None:
        pool = SlotPool(1)
        first_entered = asyncio.Event()
        first_release = asyncio.Event()
        second_entered = asyncio.Event()

        async def first() -> None:
            async with pool.acquire(1):
                first_entered.set()
                await first_release.wait()

        async def second() -> None:
            async with pool.acquire(1):
                second_entered.set()

        t1 = asyncio.create_task(first())
        await first_entered.wait()
        t2 = asyncio.create_task(second())
        await asyncio.sleep(0.02)
        assert not second_entered.is_set()

        prev = await pool.resize(2)
        assert prev == 1 and pool.capacity == 2
        await asyncio.wait_for(second_entered.wait(), timeout=1.0)
        first_release.set()
        await asyncio.gather(t1, t2)
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_resize_down_reclamps_pending_heavy_waiter_without_deadlock(self) -> None:
        pool = SlotPool(4)
        hold_ready = asyncio.Event()
        hold_done = asyncio.Event()
        granted_heavy: list[int] = []

        async def holder() -> None:
            async with pool.acquire(2):
                hold_ready.set()
                await hold_done.wait()

        async def heavy() -> None:
            async with pool.acquire(4) as g:
                granted_heavy.append(g)

        t_hold = asyncio.create_task(holder())
        await hold_ready.wait()
        t_heavy = asyncio.create_task(heavy())
        await asyncio.sleep(0.02)

        # Shrink capacity below the waiter's requested 4 slots.
        await pool.resize(2)
        hold_done.set()
        await asyncio.wait_for(asyncio.gather(t_hold, t_heavy), timeout=1.0)
        assert granted_heavy == [2]
        assert pool.in_use == 0


class TestSlotPoolAgentLimits:
    @pytest.mark.asyncio
    async def test_one_capped_account_does_not_stall_other_models(self) -> None:
        limits = parse_agent_limits(["claude-code=1"])
        pool = SlotPool(4, limits=limits)

        claude_running = asyncio.Event()
        release_claude = asyncio.Event()
        claude2_started = asyncio.Event()
        codex_ran: list[int] = []

        async def claude_job(idx: int) -> None:
            async with pool.acquire(1, agent="claude-code", model="anthropic/opus"):
                if idx == 1:
                    claude_running.set()
                    await release_claude.wait()
                else:
                    claude2_started.set()

        async def codex_job(idx: int) -> None:
            async with pool.acquire(1, agent="codex", model="openai/gpt-5"):
                codex_ran.append(idx)

        c1 = asyncio.create_task(claude_job(1))
        await claude_running.wait()
        c2 = asyncio.create_task(claude_job(2))
        await asyncio.sleep(0.02)
        assert not claude2_started.is_set()
        summary = pool.waiting_summary()
        assert summary["waiting_limits"] == {"claude-code": 1}
        assert summary["waiting_slots"] == 0

        # Codex jobs arrive AFTER the blocked claude-code waiter and must NOT stall.
        codex_tasks = [asyncio.create_task(codex_job(i)) for i in range(3)]
        await asyncio.wait_for(asyncio.gather(*codex_tasks), timeout=1.0)
        assert sorted(codex_ran) == [0, 1, 2]
        assert not claude2_started.is_set()

        release_claude.set()
        await asyncio.wait_for(asyncio.gather(c1, c2), timeout=1.0)
        assert claude2_started.is_set()
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_model_specific_cap_does_not_stall_sibling_model(self) -> None:
        limits = parse_agent_limits([
            "claude-code=2",
            "claude-code:anthropic/opus=1",
        ])
        pool = SlotPool(4, limits=limits)
        opus1_ready = asyncio.Event()
        opus1_done = asyncio.Event()
        opus2_started = asyncio.Event()
        sonnet_started = asyncio.Event()

        async def run_model(model: str, ready: asyncio.Event | None, wait: asyncio.Event | None):
            async with pool.acquire(1, agent="claude-code", model=model):
                if ready is not None:
                    ready.set()
                if wait is not None:
                    await wait.wait()

        t_opus1 = asyncio.create_task(run_model("anthropic/opus", opus1_ready, opus1_done))
        await opus1_ready.wait()
        t_opus2 = asyncio.create_task(run_model("anthropic/opus", opus2_started, None))
        await asyncio.sleep(0.02)
        assert not opus2_started.is_set()

        # Sibling model under same agent uses remaining agent limit (1/2) without stalling.
        t_sonnet = asyncio.create_task(run_model("anthropic/sonnet", sonnet_started, None))
        await asyncio.wait_for(t_sonnet, timeout=1.0)
        assert sonnet_started.is_set()
        assert not opus2_started.is_set()

        opus1_done.set()
        await asyncio.wait_for(asyncio.gather(t_opus1, t_opus2), timeout=1.0)
        assert opus2_started.is_set()

    @pytest.mark.asyncio
    async def test_weighted_request_clamps_to_agent_limit_without_deadlock(self) -> None:
        limits = parse_agent_limits(["codex:openai/gpt-5=1", "agy-host=2"])
        pool = SlotPool(4, limits=limits)
        active_codex = 0
        max_codex = 0
        granted_values: list[int] = []

        async def run_codex() -> None:
            nonlocal active_codex, max_codex
            async with pool.acquire(3, agent="codex", model="openai/gpt-5") as g:
                granted_values.append(g)
                active_codex += 1
                max_codex = max(max_codex, active_codex)
                await asyncio.sleep(0.02)
                active_codex -= 1

        async def run_agy() -> None:
            async with pool.acquire(
                3, agent="touchstone.agents.agy_host:AgyHost", model=None
            ) as g:
                granted_values.append(g)
                await asyncio.sleep(0.01)

        await asyncio.wait_for(
            asyncio.gather(run_codex(), run_codex(), run_agy(), run_agy()),
            timeout=2.0,
        )
        assert max_codex == 1
        assert sorted(granted_values) == [1, 1, 2, 2]
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_heavy_contention_under_mixed_caps_and_resize_never_deadlocks(self) -> None:
        limits = (
            AgentLimit("claude-code", None, 2),
            AgentLimit("claude-code", "anthropic/opus", 1),
            AgentLimit("codex", None, 2),
        )
        pool = SlotPool(3, limits=limits)
        active = {"total": 0, "claude": 0, "opus": 0, "codex": 0}
        peaks = dict(active)

        async def worker(agent: str, model: str | None, req: int) -> None:
            async with pool.acquire(req, agent=agent, model=model) as g:
                active["total"] += g
                if agent == "claude-code":
                    active["claude"] += g
                    if model == "anthropic/opus":
                        active["opus"] += g
                elif agent == "codex":
                    active["codex"] += g
                for key in peaks:
                    peaks[key] = max(peaks[key], active[key])
                await asyncio.sleep(0.005)
                active["total"] -= g
                if agent == "claude-code":
                    active["claude"] -= g
                    if model == "anthropic/opus":
                        active["opus"] -= g
                elif agent == "codex":
                    active["codex"] -= g

        async def resizer() -> None:
            await asyncio.sleep(0.01)
            await pool.resize(2)
            await asyncio.sleep(0.01)
            await pool.resize(4)

        jobs = [
            worker("claude-code", "anthropic/opus", 2),
            worker("claude-code", "anthropic/opus", 1),
            worker("claude-code", "anthropic/sonnet", 2),
            worker("codex", "openai/gpt-5", 3),
            worker("codex", "openai/gpt-5", 1),
            worker("oracle", None, 2),
            worker("oracle", None, 1),
            resizer(),
        ]
        await asyncio.wait_for(asyncio.gather(*jobs), timeout=3.0)
        assert peaks["opus"] <= 1
        assert peaks["claude"] <= 2
        assert peaks["codex"] <= 2
        assert peaks["total"] <= 4
        assert pool.in_use == 0

    @pytest.mark.asyncio
    async def test_cancellation_while_waiting_wakes_next_waiter(self) -> None:
        pool = SlotPool(1)
        ready = asyncio.Event()
        release = asyncio.Event()
        third_done = asyncio.Event()

        async def hold() -> None:
            async with pool.acquire(1):
                ready.set()
                await release.wait()

        async def doomed() -> None:
            async with pool.acquire(1):
                pass

        async def third() -> None:
            async with pool.acquire(1):
                third_done.set()

        t1 = asyncio.create_task(hold())
        await ready.wait()
        t2 = asyncio.create_task(doomed())
        await asyncio.sleep(0.01)
        t3 = asyncio.create_task(third())
        await asyncio.sleep(0.01)

        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        release.set()
        await asyncio.wait_for(asyncio.gather(t1, t3), timeout=1.0)
        assert third_done.is_set()
        assert pool.in_use == 0


class TestSlotPoolDiskGate:
    @pytest.mark.asyncio
    async def test_disk_gate_waits_emits_once_and_continues(self, tmp_path: Path) -> None:
        free_state = {"mb": 1024}
        messages: list[str] = []
        gate = DiskGate(
            tmp_path,
            floor_mb=5120,
            poll_sec=0.01,
            on_wait=messages.append,
            free_mb_fn=lambda _: free_state["mb"],
        )
        pool = SlotPool(2, disk_gate=gate)
        started: list[int] = []

        async def job(idx: int) -> None:
            async with pool.acquire(1):
                started.append(idx)

        t1 = asyncio.create_task(job(1))
        t2 = asyncio.create_task(job(2))
        await asyncio.sleep(0.05)
        assert started == []
        assert gate.is_waiting is True
        assert pool.waiting_summary()["waiting_disk"] is True
        assert len(messages) == 1
        assert "1.0 GiB free" in messages[0] and "5.0 GiB" in messages[0]

        free_state["mb"] = 6000
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=1.0)
        assert sorted(started) == [1, 2]
        assert gate.is_waiting is False
        assert len(messages) == 1

        # Dropping low a second time notifies once again.
        free_state["mb"] = 512
        t3 = asyncio.create_task(job(3))
        await asyncio.sleep(0.04)
        assert len(messages) == 2
        free_state["mb"] = 6000
        await asyncio.wait_for(t3, timeout=1.0)
        assert 3 in started
