"""Unit tests for multi-writer specs, fair job sharing, concurrency caps, and stats."""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest

from touchstone.modes.pool import SlotPool
from touchstone.writers import (
    AuthorSpec,
    WriterJobStream,
    WriterPool,
    WriterTracker,
    assign_writer_units,
    author_from_agent_model,
    format_writer_summary_line,
    parse_author,
    parse_authors,
    resolve_authors,
    resolve_task_writer,
    writer_from_manifest,
)


def _plan(n_jobs: int) -> dict[str, object]:
    return {
        "shape": "code",
        "internals": [],
        "jobs": [{"name": f"job-{i}", "description": f"desc {i}"} for i in range(n_jobs)],
    }


class TestAuthorSpecParsing:
    def test_parses_alias_agent_model_kwargs_and_concurrency(self) -> None:
        w1 = parse_author("w1=claude-code:anthropic/claude-opus-4-5")
        assert (w1.alias, w1.agent, w1.model, w1.kwargs, w1.concurrency) == (
            "w1",
            "claude-code",
            "anthropic/claude-opus-4-5",
            {},
            None,
        )
        assert w1.agent_config().name == "claude-code"
        assert w1.agent_config().model_name == "anthropic/claude-opus-4-5"

        w2 = parse_author("w2=codex:openai/gpt-5?reasoning_effort=xhigh*3")
        assert (w2.alias, w2.agent, w2.model, w2.concurrency) == (
            "w2",
            "codex",
            "openai/gpt-5",
            3,
        )
        assert w2.kwargs == {"reasoning_effort": "xhigh"}
        cfg2 = w2.agent_config(override_timeout_sec=7200)
        assert cfg2.kwargs == {"reasoning_effort": "xhigh"}
        assert cfg2.override_timeout_sec == 7200.0

        w3 = parse_author("claude-code:anthropic/claude-sonnet-4-5*2")
        assert (w3.alias, w3.concurrency) == ("claude-sonnet-4-5", 2)

        w4 = parse_author("agy=agy-host*2")
        assert (w4.alias, w4.agent, w4.model, w4.concurrency) == ("agy", "agy-host", None, 2)
        assert w4.canonical_agent == "touchstone.agents.agy_host:AgyHost"

        w5 = parse_author("agy=agy-host?timeout_sec=600*4")
        assert w5.kwargs == {"timeout_sec": 600}
        assert w5.concurrency == 4

        w6 = parse_author("custom=my.pkg:MyAgent:org/model-v1*2")
        assert (w6.alias, w6.agent, w6.model, w6.concurrency) == (
            "custom",
            "my.pkg:MyAgent",
            "org/model-v1",
            2,
        )

        # Model tags containing colons work cleanly with *N and ?k=v.
        w7 = parse_author("loc=terminus-2:ollama/llama3:8b?max_turns=25*2")
        assert (w7.model, w7.kwargs, w7.concurrency) == ("ollama/llama3:8b", {"max_turns": 25}, 2)

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "*2",
            "w=claude-code",
            "w=claude-code:anthropic/m*0",
            "w=claude-code:anthropic/m*-1",
            "w=claude-code:anthropic/m*+2",
            "w=claude-code:anthropic/m*abc",
            "w=claude-code:anthropic/m*",
            "w=claude-code:anthropic/m*1.5",
            "w=claude-code:anthropic/m*2*3",
            "w=codex:openai/gpt-5*2?reasoning_effort=xhigh",
            "w=codex:openai/gpt-5?*2",
            "w=codex:openai/gpt-5?unknown_opt=1*2",
            "w=codex:openai/gpt-5?reasoning_effort=turbo*2",
            "fails=claude-code:anthropic/m*2",
        ],
    )
    def test_rejects_invalid_author_specs(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_author(bad)

    def test_parse_authors_and_resolve_authors_validation(self) -> None:
        pair = parse_authors(
            [
                "w1=claude-code:anthropic/m1*2",
                "w2=codex:openai/m2?reasoning_effort=high*1",
            ]
        )
        assert [w.alias for w in pair] == ["w1", "w2"]

        with pytest.raises(ValueError, match="at least one"):
            parse_authors([])
        with pytest.raises(ValueError, match="Duplicate author alias"):
            parse_authors(["w1=claude-code:a/m1", "w1=codex:b/m2"])
        with pytest.raises(ValueError, match="Duplicate author alias"):
            parse_authors(["claude-code:a/same", "codex:b/same"])

        # Legacy -a/-m shorthand accepts bare agent names without model.
        legacy = resolve_authors(None, "claude-code", None)
        assert len(legacy) == 1
        assert (legacy[0].agent, legacy[0].model, legacy[0].concurrency) == (
            "claude-code",
            None,
            None,
        )
        legacy_m = resolve_authors(None, "claude-code", "anthropic/m1")
        assert (legacy_m[0].alias, legacy_m[0].model) == ("m1", "anthropic/m1")

        # Reserved agent name via shorthand gets a safe alias.
        reserved_short = author_from_agent_model("fails", None)
        assert reserved_short.alias == "w_fails"

        # Mixing --author and -a/-m is rejected.
        with pytest.raises(ValueError, match="not both"):
            resolve_authors(["w1=claude-code:a/m1"], "claude-code", None)
        with pytest.raises(ValueError, match="not both"):
            resolve_authors(["w1=claude-code:a/m1"], None, "a/m1")
        with pytest.raises(ValueError, match="--model requires -a/--agent"):
            resolve_authors(None, None, "a/m1")
        with pytest.raises(ValueError, match="Pass -a/--agent"):
            resolve_authors(None, None, None, required=True)
        assert resolve_authors(None, None, None, required=False) == ()

        # Pre-parsed AuthorSpec validation catches bad concurrency.
        bad_spec = AuthorSpec(alias="w", agent="claude-code", model="a/m", concurrency=0)
        with pytest.raises(ValueError, match="concurrency"):
            resolve_authors([bad_spec])


class TestManifestAndTaskWriterResolution:
    def test_reads_writer_from_manifest_and_falls_back_to_agent_model(self) -> None:
        w = parse_author("w1=codex:openai/gpt-5?reasoning_effort=xhigh*2")
        rec = w.to_record()
        assert rec == {
            "alias": "w1",
            "agent": "codex",
            "model": "openai/gpt-5",
            "kwargs": {"reasoning_effort": "xhigh"},
        }
        parsed = writer_from_manifest({"writer": rec, "agent": "ignored"})
        assert parsed is not None
        assert parsed.alias == "w1"
        assert parsed.identity == w.identity

        legacy = writer_from_manifest({"agent": "claude-code", "model": "anthropic/m1"})
        assert legacy is not None
        assert (legacy.agent, legacy.model) == ("claude-code", "anthropic/m1")
        assert writer_from_manifest({}) is None

        w_other = parse_author("w2=claude-code:anthropic/m1*1")
        # Matches configured writer by identity, inheriting its concurrency cap.
        matched = resolve_task_writer({"writer": rec}, [w_other, w])
        assert matched == w
        assert matched.concurrency == 2
        # Unknown recorded writer falls back to configured writers[0].
        fallback = resolve_task_writer({"agent": "unknown-agent"}, [w_other, w])
        assert fallback == w_other


class TestFairJobSharing:
    @pytest.mark.parametrize(
        "n_jobs, n_writers, total",
        [
            (5, 2, 10),
            (6, 2, 12),
            (6, 4, 24),
            (5, 3, 15),
            (4, 3, 12),
            (5, 1, 7),
        ],
    )
    def test_fair_prefix_balance_and_full_job_coverage_across_writers(
        self, n_jobs: int, n_writers: int, total: int
    ) -> None:
        writers = tuple(
            parse_author(f"w{i}=claude-code:org/m{i}") for i in range(n_writers)
        )
        assigned = assign_writer_units(_plan(n_jobs), writers, total)
        assert len(assigned) == total

        # Every prefix stays balanced within 1 unit across all writers.
        counts: Counter[str] = Counter({w.alias: 0 for w in writers})
        for _unit, writer in assigned:
            counts[writer.alias] += 1
            assert max(counts.values()) - min(counts.values()) <= 1

        # Across n_jobs * n_writers units, every job is visited by every writer once at occ=0.
        if total == n_jobs * n_writers:
            pairs = {(unit.job["name"], writer.alias, unit.occurrence) for unit, writer in assigned}
            expected = {
                (f"job-{j}", f"w{i}", 0) for j in range(n_jobs) for i in range(n_writers)
            }
            assert pairs == expected

    def test_distinct_aliases_with_same_identity_increment_occurrence(self) -> None:
        w1 = parse_author("a1=claude-code:org/m1")
        w2 = parse_author("a2=claude-code:org/m1")
        assigned = assign_writer_units(_plan(2), (w1, w2), 4)
        # job-0 gets occ=0 for a1, then occ=1 for a2 so ledger keys never collide.
        job0_occs = [(w.alias, u.occurrence) for u, w in assigned if u.job["name"] == "job-0"]
        assert job0_occs == [("a1", 0), ("a2", 1)]


class TestWriterPoolAndDeadlockFreedom:
    @pytest.mark.asyncio
    async def test_per_writer_caps_and_shared_slot_pool_hold_without_deadlock(self) -> None:
        w1 = parse_author("w1=claude-code:org/m1*1")
        w2 = parse_author("w2=codex:org/m2*2")
        writer_pool = WriterPool((w1, w2))
        slot_pool = SlotPool(3)
        stream = WriterJobStream(_plan(6), (w1, w2))

        active_by_writer: dict[str, int] = {"w1": 0, "w2": 0}
        max_by_writer: dict[str, int] = {"w1": 0, "w2": 0}
        active_slots = 0
        max_slots = 0
        handled: Counter[str] = Counter()
        remaining = 8

        async def worker() -> None:
            nonlocal active_slots, max_slots, remaining
            while remaining > 0:
                remaining -= 1
                skip = min(writer_pool.max_skip(), remaining)
                _, _unit, writer = stream.next_unit(writer_pool.has_capacity, max_skip=skip)
                async with writer_pool.acquire(writer):
                    active_by_writer[writer.alias] += 1
                    max_by_writer[writer.alias] = max(
                        max_by_writer[writer.alias], active_by_writer[writer.alias]
                    )
                    try:
                        async with slot_pool.acquire(1):
                            active_slots += 1
                            max_slots = max(max_slots, active_slots)
                            try:
                                await asyncio.sleep(0.02)
                            finally:
                                active_slots -= 1
                    finally:
                        active_by_writer[writer.alias] -= 1
                # Interleave gate/solver SlotPool work AND an own-writer harden pass!
                async with slot_pool.acquire(2):
                    active_slots += 2
                    max_slots = max(max_slots, active_slots)
                    try:
                        await asyncio.sleep(0.005)
                    finally:
                        active_slots -= 2
                async with writer_pool.acquire(writer):
                    active_by_writer[writer.alias] += 1
                    max_by_writer[writer.alias] = max(
                        max_by_writer[writer.alias], active_by_writer[writer.alias]
                    )
                    try:
                        async with slot_pool.acquire(1):
                            await asyncio.sleep(0.005)
                    finally:
                        active_by_writer[writer.alias] -= 1
                handled[writer.alias] += 1

        await asyncio.wait_for(
            asyncio.gather(*(worker() for _ in range(4))),
            timeout=5.0,
        )
        assert max_by_writer["w1"] == 1
        assert 1 <= max_by_writer["w2"] <= 2
        assert max_slots <= 3
        assert handled["w1"] == 4 and handled["w2"] == 4


class TestWriterTracker:
    def test_tracks_attempts_keeps_drops_and_formats_summary(self) -> None:
        w1 = parse_author("w1=claude-code:org/m1")
        w2 = parse_author("w2=codex:org/m2")
        tracker = WriterTracker((w1, w2))
        tracker.record_attempt(w1)
        tracker.record_kept(w1)
        tracker.record_attempt(w1)
        tracker.record_drop(w1, "gate")
        tracker.record_attempt(w2)
        tracker.record_drop(w2, "condition")
        tracker.record_attempt(w2)
        tracker.record_drop(w2, "author")

        snap = tracker.snapshot()
        assert snap["w1"] == {
            "attempted": 2,
            "kept": 1,
            "dropped": 1,
            "dropped_author": 0,
            "dropped_fence": 0,
            "dropped_gate": 1,
            "dropped_condition": 0,
            "dropped_triage": 0,
        }
        assert snap["w2"]["kept"] == 0
        assert snap["w2"]["dropped"] == 2
        assert snap["w2"]["dropped_author"] == 1
        assert snap["w2"]["dropped_condition"] == 1
        assert (
            format_writer_summary_line(snap)
            == "Writers: w1 kept=1 dropped=1, w2 kept=0 dropped=2"
        )
        assert format_writer_summary_line({}) == ""
