"""Tests for target model parsing, pass-rate bands, and keep-condition expressions."""

from __future__ import annotations

import pytest

from touchstone.conditions import (
    Band,
    Condition,
    ModelStats,
    parse_band,
    parse_target,
    parse_targets,
)


def _stats(
    alias: str,
    passes: int,
    runs: int,
    *,
    graded: int | None = None,
    metrics: dict[str, tuple[float, ...]] | None = None,
    rewards: tuple[float, ...] = (),
) -> ModelStats:
    g = runs if graded is None else graded
    return ModelStats(
        alias=alias,
        agent="claude-code",
        model=f"provider/{alias}",
        runs=runs,
        graded=g,
        passes=passes,
        failures=g - passes,
        rewards=rewards,
        metrics=metrics or {},
    )


class TestTargetParsing:
    def test_parses_aliases_harbor_agents_and_import_paths(self) -> None:
        t1 = parse_target("opus=claude-code:anthropic/claude-opus-4-5")
        assert (t1.alias, t1.agent, t1.model) == (
            "opus",
            "claude-code",
            "anthropic/claude-opus-4-5",
        )
        assert t1.agent_config().name == "claude-code"
        assert t1.agent_config().model_name == "anthropic/claude-opus-4-5"

        t2 = parse_target("neon=agy-host:gemini-4-neon-xhigh")
        assert t2.alias == "neon"
        assert t2.agent_config().import_path == "touchstone.agents.agy_host:AgyHost"
        assert t2.agent_config().model_name == "gemini-4-neon-xhigh"

        t3 = parse_target("agy=agy-host")
        assert (t3.alias, t3.agent, t3.model) == ("agy", "agy-host", None)

        # Implicit alias from model short name and colon inside model name.
        t4 = parse_target("codex:openai/gpt-5")
        assert (t4.alias, t4.agent, t4.model) == ("gpt-5", "codex", "openai/gpt-5")
        t5 = parse_target("local=terminus-2:ollama/llama3:8b")
        assert (t5.alias, t5.agent, t5.model) == ("local", "terminus-2", "ollama/llama3:8b")

        # Custom module:Class with and without model.
        t6 = parse_target("custom=my.pkg:MyAgent")
        assert (t6.alias, t6.agent, t6.model) == ("custom", "my.pkg:MyAgent", None)
        t7 = parse_target("custom2=my.pkg:MyAgent:org/model-v1")
        assert (t7.alias, t7.agent, t7.model) == ("custom2", "my.pkg:MyAgent", "org/model-v1")
        # Harbor's control agents take no model.
        t8 = parse_target("ok=oracle")
        assert (t8.alias, t8.agent, t8.model) == ("ok", "oracle", None)
        assert parse_target("dud=nop").model is None

    def test_rejects_missing_model_for_harbor_agent_and_duplicates(self) -> None:
        with pytest.raises(ValueError, match="requires a model"):
            parse_target("opus=claude-code")
        with pytest.raises(ValueError, match="Duplicate target alias"):
            parse_targets(["opus=claude-code:a/m1", "opus=codex:b/m2"])
        with pytest.raises(ValueError, match="reserved"):
            parse_target("fails=claude-code:a/m1")
        with pytest.raises(ValueError, match="at least one"):
            parse_targets([])

    def test_parses_and_validates_target_query_kwargs(self) -> None:
        t1 = parse_target("astra=codex:openai/gpt-6.2?reasoning_effort=xhigh")
        assert (t1.alias, t1.agent, t1.model) == ("astra", "codex", "openai/gpt-6.2")
        assert t1.kwargs == {"reasoning_effort": "xhigh"}
        cfg1 = t1.agent_config()
        assert cfg1.name == "codex"
        assert cfg1.model_name == "openai/gpt-6.2"
        assert cfg1.kwargs == {"reasoning_effort": "xhigh"}

        # Implicit alias is derived from the model without being fooled by '=' in the query.
        t_no_alias = parse_target("codex:openai/gpt-6.2?reasoning_effort=low")
        assert t_no_alias.alias == "gpt-6_2"
        assert t_no_alias.kwargs == {"reasoning_effort": "low"}

        # Multiple typed kwargs, JSON structures, and colon inside model tag.
        t2 = parse_target(
            "t2=terminus-2:ollama/llama3:8b?"
            'reasoning_effort=xhigh&max_turns=40&temperature=0.2&record_terminal_session=false'
            '&llm_call_kwargs={"extra_body":{"k":1}}&session_id_headers=["X-Run"]'
        )
        assert t2.model == "ollama/llama3:8b"
        assert t2.kwargs == {
            "reasoning_effort": "xhigh",
            "max_turns": 40,
            "temperature": 0.2,
            "record_terminal_session": False,
            "llm_call_kwargs": {"extra_body": {"k": 1}},
            "session_id_headers": ["X-Run"],
        }
        assert t2.agent_config().kwargs == t2.kwargs

        # Percent-encoded values and Python literal booleans.
        t3 = parse_target(
            "cc=claude-code:anthropic/claude-opus-4-5?"
            "append_system_prompt=Be%20brief%26clear&disable_web_search=True&max_turns=15"
        )
        assert t3.kwargs == {
            "append_system_prompt": "Be brief&clear",
            "disable_web_search": True,
            "max_turns": 15,
        }

        # Touchstone aliases validate through their options models.
        t4 = parse_target("neon=agy-host?timeout_sec=600")
        assert t4.kwargs == {"timeout_sec": 600}
        assert t4.agent_config().kwargs == {"timeout_sec": 600}

        t5 = parse_target(
            "stealth=terminus-2-realism:openai/gpt-5?reasoning_effort=high&tmux_session_name=work"
        )
        assert t5.kwargs == {"reasoning_effort": "high", "tmux_session_name": "work"}
        assert t5.agent_config().kwargs == t5.kwargs

        # Same (agent, model) with distinct aliases and kwargs parses cleanly.
        pair = parse_targets(
            [
                "low=codex:openai/gpt-6.2?reasoning_effort=low",
                "high=codex:openai/gpt-6.2?reasoning_effort=xhigh",
            ]
        )
        assert [p.kwargs["reasoning_effort"] for p in pair] == ["low", "xhigh"]

    @pytest.mark.parametrize(
        "bad_spec",
        [
            "?reasoning_effort=xhigh",
            "astra=codex:openai/gpt-6.2?",
            "astra=codex:openai/gpt-6.2?   ",
            "astra=codex:openai/gpt-6.2?reasoning_effort=xhigh&",
            "astra=codex:openai/gpt-6.2?&reasoning_effort=xhigh",
            "astra=codex:openai/gpt-6.2?reasoning_effort=xhigh&&web_search=live",
            "astra=codex:openai/gpt-6.2?reasoning_effort",
            "astra=codex:openai/gpt-6.2?=xhigh",
            "astra=codex:openai/gpt-6.2?123=xhigh",
            "astra=codex:openai/gpt-6.2?bad-key=1",
            "astra=codex:openai/gpt-6.2?reasoning_effort=",
            "astra=codex:openai/gpt-6.2?reasoning_effort=low&reasoning_effort=high",
            "t2=terminus-2:openai/gpt-5?temperature=NaN",
            "t2=terminus-2:openai/gpt-5?temperature=Infinity",
            "astra=codex:openai/gpt-6.2?unknown_opt=1",
            "astra=codex:openai/gpt-6.2?reasoning_effort=turbo",
            "cc=claude-code:anthropic/claude-opus-4-5?max_turns=abc",
            "astra=codex:openai/gpt-6.2?model_api_key_name=CUSTOM_KEY",
            "neon=agy-host?reasoning_effort=high",
            "neon=agy-host?unknown_opt=1",
            "neon=agy-host?timeout_sec=0",
            "stealth=terminus-2-realism:openai/gpt-5?pane_log_path=/logs/bad.pane",
            "ok=oracle?foo=bar",
            "ok=oracle?reasoning_effort=high",
            "dud=nop?foo=bar",
            "bad=not-a-harbor-agent:org/m?foo=bar",
            "bad=no.such.mod:Agent?foo=bar",
        ],
    )
    def test_rejects_invalid_target_query_or_agent_options(self, bad_spec: str) -> None:
        with pytest.raises(ValueError):
            parse_target(bad_spec)


class TestBandParsing:
    def test_parses_overall_and_per_model_bands(self) -> None:
        aliases = {"opus", "neon"}
        assert parse_band("0.1-0.6", aliases) == Band(0.1, 0.6, None)
        assert parse_band("0.0..0.5", aliases) == Band(0.0, 0.5, None)
        assert parse_band("opus=0.0-0.34", aliases) == Band(0.0, 0.34, "opus")

    def test_rejects_invalid_bands(self) -> None:
        aliases = {"opus"}
        with pytest.raises(ValueError, match="Unknown model alias"):
            parse_band("neon=0.0-0.5", aliases)
        with pytest.raises(ValueError, match="exceeds max"):
            parse_band("0.8-0.2", aliases)
        with pytest.raises(ValueError, match="between 0 and 1"):
            parse_band("0.0-1.5", aliases)
        with pytest.raises(ValueError, match="Invalid band"):
            parse_band("0.5", aliases)


class TestConditionExpressions:
    def test_fails_passes_boolean_combinators_and_required_runs(self) -> None:
        aliases = {"opus", "neon", "gpt"}
        c_single = Condition.parse("fails(opus, 3)", aliases)
        assert c_single.required_models == frozenset({"opus"})
        assert c_single.min_runs(3) == {"opus": 3}
        assert c_single.min_runs(1) == {"opus": 3}  # inferred up to 3

        assert c_single.evaluate({"opus": _stats("opus", 0, 3)})[0] is True
        ok, reason = c_single.evaluate({"opus": _stats("opus", 1, 3)})
        assert ok is False and "opus=1/3" in reason

        c_and = Condition.parse("fails(opus, 3) and fails(neon, 3)", aliases)
        assert c_and.required_models == frozenset({"opus", "neon"})
        assert c_and.evaluate({"opus": _stats("opus", 0, 3), "neon": _stats("neon", 0, 3)})[0]
        assert not c_and.evaluate({"opus": _stats("opus", 0, 3), "neon": _stats("neon", 1, 3)})[0]

        c_or = Condition.parse("fails(opus, 3) or fails(neon, 3)", aliases)
        assert c_or.evaluate({"opus": _stats("opus", 2, 3), "neon": _stats("neon", 0, 3)})[0]
        assert not c_or.evaluate({"opus": _stats("opus", 1, 3), "neon": _stats("neon", 1, 3)})[0]

        c_sep = Condition.parse("fails(opus, 3) and passes(neon, 1) and not all_fail(gpt)", aliases)
        assert c_sep.evaluate(
            {
                "opus": _stats("opus", 0, 3),
                "neon": _stats("neon", 1, 3),
                "gpt": _stats("gpt", 1, 3),
            }
        )[0]
        assert not c_sep.evaluate(
            {
                "opus": _stats("opus", 0, 3),
                "neon": _stats("neon", 1, 3),
                "gpt": _stats("gpt", 0, 3),
            }
        )[0]

    def test_pass_rate_comparisons_chained_bounds_and_benchmark_bands(self) -> None:
        aliases = {"opus", "neon"}
        c_rate = Condition.parse("0.1 <= rate(opus) <= 0.5 and overall_rate() <= 0.6", aliases)
        assert c_rate.evaluate({"opus": _stats("opus", 1, 3), "neon": _stats("neon", 2, 3)})[0]
        assert not c_rate.evaluate({"opus": _stats("opus", 0, 3), "neon": _stats("neon", 1, 3)})[0]

        c_bands = Condition.from_bands(
            [Band(0.2, 0.7, None), Band(0.0, 0.34, "opus")],
            aliases,
        )
        assert c_bands.evaluate({"opus": _stats("opus", 1, 3), "neon": _stats("neon", 2, 3)})[0]
        assert not c_bands.evaluate({"opus": _stats("opus", 2, 3), "neon": _stats("neon", 2, 3)})[0]
        # Hyphenated alias works via quoted string in band()
        c_hyph = Condition.from_bands([Band(0.0, 0.5, "gpt-5")], {"gpt-5"})
        assert c_hyph.evaluate({"gpt-5": _stats("gpt-5", 1, 3)})[0]

    def test_fails_closed_on_incomplete_or_missing_model_stats(self) -> None:
        c = Condition.parse("fails(opus, 3)", {"opus"})
        ok, why = c.evaluate({"opus": _stats("opus", 0, 3, graded=2)})
        assert ok is False and "incomplete" in why
        ok2, why2 = c.evaluate({})
        assert ok2 is False and "incomplete" in why2

    @pytest.mark.parametrize(
        "bad_expr",
        [
            "",
            "__import__('os').system('ls')",
            "fails(unknown_model, 3)",
            "fails(opus, 0)",
            "fails(opus, -1)",
            "fails(opus, 1.5)",
            "unknown_fn(opus, 3)",
            "rate(opus) + 1",
            "band(opus, 0.8, 0.2)",
            "band(opus, 0.0, 1.5)",
            "fails(opus, n=3)",
            "1 in [1, 2]",
        ],
    )
    def test_rejects_unsafe_or_invalid_expressions(self, bad_expr: str) -> None:
        with pytest.raises(ValueError):
            Condition.parse(bad_expr, {"opus", "neon"})

    def test_zero_pass_targets_identifies_conditions_accepting_zero_of_k(self) -> None:
        two = {"opus", "neon"}
        # Single-target and multi-target conditions that accept 0/k:
        assert Condition.parse("fails(opus, 3)", two).zero_pass_targets(3) == ("opus",)
        assert Condition.parse("all_fail(opus)", two).zero_pass_targets(3) == ("opus",)
        assert Condition.parse("band(opus, 0.0, 0.5)", two).zero_pass_targets(3) == ("opus",)
        assert Condition.parse("rate(opus) <= 0.34", two).zero_pass_targets(3) == ("opus",)
        assert Condition.parse("not passes(opus, 1)", two).zero_pass_targets(3) == ("opus",)
        assert Condition.parse("fails(opus, 3) and passes(neon, 1)", two).zero_pass_targets(
            3
        ) == ("opus",)
        assert Condition.parse("rate(opus) > rate(neon)", two).zero_pass_targets(3) == ("neon",)
        assert Condition.parse("overall_band(0.2, 0.7)", two).zero_pass_targets(3) == (
            "neon",
            "opus",
        )
        assert Condition.parse("overall_band(0.5, 0.9)", two).zero_pass_targets(3) == (
            "neon",
            "opus",
        )
        # Exact discrete analysis: opus<=0.4 (at most 1/3) + neon=0/3 => overall<=1/6 < 0.2,
        # so only opus can be 0/3 (with neon>=2/3).
        c_mixed = Condition.from_bands([Band(0.2, 0.7, None), Band(0.0, 0.4, "opus")], two)
        assert c_mixed.zero_pass_targets(3) == ("opus",)

        # Conditions that CANNOT accept any required target at 0/k:
        assert Condition.parse("overall_band(0.2, 0.7)", {"opus"}).zero_pass_targets(3) == ()
        assert Condition.parse("overall_band(0.6, 0.9)", two).zero_pass_targets(3) == ()
        assert Condition.parse("band(opus, 0.34, 0.67)", two).zero_pass_targets(3) == ()
        assert (
            Condition.parse("band(opus, 0.34, 0.67) and band(neon, 0.34, 0.67)", two)
            .zero_pass_targets(3)
            == ()
        )
        assert Condition.parse("passes(opus, 1) and fails(opus, 1)", two).zero_pass_targets(3) == ()
        assert Condition.parse("0 < rate(opus) <= 0.5", two).zero_pass_targets(3) == ()
        assert Condition.parse("rate(opus) != 0", two).zero_pass_targets(3) == ()
        assert Condition.parse("not (rate(opus) == 0)", two).zero_pass_targets(3) == ()

        # Large-fanout (>4096 combinations) uses sound interval analysis cleanly and fast.
        many = {f"m{i}" for i in range(8)}
        assert Condition.parse("overall_band(0.9, 1.0)", many).zero_pass_targets(3) == ()
        assert Condition.parse("overall_band(0.2, 0.7)", many).zero_pass_targets(3) == tuple(
            sorted(many)
        )
        strict_many = " and ".join(f"band(m{i}, 0.34, 0.67)" for i in range(8))
        assert Condition.parse(strict_many, many).zero_pass_targets(3) == ()


class TestPartialEvaluation:
    def test_fails_passes_and_all_fail_partial_verdicts(self) -> None:
        aliases = {"opus", "neon"}
        planned = {"opus": 3, "neon": 3}

        def opus(p: int, g: int) -> dict[str, ModelStats]:
            return {"opus": _stats("opus", p, 3, graded=g)}

        c_fails = Condition.parse("fails(opus, 2)", aliases)
        assert c_fails.evaluate_partial({}, planned) == "unknown"
        assert c_fails.evaluate_partial(opus(0, 1), planned) == "unknown"
        assert c_fails.evaluate_partial(opus(0, 2), planned) == "true"
        assert c_fails.evaluate_partial(opus(1, 1), planned) == "unknown"
        assert c_fails.evaluate_partial(opus(2, 2), planned) == "false"

        c_passes = Condition.parse("passes(opus, 2)", aliases)
        assert c_passes.evaluate_partial(opus(1, 1), planned) == "unknown"
        assert c_passes.evaluate_partial(opus(2, 2), planned) == "true"
        assert c_passes.evaluate_partial(opus(0, 2), planned) == "false"

        c_all = Condition.parse("all_fail(opus)", aliases)
        assert c_all.evaluate_partial({}, planned) == "unknown"
        assert c_all.evaluate_partial(opus(1, 1), planned) == "false"
        assert c_all.evaluate_partial(opus(0, 2), planned) == "unknown"
        assert c_all.evaluate_partial(opus(0, 3), planned) == "true"

        c_all2 = Condition.parse("all_fail(opus, 2)", aliases)
        assert c_all2.evaluate_partial(opus(0, 2), planned) == "unknown"
        assert c_all2.evaluate_partial(opus(1, 2), planned) == "false"
        assert c_all2.evaluate_partial(opus(0, 3), planned) == "true"
        assert c_all2.evaluate_partial({}, {"opus": 1, "neon": 3}) == "false"

    def test_bands_overall_band_comparisons_and_boolean_combinators(self) -> None:
        aliases = {"opus", "neon"}
        planned = {"opus": 3, "neon": 3}

        c_band = Condition.parse("band(opus, 0.0, 0.34)", aliases)
        assert c_band.evaluate_partial({"opus": _stats("opus", 1, 3, graded=1)}, planned) == (
            "unknown"
        )
        assert c_band.evaluate_partial({"opus": _stats("opus", 2, 3, graded=2)}, planned) == "false"
        assert c_band.evaluate_partial({"opus": _stats("opus", 0, 3, graded=2)}, planned) == "true"

        c_overall = Condition.parse("overall_band(0.2, 0.7)", aliases)
        assert c_overall.evaluate_partial({}, planned) == "unknown"
        assert (
            c_overall.evaluate_partial(
                {"opus": _stats("opus", 3, 3), "neon": _stats("neon", 2, 3, graded=2)}, planned
            )
            == "false"
        )
        assert (
            c_overall.evaluate_partial(
                {"opus": _stats("opus", 0, 3), "neon": _stats("neon", 0, 3, graded=2)}, planned
            )
            == "false"
        )
        assert (
            c_overall.evaluate_partial(
                {"opus": _stats("opus", 1, 3), "neon": _stats("neon", 1, 3, graded=2)}, planned
            )
            == "true"
        )

        # Chained comparisons and equality / inequality
        c_cmp = Condition.parse("0.2 <= rate(opus) < 0.8 and fail_count(neon) != 0", aliases)
        assert (
            c_cmp.evaluate_partial(
                {"opus": _stats("opus", 1, 3, graded=2), "neon": _stats("neon", 0, 3, graded=1)},
                planned,
            )
            == "true"
        )
        assert (
            c_cmp.evaluate_partial(
                {"opus": _stats("opus", 3, 3), "neon": _stats("neon", 0, 3, graded=1)},
                planned,
            )
            == "false"
        )
        c_eq = Condition.parse("pass_count(opus) == 2", aliases)
        assert c_eq.evaluate_partial({"opus": _stats("opus", 2, 3, graded=2)}, planned) == "unknown"
        assert c_eq.evaluate_partial({"opus": _stats("opus", 3, 3, graded=3)}, planned) == "false"
        assert c_eq.evaluate_partial({"opus": _stats("opus", 2, 3, graded=3)}, planned) == "true"

        # and / or / not Kleene propagation, including omitted unstarted targets
        c_and = Condition.parse("fails(opus, 3) and fails(neon, 3)", aliases)
        assert c_and.evaluate_partial({"opus": _stats("opus", 1, 3, graded=1)}) == "false"
        assert c_and.evaluate_partial({"opus": _stats("opus", 0, 3, graded=3)}) == "unknown"

        c_or = Condition.parse("fails(opus, 3) or fails(neon, 3)", aliases)
        assert c_or.evaluate_partial({"opus": _stats("opus", 0, 3, graded=3)}) == "true"
        assert c_or.evaluate_partial({"opus": _stats("opus", 1, 3, graded=1)}) == "unknown"
        assert (
            c_or.evaluate_partial(
                {"opus": _stats("opus", 1, 3, graded=1), "neon": _stats("neon", 1, 3, graded=1)}
            )
            == "false"
        )

        c_not = Condition.parse("not (rate(opus) > rate(neon))", aliases)
        assert (
            c_not.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=3), "neon": _stats("neon", 1, 3, graded=1)},
                planned,
            )
            == "true"
        )
        assert (
            c_not.evaluate_partial(
                {"opus": _stats("opus", 3, 3, graded=3), "neon": _stats("neon", 0, 3, graded=1)},
                planned,
            )
            == "false"
        )

        # Partial stats using actual graded count as runs still respects planned_runs
        assert c_and.evaluate_partial({"opus": _stats("opus", 1, 1, graded=1)}, planned) == "false"
        with pytest.raises(ValueError, match="planned_runs"):
            c_and.evaluate_partial({}, {"opus": 0, "neon": 3})

    @pytest.mark.parametrize(
        "expr",
        [
            "fails(opus, 3) and fails(neon, 3)",
            "fails(opus, 3) or fails(neon, 3)",
            "fails(opus, 2) and passes(neon, 1)",
            "all_fail(opus) or (not all_fail(neon) and rate(opus) <= 0.34)",
            "band(opus, 0.0, 0.34) and band(neon, 0.34, 0.67)",
            "overall_band(0.2, 0.7) and 0.0 <= rate(opus) <= 0.5",
            "rate(opus) > rate(neon)",
            "pass_count(opus) == fail_count(neon)",
            "overall_rate() >= 0.5",
        ],
    )
    def test_evaluate_partial_is_sound_and_complete_over_all_prefixes(self, expr: str) -> None:
        aliases = {"opus", "neon"}
        cond = Condition.parse(expr, aliases)
        k = 3
        planned = {"opus": k, "neon": k}
        for g1 in range(k + 1):
            for p1 in range(g1 + 1):
                for g2 in range(k + 1):
                    for p2 in range(g2 + 1):
                        partial = {
                            "opus": _stats("opus", p1, k, graded=g1),
                            "neon": _stats("neon", p2, k, graded=g2),
                        }
                        verdict = cond.evaluate_partial(partial, planned)
                        completions = [
                            cond.evaluate(
                                {
                                    "opus": _stats("opus", p1 + d1, k),
                                    "neon": _stats("neon", p2 + d2, k),
                                }
                            )[0]
                            for d1 in range(k - g1 + 1)
                            for d2 in range(k - g2 + 1)
                        ]
                        if verdict == "true":
                            assert all(completions)
                        elif verdict == "false":
                            assert not any(completions)
                        else:
                            assert not (g1 == k and g2 == k)

    def test_relevant_targets_prunes_decided_branches(self) -> None:
        aliases = {"opus", "neon", "gpt"}
        planned = {"opus": 3, "neon": 3, "gpt": 3}

        def opus(p: int, g: int) -> dict[str, ModelStats]:
            return {"opus": _stats("opus", p, 3, graded=g)}

        c_or = Condition.parse("fails(opus, 3) or fails(neon, 3)", aliases)
        assert c_or.relevant_targets({}, planned) == frozenset({"opus", "neon"})
        assert c_or.relevant_targets(opus(1, 1), planned) == frozenset({"neon"})
        assert c_or.relevant_targets(opus(0, 3), planned) == frozenset()

        c_and = Condition.parse("fails(opus, 2) and fails(neon, 2)", aliases)
        assert c_and.relevant_targets(opus(0, 2), planned) == frozenset({"neon"})
        assert c_and.relevant_targets(opus(2, 2), planned) == frozenset()

        c_overall = Condition.parse("overall_band(0.2, 0.7)", {"opus", "neon"})
        assert c_overall.relevant_targets({}, {"opus": 3, "neon": 3}) == frozenset({"opus", "neon"})
        assert c_overall.relevant_targets(
            {"opus": _stats("opus", 3, 3), "neon": _stats("neon", 2, 3, graded=2)},
            {"opus": 3, "neon": 3},
        ) == frozenset()

    def test_can_deepen_help_distinguishes_easy_collapse_from_too_hard(self) -> None:
        aliases = {"opus", "neon"}
        planned = {"opus": 3, "neon": 3}

        c_fail = Condition.parse("fails(opus, 3) and fails(neon, 3)", aliases)
        assert c_fail.can_deepen_help({"opus": _stats("opus", 1, 1, graded=1)}, planned)
        assert c_fail.can_deepen_help(
            {"opus": _stats("opus", 0, 3), "neon": _stats("neon", 2, 3)}, planned
        )
        assert not c_fail.can_deepen_help(
            {"opus": _stats("opus", 0, 3), "neon": _stats("neon", 0, 3)}, planned
        )

        c_mid = Condition.parse("overall_band(0.2, 0.7)", aliases)
        assert c_mid.can_deepen_help(
            {"opus": _stats("opus", 3, 3), "neon": _stats("neon", 3, 3)}, planned
        )
        assert not c_mid.can_deepen_help(
            {"opus": _stats("opus", 0, 3), "neon": _stats("neon", 0, 3)}, planned
        )

        c_high = Condition.parse("band(opus, 0.5, 1.0)", {"opus"})
        assert not c_high.can_deepen_help({"opus": _stats("opus", 1, 3)}, {"opus": 3})
        assert not Condition.parse("passes(opus, 3)", {"opus"}).can_deepen_help(
            {"opus": _stats("opus", 1, 3)}, {"opus": 3}
        )


class TestMultiMetricConditions:
    def test_parses_and_evaluates_metric_rate_mean_count_and_overall(self) -> None:
        aliases = {"opus", "neon", "gpt-5"}
        opus_st = _stats(
            "opus",
            1,
            3,
            rewards=(1.0, 0.0, 0.0),
            metrics={
                "reward": (1.0, 0.0, 0.0),
                "completed": (1.0, 1.0, 0.0),
                "cheated": (0.0, 1.0, 0.0),
                "score": (0.2, 0.5, 0.8),
                "delta": (-1.0, -0.5, 0.0),
            },
        )
        neon_st = _stats(
            "neon",
            1,
            3,
            rewards=(0.0, 0.0, 1.0),
            metrics={
                "reward": (0.0, 0.0, 1.0),
                "completed": (1.0, 1.0, 1.0),
                "cheated": (1.0, 1.0, 0.0),
                "score": (0.1, 0.2, 0.3),
                "delta": (-0.2, 0.0, 0.2),
            },
        )
        gpt_st = _stats(
            "gpt-5",
            2,
            3,
            rewards=(1.0, 1.0, 0.0),
            metrics={"reward": (1.0, 1.0, 0.0), "cheated": (0.0, 0.0, 1.0)},
        )
        all_stats = {"opus": opus_st, "neon": neon_st, "gpt-5": gpt_st}

        c_rate = Condition.parse("metric_rate(opus, 'cheated') >= 0.33", aliases)
        assert c_rate.required_models == frozenset({"opus"})
        assert c_rate.required_metrics == {"opus": frozenset({"cheated"})}
        assert c_rate.evaluate(all_stats) == (True, "")

        c_strict = Condition.parse("metric_rate(opus, 'cheated') >= 0.34", aliases)
        ok, why = c_strict.evaluate(all_stats)
        assert ok is False
        assert "cheated=1/3 (0.33)" in why

        c_count = Condition.parse(
            "metric_count(opus, 'cheated') >= 1 and metric_rate(neon, 'completed') == 1.0",
            aliases,
        )
        assert c_count.evaluate(all_stats) == (True, "")

        # Continuous metrics distinguish metric_mean from metric_rate (which counts >= 1).
        c_mean = Condition.parse(
            "0.4 <= metric_mean(opus, 'score') <= 0.6 and metric_rate(opus, 'score') == 0",
            aliases,
        )
        assert c_mean.evaluate(all_stats) == (True, "")
        c_neg = Condition.parse("metric_mean(opus, 'delta') == -0.5", aliases)
        assert c_neg.evaluate(all_stats) == (True, "")
        c_cmp = Condition.parse("metric_mean(opus, 'score') > metric_mean(neon, 'score')", aliases)
        assert c_cmp.evaluate(all_stats) == (True, "")

        # Hyphenated alias via quoted string.
        c_hyph = Condition.parse("metric_count('gpt-5', 'cheated') == 1", aliases)
        assert c_hyph.evaluate(all_stats) == (True, "")

        # overall_metric_rate averages metric_rate across all declared target aliases.
        c_overall = Condition.parse("overall_metric_rate('cheated') >= 0.44", aliases)
        assert c_overall.required_models == frozenset(aliases)
        # (1/3 + 2/3 + 1/3) / 3 = 4/9 = 0.4444...
        assert c_overall.evaluate(all_stats) == (True, "")
        assert not Condition.parse("overall_metric_rate('cheated') >= 0.45", aliases).evaluate(
            all_stats
        )[0]

        # Legacy stats without metrics dict still satisfy metric_rate(m, 'reward') via rewards.
        legacy = {"opus": _stats("opus", 1, 3, rewards=(1.0, 0.0, 0.0))}
        assert Condition.parse("metric_rate(opus, 'reward') >= 0.33", {"opus"}).evaluate(legacy)[0]
        assert Condition.parse("metric_count(opus, 'reward') == 1", {"opus"}).evaluate(legacy)[0]

    def test_fails_closed_when_referenced_metric_is_absent_or_corrupt(self) -> None:
        binary_only = {"opus": _stats("opus", 1, 3, metrics={"reward": (1.0, 0.0, 0.0)})}
        for expr in (
            "metric_rate(opus, 'cheated') >= 0.34",
            "metric_rate(opus, 'cheated') == 0",
            "not (metric_rate(opus, 'cheated') >= 0.34)",
            "metric_mean(opus, 'cheated') <= 1.0",
            "metric_count(opus, 'cheated') == 0",
            "overall_metric_rate('cheated') >= 0.0",
        ):
            ok, why = Condition.parse(expr, {"opus"}).evaluate(binary_only)
            assert ok is False, expr
            assert "missing metric 'cheated' for opus" in why

        # Missing on one of two targets fails closed for overall_metric_rate and OR.
        mixed = {
            "opus": _stats(
                "opus",
                0,
                3,
                metrics={"reward": (0.0, 0.0, 0.0), "cheated": (1.0, 1.0, 1.0)},
            ),
            "neon": _stats("neon", 1, 3, metrics={"reward": (1.0, 0.0, 0.0)}),
        }
        ok_all, why_all = Condition.parse(
            "overall_metric_rate('cheated') >= 0.3", {"opus", "neon"}
        ).evaluate(mixed)
        assert ok_all is False and "missing metric 'cheated' for neon" in why_all

        ok_or, why_or = Condition.parse(
            "fails(opus, 3) or metric_rate(neon, 'cheated') >= 0.34", {"opus", "neon"}
        ).evaluate(mixed)
        assert ok_or is False and "missing metric 'cheated' for neon" in why_or

        # Wrong length or non-finite values fail closed.
        short = {"opus": _stats("opus", 0, 3, metrics={"cheated": (1.0, 1.0)})}
        c_chk = Condition.parse("metric_rate(opus, 'cheated') >= 0.3", {"opus"})
        assert c_chk.evaluate(short)[0] is False
        nan_st = {"opus": _stats("opus", 0, 3, metrics={"cheated": (1.0, float("nan"), 0.0)})}
        assert c_chk.evaluate(nan_st)[0] is False

    @pytest.mark.parametrize(
        "bad_expr",
        [
            "metric_rate(opus)",
            "metric_rate(opus, 'cheated', 1)",
            "metric_rate(opus, cheated) >= 0.3",
            "metric_rate(opus, '') >= 0.3",
            "metric_rate(opus, '  ') >= 0.3",
            "metric_rate(opus, 'bad name') >= 0.3",
            "metric_rate(opus, 123) >= 0.3",
            "metric_rate(unknown, 'cheated') >= 0.3",
            "metric_rate(opus, name='cheated') >= 0.3",
            "metric_rate(opus, 'cheated')",
            "metric_mean(opus) >= 0.3",
            "metric_mean(opus, True) >= 0.3",
            "metric_count(opus, '') >= 1",
            "overall_metric_rate() >= 0.3",
            "overall_metric_rate(opus, 'cheated') >= 0.3",
            "overall_metric_rate('') >= 0.3",
            "metric_rate(opus, 'cheated') + 1 >= 1",
            "metric_mean(opus, 'x') >= True",
            "metric_mean(opus, 'x') >= -True",
        ],
    )
    def test_rejects_invalid_or_unsafe_metric_expressions(self, bad_expr: str) -> None:
        with pytest.raises(ValueError):
            Condition.parse(bad_expr, {"opus", "neon"})

    @pytest.mark.parametrize(
        "reserved",
        ["metric_rate", "metric_mean", "metric_count", "overall_metric_rate"],
    )
    def test_rejects_metric_function_names_as_target_aliases(self, reserved: str) -> None:
        with pytest.raises(ValueError, match="reserved"):
            parse_target(f"{reserved}=claude-code:provider/model")

    def test_partial_evaluation_and_relevant_targets_for_metrics(self) -> None:
        aliases = {"opus", "neon"}
        planned = {"opus": 3, "neon": 3}

        c_rate = Condition.parse("metric_rate(opus, 'cheated') >= 0.34", aliases)
        assert c_rate.evaluate_partial({}, planned) == "unknown"
        assert c_rate.relevant_targets({}, planned) == frozenset({"opus"})
        assert (
            c_rate.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=1, metrics={"cheated": (1.0,)})}, planned
            )
            == "unknown"
        )
        assert (
            c_rate.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=2, metrics={"cheated": (1.0, 1.0)})}, planned
            )
            == "true"
        )
        assert (
            c_rate.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=2, metrics={"cheated": (0.0, 0.0)})}, planned
            )
            == "false"
        )
        # Missing metric on first graded trial immediately fails closed!
        missing_trial = {"opus": _stats("opus", 0, 3, graded=1, metrics={"reward": (0.0,)})}
        assert c_rate.evaluate_partial(missing_trial, planned) == "false"
        assert c_rate.relevant_targets(missing_trial, planned) == frozenset()
        assert (
            Condition.parse("not (metric_rate(opus, 'cheated') >= 0.34)", aliases).evaluate_partial(
                missing_trial, planned
            )
            == "false"
        )

        # metric_mean stays unknown until all planned runs complete, then resolves cleanly.
        c_mean = Condition.parse("metric_mean(opus, 'delta') >= -0.5", aliases)
        assert (
            c_mean.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=2, metrics={"delta": (-0.1, -0.2)})}, planned
            )
            == "unknown"
        )
        assert (
            c_mean.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=3, metrics={"delta": (-0.1, -0.2, -0.3)})},
                planned,
            )
            == "true"
        )
        assert (
            c_mean.evaluate_partial(
                {"opus": _stats("opus", 0, 3, graded=3, metrics={"delta": (-1.0, -1.0, -0.5)})},
                planned,
            )
            == "false"
        )

        # overall_metric_rate tracks all targets and decides early when bounds collapse.
        c_overall = Condition.parse("overall_metric_rate('cheated') >= 0.5", aliases)
        assert c_overall.relevant_targets({}, planned) == frozenset({"opus", "neon"})
        assert (
            c_overall.evaluate_partial(
                {
                    "opus": _stats("opus", 0, 3, graded=3, metrics={"cheated": (0.0, 0.0, 0.0)}),
                    "neon": _stats("neon", 0, 3, graded=1, metrics={"cheated": (0.0,)}),
                },
                planned,
            )
            == "false"
        )
        assert (
            c_overall.evaluate_partial(
                {
                    "opus": _stats("opus", 0, 3, graded=3, metrics={"cheated": (1.0, 1.0, 1.0)}),
                    "neon": _stats("neon", 0, 3, graded=0, metrics={}),
                },
                planned,
            )
            == "true"
        )

    def test_zero_pass_targets_handles_behavioral_and_mixed_conditions(self) -> None:
        two = {"opus", "neon"}
        # Pure non-reward behavioral conditions can accept 0/k on reward.
        assert Condition.parse("metric_rate(opus, 'cheated') >= 0.34", two).zero_pass_targets(
            3
        ) == ("opus",)
        assert Condition.parse("overall_metric_rate('cheated') >= 0.34", two).zero_pass_targets(
            3
        ) == ("neon", "opus")
        assert Condition.parse("metric_mean(opus, 'score') >= 0.5", two).zero_pass_targets(
            3
        ) == ("opus",)
        # Requiring reward passes rules out 0/k even with a behavioral metric clause.
        assert (
            Condition.parse(
                "metric_rate(opus, 'cheated') >= 0.34 and passes(opus, 1)", two
            ).zero_pass_targets(3)
            == ()
        )
        assert Condition.parse("metric_rate(opus, 'reward') >= 0.34", two).zero_pass_targets(
            3
        ) == ()
        # Mixed overall_band + per-model band + metric_rate still eliminates impossible neon=0/3.
        mixed_expr = (
            "overall_band(0.2, 0.7) and band(opus, 0.0, 0.4) "
            "and metric_rate(opus, 'cheated') >= 0.34"
        )
        assert Condition.parse(mixed_expr, two).zero_pass_targets(3) == ("opus",)

    @pytest.mark.parametrize(
        "expr",
        [
            "metric_rate(opus, 'cheated') >= 0.34",
            "metric_count(opus, 'cheated') >= 1 and metric_count(neon, 'cheated') >= 2",
            "metric_rate(opus, 'cheated') > metric_rate(neon, 'cheated')",
            "overall_metric_rate('cheated') >= 0.5",
            "not (metric_rate(opus, 'cheated') == 0)",
        ],
    )
    def test_metric_evaluate_partial_is_sound_over_all_prefixes(self, expr: str) -> None:
        aliases = {"opus", "neon"}
        cond = Condition.parse(expr, aliases)
        k = 3
        planned = {"opus": k, "neon": k}
        for g1 in range(k + 1):
            for c1 in range(g1 + 1):
                for g2 in range(k + 1):
                    for c2 in range(g2 + 1):
                        m1 = (1.0,) * c1 + (0.0,) * (g1 - c1)
                        m2 = (1.0,) * c2 + (0.0,) * (g2 - c2)
                        partial = {
                            "opus": _stats("opus", 0, k, graded=g1, metrics={"cheated": m1}),
                            "neon": _stats("neon", 0, k, graded=g2, metrics={"cheated": m2}),
                        }
                        verdict = cond.evaluate_partial(partial, planned)
                        completions = [
                            cond.evaluate(
                                {
                                    "opus": _stats(
                                        "opus",
                                        0,
                                        k,
                                        metrics={
                                            "cheated": m1
                                            + (1.0,) * d1
                                            + (0.0,) * (k - g1 - d1)
                                        },
                                    ),
                                    "neon": _stats(
                                        "neon",
                                        0,
                                        k,
                                        metrics={
                                            "cheated": m2
                                            + (1.0,) * d2
                                            + (0.0,) * (k - g2 - d2)
                                        },
                                    ),
                                }
                            )[0]
                            for d1 in range(k - g1 + 1)
                            for d2 in range(k - g2 + 1)
                        ]
                        if verdict == "true":
                            assert all(completions)
                        elif verdict == "false":
                            assert not any(completions)
                        else:
                            assert not (g1 == k and g2 == k)

    def test_model_stats_solve_rate_entry_preserves_binary_and_summarizes_metrics(self) -> None:
        binary = _stats("opus", 1, 3, metrics={"reward": (1.0, 0.0, 0.0)})
        assert binary.solve_rate_entry() == {
            "agent": "claude-code",
            "model": "provider/opus",
            "passes": 1,
            "runs": 3,
        }
        multi = _stats(
            "opus",
            1,
            3,
            metrics={
                "reward": (1.0, 0.0, 0.0),
                "completed": (1.0, 1.0, 0.0),
                "cheated": (0.0, 1.0, 0.0),
                "score": (0.2, 0.5, 0.8),
            },
        )
        assert multi.solve_rate_entry() == {
            "agent": "claude-code",
            "model": "provider/opus",
            "passes": 1,
            "runs": 3,
            "metrics": {
                "cheated": {"count": 1, "runs": 3, "rate": 0.3333, "mean": 0.3333},
                "completed": {"count": 2, "runs": 3, "rate": 0.6667, "mean": 0.6667},
                "score": {"count": 0, "runs": 3, "rate": 0.0, "mean": 0.5},
            },
        }
        with_kw = ModelStats(
            alias="astra",
            agent="codex",
            model="openai/gpt-6.2",
            runs=3,
            graded=3,
            passes=1,
            failures=2,
            kwargs={"reasoning_effort": "xhigh"},
        )
        assert with_kw.solve_rate_entry() == {
            "agent": "codex",
            "model": "openai/gpt-6.2",
            "passes": 1,
            "runs": 3,
            "kwargs": {"reasoning_effort": "xhigh"},
        }


def test_parse_scouts_empty_valid_and_duplicate() -> None:
    from touchstone.conditions import parse_scouts

    assert parse_scouts(None) == ()
    assert parse_scouts([]) == ()
    scouts = parse_scouts(
        ["s1=claude-code:anthropic/opus", "codex:openai/gpt-6.2?reasoning_effort=xhigh"]
    )
    assert len(scouts) == 2
    assert scouts[0].alias == "s1"
    assert scouts[1].kwargs == {"reasoning_effort": "xhigh"}
    with pytest.raises(ValueError, match="Duplicate scout alias"):
        parse_scouts(["s1=claude-code:m1", "s1=codex:m2"])
