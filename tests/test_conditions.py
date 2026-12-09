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


def _stats(alias: str, passes: int, runs: int, *, graded: int | None = None) -> ModelStats:
    g = runs if graded is None else graded
    return ModelStats(
        alias=alias,
        agent="claude-code",
        model=f"provider/{alias}",
        runs=runs,
        graded=g,
        passes=passes,
        failures=g - passes,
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
