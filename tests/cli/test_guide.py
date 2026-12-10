"""Tests for `touchstone guide`, the installable skill file, and question sync."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

import yaml
from test_docs import parse_cli_command
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.cli.guide import GUIDE_WORD_LIMIT, render_guide
from touchstone.cli.init import QUESTION_SPECS

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_PATH = REPO_ROOT / "skills" / "touchstone" / "SKILL.md"

_FENCED_BASH = re.compile(r"```(?:bash|sh|shell)\n(.*?)```", re.DOTALL)
_INLINE_CMD = re.compile(r"`(touchstone [^`\n]+)`")


def _split_skill_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    _, raw_meta, body = text.split("---\n", 2)
    meta = yaml.safe_load(raw_meta)
    assert isinstance(meta, dict)
    return meta, body.lstrip("\n")


def _extract_guide_commands(text: str) -> list[list[str]]:
    commands: list[list[str]] = []
    for block in _FENCED_BASH.findall(text):
        for raw_line in block.replace("\\\n", " ").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = shlex.split(line)
            if tokens and tokens[0] == "touchstone":
                commands.append(tokens[1:])
    for match in _INLINE_CMD.findall(text):
        tokens = shlex.split(match)
        if tokens and tokens[0] == "touchstone":
            commands.append(tokens[1:])
    return commands


def test_guide_cli_prints_plain_one_page_under_word_limit() -> None:
    res = CliRunner().invoke(app, ["guide"])
    assert res.exit_code == 0, res.output
    assert res.output == render_guide()
    assert "\x1b[" not in res.output
    assert len(res.output.split()) < GUIDE_WORD_LIMIT

    lower = res.output.lower()
    for required in (
        "when to use touchstone",
        "command sequence",
        "what to ask the person",
        "what never to do",
        "how to read status",
        "lower difficulty",
        "hide a failed check",
        "spend past",
        "api keys",
    ):
        assert required in lower, f"Missing expected guidance: {required}"


def test_guide_listed_in_root_help() -> None:
    res = CliRunner().invoke(app, ["--help"])
    assert res.exit_code == 0, res.output
    assert "guide" in res.output


def test_skill_file_matches_guide_and_has_valid_frontmatter() -> None:
    raw = SKILL_PATH.read_text(encoding="utf-8")
    meta, body = _split_skill_frontmatter(raw)
    assert meta["name"] == "touchstone"
    assert isinstance(meta["description"], str) and meta["description"].strip()
    assert body == render_guide()
    assert len(raw.split()) < GUIDE_WORD_LIMIT


def test_guide_agrees_with_live_init_questions() -> None:
    res = CliRunner().invoke(app, ["init", "--questions", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    live_questions = payload["questions"]
    assert len(live_questions) == len(QUESTION_SPECS)

    rendered = render_guide()
    assert rendered == render_guide(questions=live_questions)
    assert len(rendered.split()) < GUIDE_WORD_LIMIT

    for q in live_questions:
        if q["ask_person"]:
            assert f"- {q['question']}" in rendered
        else:
            assert f"- {q['question']}" not in rendered

    assert "parallel default of 4" in rendered
    custom = [{**q, "recommended": 2} if q["id"] == "concurrent" else q for q in live_questions]
    assert "parallel default of 2" in render_guide(questions=custom)


def test_guide_commands_all_parse() -> None:
    commands = _extract_guide_commands(render_guide())
    assert commands
    seen = {parse_cli_command(args)[0] for args in commands}
    assert {"check", "init", "run", "status", "wait", "stop", "inspect"}.issubset(seen)
