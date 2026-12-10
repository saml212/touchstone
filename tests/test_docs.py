"""Repository documentation, link, and README command checks."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import typer.main

from touchstone.cli import app
from touchstone.cli.common import resolve_solver, resolve_triage
from touchstone.conditions import Condition, parse_band, parse_scouts, parse_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
AGENTS = REPO_ROOT / "AGENTS.md"
DOCS_DIR = REPO_ROOT / "docs"
SKILL_FILE = REPO_ROOT / "skills" / "touchstone" / "SKILL.md"

_FENCED_BLOCK = re.compile(r"```(?P<lang>[^\n]*)\n(?P<body>.*?)```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_MD_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _strip_code(text: str) -> str:
    text = _FENCED_BLOCK.sub("", text)
    return _INLINE_CODE.sub("", text)


def _heading_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    body = _FENCED_BLOCK.sub("", text)
    for match in _HEADING.finditer(body):
        raw = match.group(1).strip().lower()
        raw = re.sub(r"`([^`]+)`", r"\1", raw)
        slug = re.sub(r"[^a-z0-9 -]", "", raw).replace(" ", "-")
        slug = re.sub(r"-{2,}", "-", slug).strip("-")
        if slug:
            anchors.add(slug)
    return anchors


def _extract_touchstone_commands(markdown: str) -> list[list[str]]:
    commands: list[list[str]] = []
    for match in _FENCED_BLOCK.finditer(markdown):
        lang = match.group("lang").strip().lower()
        if lang not in {"bash", "sh", "shell"}:
            continue
        joined = match.group("body").replace("\\\n", " ")
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = shlex.split(line)
            if tokens and tokens[0] == "touchstone":
                commands.append(tokens[1:])
    return commands


def parse_cli_command(args: list[str]) -> tuple[str, dict[str, object]]:
    """Parse a touchstone CLI invocation strictly against the real CLI app."""
    root = typer.main.get_command(app)
    with root.context_class(root, info_name="touchstone") as parent:
        sub_name, sub_cmd, rest = root.resolve_command(parent, args)
        assert sub_name is not None and sub_cmd is not None
        with sub_cmd.make_context(sub_name, list(rest), parent=parent) as ctx:
            return sub_name, dict(ctx.params)


def _validate_touchstone_command(args: list[str], source: str) -> str:
    cmd_name, params = parse_cli_command(args)
    if cmd_name in {"generate", "gate"}:
        resolve_solver(
            bool(params["no_solver"]),
            params["solver_agent"],  # type: ignore[arg-type]
            params["solver_model"],  # type: ignore[arg-type]
        )
    elif cmd_name in {"benchmark", "factory"}:
        targets = parse_targets(params["target"])  # type: ignore[arg-type]
        aliases = {t.alias for t in targets}
        if cmd_name == "benchmark":
            bands = [parse_band(b, aliases) for b in params["band"]]  # type: ignore[union-attr]
            cond = Condition.from_bands(bands, aliases)
        else:
            cond = Condition.parse(str(params["when"]), aliases)
        triage = resolve_triage(
            params["triage_agent"],  # type: ignore[arg-type]
            params["triage_model"],  # type: ignore[arg-type]
        )
        scouts = parse_scouts(params.get("scout"))  # type: ignore[arg-type]
        if scouts:
            assert triage is not None, f"{source} {cmd_name} with --scout needs --triage-agent"
        if params["require_zero_audit"] and cond.zero_pass_targets(int(params["solver_k"])):
            assert triage is not None, f"{source} {cmd_name} command needs --triage-agent"
        if params.get("from_tasks"):
            assert params.get("env") is None, f"{source} {cmd_name} mixes --from-tasks and --env"
        else:
            assert params.get("agent") or params.get("author"), (
                f"{source} {cmd_name} needs --agent, --author, or --from-tasks"
            )
    return cmd_name


def test_readme_under_350_words_leads_with_agent_and_commands_parse() -> None:
    text = README.read_text(encoding="utf-8")
    assert len(text.split()) < 350
    assert "![" not in text

    agent_pos = text.index("## Give this to your agent")
    human_pos = text.index("## Run it yourself")
    assert agent_pos < human_pos

    commands = _extract_touchstone_commands(text)
    assert len(commands) >= 4
    seen = {_validate_touchstone_command(args, "README.md") for args in commands}
    assert {"guide", "check", "init", "run"}.issubset(seen)


def test_docs_commands_parse() -> None:
    for doc in sorted(DOCS_DIR.glob("*.md")):
        for args in _extract_touchstone_commands(doc.read_text(encoding="utf-8")):
            _validate_touchstone_command(args, doc.name)


def test_docs_limits_and_agents_word_count() -> None:
    doc_files = sorted(DOCS_DIR.iterdir())
    assert all(p.is_file() and p.suffix == ".md" for p in doc_files)
    assert len(doc_files) <= 5
    total_words = sum(len(p.read_text(encoding="utf-8").split()) for p in doc_files)
    assert total_words < 5000
    assert len(AGENTS.read_text(encoding="utf-8").split()) < 300


def test_markdown_relative_links_resolve() -> None:
    md_files = [
        README,
        AGENTS,
        SKILL_FILE,
        *sorted(DOCS_DIR.glob("*.md")),
        *sorted((REPO_ROOT / "examples").rglob("*.md")),
    ]
    anchors_cache: dict[Path, set[str]] = {}
    broken: list[str] = []

    for md_file in md_files:
        cleaned = _strip_code(md_file.read_text(encoding="utf-8"))
        for match in _MD_LINK.finditer(cleaned):
            raw_target = match.group(1)
            if raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, _, anchor = raw_target.partition("#")
            target = md_file if not path_part else (md_file.parent / path_part).resolve()
            if not target.exists():
                broken.append(f"{md_file.relative_to(REPO_ROOT)} -> {raw_target}")
                continue
            if anchor and target.is_file() and target.suffix == ".md":
                if target not in anchors_cache:
                    anchors_cache[target] = _heading_anchors(target.read_text(encoding="utf-8"))
                if anchor not in anchors_cache[target]:
                    broken.append(f"{md_file.relative_to(REPO_ROOT)} -> {raw_target} (anchor)")

    assert not broken, f"Broken relative markdown links: {broken}"


def test_no_references_to_removed_files() -> None:
    removed = (
        "docs/design.md",
        "docs/human-time.md",
        "docs/packs.md",
        "touchstone.generate",
        "touchstone/generate",
        "test_compat.py",
    )
    checked = [
        README,
        AGENTS,
        SKILL_FILE,
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "licenses" / "NOTICE",
        *sorted(DOCS_DIR.glob("*.md")),
        *sorted((REPO_ROOT / "touchstone").rglob("*.py")),
        *sorted((REPO_ROOT / "examples").rglob("*.md")),
    ]
    hits: list[str] = []
    for path in checked:
        text = path.read_text(encoding="utf-8")
        for needle in removed:
            if needle in text:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {needle}")
    assert not hits, f"Stale references to removed files: {hits}"
