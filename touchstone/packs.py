# SPDX-License-Identifier: Apache-2.0
"""Pack layout: optional environment, prompt overlays, author tools, hash pins, and lint rules."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from harbor.lint.builtin import DEFAULT_RULES
from harbor.lint.models import LintFinding, LintRule
from harbor.lint.rules import RuleError, RuleSpec
from harbor.lint.runner import lint_task, load_rules
from harbor.models.trial.config import ServiceVolumeConfig

from .harness import _mount

PACK_TOOLS_MOUNT = "/privileged/pack/tools"
_TOOLS_NOTE = (
    f"Pack tools are mounted read-only at {PACK_TOOLS_MOUNT}. "
    "When the pack ships a grading library there, copy it into tests/ unchanged; "
    "the gate checks tests/<name> against the pack's tools/<name>.sha256 pin."
)


def _pinned(sha_file: Path) -> tuple[str, str]:
    digest, _, name = sha_file.read_text(encoding="utf-8").strip().partition(" ")
    return digest, name.strip().lstrip("*") or sha_file.stem


def _vendored_mismatch(tests_root: Path, digest: str, name: str) -> bool:
    vendored = (tests_root / name).resolve()
    if tests_root not in vendored.parents or not vendored.is_file():
        return False
    return hashlib.sha256(vendored.read_bytes()).hexdigest() != digest


def _format_lint_finding(root: Path, finding: LintFinding) -> str:
    path = Path(finding.path).resolve()
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else finding.path
    parts = [] if rel in ("", ".") else [rel]
    if parts and finding.line is not None:
        parts.append(str(finding.line))
        if finding.column is not None:
            parts.append(str(finding.column))
    loc = f" {':'.join(parts)}" if parts else ""
    return f"lint [{finding.rule}]{loc}: {finding.message}"


# Built-in Harbor lint rules run as gate pre-checks on every task. Exclude
# unpinned-python-dependency because some pack and user Dockerfiles do not pin every pip package.
BUILTIN_LINT_RULES: frozenset[str] = frozenset(
    spec.value for spec in DEFAULT_RULES if spec != LintRule.UNPINNED_PYTHON_DEPENDENCY
)


def builtin_lint_reasons(task: Path) -> list[str]:
    """Run Touchstone's selected Harbor built-in lint rules statically on ``task``."""
    resolved = task.resolve()
    findings = lint_task(resolved, selected_rules=set(BUILTIN_LINT_RULES))
    return [_format_lint_finding(resolved, finding) for finding in findings]


def _load_lint_dir(lint_dir: Path | None) -> tuple[RuleSpec, ...]:
    if lint_dir is None:
        return ()
    try:
        return tuple(load_rules([lint_dir]))
    except RuleError as exc:
        raise ValueError(str(exc)) from None


@dataclass(frozen=True)
class Pack:
    """A validated pack directory. Packs cannot loosen gate keep rules or override thresholds."""

    root: Path
    environment: Path | None
    survey_md: Path | None
    author_md: Path | None
    tools_dir: Path | None
    lint_dir: Path | None = None
    lint_rules: tuple[RuleSpec, ...] = ()

    def survey_prompt(self) -> str:
        if self.survey_md is None:
            return ""
        return self.survey_md.read_text(encoding="utf-8").strip()

    def author_prompt(self) -> str:
        parts: list[str] = []
        if self.author_md is not None:
            text = self.author_md.read_text(encoding="utf-8").strip()
            if text:
                parts.append(text)
        if self.tools_dir is not None:
            parts.append(_TOOLS_NOTE)
        return "\n\n".join(parts)

    def author_mounts(self) -> list[ServiceVolumeConfig]:
        if self.tools_dir is None:
            return []
        return [_mount(self.tools_dir, PACK_TOOLS_MOUNT)]

    def pinned_tools(self) -> list[tuple[str, str]]:
        if self.tools_dir is None:
            return []
        return [_pinned(f) for f in sorted(self.tools_dir.glob("*.sha256"))]

    def vendored_reasons(self, task: Path) -> list[str]:
        """Reasons for each pack library the task vendored under tests/ but changed."""
        tests_root = (task / "tests").resolve()
        return [
            f"tests/{name} differs from the pack's library"
            for digest, name in self.pinned_tools()
            if _vendored_mismatch(tests_root, digest, name)
        ]

    def lint_reasons(self, task: Path) -> list[str]:
        """Run enabled loaded pack lint rules statically on ``task`` and return drop reasons."""
        selected = {spec.name for spec in self.lint_rules if spec.enabled}
        if not selected:
            return []
        resolved = task.resolve()
        try:
            findings = lint_task(resolved, selected_rules=selected, rules=list(self.lint_rules))
        except RuleError as exc:
            raise ValueError(str(exc)) from None
        return [_format_lint_finding(resolved, finding) for finding in findings]


def load_pack(path: Path, *, load_lint: bool = False) -> Pack:
    """Validate and describe a pack directory (importing ``lint/`` only when ``load_lint=True``)."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"pack directory not found: {path}")
    lint_dir = root / "lint" if (root / "lint").is_dir() else None
    return Pack(
        root=root,
        environment=root / "environment" if (root / "environment").is_dir() else None,
        survey_md=root / "survey.md" if (root / "survey.md").is_file() else None,
        author_md=root / "author.md" if (root / "author.md").is_file() else None,
        tools_dir=root / "tools" if (root / "tools").is_dir() else None,
        lint_dir=lint_dir,
        lint_rules=_load_lint_dir(lint_dir) if load_lint else (),
    )


def resolve_env(env: Path | None, pack: Pack | None) -> Path:
    """Return the environment directory: explicit -e wins, else pack/environment/."""
    if env is not None:
        return env
    if pack is not None and pack.environment is not None:
        if not (pack.environment / "Dockerfile").is_file():
            raise ValueError(f"no Dockerfile under {pack.environment}")
        return pack.environment
    if pack is not None:
        raise ValueError(f"no -e/--env given and pack {pack.root} has no environment/ directory")
    raise ValueError("either -e/--env or --pack with an environment/ directory is required")


def combine_prompt(overlay: str, addendum: str) -> str:
    """Combine a pack prompt overlay with a per-job addendum."""
    parts = [p.strip() for p in (overlay, addendum) if p and p.strip()]
    return "\n\n".join(parts)
