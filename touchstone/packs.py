# SPDX-License-Identifier: Apache-2.0
"""Pack layout: optional environment, prompt overlays, author tools, hash pins, and lint rules."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from harbor.lint.models import LintFinding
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


def _relative_lint_path(root: Path, raw_path: str) -> str:
    try:
        rel = Path(raw_path).resolve().relative_to(root)
    except ValueError:
        return raw_path
    return "" if rel == Path(".") else rel.as_posix()


def _format_lint_location(root: Path, finding: LintFinding) -> str:
    rel = _relative_lint_path(root, finding.path)
    if not rel or finding.line is None:
        return rel
    if finding.column is None:
        return f"{rel}:{finding.line}"
    return f"{rel}:{finding.line}:{finding.column}"


def _format_lint_finding(root: Path, finding: LintFinding) -> str:
    loc = _format_lint_location(root, finding)
    prefix = f"lint [{finding.rule}] {loc}" if loc else f"lint [{finding.rule}]"
    return f"{prefix}: {finding.message}"


@dataclass(frozen=True)
class Pack:
    """A validated pack directory. Packs cannot loosen gate keep rules or override thresholds."""

    root: Path
    environment: Path | None
    survey_md: Path | None
    author_md: Path | None
    tools_dir: Path | None
    lint_dir: Path | None = None
    lint_file: Path | None = None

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

    def lint_paths(self) -> list[Path]:
        """Return existing pack lint sources (``lint.py`` and/or ``lint/``)."""
        return [p for p in (self.lint_file, self.lint_dir) if p is not None]

    def load_lint_rules(self) -> list[RuleSpec]:
        """Load Harbor ``@rule`` lint rules from ``lint.py`` and/or ``lint/``."""
        paths = self.lint_paths()
        if not paths:
            return []
        try:
            return load_rules(paths)
        except RuleError as exc:
            raise ValueError(str(exc)) from None

    def lint_reasons(
        self, task: Path, rules: Sequence[RuleSpec] | None = None
    ) -> list[str]:
        """Run enabled pack lint rules statically on ``task`` and return drop reasons."""
        loaded = self.load_lint_rules() if rules is None else list(rules)
        selected = {spec.name for spec in loaded if spec.enabled}
        if not selected:
            return []
        resolved = task.resolve()
        try:
            findings = lint_task(resolved, selected_rules=selected, rules=loaded)
        except RuleError as exc:
            raise ValueError(str(exc)) from None
        return [_format_lint_finding(resolved, finding) for finding in findings]


def load_pack(path: Path) -> Pack:
    """Validate and describe a pack directory."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"pack directory not found: {path}")
    return Pack(
        root=root,
        environment=root / "environment" if (root / "environment").is_dir() else None,
        survey_md=root / "survey.md" if (root / "survey.md").is_file() else None,
        author_md=root / "author.md" if (root / "author.md").is_file() else None,
        tools_dir=root / "tools" if (root / "tools").is_dir() else None,
        lint_dir=root / "lint" if (root / "lint").is_dir() else None,
        lint_file=root / "lint.py" if (root / "lint.py").is_file() else None,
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
