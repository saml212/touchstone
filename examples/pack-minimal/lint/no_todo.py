"""Example pack lint rule using Harbor's `@rule` API."""

from __future__ import annotations

from pathlib import Path

from harbor.lint.rules import Finding, Location, rule


@rule(
    name="pack-minimal/no-todo",
    description="Fail when instruction.md still contains TODO or FIXME placeholders.",
)
def no_todo(task: Path) -> list[Finding]:
    instruction = task / "instruction.md"
    if not instruction.is_file():
        return []
    findings: list[Finding] = []
    for line_no, line in enumerate(instruction.read_text(encoding="utf-8").splitlines(), 1):
        if "TODO" in line or "FIXME" in line:
            findings.append(
                Finding(
                    message="Placeholder left in instruction.md; remove TODO/FIXME before gating.",
                    location=Location(file="instruction.md", line=line_no),
                )
            )
    return findings
