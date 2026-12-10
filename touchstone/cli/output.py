"""Shared machine-readable output contract for agent-first CLI commands.

With ``--json``, stdout receives exactly one JSON object carrying ``"version": 1``
and all progress or diagnostic logs go to stderr without color or progress bars.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any, NoReturn, TextIO

OUTPUT_VERSION = 1


def log(message: str, *, stream: TextIO | None = None) -> None:
    """Write one plain log line to stderr (never stdout, no ANSI color)."""
    target = sys.stderr if stream is None else stream
    target.write(f"{message}\n")
    target.flush()


def emit(
    obj: Mapping[str, Any], *, stream: TextIO | None = None, compact: bool = False
) -> None:
    """Print one JSON object with ``"version": 1`` to stdout."""
    payload = {"version": OUTPUT_VERSION, **{k: v for k, v in obj.items() if k != "version"}}
    target = sys.stdout if stream is None else stream
    text = (
        json.dumps(payload, separators=(",", ":"), default=str)
        if compact
        else json.dumps(payload, indent=2, default=str)
    )
    target.write(text + "\n")
    target.flush()


def error_payload(
    code: str,
    message: str,
    next_command: str = "",
    *,
    details: Any = None,
) -> dict[str, Any]:
    """Build a structured versioned error object."""
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "next_command": next_command,
    }
    if details is not None:
        error["details"] = details
    return {"version": OUTPUT_VERSION, "ok": False, "error": error}


def _format_issue_line(item: Any) -> str:
    if not isinstance(item, Mapping):
        return f"- {item}"
    field_id = item.get("id")
    msg = item.get("message", "")
    fix = item.get("fix", "")
    prefix = f"{field_id}: " if field_id else ""
    suffix = f" Fix: {fix}" if fix else ""
    return f"- {prefix}{msg}{suffix}".strip()


def _write_plain_error(
    code: str,
    message: str,
    next_command: str,
    details: Any,
    stream: TextIO,
) -> None:
    stream.write(f"Error [{code}]: {message}\n")
    if isinstance(details, list):
        for item in details:
            stream.write(f"  {_format_issue_line(item)}\n")
    if next_command:
        stream.write(f"Next: {next_command}\n")
    stream.flush()


def fail(
    code: str,
    message: str,
    next_command: str = "",
    exit_code: int = 1,
    *,
    as_json: bool = True,
    details: Any = None,
) -> NoReturn:
    """Report a structured error and exit with ``exit_code``."""
    if as_json:
        emit(error_payload(code, message, next_command, details=details))
    else:
        _write_plain_error(code, message, next_command, details, sys.stderr)
    raise SystemExit(exit_code)
