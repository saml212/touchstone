"""Touchstone CLI. Each command module binds onto `app`, imported at the bottom."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import Any

import click
import typer
import typer.core
from typer.core import TyperGroup

from . import output as _out

_typer_click = getattr(typer.core, "_click", click)
_CLICK_ERRORS = (click.ClickException, _typer_click.ClickException)
_CLICK_ABORTS = (click.Abort, typer.Abort)


def _wants_json_error(args: Sequence[str]) -> bool:
    before_sep = args[: args.index("--")] if "--" in args else args
    if any(flag in before_sep for flag in ("--help", "-h", "--version")):
        return False
    return "--json" in before_sep


def _subcommand_hint(args: Sequence[str], commands: Mapping[str, Any]) -> str:
    for arg in args:
        if arg == "--":
            break
        if not arg.startswith("-"):
            return arg if arg in commands else ""
    return ""


class _JsonAwareGroup(TyperGroup):
    """Ensure Click/Typer usage errors emit one versioned JSON object when --json is passed."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        raw_args = list(sys.argv[1:] if args is None else args)
        if not standalone_mode or not _wants_json_error(raw_args):
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        return self._main_json_errors(
            raw_args,
            args=args,
            prog_name=prog_name,
            complete_var=complete_var,
            windows_expand_args=windows_expand_args,
            **extra,
        )

    def _main_json_errors(self, raw_args: list[str], **kwargs: Any) -> Any:
        try:
            rv = super().main(standalone_mode=False, **kwargs)
        except _CLICK_ERRORS as exc:
            sub = _subcommand_hint(raw_args, self.commands)
            next_cmd = f"touchstone {sub} --help" if sub else "touchstone --help"
            _out.fail("usage_error", exc.format_message(), next_cmd, exc.exit_code, as_json=True)
        except _CLICK_ABORTS:
            _out.fail("aborted", "Aborted.", "touchstone --help", 1, as_json=True)
        except Exception as exc:
            sub = _subcommand_hint(raw_args, self.commands)
            next_cmd = f"touchstone {sub} --help" if sub else "touchstone --help"
            _out.fail("internal_error", str(exc) or type(exc).__name__, next_cmd, 1, as_json=True)
        raise SystemExit(rv if isinstance(rv, int) else 0)


app = typer.Typer(add_completion=False, cls=_JsonAwareGroup)

_OVERVIEW = """\
Touchstone turns a Docker environment into hard, verified tasks for AI agents.

Workflow:
  1. touchstone guide                     Print the one-page operating guide for coding agents.
  2. touchstone check --json              Verify backend and credentials.
  3. touchstone init --questions --json   See detected setup and questions to answer.
  4. touchstone init --answers FILE --json Validate answers and write touchstone-run.toml.
  5. touchstone run FILE --dry-run --json Review the resolved plan without starting jobs.
  6. touchstone run FILE --detach --json  Start in the background (resumes safely on re-run).
  7. touchstone status OUT --json         Check progress; use wait, set, stop, and inspect.

Interactive setup (terminal only):
  touchstone init

Other commands:
  survey, generate, gate, harden, benchmark, factory  (run touchstone --help)

Next command:
  touchstone init --questions --json"""


def _package_version() -> str:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _v

    try:
        return _v("touchstone-bench")
    except PackageNotFoundError:
        return "0.0.0"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(_package_version())
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(  # noqa: ARG001 - consumed eagerly by the callback
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Print the version and exit.",
    ),
) -> None:
    """Turn an environment into gated Harbor tasks."""
    if ctx.invoked_subcommand is None:
        typer.echo(_OVERVIEW)


from . import (  # noqa: E402,F401
    check,
    generate,
    guide,
    harden,
    init,
    inspect,
    modes,
    run,
    set_cmd,
    status,
    survey,
)
