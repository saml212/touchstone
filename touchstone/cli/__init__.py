"""Touchstone CLI. Each command module binds onto `app`, imported at the bottom."""

from __future__ import annotations

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)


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


@app.callback()
def main(
    version: bool = typer.Option(  # noqa: ARG001 - consumed eagerly by the callback
        None, "--version", callback=_version_callback, is_eager=True,
        help="Print the version and exit."),
) -> None:
    """Turn an environment into gated Harbor tasks."""


from . import generate, inspect, modes, survey  # noqa: E402,F401
