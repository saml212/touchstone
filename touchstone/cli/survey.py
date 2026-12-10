# SPDX-License-Identifier: Apache-2.0
"""CLI command: `touchstone survey` (stage 1 alone, writing survey.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from harbor.cli.utils import run_async
from pydantic import ValidationError
from rich.markup import escape as _escape_markup
from typer import Option

from .. import survey as _survey
from ..agents import agent_config
from ..packs import load_pack, resolve_env
from ..profiles import DEFAULT_PROFILE
from . import app
from .common import (
    AgentOption,
    BackendOption,
    EnvOption,
    EnvTypeOption,
    FromOption,
    JobsDirOption,
    ModelOption,
    PackOption,
    ProfileOption,
    QuietOption,
    SkipCredCheckOption,
    console,
    effective_env_type,
    preflight_agent_credentials,
    prepare_backend,
    resolve_profile,
)


def _survey_output_path(out: Path) -> Path:
    return out / "survey.json" if out.is_dir() else out


@app.command(short_help="Explore an environment and write survey.json for reuse.")
def survey(
    agent: AgentOption,
    env: EnvOption = None,
    model: ModelOption = None,
    out: Annotated[
        Path,
        Option("-o", "--out", help="File or directory to write survey.json."),
    ] = Path("survey.json"),
    pack: PackOption = None,
    profile: ProfileOption = DEFAULT_PROFILE,
    src: FromOption = None,
    backend: BackendOption = None,
    env_type: EnvTypeOption = None,
    jobs_dir: JobsDirOption = None,
    quiet: QuietOption = False,
    skip_cred_check: SkipCredCheckOption = False,
) -> None:
    """Run stage 1 (survey) alone and write survey.json for `touchstone generate --survey`."""
    try:
        active_profile = resolve_profile(profile)
        loaded_pack = load_pack(pack) if pack is not None else None
        resolved_env = resolve_env(env, loaded_pack)
        preflight_agent_credentials(
            [("agent", agent_config(agent, model))], skip=skip_cred_check
        )
        active_backend = prepare_backend(backend, env_type)
        eff_env_type = effective_env_type(active_backend, env_type)
        plan, job_dir = run_async(
            _survey.survey(
                resolved_env,
                agent,
                model,
                src,
                eff_env_type,
                jobs_dir,
                quiet,
                pack=pack,
                backend=active_backend,
                profile=active_profile,
            )
        )
        target = _survey_output_path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        console.print(
            f"[blue]Wrote:[/blue] {target} "
            f"({len(plan['jobs'])} jobs, shape: {plan['shape']}; job: {job_dir})"
        )
    except (OSError, ValueError, RuntimeError, ValidationError) as e:
        console.print(f"[red]Error: {_escape_markup(str(e))}[/red]")
        raise SystemExit(1) from None
