"""Remove the Docker leftovers of trials that were cut short."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from harbor.environments.docker.docker import _sanitize_docker_compose_project_name

from .backends import CommandRunner

_PROJECT = '{{.Label "com.docker.compose.project"}}'
# Harbor names each Compose project <trial>__env or <trial>__verifier__<key>, and its built
# images after the project. Containers go first: networks and images in use cannot be removed.
_LIST_AND_REMOVE = (
    (["ps", "-a", "--format", f"{{{{.ID}}}}\t{_PROJECT}"], ["rm", "-f", "-v"]),
    (["network", "ls", "--format", f"{{{{.ID}}}}\t{_PROJECT}"], ["network", "rm"]),
    (["volume", "ls", "--format", f"{{{{.Name}}}}\t{_PROJECT}"], ["volume", "rm"]),
    (
        ["images", "--format", "{{.Repository}}:{{.Tag}}\t{{.Repository}}"],
        ["rmi", "-f"],
    ),
)


def trial_project_prefixes(job_dirs: Iterable[str | None]) -> tuple[str, ...]:
    """Return the Compose project prefix of every trial found in ``job_dirs``."""
    prefixes: set[str] = set()
    for job_dir in job_dirs:
        root = Path(job_dir) if job_dir else None
        if root is None or not root.is_dir():
            continue
        prefixes.update(
            _sanitize_docker_compose_project_name(f"{trial.name}__")
            for trial in root.iterdir()
            if trial.is_dir() and "__" in trial.name
        )
    return tuple(sorted(prefixes))


def _matching(listing: str, prefixes: tuple[str, ...]) -> list[str]:
    rows = (line.partition("\t") for line in listing.splitlines())
    return [ref.strip() for ref, _, project in rows if project.strip().startswith(prefixes)]


def remove_trial_leftovers(
    prefixes: tuple[str, ...], *, runtime: str, env: Mapping[str, str], runner: CommandRunner
) -> list[str]:
    """Remove containers, networks, volumes and images of these trials; return container ids."""
    if not prefixes:
        return []
    containers: list[str] = []
    for list_args, remove_args in _LIST_AND_REMOVE:
        listed = runner([runtime, *list_args], env=env, timeout=15)
        refs = _matching(listed.stdout, prefixes) if listed.returncode == 0 else []
        if not refs:
            continue
        runner([runtime, *remove_args, *refs], env=env, timeout=60)
        if remove_args[0] == "rm":
            containers = refs
    return containers
