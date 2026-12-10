"""Tests for removing Docker leftovers of interrupted trials."""

from __future__ import annotations

from pathlib import Path

from touchstone.backends.base import CommandResult
from touchstone.cleanup import remove_trial_leftovers, trial_project_prefixes


def test_only_this_runs_trials_are_removed(tmp_path: Path) -> None:
    job = tmp_path / "job"
    (job / "fix-cache__AbC123x").mkdir(parents=True)
    (job / "not-a-trial").mkdir()
    (job / "job.log").touch()
    prefixes = trial_project_prefixes([str(job), str(tmp_path / "gone"), None])
    assert prefixes == ("fix-cache__abc123x__",)

    mine, other = "fix-cache__abc123x__verifier__trial", "fix-cache__zzz999z__env"
    listings = {
        "ps": f"c1\t{mine}\nc2\t{other}\nc3\t\n",
        "network": f"n1\t{mine}\nn2\t{other}\nn3\t\n",
        "volume": f"v2\t{other}\n",
        "images": f"{mine}-main:latest\t{mine}-main\n{other}-main:latest\t{other}-main\n",
    }
    removed: list[list[str]] = []

    def runner(cmd, *, stdin=None, env=None, timeout=None):
        if "--format" in cmd:
            return CommandResult(0, stdout=listings[cmd[1]])
        removed.append(cmd[1:])
        return CommandResult(0)

    found = remove_trial_leftovers(prefixes, runtime="docker", env={}, runner=runner)
    assert found == ["c1"]
    assert removed == [
        ["rm", "-f", "-v", "c1"],
        ["network", "rm", "n1"],
        ["rmi", "-f", f"{mine}-main:latest"],
    ]


def test_no_trials_means_docker_is_never_called() -> None:
    def runner(*_args, **_kwargs):
        raise AssertionError("docker must not be called")

    assert remove_trial_leftovers((), runtime="docker", env={}, runner=runner) == []
