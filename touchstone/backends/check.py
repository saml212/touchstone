"""End-to-end smoke check for any configured execution backend.

Run with: ``uv run python -m touchstone.backends.check [--backend NAME] [--host HOST]``
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path

from harbor.models.job.config import JobConfig
from harbor.models.trial.config import AgentConfig, TaskConfig

from touchstone.backends import Backend, RemoteSSHBackend, load_backend
from touchstone.settings import load_settings

_CHECK_DOCKERFILE = """\
FROM python:3.12-slim
WORKDIR /app
"""

_CHECK_TASK_TOML = """\
version = "1.0"

[metadata]
author_name = "touchstone-check"

[verifier]
timeout_sec = 60.0

[agent]
timeout_sec = 60.0

[environment]
build_timeout_sec = 120.0
cpus = 1
memory_mb = 512
storage_mb = 1024
"""

_CHECK_SOLVE_SH = """\
#!/usr/bin/env bash
set -euo pipefail
echo "ok" > /tmp/touchstone-backend-check
"""

_CHECK_TEST_SH = """\
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
if [ "$(cat /tmp/touchstone-backend-check 2>/dev/null || true)" = "ok" ]; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi
"""


def write_smoke_task(task_dir: Path) -> Path:
    """Create a tiny self-contained Harbor task for backend verification."""
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)

    (task_dir / "instruction.md").write_text("Write 'ok' to /tmp/touchstone-backend-check.\n")
    (task_dir / "task.toml").write_text(_CHECK_TASK_TOML)
    (task_dir / "environment" / "Dockerfile").write_text(_CHECK_DOCKERFILE)

    solve = task_dir / "solution" / "solve.sh"
    solve.write_text(_CHECK_SOLVE_SH)
    solve.chmod(0o755)

    test = task_dir / "tests" / "test.sh"
    test.write_text(_CHECK_TEST_SH)
    test.chmod(0o755)
    return task_dir


def _extract_reward(rewards: dict[str, float | int] | None) -> float | None:
    if not rewards:
        return None
    val = rewards.get("reward")
    return float(val) if val is not None else None


async def run_backend_check(backend: Backend) -> tuple[str, float]:
    """Run preflight + one oracle smoke trial on ``backend`` and return ``(arch, reward)``."""
    backend.preflight()
    arch = backend.arch()
    with tempfile.TemporaryDirectory(prefix="touchstone-check-") as tmp:
        root = Path(tmp)
        task_dir = write_smoke_task(root / "smoke-task")
        config = JobConfig(
            job_name=f"check-{uuid.uuid4().hex[:8]}",
            jobs_dir=root / "jobs",
            quiet=True,
            n_concurrent_trials=1,
            agents=[AgentConfig(name="oracle")],
            tasks=[TaskConfig(path=task_dir)],
        )
        _, result = await backend.run(config)
        if not result.trial_results:
            raise RuntimeError(f"Backend {backend.name!r} returned no trial results")
        trial = result.trial_results[0]
        if trial.exception_info is not None:
            raise RuntimeError(
                f"Smoke trial failed on {backend.name!r}: {trial.exception_info.exception_message}"
            )
        rewards = trial.verifier_result.rewards if trial.verifier_result else None
        reward = _extract_reward(rewards)
        if reward != 1.0:
            raise RuntimeError(f"Smoke trial expected reward 1.0 on {backend.name!r}, got {reward}")
        return arch, reward


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m touchstone.backends.check",
        description="Verify a Touchstone execution backend end to end with one oracle trial.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Backend name override (local, ssh, ec2, ...). Defaults to touchstone.toml / env.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Quick SSH host override (implies --backend ssh if --backend is omitted).",
    )
    parser.add_argument(
        "--docker-host",
        default=None,
        help="Optional remote DOCKER_HOST when using --host.",
    )
    parser.add_argument(
        "-i",
        "--identity",
        default=None,
        help="Optional SSH private key path (-i) when using --host.",
    )
    return parser.parse_args(argv)


def _select_backend(args: argparse.Namespace) -> Backend:
    if not args.host:
        return load_backend(args.backend)
    if args.backend and args.backend != "ssh":
        raise ValueError("--host can only be used with --backend ssh")
    opts = load_settings(backend="ssh").options_for("ssh")
    opts.pop("hosts", None)
    opts["host"] = args.host
    if args.docker_host:
        opts["docker_host"] = args.docker_host
    if args.identity:
        existing = list(opts.get("ssh_options") or ())
        opts["ssh_options"] = [*existing, "-i", args.identity]
    return RemoteSSHBackend(opts)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m touchstone.backends.check``."""
    args = _parse_args(argv)
    try:
        backend = _select_backend(args)
        arch, reward = asyncio.run(run_backend_check(backend))
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"OK: backend={backend.name} arch={arch} oracle_reward={reward:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
