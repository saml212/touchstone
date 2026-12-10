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

_CHECK_DOCKERFILE = "FROM python:3.12-slim\nWORKDIR /app\n"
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
_CHECK_SOLVE_SH = '#!/usr/bin/env bash\nset -euo pipefail\necho "ok" > /tmp/touchstone-check\n'
_CHECK_TEST_SH = """\
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
if [ "$(cat /tmp/touchstone-check 2>/dev/null || true)" = "ok" ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
"""


def write_smoke_task(task_dir: Path) -> Path:
    """Create a tiny self-contained Harbor task for backend verification."""
    for sub in ("environment", "solution", "tests"):
        (task_dir / sub).mkdir(parents=True, exist_ok=True)
    (task_dir / "instruction.md").write_text("Write 'ok' to /tmp/touchstone-check.\n")
    (task_dir / "task.toml").write_text(_CHECK_TASK_TOML)
    (task_dir / "environment" / "Dockerfile").write_text(_CHECK_DOCKERFILE)
    for rel, body in (("solution/solve.sh", _CHECK_SOLVE_SH), ("tests/test.sh", _CHECK_TEST_SH)):
        script = task_dir / rel
        script.write_text(body)
        script.chmod(0o755)
    return task_dir


def _require_reward_one(backend_name: str, trial_results: Sequence[object]) -> float:
    if not trial_results:
        raise RuntimeError(f"Backend {backend_name!r} returned no trial results")
    trial: object = trial_results[0]
    exc = getattr(trial, "exception_info", None)
    if exc is not None:
        raise RuntimeError(f"Smoke trial failed on {backend_name!r}: {exc.exception_message}")
    verifier = getattr(trial, "verifier_result", None)
    raw = (verifier.rewards or {}).get("reward") if verifier else None
    reward = float(raw) if raw is not None else None
    if reward != 1.0:
        raise RuntimeError(f"Smoke trial expected reward 1.0 on {backend_name!r}, got {reward}")
    return reward


def _run_preflight(backend: Backend) -> None:
    try:
        backend.preflight()
    except SystemExit as exc:
        msg = str(exc).strip() or f"Backend {backend.name!r} preflight failed"
        raise RuntimeError(msg) from None


async def run_backend_check(backend: Backend) -> tuple[str, float]:
    """Run preflight + one oracle smoke trial on ``backend`` and return ``(arch, reward)``."""
    _run_preflight(backend)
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
        return arch, _require_reward_one(backend.name, result.trial_results)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m touchstone.backends.check",
        description="Verify a Touchstone execution backend end to end with one oracle trial.",
    )
    parser.add_argument("--backend", default=None, help="Backend name override (local, ssh, ec2).")
    parser.add_argument("--host", default=None, help="SSH host override (implies --backend ssh).")
    parser.add_argument("--docker-host", default=None, help="Remote DOCKER_HOST with --host.")
    parser.add_argument("-i", "--identity", default=None, help="SSH private key path with --host.")
    return parser.parse_args(argv)


def _ssh_override_backend(
    host: str, docker_host: str | None, identity: str | None
) -> RemoteSSHBackend:
    opts = load_settings(backend="ssh").options_for("ssh")
    opts["host"] = host
    if docker_host:
        opts["docker_host"] = docker_host
    if identity:
        opts["ssh_options"] = [*list(opts.get("ssh_options") or ()), "-i", identity]
    return RemoteSSHBackend(opts)


def select_backend(
    backend: str | None = None,
    *,
    host: str | None = None,
    docker_host: str | None = None,
    identity: str | None = None,
) -> Backend:
    """Load the selected backend, applying optional SSH CLI overrides."""
    if not host:
        if docker_host or identity:
            raise ValueError("--docker-host and --identity require --host")
        return load_backend(backend)
    if backend and backend != "ssh":
        raise ValueError("--host can only be used with --backend ssh")
    return _ssh_override_backend(host, docker_host, identity)


def _select_backend(args: argparse.Namespace) -> Backend:
    return select_backend(
        args.backend,
        host=args.host,
        docker_host=args.docker_host,
        identity=args.identity,
    )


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
