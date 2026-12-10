"""A claim must not outlive the process that made it."""

from __future__ import annotations

import os
import socket
import subprocess
import sys

from touchstone.ledger.models import is_owner_gone, make_owner
from touchstone.ledger.sqlite_store import SqliteLedgerStore


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", ""])
    proc.wait()
    return proc.pid


def test_only_a_dead_process_on_this_machine_counts_as_gone() -> None:
    host, dead = socket.gethostname(), _dead_pid()
    assert is_owner_gone(f"{host}:{dead}:abcd1234") is True
    assert is_owner_gone(make_owner()) is False
    assert is_owner_gone(f"another-machine:{dead}:abcd1234") is False
    for odd in ("", "w", "local-worker", f"{host}:not-a-pid:x"):
        assert is_owner_gone(odd) is False


def test_resumed_run_takes_over_a_stopped_runs_claim_at_once() -> None:
    ledger = SqliteLedgerStore(":memory:")
    try:
        stopped = f"{socket.gethostname()}:{_dead_pid()}:aaaa1111"
        assert ledger.try_claim("gate", "sha256:k", stopped, 300).outcome == "claimed"
        taken = ledger.try_claim("gate", "sha256:k", make_owner(), 300)
        assert taken.outcome == "claimed"
        assert taken.record.owner.split(":")[-2] == str(os.getpid())
        assert ledger.try_claim("gate", "sha256:k", make_owner(), 300).outcome == "busy"
    finally:
        ledger.close()
