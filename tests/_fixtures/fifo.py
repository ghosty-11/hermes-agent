"""POSIX named-pipe substitution for the local-update rollback capsule tests."""

from contextlib import contextmanager
import os
import signal

import pytest


@contextmanager
def substituted_fifo(path):
    if os.name != "posix":
        raise RuntimeError("FIFO substitution requires POSIX")
    original = path.read_bytes()
    path.unlink()
    os.mkfifo(path, 0o600)

    def timeout(_signum, _frame):
        pytest.fail(f"rollback blocked on FIFO input: {path}")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(5)
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        path.unlink()
        path.write_bytes(original)
