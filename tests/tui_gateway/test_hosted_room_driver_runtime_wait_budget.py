"""Sleep-budget invariant for ``_wait_for_terminal`` (hosted-room lease renewal).

Active polling stays within the hosted-room lease renewal budget.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from gateway import hosted_rooms
from tests.tui_gateway.test_hosted_room_driver_runtime.fakes import (
    PROFILE,
    ROOM_ID,
    FakeSessionRPC,
)
from tests.tui_gateway.test_hosted_room_driver_runtime.test_runtime import (
    BINDING,
    _admit,
    _identity,
    _runtime,
)
from tests.waiting import wait_until


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "state.db"
    hosted_rooms.create_room(
        path,
        room_id=ROOM_ID,
        name="Release room",
        members=[{"profile": PROFILE, "handle": PROFILE}],
        authority_gateway_id=BINDING.gateway_id,
        now=time.time(),
    )
    return path


def test_wait_for_terminal_sleep_budget_stays_inside_the_renewal_window(db: Path):
    identity = _identity()
    _admit(db, identity)
    rpc = FakeSessionRPC(auto_complete=False)
    runtime = _runtime(db, rpc, turn_timeout_seconds=30)
    waits: list[float] = []

    class RecordingWake(threading.Event):
        """Record each requested wait budget, then block like the real wake event."""

        def wait(self, timeout=None):
            waits.append(timeout if timeout is not None else float("inf"))
            return super().wait(timeout)

    runtime._wake = RecordingWake()
    runtime.start()
    try:
        assert rpc.submitted.wait(timeout=5.0)
        wait_until(lambda: len([w for w in waits if w >= 0.05]) >= 3, timeout=5.0)
        cap = min(runtime.active_poll_interval_seconds, runtime.lease_ttl_seconds / 4)
        assert all(timeout <= cap + 1e-9 for timeout in waits)
    finally:
        if rpc.submitted.is_set():
            rpc.complete(identity.task_id, content="done")
        assert runtime.stop(timeout=5.0)
