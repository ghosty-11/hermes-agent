"""A room turn keeps its driver lease while it waits for the profile lock and while it runs.

``turn_lock(profile)`` can block for up to ``bot_mode.turn_wait_seconds`` (120 s) behind another
turn on the same profile, past the 30 s room lease. Scaled down here: a lock wait longer than the
lease ttl must still settle the turn, and a lease genuinely taken over during that wait must still
fence the turn before it is submitted.
"""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as state
from gateway import hosted_rooms
from tests.tui_gateway.test_hosted_room_driver_runtime.fakes import PROFILE, ROOM_ID
from tests.tui_gateway.test_hosted_room_driver_runtime.test_runtime import BINDING, _identity
from tests.waiting import wait_until
from tui_gateway.hosted_room_driver import HostedRoomRuntime
from tui_gateway.hosted_room_server_rpc import HostedRoomServerRPC

TTL = 0.6


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "state.db"
    hosted_rooms.create_room(
        path, room_id=ROOM_ID, name="Release room", members=[{"profile": PROFILE, "handle": PROFILE}],
        authority_gateway_id=BINDING.gateway_id, now=time.time())
    return path


def _server(submits: list, *, finish_after: float, finish=None):
    """Installed server surface whose turn finishes ``finish_after`` seconds after submit.

    ``finish(done)`` replaces the plain timer: it runs on an owned daemon thread and must
    invoke ``done`` itself, the real terminal callback, when the turn settles.
    """
    def ok(result):
        return lambda rid, params: {"id": rid, "result": result}

    def prompt_submit(rid, params):
        submits.append(params)
        done = params["_hosted_terminal_callback"]
        if finish is None:
            threading.Timer(finish_after, done, args=({"status": "settled", "text": "Done."},)).start()
        else:
            threading.Thread(target=finish, args=(done,), daemon=True).start()
        return {"id": rid, "result": {"status": "streaming"}}

    return SimpleNamespace(
        _methods={
            "session.list": ok({"sessions": []}), "session.create": ok({"session_id": "runtime"}),
            "session.resume": ok({"session_id": "runtime"}), "session.history": ok({"messages": []}),
            "prompt.submit": prompt_submit},
        _sessions={}, _sessions_lock=threading.Lock(),
        _pending_approval_request_payload=lambda _session_key: None)


def _run(db: Path, turn_lock, submits: list, clock=time.time, server=None) -> dict:
    identity = _identity()
    state.admit_task(db, identity, clock=clock, payload={
        "target_profile": PROFILE, "target_member_id": "member-ops", "prompt": "Ship it.",
        "source_event_seq": 1})
    runtime = HostedRoomRuntime(
        db_path=db, rooms=[BINDING], rpc=HostedRoomServerRPC(
            server if server is not None else _server(submits, finish_after=TTL)),
        turn_lock=turn_lock, clock=clock, lease_ttl_seconds=TTL, poll_interval_seconds=0.01,
        active_poll_interval_seconds=0.02)
    runtime.start()
    try:
        wait_until(lambda: (
            state.get_task(db, identity)["status"] in state.TERMINAL_STATUSES
            or runtime.status()["last_error"] is not None), timeout=10.0)
    finally:
        assert runtime.stop(timeout=5.0)
    return {"task": state.get_task(db, identity), "last_error": runtime.status()["last_error"]}


def test_turn_settles_when_the_profile_lock_wait_and_the_run_outlast_the_lease(db: Path, monkeypatch):
    now = [time.time()]  # logical wall clock, initialized after the db fixture
    ticks = [0]  # committed real lease renewals since the last advance
    progress = threading.Condition()

    def clock() -> float:
        with progress:
            return now[0]

    real_renew = state.renew_lease

    def renew(*args, **kwargs):
        renewed = real_renew(*args, **kwargs)  # the actual SQLite renewal, or its failure surfaces
        with progress:
            ticks[0] += 1
            progress.notify_all()
        return renewed

    monkeypatch.setattr(state, "renew_lease", renew)

    def outlast_lease():
        """Hold the turn past its lease: six TTL/3 advances (2 TTL), each released only by a
        strictly newer committed renewal, so a lost independent renewal fails this case."""
        for _ in range(6):
            with progress:
                seen = ticks[0]
                now[0] += TTL / 3
                renewed = progress.wait_for(lambda: ticks[0] > seen, timeout=5.0)
            assert renewed, (
                f"no committed renewal newer than tick {seen} landed within 5s of the "
                f"advance to logical {now[0]:.3f}")

    completion_errors: list = []

    def finish(done):
        try:
            outlast_lease()  # the active model execution also outlasts the lease before settling
            done({"status": "settled", "text": "Done."})
        except Exception as exc:  # health: allow BLE001 -- surfaced below, never swallowed
            completion_errors.append(exc)

    @contextlib.contextmanager
    def busy_lock(_profile):
        # the lock wait outlasting the lease ttl IS the behaviour under test
        outlast_lease()
        yield

    submits: list = []
    try:
        outcome = _run(db, busy_lock, submits, clock=clock, server=_server(
            submits, finish_after=TTL, finish=finish))
    finally:
        assert not completion_errors, completion_errors

    assert len(submits) == 1
    assert outcome["last_error"] is None
    assert outcome["task"]["status"] == "settled"


def test_turn_is_fenced_before_submit_when_the_lease_is_taken_over_during_the_wait(db: Path):
    offset = [0.0]

    def clock():
        return time.time() + offset[0]

    @contextlib.contextmanager
    def lock_while_another_process_reclaims(_profile):
        offset[0] += TTL * 2  # this process stalls past its lease; another process reclaims it
        state.acquire_lease(
            db, room_id=ROOM_ID, gateway_id=BINDING.gateway_id, authority_epoch=BINDING.authority_epoch,
            process_generation="process-b", ttl_seconds=3600, clock=clock)
        yield

    submits: list = []
    outcome = _run(db, lock_while_another_process_reclaims, submits, clock=clock)

    assert submits == []
    assert outcome["task"]["status"] != "settled"
    assert "fenced" in (outcome["last_error"] or "")


def test_ambiguous_submit_recovers_the_room_when_the_keeper_renewal_lands_late(db: Path, monkeypatch):
    """A keeper renewal committed before the turn's own renewal but cached after it must not
    roll the cached expiry back: the ambiguous deferral would end before the row expires, the
    next scan would renew the same generation in place, and the attempt would stay running.

    The race is arranged causally on a logical clock instead of a wall-clock sleep: the
    keeper's first renewal commits at logical 100.0 and is held between its SQLite commit and
    its cache write until the turn's renewal has committed a later expiry and submitted; the
    cached expiry that delayed write leaves behind must still be at least the turn renewal's
    committed expiry, and the ambiguous attempt must still recover to indeterminate.
    """
    now = [100.0]  # logical lease clock: fixed except for test-caused causal advances

    def clock() -> float:
        return now[0]

    keeper_committed, submitted = threading.Event(), threading.Event()
    keeper_cached = threading.Event()
    turn_expiry = [None]  # the turn thread's committed renewal, recorded before Submitted
    observed = [None]  # the actual cached lease the delayed keeper write left behind
    real_renew = state.renew_lease

    def renew(*args, **kwargs):
        renewed = real_renew(*args, **kwargs)  # the actual SQLite renewal, or its failure surfaces
        is_keeper = threading.current_thread().name.startswith("hosted-room-lease-")
        if is_keeper and not keeper_committed.is_set():
            keeper_committed.set()  # first keeper renewal commits before the clock is advanced
            submitted.wait(5.0)  # descheduled between its commit and its cache write
        if not is_keeper and not submitted.is_set():
            turn_expiry[0] = renewed.expires_at  # the actual committed expiry, not a recomputed one
        return renewed

    monkeypatch.setattr(state, "renew_lease", renew)

    @contextlib.contextmanager
    def lock_released_after_the_keeper_commit(_profile):
        assert keeper_committed.wait(5.0), "keeper's first renewal never committed"
        now[0] += 0.1  # the turn's renewal commits a later expiry than the keeper's
        yield

    class AmbiguousSubmit:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def submit(self, **_kwargs):
            submitted.set()
            keeper_cached.wait(5.0)  # the older keeper write is observed before the handler runs
            raise RuntimeError("connection reset after send")

    identity = _identity()
    state.admit_task(db, identity, clock=clock, payload={
        "target_profile": PROFILE, "target_member_id": "member-ops", "prompt": "Ship it.",
        "source_event_seq": 1})
    runtime = HostedRoomRuntime(
        db_path=db, rooms=[BINDING], rpc=HostedRoomServerRPC(_server([], finish_after=TTL)),
        turn_lock=lock_released_after_the_keeper_commit, clock=clock, lease_ttl_seconds=TTL,
        poll_interval_seconds=0.01, active_poll_interval_seconds=0.02)
    resolve = runtime._transport_for
    runtime._transport_for = lambda binding, task: AmbiguousSubmit(resolve(binding, task))
    real_cache = runtime._cache_lease

    def cache_observing_the_delayed_keeper_write(lease):
        cached = real_cache(lease)  # the native guard-or-overwrite decision, whatever it is
        if (submitted.is_set() and not keeper_cached.is_set()
                and threading.current_thread().name.startswith("hosted-room-lease-")):
            with runtime._status_lock:  # copy what this write actually left in the cache
                observed[0] = runtime._leases.get(ROOM_ID)
            keeper_cached.set()
        return cached

    runtime._cache_lease = cache_observing_the_delayed_keeper_write
    deadline = time.monotonic() + TTL * 8  # one wall budget shared by every wait phase below
    runtime.start()
    try:
        wait_until(lambda: (
            runtime._ambiguous_rooms.get(ROOM_ID) is not None
            and not any(t.name.startswith("hosted-room-lease-") for t in threading.enumerate())),
            timeout=deadline - time.monotonic())
        assert observed[0] is not None, "delayed keeper cache write never observed a cached lease"
        assert observed[0].expires_at >= turn_expiry[0], (
            f"cached lease expiry {observed[0].expires_at:.3f} regressed below the turn "
            f"renewal committed at {turn_expiry[0]:.3f}")
        now[0] = turn_expiry[0] + 0.1  # past the later committed expiry: the deferral may end
        runtime.wakeup()
        wait_until(lambda: state.get_task(db, identity)["status"] != "running" and submitted.is_set(),
                  timeout=deadline - time.monotonic())
    finally:
        assert runtime.stop(timeout=5.0)
    assert state.get_task(db, identity)["status"] == "indeterminate"
