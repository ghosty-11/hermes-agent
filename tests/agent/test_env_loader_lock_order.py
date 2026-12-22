"""Lock order of the secret-source cache: ``_SECRET_SOURCE_CACHE_LOCK`` before ``_SECRET_SOURCE_RECORD_LOCK``.

``get_secret_source_record`` used to take the record lock and reach the cache lock through
``get_secret_source_values``, while ``reset_secret_source_cache(None)`` (and every writer of the record
pair) takes cache, then record. A scope build reading the pair beside a global reset could therefore
deadlock AB-BA, and ``build_profile_secret_scope`` swallows ``Exception`` around that read, so the
thread hung instead of raising.

The tests drive the real module locks through a recording stand-in, so the order is asserted from what
the code acquired, never from how long anything took.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_cli import env_loader
from hermes_constants import hermes_home_key

# Deadlines, not delays: only a hung (deadlocked) call ever waits this long.
_WAIT = 5.0
_SLICE = 0.02  # the stand-in re-checks ``poisoned`` this often while it waits for the real lock
_ROUNDS = 50

# Every ``env_loader`` global a reset or a hydrate mutates. The fixture puts each back exactly as it found
# it: a plain ``reset_secret_source_cache()`` is not a restore (the epoch and the generations only advance,
# and the per-home maps and hydration locks keep what the test added).
_MUTATED = (
    "_SECRET_SOURCES",
    "_SOURCE_SUPPLIED_NAMES",
    "_SECRET_SOURCE_VALUES_BY_HOME",
    "_SECRET_SOURCE_AUTHORITY_BY_HOME",
    "_SECRET_SOURCE_RESTORE_BY_HOME",
    "_SECRET_SOURCE_WRITES_BY_HOME",
    "_SKIPPED_SOURCE_VALUES_BY_HOME",
    "_RELEASED_BRIDGE_CLAIMS_BY_HOME",
    "_APPLIED_HOMES",
    "_SECRET_SOURCE_FETCH_GENERATION_BY_HOME",
    "_SECRET_SOURCE_RESET_GENERATION_BY_HOME",
    "_HOME_GENERATIONS",
    "_GLOBAL_GENERATION",
    "_HYDRATE_HOME_LOCKS",
)

_VALUES = {"SHARED_KEY": "vault", "SOURCE_ONLY": "vault"}
_RESTORE = {"SHARED_KEY": "vault", "GONE_KEY": "vault"}
_SEEDED = (_VALUES, frozenset({"SHARED_KEY"}))  # the reader's view of the seeded pair
_CLEARED = ({}, frozenset())  # its view once a reset removed the pair


@pytest.fixture(autouse=True)
def _restored_state(monkeypatch):
    """Puts back every module global the test moved, and only once no worker thread is left.

    A reset bumps the reset epoch; everything else is a container the calls mutate in place, so each is
    restored in place too (a reference another module holds stays valid). Worker threads are joined first:
    a stand-in lock must not be swapped out from under a call that still holds it, and this fixture
    requests ``monkeypatch``, so its teardown runs before the stand-ins are removed.
    """
    saved = {name: _copy(getattr(env_loader, name)) for name in _MUTATED}
    monkeypatch.setattr(env_loader, "_SECRET_SOURCE_RESET_EPOCH", env_loader._SECRET_SOURCE_RESET_EPOCH)
    state = _Workers()
    yield state
    state.poisoned.set()  # a call still waiting for a lock unwinds instead of hanging
    for thread in state.started:
        thread.join(_WAIT)
    alive = [thread.name for thread in state.started if thread.is_alive()]
    assert not alive, f"worker threads still running after unwind: {alive}"
    for name, before in saved.items():
        _refill(getattr(env_loader, name), before)


def _copy(container):
    """A shallow copy of the same kind: the values are replaced wholesale, never edited."""
    return type(container)(container)


def _refill(container, before) -> None:
    """Put a dict, set or list back to ``before`` in place."""
    if isinstance(container, list):
        container[:] = before
    else:
        container.clear()
        container.update(before)


@pytest.fixture(autouse=True)
def _quiet_redactor(monkeypatch):
    """A hydrate hands its values to the redactor; record them instead of touching its process state."""
    published = []
    monkeypatch.setattr(
        "agent.redact_secret_sources.publish_secret_source_values",
        lambda home, values: published.append((home, dict(values))))
    return published


class _Unwound(RuntimeError):
    """The probe is poisoned: the call lost a lock it was waiting for, so it unwinds instead of hanging."""


class _Workers:
    """The threads a test started, and the switch that unwinds whatever they are waiting for."""

    def __init__(self) -> None:
        self.poisoned = threading.Event()
        self.started: list[threading.Thread] = []


@dataclass(frozen=True)
class _Acquire:
    thread: str
    lock: str            # "cache" | "record"
    held: frozenset[str]  # what this thread already held when it took the lock


class _ProbeLock:
    """The real lock, recording each acquire with what the calling thread already held.

    ``env_loader`` only uses ``with``, so that is the whole surface. The record lock is a plain
    ``Lock``: its ``release`` must come from the owning thread, which the ``with`` blocks guarantee.
    """

    def __init__(self, hub: _Probe, lock: str, real) -> None:
        self._hub = hub
        self._lock = lock
        self._real = real

    def acquire(self) -> None:
        hub, held = self._hub, self._hub._held()
        gate = hub.gate
        if gate is not None and not gate.passed and gate.thread == held.name and gate.lock == self._lock:
            gate.passed = True
            gate.reached.set()
            while not gate.go.wait(_SLICE):
                if hub.workers.poisoned.is_set():
                    raise _Unwound(f"{held.name} was parked at {self._lock}")
        hub.attempted.setdefault((held.name, self._lock), threading.Event()).set()
        while not self._real.acquire(True, _SLICE):
            if hub.workers.poisoned.is_set():
                raise _Unwound(f"{held.name} gave up waiting for {self._lock}")
        hub.acquires.append(_Acquire(held.name, self._lock, frozenset(held.holds)))
        held.holds.append(self._lock)

    def release(self) -> None:
        self._hub._held().holds.pop()
        self._real.release()

    def locked(self) -> bool:
        """Whether any thread holds it (the stand-in's own view, so it needs no ``RLock.locked``)."""
        return any(self._lock in held.holds for held in self._hub._threads.values())

    def __enter__(self) -> _ProbeLock:
        self.acquire()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class _Thread:
    def __init__(self, name: str) -> None:
        self.name = name
        self.holds: list[str] = []


@dataclass
class _Gate:
    """Parks one thread just before it takes one lock, until the test lets it through."""
    thread: str
    lock: str
    reached: threading.Event
    go: threading.Event
    passed: bool = False


class _Probe:
    """Both module locks swapped for recording stand-ins."""

    def __init__(self, monkeypatch, workers: _Workers) -> None:
        self.acquires: list[_Acquire] = []
        self.attempted: dict[tuple[str, str], threading.Event] = {}
        self.gate: _Gate | None = None
        self.workers = workers
        self._threads: dict[str, _Thread] = {}  # by thread name: a name is known before the thread starts
        for lock, attr in (("cache", "_SECRET_SOURCE_CACHE_LOCK"), ("record", "_SECRET_SOURCE_RECORD_LOCK")):
            monkeypatch.setattr(env_loader, attr, _ProbeLock(self, lock, getattr(env_loader, attr)))

    def _held(self) -> _Thread:
        return self._threads.setdefault(threading.current_thread().name, _Thread(threading.current_thread().name))

    def park(self, thread: str, lock: str) -> _Gate:
        """Next acquire of *lock* by *thread* waits for ``gate.go``; callers wait on ``gate.reached``."""
        self.gate = _Gate(thread, lock, threading.Event(), threading.Event())
        return self.gate

    def expect(self, thread: str, lock: str) -> threading.Event:
        """Set once *thread* tries to take *lock*. Registered before the thread starts: the event the
        stand-in sets on that attempt is this same object, so waiting on it never races its creation."""
        return self.attempted.setdefault((thread, lock), threading.Event())

    def start(self, name: str, fn, *args):
        """Run ``fn(*args)`` on a worker thread; returns the thread and its outcome slot."""
        outcome: dict[str, object] = {}

        def run():
            try:
                outcome["result"] = fn(*args)
            except BaseException as error:  # the test asserts on it by name
                outcome["error"] = error

        self._threads[name] = _Thread(name)
        thread = self.track(threading.Thread(target=run, name=name, daemon=True))
        thread.start()
        return thread, outcome

    def track(self, thread: threading.Thread) -> threading.Thread:
        """A thread the test started itself: the state fixture unwinds and joins it too."""
        self.workers.started.append(thread)
        return thread


@pytest.fixture
def probe(monkeypatch, _restored_state):
    return _Probe(monkeypatch, _restored_state)


def _acquires(hub: _Probe, thread: str | None = None) -> list[_Acquire]:
    return [a for a in hub.acquires if thread is None or a.thread == thread]


def _assert_one_lock_order(acquires: list[_Acquire]) -> None:
    """No thread reaches for the cache lock while it holds the record lock and not the cache lock: the
    wait that, beside a reset holding the cache lock and waiting for the record lock, is a deadlock. A
    re-entrant take by a thread that already owns the cache lock waits for nothing."""
    crossed = [a for a in acquires if a.lock == "cache" and "record" in a.held and "cache" not in a.held]
    assert not crossed, f"cache taken under the record lock alone: {crossed[:3]}"


def _assert_record_only_under_cache(acquires: list[_Acquire]) -> None:
    _assert_one_lock_order(acquires)
    taken = [a for a in acquires if a.lock == "record"]
    assert taken, f"the call never took the record lock: {acquires}"
    stray = [a for a in taken if "cache" not in a.held]
    assert not stray, f"record taken before the cache lock: {stray[:3]}"


def _seed_record(hub: _Probe, home: Path) -> None:
    """A home whose record pair agrees on one name and whose restore record names one more.

    Seeding goes through the stand-ins too, so the trace is emptied afterwards: what a test asserts on is
    the call it makes, never its own setup."""
    key = hermes_home_key(home)
    with env_loader._SECRET_SOURCE_CACHE_LOCK, env_loader._SECRET_SOURCE_RECORD_LOCK:
        env_loader._SECRET_SOURCE_VALUES_BY_HOME[key] = dict(_VALUES)
        env_loader._SECRET_SOURCE_RESTORE_BY_HOME[key] = dict(_RESTORE)
    hub.acquires.clear()


def _assert_joined(threads, what: str) -> None:
    for thread in threads:
        thread.join(_WAIT)
        assert not thread.is_alive(), f"deadlock: {what} never finished"


@pytest.mark.parametrize("call", ["reader", "global-reset"])
def test_record_lock_is_taken_only_under_the_cache_lock(probe, tmp_path, call):
    """The reader and the global reset each take cache first, record second: one order for both sides."""
    _seed_record(probe, tmp_path)
    if call == "reader":
        assert env_loader.get_secret_source_record(tmp_path) == _SEEDED
    else:
        assert env_loader.reset_secret_source_cache(None) is None

    _assert_record_only_under_cache(_acquires(probe, threading.current_thread().name))


def test_reader_beside_a_global_reset_completes(probe, tmp_path):
    """The deadlock schedule, forced: the reader is parked at its first cache acquire while a global
    reset runs to its record acquire, then let through. The reset holds the cache lock across its
    whole body, so the reader can only ever observe the cleared record."""
    _seed_record(probe, tmp_path)
    park = probe.park("reader", "cache")
    reader, reader_outcome = probe.start("reader", env_loader.get_secret_source_record, tmp_path)
    assert park.reached.wait(_WAIT), "reader never reached the cache lock"

    at_record = probe.expect("resetter", "record")
    resetter, reset_outcome = probe.start("resetter", env_loader.reset_secret_source_cache, None)
    assert at_record.wait(_WAIT), "reset never reached the record lock"
    park.go.set()

    _assert_joined([reader, resetter], "reader / global reset")
    assert reset_outcome == {"result": None}
    assert reader_outcome == {"result": _CLEARED}
    _assert_record_only_under_cache(_acquires(probe, "reader"))
    _assert_record_only_under_cache(_acquires(probe, "resetter"))
    assert env_loader.get_secret_source_record(tmp_path) == _CLEARED


def test_every_secret_source_caller_shares_the_lock_order(probe, tmp_path):
    """Readers, per-home resets, global resets and hydrates released together: none reaches the cache
    lock under the record lock alone, none hangs, and every record a reader returns is whole. Only
    resets act on this home, so each read is exactly the seeded pair or exactly the cleared one, with
    authority only over names whose two records still agree."""
    _seed_record(probe, tmp_path)
    home = tmp_path / "profile"
    home.mkdir()
    read: list[tuple[dict[str, str], frozenset[str]]] = []
    callers = {
        "reader": lambda: read.append(env_loader.get_secret_source_record(tmp_path)),
        "values": lambda: env_loader.get_secret_source_values(tmp_path),
        "ready": lambda: env_loader.secret_sources_ready(tmp_path),
        "home-reset": lambda: env_loader.reset_secret_source_cache(tmp_path),
        "global-reset": lambda: env_loader.reset_secret_source_cache(None),
        "hydrate": lambda: env_loader.hydrate_profile_secret_sources(home),
    }
    names = list(callers) * 2
    start = threading.Barrier(len(names))
    errors: list[BaseException] = []

    def run(name: str) -> None:
        start.wait(_WAIT)
        for _ in range(_ROUNDS):
            try:
                callers[name]()
            except BaseException as error:  # reported by the main thread
                errors.append(error)
                return

    threads = [probe.track(threading.Thread(target=run, name=f"{name}-{i}", args=(name,), daemon=True))
               for i, name in enumerate(names)]
    for thread in threads:
        thread.start()

    _assert_joined(threads, "concurrent secret-source callers")
    assert not errors, errors
    _assert_one_lock_order(probe.acquires)
    for thread in threads:
        if thread.name.startswith(("reader", "home-reset", "global-reset")):
            # Every round of these callers takes the record lock, and only under the cache lock: a caller
            # that never reached its lock (a reset that was never invoked) fails here, not silently.
            assert sum(a.lock == "record" for a in _acquires(probe, thread.name)) >= _ROUNDS
            _assert_record_only_under_cache(_acquires(probe, thread.name))
    for acquire in probe.acquires:
        if acquire.lock == "record" and "cache" not in acquire.held:
            # A leaf take (nothing under it) is the record lock's other, legal use.
            assert acquire.thread.startswith(("ready", "hydrate")), acquire

    assert len(read) == 2 * _ROUNDS  # two reader threads, every round returned
    for values, authoritative in read:
        assert (values, authoritative) in (_SEEDED, _CLEARED)
        assert authoritative <= values.keys()
        assert all(values[name] == "vault" for name in authoritative)

    env_loader.reset_secret_source_cache(None)
    assert env_loader.get_secret_source_record(tmp_path) == _CLEARED
    assert not env_loader._SECRET_SOURCE_CACHE_LOCK.locked()
    assert not env_loader._SECRET_SOURCE_RECORD_LOCK.locked()
