"""Failure-time observer for the hosted-room runtime test package.

Contract:

- Public plain hook ``pytest_exception_interact(self, node, call, report)``:
  pytest fires it after the phase report is logged and before teardown, only
  for unexpected exceptions. Other phases and collection errors are filtered
  by the guards; the hook always returns ``None`` and never mutates
  ``report``/``call``/``node``, any outcome, or the clock.
- Standard-library imports only, all at top level; the target Source is never
  imported. The native runtime class is read from ``sys.modules`` after the
  failure (pytest already imported the module under test); if absent there
  are no runtime instances and none are imported.
- Each unexpected CALL failure whose record can be constructed appends one
  record dict to ``FailureObserver().records``: failure identification and
  timing, and per-runtime snapshots built from its OWN traceback frame: the
  named context locals ``db``, ``identity``, ``identities``, ``rpc``,
  ``waiting``, ``healthy``, ``locks``, ``state`` of that same frame,
  ``runtime.status()``, tasks queried through the native
  ``state.get_task(db, identity, placement="profile")`` API, and copies of the context objects'
  actual ``.calls`` and ``locks.events`` — context callables are never
  invoked. Plus code-only stacks of own ``hosted-room*`` worker threads and
  per-instance native cleanup results. Missing data is the explicit marker
  ``not captured`` — never a fabricated fallback. Frame locals beyond the
  named context keys, environment, and credentials are never dumped; the
  module-level hook serializes each new record with
  ``json.dumps(default=repr)``.
- Capture errors enter ``record["diagnostic_errors"]`` as reprs; the record
  is appended even when capture fails. The module-level guard preserves the
  original failure if record construction fails. Owned runtimes are
  snapshotted first, then stopped once
  each in ``finally`` via the native class ``stop(runtime, timeout=5.0)``;
  the actual return value is recorded truthfully (``stopped`` only when it
  is ``True``); cleanup failures are recorded, never raised.
- ``pytest_exception_interact(node, call, report)`` at module level delegates
  to one shared ``FailureObserver`` and prints each new record as one line
  prefixed ``HOSTED_ROOM_FAILURE_OBSERVATION=``; a construction, serialization
  or print failure is reported on stderr prefixed
  ``HOSTED_ROOM_FAILURE_DIAGNOSTIC_ERROR=``, and a broken stderr leaves the
  original test failure untouched. No plugin registration, argv, environment
  or import path is touched.
"""

import copy
import json
import sys
import threading
import time
import traceback

_DRIVER_MODULE_NAME = "tui_gateway.hosted_room_driver"
_RUNTIME_CLASS_NAME = "HostedRoomRuntime"
_STOP_TIMEOUT_SECONDS = 5.0
_NOT_CAPTURED = "not captured"
_MISSING = object()
_CONTEXT_KEYS = (
    "db",
    "identity",
    "identities",
    "rpc",
    "waiting",
    "healthy",
    "locks",
    "state",
)


class FailureObserver:
    """Passive pytest_exception_interact observer appending record dicts."""

    def __init__(self) -> None:
        self.records = []

    def pytest_exception_interact(self, node, call, report) -> None:
        """Observe one unexpected CALL-phase exception; always returns None."""
        if getattr(report, "when", None) != "call":
            return
        if call is None:
            return
        excinfo = getattr(call, "excinfo", None)
        if excinfo is None:
            return
        if not getattr(report, "failed", False):
            return

        record = {
            "nodeid": getattr(node, "nodeid", _NOT_CAPTURED),
            "when": getattr(report, "when", _NOT_CAPTURED),
            "outcome": getattr(report, "outcome", _NOT_CAPTURED),
            "exception": repr(getattr(excinfo, "value", None)),
            "wall_time": time.time(),
            "monotonic": time.monotonic(),
            "call_start": getattr(call, "start", _NOT_CAPTURED),
            "call_stop": getattr(call, "stop", _NOT_CAPTURED),
            "call_duration": getattr(call, "duration", _NOT_CAPTURED),
            "diagnostic_errors": [],
            "snapshots": [],
            "worker_stacks": [],
            "cleanup": [],
        }
        try:
            runtime_class = self._native_runtime_class()
            owned = self._inspect_original_traceback(excinfo, runtime_class, record)
            try:
                self._snapshot_owned(node, owned, record)
                self._capture_worker_stacks(record)
            finally:
                self._stop_owned(runtime_class, owned, record)
        except Exception as diagnostic_error:
            record["diagnostic_errors"].append(repr(diagnostic_error))
        finally:
            self.records.append(record)

    def _native_runtime_class(self):
        """Native class from the pytest-loaded module; no Source import here."""
        module = sys.modules.get(_DRIVER_MODULE_NAME)
        if module is None:
            return None
        return getattr(module, _RUNTIME_CLASS_NAME, None)

    def _inspect_original_traceback(self, excinfo, runtime_class, record):
        """Read-only walk of the ORIGINAL exception traceback frames.

        For each deduplicated native runtime instance it captures ONLY the
        named context locals of the SAME frame (``db``, ``identity``,
        ``identities``, ``rpc``, ``waiting``, ``healthy``, ``locks``,
        ``state``); no whole locals mapping or frame is stored. Absent keys
        stay ``_MISSING`` internally and surface as explicit
        ``not captured`` markers in records.
        """
        owned = []
        seen_ids = set()
        try:
            tb = getattr(getattr(excinfo, "value", None), "__traceback__", None)
            while tb is not None:
                frame_locals = tb.tb_frame.f_locals
                if runtime_class is not None:
                    for local_value in frame_locals.values():
                        if not isinstance(local_value, runtime_class):
                            continue
                        runtime_id = id(local_value)
                        if runtime_id in seen_ids:
                            continue
                        seen_ids.add(runtime_id)
                        context = {"runtime": local_value}
                        for name in _CONTEXT_KEYS:
                            context[name] = frame_locals.get(name, _MISSING)
                        owned.append(context)
                tb = tb.tb_next
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
        return owned

    def _snapshot_owned(self, node, owned, record):
        """Snapshot each owned runtime from its same-frame context; no raise."""
        for context in owned:
            runtime = context["runtime"]
            record["snapshots"].append(
                {
                    "target_id": id(runtime),
                    "status": self._capture_status(runtime, record),
                    "tasks": self._task_entries(node, context, record),
                    "rpc_calls": self._context_calls_copy(context, "rpc", record),
                    "waiting_calls": self._context_calls_copy(
                        context, "waiting", record
                    ),
                    "healthy_calls": self._context_calls_copy(
                        context, "healthy", record
                    ),
                    "lock_events": self._lock_events_copy(context, record),
                }
            )

    def _task_entries(self, node, context, record):
        """Actual tasks via the native state.get_task(db, identity, placement="profile") API."""
        state = context.get("state")
        if state is _MISSING:
            module = getattr(node, "module", None)
            state = (
                getattr(module, "state", _MISSING)
                if module is not None
                else _MISSING
            )
        get_task = getattr(state, "get_task", None) if state is not _MISSING else None
        if not callable(get_task):
            return "not captured: state.get_task not present"
        db = context.get("db")
        if db is _MISSING:
            return "not captured: no db in traceback context"
        identity = context.get("identity")
        if identity is not _MISSING:
            identity_values = [identity]
        elif context.get("identities") is not _MISSING:
            identity_values = context.get("identities")
        else:
            return "not captured: no identity/identities in traceback context"
        tasks = []
        try:
            for identity_value in identity_values:
                tasks.append(get_task(db, identity_value, placement="profile"))
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
        return tasks

    def _capture_status(self, runtime, record):
        try:
            return runtime.status()
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
            return _NOT_CAPTURED

    def _context_calls_copy(self, context, name, record):
        """Copy of the same-frame context object's actual ``calls``; no call."""
        value = context.get(name)
        if value is _MISSING:
            return f"not captured: no {name} in traceback context"
        try:
            calls = getattr(value, "calls", _MISSING)
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
            return _NOT_CAPTURED
        if calls is _MISSING:
            return f"not captured: context {name} has no calls"
        try:
            return copy.copy(calls)
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
            return _NOT_CAPTURED

    def _lock_events_copy(self, context, record):
        """Copy of the same-frame context locks' actual ``events``; no call."""
        locks = context.get("locks")
        if locks is _MISSING:
            return "not captured: no locks in traceback context"
        try:
            events = getattr(locks, "events", _MISSING)
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
            return _NOT_CAPTURED
        if events is _MISSING:
            return "not captured: context locks have no events"
        try:
            return copy.copy(events)
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))
            return _NOT_CAPTURED

    def _capture_worker_stacks(self, record):
        """Code-only stacks of own-process 'hosted-room*' threads."""
        try:
            current_frames = sys._current_frames()
            for thread in threading.enumerate():
                name = getattr(thread, "name", None)
                if not isinstance(name, str) or not name.startswith("hosted-room"):
                    continue
                ident = getattr(thread, "ident", None)
                entry = {
                    "thread": name,
                    "ident": ident if ident is not None else _NOT_CAPTURED,
                }
                frame = current_frames.get(ident)
                if frame is None:
                    entry["stack"] = _NOT_CAPTURED
                else:
                    entry["stack"] = "".join(traceback.format_stack(frame))
                record["worker_stacks"].append(entry)
        except Exception as error:
            record["diagnostic_errors"].append(repr(error))

    def _stop_owned(self, runtime_class, owned, record):
        """Native cleanup: class.stop(runtime, timeout=5.0), once per instance.

        ``stop`` returns its actual value; it is recorded truthfully and
        ``stopped`` is set only when that value is ``True``. A non-``True``
        return or a raise is recorded plus a diagnostic error, never
        fabricated and never raised over the original report.
        """
        if runtime_class is None:
            return
        for context in owned:
            runtime = context["runtime"]
            entry = {
                "target_id": id(runtime),
                "returned": _NOT_CAPTURED,
                "stopped": False,
            }
            try:
                value = runtime_class.stop(runtime, timeout=_STOP_TIMEOUT_SECONDS)
            except Exception as error:
                entry["returned"] = f"not captured: stop raised {error!r}"
                record["diagnostic_errors"].append(repr(error))
            else:
                entry["returned"] = value
                entry["stopped"] = value is True
                if value is not True:
                    record["diagnostic_errors"].append(f"stop returned {value!r}")
            record["cleanup"].append(entry)


_observer = FailureObserver()


def pytest_exception_interact(node, call, report):
    try:
        before = len(_observer.records)
        _observer.pytest_exception_interact(node, call, report)
        if len(_observer.records) != before:
            print(
                "HOSTED_ROOM_FAILURE_OBSERVATION="
                + json.dumps(_observer.records[-1], default=repr),
                flush=True,
            )
    except Exception as error:
        try:
            print(
                "HOSTED_ROOM_FAILURE_DIAGNOSTIC_ERROR=" + repr(error),
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            # A broken diagnostic stream cannot replace the original
            # test failure.
            pass
