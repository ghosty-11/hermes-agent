"""The delivery-obligation verbs of the SQLite ``CoordinationRepository``: the ``delivery_obligations`` rows of the
bound profile's ``state.db``, each verb one transaction on the store's writer.

The ledger creates its own table: before a verb's transaction, the table step runs on the store's writer outside any
transaction, once per writer connection. The sweeps take the owner probe as data and claim each row guarded on its
previous owner stamp. A row may carry the turn's receipt (the gateway's opaque JSON record): its ``egress_declined``
mark makes a refusal terminal, its ``delivery_ambiguous`` mark (or a legacy timeout error) keeps the row from any
automatic replay, and ``original_content`` keeps the immutable reply identity a narrowed failure and a crash-left
adoption settle against."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Sequence
from typing import Any, Callable, Literal, Optional, TypeVar

from persistence.authority.coordination import (
    OBLIGATION_FLOOD_MARKER, OBLIGATION_MAX_ATTEMPTS, OBLIGATION_MAX_ROWS, OBLIGATION_RECONNECTED_MARKER,
    OBLIGATION_RETENTION_SECONDS, OBLIGATION_STALE_AFTER_SECONDS, ClaimedObligation, FailedObligationRow, OwnerStamp,
    RecordedOwner, RetryCandidate, RetryDue, flood_not_before, is_flood_error,
)
from sqlite_support import add_column_if_missing

from .._backend import translated

__all__ = ["LEDGER_PATIENCE_S", "DeliveryObligationVerbs"]

T = TypeVar("T")

# The lock wait, in seconds, of every write and read on the obligations table.
LEDGER_PATIENCE_S = 10.0


# Creates the obligations table and adds ``adapter_profile``, ``turn_receipt``, ``original_content``
# and ``routing_metadata`` to a table that predates them.
def _ensure_obligations_table(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_obligations (
            obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            thread_id TEXT,
            content TEXT NOT NULL,
            original_content TEXT,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            last_error TEXT,
            adapter_profile TEXT,
            turn_receipt TEXT,
            routing_metadata TEXT
        )"""
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(delivery_obligations)")}
    if "adapter_profile" not in columns:
        add_column_if_missing(conn, "delivery_obligations", "adapter_profile", "adapter_profile TEXT")
    if "turn_receipt" not in columns:
        add_column_if_missing(conn, "delivery_obligations", "turn_receipt", "turn_receipt TEXT")
    if "routing_metadata" not in columns:
        add_column_if_missing(conn, "delivery_obligations", "routing_metadata", "routing_metadata TEXT")
    # A legacy row must capture its identity before mark_failed narrows mutable content.
    # Only the migrator backfills: repeated opens must not rewrite the original reply.
    if "original_content" not in columns:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if add_column_if_missing(conn, "delivery_obligations", "original_content", "original_content TEXT"):
                conn.execute(
                    "UPDATE delivery_obligations SET original_content=content WHERE original_content IS NULL")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


# Drops settled rows past retention, then the oldest rows over the row cap, settled ones first.
def _prune_unlocked(conn, now: float) -> None:
    """Retention DELETEs on the caller's open connection; must run inside the caller's transaction."""
    conn.execute(
        """DELETE FROM delivery_obligations
           WHERE state IN ('delivered', 'declined', 'abandoned') AND updated_at < ?""", (now - OBLIGATION_RETENTION_SECONDS,))
    total = conn.execute("SELECT COUNT(*) FROM delivery_obligations").fetchone()[0]
    if total > OBLIGATION_MAX_ROWS:
        conn.execute(
            """DELETE FROM delivery_obligations WHERE obligation_id IN (
                 SELECT obligation_id FROM delivery_obligations
                 ORDER BY CASE state
                            WHEN 'delivered' THEN 0
                            WHEN 'declined' THEN 0
                            WHEN 'abandoned' THEN 1
                            ELSE 2
                          END, updated_at ASC
                 LIMIT ?)""", (total - OBLIGATION_MAX_ROWS,))


# An error shape whose send contract admits the platform may have accepted the request after all: the
# legacy failed row whose acknowledgement is unknowable, kept from any automatic replay.
_UNCERTAIN_ERROR_RE = re.compile(r"timed out|timeout|deadline exceeded", re.IGNORECASE)


def _receipt_declined(receipt: Optional[str]) -> bool:
    """A receipt's destination verdict: the egress guard refused the send (``egress_declined`` true).
    A missing or corrupt receipt never declines — it still takes the uncertain path."""
    if receipt is None:
        return False
    try:
        record = json.loads(receipt)
    except (TypeError, ValueError):
        return False
    return isinstance(record, dict) and record.get("egress_declined") is True


def _receipt_uncertain(receipt: Optional[str], state: str, error: Optional[str]) -> bool:
    """Whether an automatic resend may not be armed for this row: a receipt is present and its
    ``delivery_ambiguous`` mark is set, missing, or the record itself is unreadable (a corrupt owner
    cannot authorize an automatic resend); a receipt-less legacy ``failed`` row is uncertain only when
    its error says the request may have been accepted after all."""
    if receipt is not None:
        try:
            record = json.loads(receipt)
        except (TypeError, ValueError):
            return True
        return not isinstance(record, dict) or "delivery_ambiguous" not in record or bool(record["delivery_ambiguous"])
    return state == "failed" and bool(_UNCERTAIN_ERROR_RE.search(error or ""))


def _declined_since(conn: sqlite3.Connection, session_key: str, since: float) -> bool:
    """A terminal row or a crash-left canonical refusal owns the turn."""
    rows = conn.execute(
        """SELECT state, turn_receipt FROM delivery_obligations
           WHERE session_key=? AND created_at>=?
             AND (state='declined' OR turn_receipt IS NOT NULL)""",
        (session_key, since),
    )
    return any(state == "declined" or _receipt_declined(receipt) for state, receipt in rows)


def _claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts, profile, *,
                 needs_marker: bool, runtime: bool = False, flood: bool = False,
                 last_error: Optional[str] = None, original_content: Optional[str] = None,
                 turn_receipt: Optional[str] = None, routing_metadata: Optional[str] = None) -> ClaimedObligation:
    """A claimed row for redelivery. A marked row names its own cause: ``flood`` gets the flood marker at boot or at
    runtime, a ``runtime`` reconnect replay the reconnect marker, and a boot-recovered crash the caller's restart
    marker default (``marker`` None). ``last_error`` is the row's pre-claim error. ``original_content`` and
    ``turn_receipt`` keep the durable turn identity a redelivery must settle against."""
    marker = OBLIGATION_FLOOD_MARKER if flood else (OBLIGATION_RECONNECTED_MARKER if runtime else None)
    return ClaimedObligation(
        obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id, thread_id=thread_id,
        content=content, needs_marker=needs_marker, marker=marker if needs_marker and marker else None,
        profile=profile, runtime_recovery=runtime, last_error=last_error or None, attempts=attempts + 1,
        original_content=original_content, turn_receipt=turn_receipt,
        routing_metadata=routing_metadata)


def _expected_profile(profile: Optional[str]) -> str:
    return "default" if not profile or profile == "default" else str(profile)


class DeliveryObligationVerbs:
    """The obligation verbs; the host class provides ``_ledger_write``, ``_ledger_read``, ``_ledger_probe_read`` and ``_ledger_setup``."""

    _ledger_write: Callable[..., Any]
    _ledger_read: Callable[..., Any]
    _ledger_probe_read: Callable[..., Any]
    _ledger_setup: Callable[..., Any]

    def _obligation_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """``fn(conn)`` through ``_ledger_write``, after the table step."""
        self._ledger_setup(_ensure_obligations_table)
        return self._ledger_write(fn)

    def _obligation_read(self, read: Callable[[sqlite3.Connection], T]) -> T:
        """``read(conn)`` through ``_ledger_read``, after the table step."""
        self._ledger_setup(_ensure_obligations_table)
        return self._ledger_read(read)

    # Records a pending obligation owned by ``owner``, replacing a row with the same id, then prunes.
    def record_delivery_obligation(self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
                                   thread_id: Optional[str], content: str, adapter_profile: Optional[str] = None,
                                   original_content: Optional[str] = None, turn_receipt: Optional[str] = None,
                                   owner: OwnerStamp, routing_metadata: Optional[str] = None) -> None:
        now, (pid, started) = time.time(), (owner.pid, owner.started_at)
        def _do(conn):
            conn.execute(
                """INSERT OR REPLACE INTO delivery_obligations
                   (obligation_id, session_key, platform, chat_id, thread_id,
                    content, original_content, state, attempts, created_at, updated_at,
                    owner_pid, owner_started_at, adapter_profile, turn_receipt, routing_metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?, ?, ?, ?, ?)""",
                (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
                 content, original_content if original_content is not None else content, now, now,
                 pid, started, str(adapter_profile).strip() if adapter_profile else "default",
                 turn_receipt, routing_metadata))
            _prune_unlocked(conn, now)
        with translated():
            self._obligation_write(_do)

    def record_crash_left_reply(self, *, obligation_id: str, session_key: str, platform: str, chat_id: str,
                                thread_id: Optional[str], content: str, since: float,
                                adapter_profile: Optional[str] = None) -> None:
        """Adopt a reply a killed process persisted but never ledgered: unowned and ``attempting``, a no-op when the
        same reply was ledgered since ``since`` or this turn's destination was declined since then (the turn start)."""
        now = time.time()
        def _do(conn):
            if _declined_since(conn, session_key, since):
                return
            conn.execute(
                """INSERT OR IGNORE INTO delivery_obligations
                   (obligation_id, session_key, platform, chat_id, thread_id,
                    content, original_content, state, attempts, created_at, updated_at,
                    owner_pid, owner_started_at, adapter_profile)
                   SELECT ?, ?, ?, ?, ?, ?, ?, 'attempting', 0, ?, ?, NULL, NULL, ?
                   WHERE NOT EXISTS (SELECT 1 FROM delivery_obligations
                                     WHERE session_key = ? AND created_at >= ?
                                       AND (COALESCE(original_content, content) = ?
                                            OR state='declined'))""",
                (obligation_id, session_key, platform, str(chat_id), str(thread_id) if thread_id else None,
                 content, content, now, now, str(adapter_profile).strip() if adapter_profile else "default",
                 session_key, since, content))
        with translated():
            self._obligation_write(_do)

    # Sets one row's state and error whatever its owner; the error keeps its first 500 characters.
    def _update_state(self, obligation_id: str, state: str, error: str = "") -> None:
        def _do(conn):
            conn.execute(
                """UPDATE delivery_obligations
                   SET state=?, updated_at=?, last_error=?
                   WHERE obligation_id=?""",
                (state, time.time(), error[:500] if error else None, obligation_id))
        with translated():
            self._obligation_write(_do)

    def mark_obligation_attempting(self, *, obligation_id: str) -> None:
        self._update_state(obligation_id, "attempting")

    def mark_obligation_delivered(self, *, obligation_id: str) -> None:
        self._update_state(obligation_id, "delivered")

    def mark_obligation_failed(self, *, obligation_id: str, error: str = '',
                               remaining_content: Optional[str] = None) -> None:
        """State ``failed``, ``updated_at`` now, ``last_error`` ``error[:500]`` or NULL. With
        ``remaining_content`` the same write narrows the row's mutable content to the still-owed
        payload, keeping ``original_content`` as the immutable identity a crash-left adoption and a
        receipt's ``source_content`` settle against."""
        if remaining_content is not None:
            if not isinstance(remaining_content, str) or not remaining_content:
                raise ValueError("remaining_content must be a nonempty string")
            def _do(conn):
                conn.execute(
                    """UPDATE delivery_obligations
                       SET original_content=COALESCE(original_content, content),
                           content=?, state='failed', updated_at=?, last_error=?
                       WHERE obligation_id=?""",
                    (remaining_content, time.time(), error[:500] if error else None, obligation_id))
            with translated():
                self._obligation_write(_do)
            return
        self._update_state(obligation_id, "failed", error=error)

    def finalize_obligation(self, obligation_id: str, *,
                            outcome: Literal["delivered", "failed", "declined"], error: str = "",
                            remaining_content: Optional[str] = None,
                            original_content: Optional[str] = None, turn_receipt: Optional[str] = None,
                            owner: OwnerStamp) -> bool:
        """Settle one claimed attempt, atomically narrowing content with its canonical receipt: the row
        must still be ``attempting`` and stamped exactly to ``owner``; ``original_content`` (the
        receipt's ``source_content``) must match the row's identity when given; the mutable content
        narrows to ``remaining_content`` for a failure or a refusal, keeping the row's own otherwise.
        A supplied ``turn_receipt`` replaces the pending receipt; None preserves it.
        A settled row cannot settle again."""
        pid, started = owner.pid, owner.started_at
        def _do(conn):
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET original_content=COALESCE(original_content, content),
                       content=COALESCE(?, content), state=?, updated_at=?, last_error=?,
                       turn_receipt=COALESCE(?, turn_receipt)
                   WHERE obligation_id=? AND state='attempting'
                     AND owner_pid IS ? AND owner_started_at IS ?
                     AND (? IS NULL OR COALESCE(original_content, content)=?)""",
                (remaining_content if outcome != "delivered" else None, outcome, time.time(),
                 None if outcome == "delivered" else (error[:500] if error else None),
                 turn_receipt, obligation_id, pid, started, original_content, original_content))
            return bool(cursor.rowcount)
        with translated():
            return self._obligation_write(_do)

    def decline_ownerless_attempt(self, obligation_id: str, *, attempted_content: str, error: str = "",
                                  owner: OwnerStamp) -> bool:
        """Fail closed after a refused recovery send when canonical finalization loses its identity guard:
        only the still-owned ``attempting`` row for these exact attempted bytes can be made terminal,
        and no receipt is attached to an identity we cannot prove."""
        pid, started = owner.pid, owner.started_at
        def _do(conn):
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET state='declined', updated_at=?, last_error=?
                   WHERE obligation_id=? AND state='attempting'
                     AND owner_pid IS ? AND owner_started_at IS ?
                     AND content=? AND turn_receipt IS NULL""",
                (time.time(), error[:500] if error else None, obligation_id, pid, started, attempted_content))
            return bool(cursor.rowcount)
        with translated():
            return self._obligation_write(_do)

    def has_terminal_decline(self, *, session_key: str, since: float) -> bool:
        """Whether a turn's destination already has a durable egress refusal: a terminal ``declined``
        row, or a row whose stored receipt's destination verdict is declined, created at or after
        ``since``."""
        def _read(conn):
            return _declined_since(conn, session_key, since)
        with translated():
            return self._obligation_read(_read)

    def release_runtime_obligation_claim(self, *, obligation_id: str, error: str = '', owner: OwnerStamp) -> bool:
        """Return an unsent runtime claim to ``failed`` without spending an attempt, fail-closed to the exact
        process instance and ``attempting`` state."""
        pid, started = owner.pid, owner.started_at
        if started is None:
            return False
        def _do(conn):
            cursor = conn.execute(
                """UPDATE delivery_obligations
                   SET state='failed', attempts=CASE
                           WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                       updated_at=?, last_error=?
                   WHERE obligation_id=? AND state='attempting'
                     AND owner_pid IS ? AND owner_started_at IS ?""",
                (time.time(), error[:500] if error else None, obligation_id, pid, started))
            return bool(cursor.rowcount)
        with translated():
            return self._obligation_write(_do)

    # The caller probes owner liveness and passes the dead owners as ``dead_owners``.
    def sweep_recoverable_obligations(self, *, now: Optional[float] = None,
                                      deliverable_platforms: Optional[frozenset[str]] = None,
                                      deliverable_targets: Optional[frozenset[tuple[str, str]]] = None,
                                      owner: OwnerStamp,
                                      dead_owners: frozenset[RecordedOwner]) -> tuple[ClaimedObligation, ...]:
        """Claim undelivered rows of dead owners: each claim re-stamps the owner, moves the row to ``attempting`` and
        spends an attempt, guarded on the previous owner stamp. Exhausted or stale rows become ``abandoned``; a
        flood row inside its wait is adopted without spending an attempt; rows of a platform or target the caller
        cannot send on are left alone. A dead owner's declined-receipt row is terminalized (adopted, never sent);
        an acknowledgement-uncertain row is adopted to ``failed`` under this owner without a claim, so no boot,
        reconnect or timer may replay it."""
        now, (pid, started) = now if now is not None else time.time(), (owner.pid, owner.started_at)
        def _do(conn):
            claimed: list[ClaimedObligation] = []
            rows = conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, COALESCE(original_content, content), state, attempts, created_at,
                          owner_pid, owner_started_at, adapter_profile, last_error, updated_at,
                          turn_receipt, routing_metadata
                   FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')"""
            ).fetchall()
            for (oid, session_key, platform, chat_id, thread_id, content, original_content, state, attempts,
                 created_at, owner_pid, owner_started_at, adapter_profile, last_error, updated_at, receipt,
                 routing_metadata) in rows:
                if RecordedOwner(pid=owner_pid, started_at=owner_started_at) not in dead_owners:
                    continue  # a live gateway still owns this row
                if _receipt_declined(receipt):
                    cursor = conn.execute(
                        """UPDATE delivery_obligations
                           SET state='declined', updated_at=?
                           WHERE obligation_id=? AND state=? AND owner_pid IS ?
                             AND owner_started_at IS ?""",
                        (now, oid, state, owner_pid, owner_started_at))
                    if cursor.rowcount:
                        claimed.append(ClaimedObligation(
                            obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id,
                            thread_id=thread_id, content=content, original_content=original_content,
                            turn_receipt=receipt, profile=adapter_profile or "default", attempts=attempts,
                            adopted=True))
                    continue
                if _receipt_uncertain(receipt, state, last_error):
                    # Adopt without claiming: resume_pending must be cleared, but neither the boot send
                    # nor the reconnect/timer may replay an acknowledgement-uncertain request.
                    cursor = conn.execute(
                        """UPDATE delivery_obligations
                           SET owner_pid=?, owner_started_at=?, state='failed',
                               last_error=COALESCE(last_error, 'delivery acknowledgement uncertain')
                           WHERE obligation_id=? AND state=? AND owner_pid IS ?
                             AND owner_started_at IS ?""",
                        (pid, started, oid, state, owner_pid, owner_started_at))
                    if cursor.rowcount:
                        claimed.append(ClaimedObligation(
                            obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id,
                            thread_id=thread_id, content=content, original_content=original_content,
                            turn_receipt=receipt, profile=adapter_profile or "default", attempts=attempts,
                            adopted=True, uncertain=True))
                    continue
                if attempts >= OBLIGATION_MAX_ATTEMPTS or (now - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(
                        """UPDATE delivery_obligations
                           SET state='abandoned', updated_at=? WHERE obligation_id=?""", (now, oid))
                    continue
                if ((deliverable_platforms is not None and platform not in deliverable_platforms)
                        or (deliverable_targets is not None
                            and (platform, adapter_profile) not in deliverable_targets)):
                    continue  # no adapter this boot: claiming would spend an attempt on a no-op
                flood_row = state == "failed" and is_flood_error(last_error)
                if flood_row and now < flood_not_before(updated_at, last_error):
                    # Still inside the platform's wait: adopt the dead owner's row without spending an attempt.
                    cursor = conn.execute(
                        """UPDATE delivery_obligations
                           SET owner_pid=?, owner_started_at=?,
                               adapter_profile=COALESCE(adapter_profile, 'default')
                           WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                        (pid, started, oid, owner_pid, owner_pid))
                    if cursor.rowcount:
                        claimed.append(ClaimedObligation(
                            obligation_id=oid, session_key=session_key, platform=platform, chat_id=chat_id,
                            thread_id=thread_id, content=content, original_content=original_content,
                            turn_receipt=receipt, profile=adapter_profile or "default",
                            attempts=attempts, adopted=True, not_before=flood_not_before(updated_at, last_error)))
                    continue
                # Every claim starts a send, so the row leaves 'pending'/'failed' for 'attempting' in the same CAS; a
                # claimed flood row also drops its stale refusal.
                cursor = conn.execute(
                    """UPDATE delivery_obligations
                       SET owner_pid=?, owner_started_at=?, attempts=attempts+1, updated_at=?,
                           adapter_profile=COALESCE(adapter_profile, 'default'), state='attempting',
                           last_error=CASE WHEN ? THEN NULL ELSE last_error END
                       WHERE obligation_id=? AND (owner_pid IS ? OR owner_pid=?)""",
                    (pid, started, now, 1 if flood_row else 0, oid, owner_pid, owner_pid))
                if cursor.rowcount:
                    # A never-claimed pending row was never sent: redeliver plainly; anything else carries a marker.
                    claimed.append(_claimed_row(oid, session_key, platform, chat_id, thread_id, content, attempts,
                                                adapter_profile or "default",
                                                needs_marker=state != "pending" or attempts > 0, flood=flood_row,
                                                last_error=last_error,
                                                original_content=original_content, turn_receipt=receipt,
                                                routing_metadata=routing_metadata))
            return tuple(claimed)
        with translated():
            return self._obligation_write(_do)

    # The caller computes each row's deadline and passes it in ``due``; a row is claimed only while it is as the
    # candidate read saw it.
    def sweep_failed_obligations_for_runtime(self, platform: str, *, now: Optional[float] = None,
                                             profile: Optional[str] = None, owner: OwnerStamp,
                                             due: Sequence[RetryDue]) -> tuple[ClaimedObligation, ...]:
        """Claim this process's failed rows that are due for another send, for one adapter: only rows stamped to
        this exact process instance and profile, every update guarded by the prior owner stamp and ``failed``
        state. Claimed rows always carry a marker: the reconnect one, or the flood one. This owner's
        declined-receipt failed rows are terminalized in the same write (never claimed); an
        acknowledgement-uncertain row is never claimed by a reconnect."""
        now, (pid, started) = now if now is not None else time.time(), (owner.pid, owner.started_at)
        if started is None:  # PID alone cannot tell this process from a stale row left after PID reuse
            return ()
        expected_profile = _expected_profile(profile)
        def _do(conn):
            claimed: list[ClaimedObligation] = []
            rows = conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, COALESCE(original_content, content), attempts, created_at, owner_pid,
                          owner_started_at, last_error, adapter_profile, updated_at, turn_receipt,
                          routing_metadata
                   FROM delivery_obligations
                   WHERE state='failed' AND platform=?""", (platform,)).fetchall()
            for (oid, _session_key, _platform, _chat_id, _thread_id, _content, _original, _attempts,
                 _created_at, owner_pid, owner_started_at, _last_error, adapter_profile, _updated_at,
                 receipt, _routing_metadata) in rows:
                # A failed row whose stored receipt's destination verdict is declined is terminal for
                # this owner and profile too, not a retry candidate: settle it here, CAS-guarded.
                if (adapter_profile == expected_profile and owner_pid == pid and owner_started_at == started
                        and _receipt_declined(receipt)):
                    conn.execute(
                        """UPDATE delivery_obligations
                           SET state='declined', updated_at=?
                           WHERE obligation_id=? AND state='failed'
                             AND owner_pid IS ? AND owner_started_at IS ?""",
                        (now, oid, owner_pid, owner_started_at))
            current = {row[0]: row for row in rows}
            for item in due:
                row = current.get(item.obligation_id)
                if row is None:
                    continue
                (oid, session_key, row_platform, chat_id, thread_id, content, original_content, attempts,
                 created_at, owner_pid, owner_started_at, last_error, adapter_profile, updated_at, receipt,
                 routing_metadata) = row
                # Exact process-start matching prevents PID reuse from stealing work.
                if adapter_profile != expected_profile or owner_pid != pid or owner_started_at != started:
                    continue
                if (updated_at, last_error, attempts) != (item.updated_at, item.last_error, item.attempts):
                    continue  # changed since the candidate read
                if _receipt_uncertain(receipt, "failed", last_error) and not (
                    receipt is None and routing_metadata is not None
                ):
                    continue  # an acknowledgement-uncertain row is never replayed by a reconnect
                owner_guard = (now, oid, owner_pid, owner_started_at)
                if attempts >= OBLIGATION_MAX_ATTEMPTS or (now - created_at) > OBLIGATION_STALE_AFTER_SECONDS:
                    conn.execute(
                        """UPDATE delivery_obligations
                           SET state='abandoned', updated_at=?
                           WHERE obligation_id=? AND state='failed'
                             AND owner_pid IS ? AND owner_started_at IS ?""", owner_guard)
                    continue
                if now < item.not_before:
                    continue  # the platform's wait or the backoff has not passed
                # The claim clears the stale error: this is a fresh attempt.
                cursor = conn.execute(
                    """UPDATE delivery_obligations
                       SET state='attempting', attempts=attempts+1, updated_at=?, last_error=NULL
                       WHERE obligation_id=? AND state='failed'
                         AND owner_pid IS ? AND owner_started_at IS ?""", owner_guard)
                if cursor.rowcount:
                    claimed.append(_claimed_row(oid, session_key, row_platform, chat_id, thread_id, content,
                                                attempts, adapter_profile, needs_marker=True, runtime=True,
                                                flood=is_flood_error(last_error), last_error=last_error,
                                                original_content=original_content, turn_receipt=receipt,
                                                routing_metadata=routing_metadata))
            return tuple(claimed)
        with translated():
            return self._obligation_write(_do)

    # The read behind the retry schedule; the caller aggregates it per adapter.
    def list_owned_failed_obligations(self, *, owner: OwnerStamp) -> tuple[FailedObligationRow, ...]:
        pid, started = owner.pid, owner.started_at
        if started is None:
            return ()
        def _read(conn):
            return conn.execute(
                """SELECT platform, adapter_profile, updated_at, last_error, attempts, created_at, turn_receipt
                   FROM delivery_obligations
                   WHERE state='failed' AND owner_pid IS ? AND owner_started_at IS ?""", (pid, started)).fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return tuple(FailedObligationRow(platform=platform, adapter_profile=adapter_profile, updated_at=updated_at,
                                         last_error=last_error, attempts=attempts, created_at=created_at,
                                         turn_receipt=turn_receipt)
                     for platform, adapter_profile, updated_at, last_error, attempts, created_at, turn_receipt in rows)

    # The owner stamps of rows still awaiting delivery: pending, attempting or failed.
    def list_obligation_owners(self) -> frozenset[RecordedOwner]:
        def _read(conn):
            return conn.execute(
                """SELECT DISTINCT owner_pid, owner_started_at
                   FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')""").fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return frozenset(RecordedOwner(pid=pid, started_at=started) for pid, started in rows)

    # The candidate read of ``sweep_failed_obligations_for_runtime``, kept to this process instance and profile.
    def list_runtime_retry_candidates(self, platform: str, *, profile: Optional[str] = None,
                                      owner: OwnerStamp) -> tuple[RetryCandidate, ...]:
        pid, started = owner.pid, owner.started_at
        if started is None:
            return ()
        expected_profile = _expected_profile(profile)
        def _read(conn):
            return conn.execute(
                """SELECT obligation_id, session_key, platform, chat_id, thread_id,
                          content, attempts, created_at, owner_pid,
                          owner_started_at, last_error, adapter_profile, updated_at, turn_receipt
                   FROM delivery_obligations
                   WHERE state='failed' AND platform=?""", (platform,)).fetchall()
        with translated():
            rows = self._obligation_read(_read)
        return tuple(RetryCandidate(obligation_id=oid, updated_at=updated_at, last_error=last_error,
                                    attempts=attempts, turn_receipt=turn_receipt)
                     for (oid, _session_key, _platform, _chat_id, _thread_id, _content, attempts, _created_at,
                          owner_pid, owner_started_at, last_error, adapter_profile, updated_at, turn_receipt) in rows
                     if adapter_profile == expected_profile and owner_pid == pid and owner_started_at == started)

    # Non-creating probe read: sessions with an undelivered obligation, keeping the handle's own lock wait.
    def list_pending_obligation_sessions(self) -> frozenset[str]:
        def _read(conn):
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'"
            ).fetchone():
                return ()
            return conn.execute(
                """SELECT DISTINCT session_key FROM delivery_obligations
                   WHERE state IN ('pending', 'attempting', 'failed')""").fetchall()
        with translated():
            rows = self._ledger_probe_read(_read)
        return frozenset(key for (key,) in rows)
