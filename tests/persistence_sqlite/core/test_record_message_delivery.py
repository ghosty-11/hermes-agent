"""``record_message_delivery`` — actual-delivery metadata on the assistant row
(companion delivery contract).

Contracts:

- Records merge a ``delivery`` member into the assistant row's EXISTING
  ``display_metadata`` — reactions and other members survive untouched, and the row's
  content is never rewritten.
- The row must be an assistant row of the addressed session; anything else (user row,
  foreign session, missing row, non-int id) is refused without writing.
- The turn identity binds the record: a SECOND turn may not overwrite the first;
  repeated receipts in a lane deduplicate IDs, and text resolution replaces only
  text IDs/errors while independent media and legacy-unknown outcomes survive.
- Dispositions are the fixed vocabulary text/media/silence/failure/unknown.
"""

from __future__ import annotations

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.core import REACTIONS_METADATA_KEY
from persistence.sqlite.conversation._store.delivery import record_message_delivery
from persistence.sqlite.conversation._store.messages import (
    _decode_display_metadata,
    _encode_display_metadata,
    append_message,
    get_messages_as_conversation,
    set_message_reaction,
)
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    holder = StoreHolder(db_path=tmp_path / "state.db")
    yield holder
    holder.close()


@pytest.fixture
def session(db):
    key = create_session(db, "delivery-test", "test")
    append_message(db, key, "user", "what is the answer")
    append_message(db, key, "assistant", "42 [SILENT]")  # raw draft kept as audit data
    rows = [m["_row_id"] for m in get_messages_as_conversation(db, key, include_row_ids=True)]
    return key, rows


def _row_meta(db, key, row_id):
    return next(
        m.get("display_metadata") for m in get_messages_as_conversation(db, key, include_row_ids=True)
        if m["_row_id"] == row_id
    )


def test_records_delivery_on_the_assistant_row(db, session):
    key, rows = session
    ok = record_message_delivery(
        db, key, rows[1], "turn-1",
        {"disposition": "text", "text": "42", "message_ids": ["m-1"], "error": None},
    )
    assert ok is True
    meta = _row_meta(db, key, rows[1])
    delivery = meta["delivery"]
    assert delivery["disposition"] == "text"
    assert delivery["text"] == "42"
    assert delivery["turn_id"] == "turn-1"
    assert delivery["message_ids"] == ["m-1"]
    # The raw draft stays as audit data; the row's own content is untouched.
    assert [m["content"] for m in get_messages_as_conversation(db, key)][1] == "42 [SILENT]"


def test_preserves_reactions_and_other_metadata(db, session):
    key, rows = session
    set_message_reaction(db, key, rows[1], "🔥", author="user")
    record_message_delivery(
        db, key, rows[1], "turn-1", {"disposition": "silence"},
    )
    meta = _row_meta(db, key, rows[1])
    assert [r["emoji"] for r in meta[REACTIONS_METADATA_KEY]] == ["🔥"]
    assert meta["delivery"]["disposition"] == "silence"
    # And the reverse order: a reaction added AFTER delivery keeps the delivery member.
    set_message_reaction(db, key, rows[1], "👍", author="agent")
    meta = _row_meta(db, key, rows[1])
    assert meta["delivery"]["disposition"] == "silence"
    assert {r["emoji"] for r in meta[REACTIONS_METADATA_KEY]} == {"🔥", "👍"}


def test_same_turn_receipts_aggregate_idempotently(db, session):
    key, rows = session
    record_message_delivery(
        db, key, rows[1], "turn-1", {"disposition": "unknown", "message_ids": ["m-1"]},
    )
    record_message_delivery(
        db, key, rows[1], "turn-1",
        {"disposition": "text", "text": "delivered text", "message_ids": ["m-1", "m-2"]},
    )
    # A repeated identical receipt is a no-op, not a duplicate entry.
    record_message_delivery(
        db, key, rows[1], "turn-1",
        {"disposition": "text", "text": "delivered text", "message_ids": ["m-1", "m-2"]},
    )
    meta = _row_meta(db, key, rows[1])
    assert len(meta["delivery"]["message_ids"]) == len(set(meta["delivery"]["message_ids"])) == 2
    assert meta["delivery"]["disposition"] == "text"
    assert meta["delivery"]["text"] == "delivered text"


def test_refuses_cross_turn_overwrite(db, session):
    key, rows = session
    record_message_delivery(db, key, rows[1], "turn-1", {"disposition": "text", "text": "first"})
    ok = record_message_delivery(
        db, key, rows[1], "turn-2", {"disposition": "text", "text": "second"})
    assert ok is False
    assert _row_meta(db, key, rows[1])["delivery"]["text"] == "first"


def test_refuses_non_assistant_rows(db, session):
    key, rows = session
    assert record_message_delivery(db, key, rows[0], "turn-1", {"disposition": "text"}) is False
    assert _row_meta(db, key, rows[0]) is None or "delivery" not in (_row_meta(db, key, rows[0]) or {})


def test_refuses_missing_row_or_session(db, session):
    key, _rows = session
    assert record_message_delivery(db, key, 999_999, "turn-1", {"disposition": "text"}) is False
    assert record_message_delivery(db, "no-such-session", 1, "turn-1", {"disposition": "text"}) is False


def test_refuses_invalid_outcomes(db, session):
    key, rows = session
    assert record_message_delivery(db, key, rows[1], "turn-1", {"disposition": "definitely-sent"}) is False
    assert record_message_delivery(db, key, rows[1], "", {"disposition": "text"}) is False
    assert record_message_delivery(db, key, rows[1], "turn-1", "sent!") is False


def test_failure_outcome_keeps_error_and_silence_keeps_absence(db, session):
    key, rows = session
    record_message_delivery(
        db, key, rows[1], "turn-1",
        {"disposition": "failure", "error": "HTTP 429: flood control", "message_ids": []},
    )
    delivery = _row_meta(db, key, rows[1])["delivery"]
    assert delivery["disposition"] == "failure"
    assert delivery["error"] == "HTTP 429: flood control"

    key2 = create_session(db, "delivery-test-2", "test")
    append_message(db, key2, "user", "hi")
    row2 = append_message(db, key2, "assistant", "[SILENT]")
    record_message_delivery(db, key2, row2, "turn-a", {"disposition": "silence"})
    delivery2 = _row_meta(db, key2, row2)["delivery"]
    assert delivery2["disposition"] == "silence"
    assert "error" not in delivery2 or delivery2.get("error") in (None, "")

def test_text_recovery_preserves_independent_media_ack_and_failure(db, session):
    key, rows = session
    address = (key, rows[1], "turn-1")
    record_message_delivery(db, *address, {
        "lane": "text", "disposition": "text", "text": "acknowledged head",
        "message_ids": ["head"], "partial": True, "error": "reply tail refused",
    })
    record_message_delivery(db, *address, {
        "lane": "media", "disposition": "media", "message_ids": ["attachment"],
        "error": "other attachment refused", "partial": True,
    })
    outstanding = _row_meta(db, key, rows[1])["delivery"]
    assert outstanding["message_ids"] == ["head", "attachment"]
    assert outstanding["error"] == "reply tail refused"
    record_message_delivery(db, *address, {
        "lane": "text", "disposition": "text", "text": "acknowledged head\nrecovered tail",
        "message_ids": ["head", "tail"], "resolved": True,
    })
    resolved = _row_meta(db, key, rows[1])["delivery"]
    assert resolved["text"] == "acknowledged head\nrecovered tail"
    assert resolved["message_ids"] == ["head", "attachment", "tail"]
    assert resolved["error"] == "other attachment refused" and resolved["partial"]
    assert resolved["lanes"]["text"]["message_ids"] == ["head", "tail"]
    assert resolved["lanes"]["media"]["message_ids"] == ["attachment"]


def test_legacy_flat_row_keeps_unattributed_ack_and_error_on_text_resolution(db, session):
    key, rows = session
    address = (key, rows[1], "turn-1")
    record_message_delivery(db, *address, {
        "disposition": "text", "text": "old", "message_ids": ["old-id"],
        "error": "old delivery error", "partial": True,
    })
    # Simulate a row written before per-lane provenance was introduced.
    def remove_lane_provenance(conn):
        row = conn.execute(
            "SELECT display_metadata FROM messages WHERE id=?", (rows[1],)).fetchone()
        meta = _decode_display_metadata(row[0])
        meta["delivery"].pop("lanes")
        conn.execute("UPDATE messages SET display_metadata=? WHERE id=?",
                     (_encode_display_metadata(meta), rows[1]))

    db._execute_write(remove_lane_provenance)
    record_message_delivery(db, *address, {
        "lane": "text", "disposition": "text", "text": "new",
        "message_ids": ["new-id"], "resolved": True,
    })
    delivery = _row_meta(db, key, rows[1])["delivery"]
    assert delivery["text"] == "new"
    assert delivery["message_ids"] == ["old-id", "new-id"]
    assert delivery["error"] == "old delivery error"

def test_delivery_survives_reopen_and_compaction_addressing(db, session):
    key, rows = session
    record_message_delivery(db, key, rows[1], "turn-1", {"disposition": "text", "text": "42"})
    db.close()
    reopened = StoreHolder(db_path=db.db_path)
    try:
        assert _row_meta(reopened, key, rows[1])["delivery"]["text"] == "42"
    finally:
        reopened.close()
