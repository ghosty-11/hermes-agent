"""The addressed turn's delivery receipt, merged by carriage lane onto the assistant row."""


from __future__ import annotations
import time
from typing import Any, Optional
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.core import DELIVERY_DISPOSITIONS, DELIVERY_METADATA_KEY
from persistence.sqlite.conversation._store.messages import (
    _decode_display_metadata, _encode_display_metadata, _resume_lineage_ids,
)
from persistence.sqlite.conversation._store.messages_sql import _DELIVERY_META_ROW_SQL, _SET_DISPLAY_META_SQL
from persistence.sqlite.conversation._store.sql_common import _placeholders


def _project_flat_delivery(delivery: dict[str, Any], lanes: dict[str, Any],
                           existing: dict[str, Any], fallback_disposition: str) -> None:
    """Rewrite, in place, the flat delivery record the clients read from the carriage lanes.

    The flat record derives from the lanes alone, legacy included: text comes from the
    text lane, else the unreconciled legacy lane; reason and error take the first truthy
    lane value in text, media, legacy order; partial marks any partial lane, or an error
    with a lane still holding message ids or text; the disposition is text when text
    exists, media when any lane holds message ids, failure on error, else the receipt's
    own *fallback_disposition*. Message ids keep the pre-lane flat record's still-active
    ids first, then the lanes' ids in legacy, text, media order, deduplicated; ``at``
    stamps the merge time.
    """
    text_lane = lanes.get("text", {})
    media_lane = lanes.get("media", {})
    for key in ("text", "reason", "error", "partial"):
        delivery.pop(key, None)
    if "text" in text_lane:
        delivery["text"] = text_lane["text"]
    elif "text" in lanes.get("legacy", {}):
        delivery["text"] = lanes["legacy"]["text"]
    for key in ("reason", "error"):
        value = next((item[key] for item in
                      (text_lane, media_lane, lanes.get("legacy", {}))
                      if item.get(key)), None)
        if value:
            delivery[key] = value
    if any(item.get("partial") for item in lanes.values()) or (
        delivery.get("error") and any(item.get("message_ids") or item.get("text")
                                      for item in lanes.values())):
        delivery["partial"] = True
    delivery["disposition"] = (
        "text" if delivery.get("text") else
        "media" if any(item.get("message_ids") for item in lanes.values()) else
        "failure" if delivery.get("error") else fallback_disposition)
    active_ids = list(dict.fromkeys(
        str(mid) for name in ("legacy", "text", "media")
        for mid in lanes.get(name, {}).get("message_ids") or []))
    retained = [str(mid) for mid in existing.get("message_ids") or []
                if str(mid) in active_ids]
    delivery["message_ids"] = list(dict.fromkeys(
        (*retained, *active_ids)))
    delivery["at"] = time.time()


def record_message_delivery(
    holder: StoreHolder, session_id: str, row_id, turn_id: str, outcome: Optional[dict[str, Any]],
) -> bool:
    """Merge an addressed turn receipt by carriage lane without rewriting row content.

    A text owner resolves only its own lane. Flat pre-lane records retain unknown
    provenance in a separate legacy lane until explicitly reconciled.
    """
    if (
        not session_id or not isinstance(row_id, int) or not turn_id
        or not isinstance(turn_id, str) or not isinstance(outcome, dict)
        or outcome.get("disposition") not in DELIVERY_DISPOSITIONS
    ):
        return False
    lineage = _resume_lineage_ids(holder, session_id)
    sql = _DELIVERY_META_ROW_SQL.format(ids=_placeholders(lineage))
    params = (row_id, *lineage)

    def _do(conn):
        row = conn.execute(sql, params).fetchone()
        if row is None:
            return False
        # row tuple: (display_metadata, role) — validate the assistant row.
        meta_raw, role = row[0], row[1]
        if role != "assistant":
            return False
        meta = _decode_display_metadata(meta_raw) or {}
        existing = meta.get(DELIVERY_METADATA_KEY)
        if not isinstance(existing, dict):
            existing = {}
        if existing.get("turn_id") not in (None, turn_id):
            # Turn identity binds the record: a later turn cannot rewrite this row's
            # delivery (the earlier outcome is history, not a scratchpad).
            return False
        delivery = dict(existing)
        lanes = dict(delivery.get("lanes") or {})
        if not lanes and existing:
            legacy = {key: existing[key] for key in (
                "disposition", "text", "message_ids", "error", "partial", "reason")
                if key in existing}
            lanes["legacy"] = legacy
        lane = outcome.get("lane") or (
            "media" if outcome["disposition"] == "media" else "text")
        if lane not in ("text", "media"):
            return False
        current = dict(lanes.get(lane) or {})
        current["disposition"] = outcome["disposition"]
        for key in ("text", "reason"):
            if key in outcome:
                current[key] = outcome[key]
        if outcome.get("error"):
            current["error"] = outcome["error"]
        elif outcome.get("resolved") is True or "error" not in current:
            current.pop("error", None)
        if outcome.get("partial") or (
            current.get("error") and outcome["disposition"] in {"text", "media"}
        ):
            current["partial"] = True
        elif outcome.get("resolved") is True or "partial" not in current:
            current.pop("partial", None)
        ids = ([] if outcome.get("resolved") is True else
               [str(mid) for mid in current.get("message_ids") or []])
        for mid in outcome.get("message_ids") or []:
            if str(mid) not in ids:
                ids.append(str(mid))
        current["message_ids"] = ids
        lanes[lane] = current
        delivery["turn_id"] = turn_id
        delivery["lanes"] = lanes
        _project_flat_delivery(delivery, lanes, existing, outcome["disposition"])
        meta[DELIVERY_METADATA_KEY] = delivery
        conn.execute(_SET_DISPLAY_META_SQL, (_encode_display_metadata(meta), row_id))
        return True
    return holder._execute_write(_do)
