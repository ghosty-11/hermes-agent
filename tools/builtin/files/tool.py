#!/usr/bin/env python3
"""File Tools Module - LLM agent file manipulation tools.

Companions: ``file_tools_paths`` (task-aware resolution), ``file_tools_write_guards``
(write-side guards), ``file_tools_read_tracking`` (per-task dedup / loop-detection /
staleness state).
"""

import base64
import binascii
import errno
import hashlib
import json
import logging
import os
import re
import stat
import threading
import time
from contextlib import ExitStack
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Optional

from agent.file_safety import get_nt_namespace_error, get_read_block_error, is_blocked_device_path
from tools.results import (
    GUARDRAIL_REFUSAL_KEY,
    _ARCHIVE_PATH_RE,
    _persist_hosted,
    _resolve_storage_dir,
    _write_to_sandbox,
    _write_to_spillover,
)
from tools.user_device.routes import current_machine_shell
from tools.builtin.files.v4a import PATCH_SHAPE_ERROR, PatchShape, patch_shape
from tools.builtin.files.binary import has_binary_extension, is_sqlite_database
from tools.skill_provenance import is_background_review
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.models import (
    DEFAULT_READ_LIMIT, cell_read_fields, count_conflict_blocks, directory_listing,
    normalize_read_pagination, normalize_search_pagination,
    tail_request, tail_start)
from tools.builtin.files import state as file_state
from hermes_platform.host import facts
from agent.redact import _is_secret_file_arg, redact_sensitive_text
from terminal_backends.backends import task_env_type
from terminal_backends.hosted_scope import hosted_scope
from terminal_backends.workspace_paths import (
    _expand_tilde, _hosted_tilde, _path_resolution_warning, _resolve_base_dir, _resolve_entry_for_task,
    _resolve_path_for_task)
from tools.builtin.files.guards import (
    _READ_DEDUP_STATUS_MESSAGE, _check_approval_required_write, _check_binary_document_write,
    _check_cross_profile_path, _check_protected_instruction_write, _check_sensitive_path,
    _is_internal_file_tool_content, _stale_overwrite_blocker, _stale_write_refusal)
from tools.builtin.files.tracking import (
    _READ_BINGE_WARN_BYTES, _bump_consecutive, _cap_read_tracker_data,
    _check_not_found_cache, _covering_range_for_line, _dedup_lookup,
    _file_metadata, _file_version, _find_gen_coverage, _invalidate_dedup_for_path,
    _mark_verification_stale, _note_gen_coverage, _note_read_coverage, _note_read_served,
    _on_host, _patch_failure_lock, _patch_failure_tracker, _read_tracker,
    _read_tracker_lock, _record_not_found, _record_patch_failure, _reset_patch_failures,
    _task_data, is_programmatic_read)

logger = logging.getLogger(__name__)


_EXPECTED_WRITE_ERRNOS = {errno.EACCES, errno.EPERM, errno.EROFS}

# Read-size guard: hard ceiling on serialized UTF-8 JSON wire bytes returned by
# read_file (~16 KiB ≈ 4-5K tokens). Configurable via file_read_max_chars.
_DEFAULT_MAX_READ_WIRE_BYTES = 16_384
_DEFAULT_MAX_READ_CHARS = _DEFAULT_MAX_READ_WIRE_BYTES
_READ_OFFLOAD_PREVIEW_BYTES = 2_048
_READ_OFFLOAD_PREVIEW_CHARS = _READ_OFFLOAD_PREVIEW_BYTES
_READ_OFFLOAD_HEAD_BYTES = 1_400
_READ_OFFLOAD_HEAD_CHARS = _READ_OFFLOAD_HEAD_BYTES
_READ_OFFLOAD_TAIL_BYTES = 648
_READ_OFFLOAD_TAIL_CHARS = _READ_OFFLOAD_TAIL_BYTES
_ARCHIVE_GUTTER_CHARS = 16  # '<n>|' line-number gutter plus newline, generously


def _json_wire_bytes(payload: dict[str, Any]) -> int:
    """UTF-8 byte count of *payload* serialized as the JSON tool result wire string."""
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8", errors="replace"))


def _json_str_inner_bytes(text: str) -> int:
    """UTF-8 byte count of *text*'s JSON-escaped body (excluding outer quotes)."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8", errors="replace")) - 2


def _utf8_json_prefix(text: str, max_json_bytes: int) -> str:
    """Longest prefix of *text* whose JSON-escaped UTF-8 bytes are ``<= max_json_bytes``."""
    if max_json_bytes <= 0 or not text:
        return ""
    if _json_str_inner_bytes(text) <= max_json_bytes:
        return text
    lo, hi = 0, min(len(text), max_json_bytes)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _json_str_inner_bytes(text[:mid]) <= max_json_bytes:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def _utf8_json_suffix(text: str, max_json_bytes: int) -> str:
    """Longest suffix of *text* whose JSON-escaped UTF-8 bytes are ``<= max_json_bytes``."""
    if max_json_bytes <= 0 or not text:
        return ""
    if _json_str_inner_bytes(text) <= max_json_bytes:
        return text
    n = len(text)
    lo, hi = 0, min(n, max_json_bytes)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _json_str_inner_bytes(text[n - mid:]) <= max_json_bytes:
            lo = mid
        else:
            hi = mid - 1
    return text[n - lo:] if lo > 0 else ""


def _get_max_read_chars() -> int:
    """Return ``file_read_max_chars`` from config.yaml (UTF-8 JSON wire-byte cap; default on
    missing/invalid). No module cache: ``load_config_readonly`` is already mtime+path cached, and
    a process-lifetime slot would pin the launch profile's value under the multiplexed gateway."""
    try:
        from hermes_cli.config import load_config_readonly
        val = load_config_readonly().get("file_read_max_chars")
    except Exception:
        val = None
    valid = isinstance(val, (int, float)) and val > 0
    return int(val) if valid else _DEFAULT_MAX_READ_WIRE_BYTES


def _truncate_to_char_budget(content: str, max_chars: int) -> tuple[str, int, bool]:
    """Trim line-numbered ``read_file`` content to the last COMPLETE line within *max_chars*
    JSON-escaped UTF-8 bytes.

    Returns ``(kept_text, lines_kept, first_line_clamped_or_truncated)``; if not even line 0
    fits, clamps line 0 on a valid UTF-8 / JSON-escape boundary so the cursor still advances.
    """
    if _json_str_inner_bytes(content) <= max_chars:
        return content, (content.count("\n") + 1 if content else 0), False

    lines = content.split("\n")
    kept: list[str] = []
    running = 0
    for line in lines:
        addition = _json_str_inner_bytes(line) + (2 if kept else 0)  # +2 for JSON "\\n"
        if running + addition > max_chars:
            break
        kept.append(line)
        running += addition
    if not kept:
        clamped = _utf8_json_prefix(lines[0], max_chars)
        if not clamped and lines[0] and max_chars > 0:
            clamped = lines[0][:1]
        kept.append(clamped)
    return "\n".join(kept), len(kept), True


def _apply_wire_byte_budget(
    result_dict: dict,
    content: str,
    offset: int,
    total_lines,
    max_wire_bytes: int,
) -> str:
    """Trim *content* to complete lines so ``_json_wire_bytes(result_dict) <= max_wire_bytes``."""
    mid_line_note = (
        " Note: the first line alone exceeded the budget and was "
        "clamped mid-line; its remainder is not retrievable via offset.")

    def _hint_for(lines_kept: int, clamped: bool = False) -> str:
        nxt = offset + lines_kept
        base = (
            f"Output truncated at the {max_wire_bytes:,}-byte read budget after "
            f"{lines_kept} line(s) (showing lines {offset}-{nxt - 1} of "
            f"{total_lines}). Use offset={nxt} to continue.")
        return base + mid_line_note if clamped else base

    probe = {
        **result_dict,
        "content": "",
        "truncated": True,
        "truncated_by": "bytes",
        "next_offset": offset + 9999,
        "hint": _hint_for(9999, clamped=False),
    }
    probe.pop("truncated_lines", None)
    env_bytes = _json_wire_bytes(probe)
    # When max_wire_bytes can hold the JSON envelope, budget content strictly inside the
    # remaining wire bytes; for tiny unit-test caps (< envelope size, e.g. 60), budget content directly.
    enforce_total = max_wire_bytes > env_bytes + 32
    content_budget = (max_wire_bytes - env_bytes) if enforce_total else max(1, max_wire_bytes)

    lines = content.split("\n") if content else [""]
    first_line_json_bytes = _json_str_inner_bytes(lines[0])
    if first_line_json_bytes <= content_budget:
        trimmed, lines_kept, _ = _truncate_to_char_budget(content, content_budget)
        result_dict.pop("truncated_lines", None)
        result_dict["content"] = trimmed
        result_dict["truncated"] = True
        result_dict["truncated_by"] = "bytes"
        result_dict["next_offset"] = offset + lines_kept
        result_dict["hint"] = _hint_for(lines_kept, clamped=False)
        while enforce_total and lines_kept > 1 and _json_wire_bytes(result_dict) > max_wire_bytes:
            kept_lines = result_dict["content"].split("\n")[:-1]
            lines_kept = len(kept_lines)
            result_dict["content"] = "\n".join(kept_lines)
            result_dict["next_offset"] = offset + lines_kept
            result_dict["hint"] = _hint_for(lines_kept, clamped=False)
        return result_dict["content"]

    probe_clamped = {
        **result_dict,
        "content": "",
        "truncated": True,
        "truncated_by": "bytes",
        "truncated_lines": True,
        "next_offset": offset + 1,
        "hint": _hint_for(1, clamped=True),
    }
    env_clamped = _json_wire_bytes(probe_clamped)
    clamp_budget = (max_wire_bytes - env_clamped) if max_wire_bytes > env_clamped else max(1, max_wire_bytes)
    clamped_line = _utf8_json_prefix(lines[0], clamp_budget)
    if not clamped_line and lines[0] and max_wire_bytes <= env_clamped:
        clamped_line = lines[0][:1]
    result_dict["content"] = clamped_line
    result_dict["truncated"] = True
    result_dict["truncated_by"] = "bytes"
    result_dict["truncated_lines"] = True
    # Clamping the LAST line leaves nothing to page to: no cursor, no continuation hint.
    result_dict["next_offset"] = offset + 1
    result_dict["hint"] = _hint_for(1, clamped=True)
    if isinstance(total_lines, int) and offset + 1 > total_lines:
        result_dict.pop("next_offset")
        result_dict["hint"] = (
            f"Output truncated at the {max_wire_bytes:,}-byte read budget after 1 line(s) "
            f"(showing line {offset} of {total_lines})." + mid_line_note)
    return clamped_line


_apply_char_budget = _apply_wire_byte_budget


def _build_read_offload_preview(
    content: str,
    max_preview_bytes: int | None = None,
    offload_path: str | None = None,
    *,
    max_preview_chars: int | None = None,
) -> tuple[str, int, bool]:
    """Build a head + marker + tail preview snapped to complete lines within *max_preview_bytes*
    JSON-escaped UTF-8 bytes.

    Targets ~1,400 contiguous head UTF-8 bytes + omission marker + ~648 tail UTF-8 bytes, scaled
    down so the full preview (marker included) never exceeds the byte budget.
    Returns ``(preview, head_lines_kept, first_line_clamped)``.
    """
    budget = (
        max_preview_bytes
        if max_preview_bytes is not None
        else (max_preview_chars if max_preview_chars is not None else _READ_OFFLOAD_PREVIEW_BYTES)
    )
    if not content or budget <= 0:
        return "", 0, False
    total_content_bytes = len(content.encode("utf-8", errors="replace"))
    if _json_str_inner_bytes(content) <= budget:
        return content, content.count("\n") + 1, False

    lines = content.split("\n")

    def _marker(omitted_lines: int, omitted_bytes: int, include_path: bool = True) -> str:
        span = f"{omitted_lines:,} lines / {omitted_bytes:,} bytes" if omitted_lines > 0 else f"{omitted_bytes:,} bytes"
        if include_path and offload_path:
            return f"\n... [omitted {span}; full content at {offload_path}] ...\n"
        return f"\n... [omitted {span}] ...\n"

    marker_probe = _marker(len(lines), total_content_bytes, include_path=True)
    include_path = _json_str_inner_bytes(marker_probe) < budget - 64
    if not include_path:
        marker_probe = _marker(len(lines), total_content_bytes, include_path=False)
    marker_probe_bytes = _json_str_inner_bytes(marker_probe)
    if marker_probe_bytes >= budget:
        clamped_head = _utf8_json_prefix(lines[0], budget)
        return clamped_head, 1, clamped_head != lines[0]

    avail = max(0, budget - marker_probe_bytes)
    ratio = _READ_OFFLOAD_HEAD_BYTES / (_READ_OFFLOAD_HEAD_BYTES + _READ_OFFLOAD_TAIL_BYTES)
    head_budget = min(_READ_OFFLOAD_HEAD_BYTES, int(avail * ratio))
    tail_budget = min(_READ_OFFLOAD_TAIL_BYTES, avail - head_budget)

    head_lines: list[str] = []
    head_running = 0
    for line in lines:
        addition = _json_str_inner_bytes(line) + (2 if head_lines else 0)
        if head_running + addition > head_budget:
            break
        head_lines.append(line)
        head_running += addition
    first_line_clamped = False
    if not head_lines:
        clamp_len = max(1, head_budget) if head_budget > 0 else max(1, avail)
        clamped_head = _utf8_json_prefix(lines[0], clamp_len)
        head_lines.append(clamped_head)
        first_line_clamped = clamped_head != lines[0]
    head_lines_kept = len(head_lines)

    tail_lines: list[str] = []
    tail_running = 0
    remaining = lines[head_lines_kept:]
    for line in reversed(remaining):
        addition = _json_str_inner_bytes(line) + (2 if tail_lines else 0)
        if tail_running + addition > tail_budget:
            break
        tail_lines.append(line)
        tail_running += addition
    tail_lines.reverse()
    if not tail_lines and remaining and tail_budget > 0:
        clamped_tail = _utf8_json_suffix(remaining[-1], tail_budget)
        if clamped_tail:
            tail_lines.append(clamped_tail)

    head_text = "\n".join(head_lines)
    tail_text = "\n".join(tail_lines)
    omitted_lines = max(0, len(lines) - len(head_lines) - len(tail_lines))
    omitted_bytes = max(
        0,
        total_content_bytes - len(head_text.encode("utf-8", errors="replace")) - len(tail_text.encode("utf-8", errors="replace")),
    )
    marker = _marker(omitted_lines, omitted_bytes, include_path=include_path)
    preview = f"{head_text}{marker}{tail_text}" if tail_text else f"{head_text}{marker.rstrip()}"
    if _json_str_inner_bytes(preview) > budget:
        marker = _marker(omitted_lines, omitted_bytes, include_path=False)
        preview = f"{head_text}{marker}{tail_text}" if tail_text else f"{head_text}{marker.rstrip()}"
    if _json_str_inner_bytes(preview) > budget:
        preview = _utf8_json_prefix(preview, budget)
    return preview, head_lines_kept, first_line_clamped


def _compute_suggested_limit(content: str, max_wire_bytes: int) -> int:
    """Dynamic continuation ``limit`` targeting ~80% of *max_wire_bytes* per page."""
    if not content:
        return DEFAULT_READ_LIMIT
    num_lines = max(1, content.count("\n") + 1)
    avg_line_utf8_bytes = max(1, _json_str_inner_bytes(content) // num_lines)
    return max(80, min(DEFAULT_READ_LIMIT, int((max_wire_bytes * 0.80) / avg_line_utf8_bytes)))


def _read_offload_hint(
    offload_path: str,
    next_offset: int,
    *,
    offset: int = 1,
    suggested_limit: int = 120,
) -> str:
    head_end = max(offset, next_offset - 1)
    return (
        f"Preview only (full redacted content at {offload_path}; "
        f"showing head lines {offset}-{head_end} + tail sample). "
        f"Use search_files to jump to symbols, or call "
        f"read_file(path={offload_path!r}, offset={next_offset}, limit={suggested_limit}) to continue."
    )


def _apply_read_offload(
    result_dict: dict,
    content: str,
    offset: int,
    total_lines,
    offload_path: str,
    *,
    max_preview_bytes: int | None = None,
    max_preview_chars: int | None = None,
    max_wire_bytes: int | None = None,
) -> tuple[str, int]:
    """Replace *content* with a compact preview + path offload and post-clamp to *max_wire_bytes*."""
    budget = (
        max_preview_bytes
        if max_preview_bytes is not None
        else (max_preview_chars if max_preview_chars is not None else _READ_OFFLOAD_PREVIEW_BYTES)
    )
    wire_cap = max_wire_bytes if max_wire_bytes is not None else _get_max_read_chars()
    suggested_limit = _compute_suggested_limit(content, wire_cap)

    def _populate(preview_budget: int, *, compact_hint: bool = False) -> tuple[str, int]:
        preview_str, head_kept_raw, first_line_clamped = _build_read_offload_preview(
            content,
            max_preview_bytes=preview_budget,
            offload_path=None if compact_hint else offload_path,
        )
        kept_lines = max(1, head_kept_raw)
        nxt = offset + kept_lines
        result_dict["content"] = preview_str
        result_dict["truncated"] = True
        result_dict["truncated_by"] = "offload"
        result_dict["offload_path"] = offload_path
        result_dict["next_offset"] = nxt
        if compact_hint:
            result_dict["hint"] = (
                f"Preview only (see offload_path; head lines {offset}-{nxt - 1}). "
                f"Use search_files or read_file(offset={nxt}, limit={suggested_limit})."
            )
        else:
            result_dict["hint"] = _read_offload_hint(
                offload_path, nxt, offset=offset, suggested_limit=suggested_limit)
        if first_line_clamped:
            result_dict["truncated_lines"] = True
            if not compact_hint:
                result_dict["hint"] += (
                    " Note: the first line alone exceeded the preview budget and was clamped mid-line.")
        else:
            result_dict.pop("truncated_lines", None)
        return preview_str, kept_lines

    preview, kept = _populate(budget, compact_hint=False)
    current_wire = _json_wire_bytes(result_dict)
    if current_wire > wire_cap:
        shrunk_budget = budget - (current_wire - wire_cap + 64)
        if shrunk_budget >= 96:
            preview, kept = _populate(shrunk_budget, compact_hint=False)
            current_wire = _json_wire_bytes(result_dict)
        if current_wire > wire_cap:
            preview, kept = _populate(budget, compact_hint=True)
            current_wire = _json_wire_bytes(result_dict)
            if current_wire > wire_cap:
                env_wire = _json_wire_bytes({**result_dict, "content": ""})
                final_budget = max(16, wire_cap - env_wire - 16)
                preview, kept = _populate(final_budget, compact_hint=True)
                if _json_wire_bytes(result_dict) > wire_cap:
                    env_wire = _json_wire_bytes({**result_dict, "content": ""})
                    result_dict["content"] = _utf8_json_prefix(
                        result_dict["content"], max(0, wire_cap - env_wire))
                    preview = result_dict["content"]
    return preview, kept


def _spill_redacted_read_text(
    resolved_str: str,
    file_size,
    plain_text: str,
    *,
    file_ops=None,
) -> str | None:
    """Write redacted extracted text once without ever spilling non-host/hosted data to host disk."""
    digest = hashlib.sha256(f"{resolved_str}:{file_size}".encode("utf-8", errors="replace")).hexdigest()[:16]
    filename = f"read_extract_{digest}.txt"
    if file_ops is None or _file_ops_uses_host_paths(file_ops):
        if hosted_scope() is not None:
            return None
        return _write_to_spillover(plain_text, filename)
    env = getattr(file_ops, "env", None)
    if env is None:
        return None
    if (hosted_path := _persist_hosted(plain_text, filename.removesuffix(".txt"), env)) is not None:
        return hosted_path or None
    remote_path = f"{_resolve_storage_dir(env)}/{filename}"
    try:
        return remote_path if _write_to_sandbox(plain_text, remote_path, env) else None
    except Exception:
        logger.debug("Non-host read offload write failed for %s", remote_path, exc_info=True)
        return None


def _is_narrowed_offload_read(
    task_data: dict,
    resolved_str: str,
    offset: int,
    limit: int,
    version_before,
) -> bool:
    """True when *(resolved_str, offset)* was previously offloaded at *version_before* and
    the caller explicitly narrowed *limit* below ``head_lines_kept``."""
    if version_before is None:
        return False
    with _read_tracker_lock:
        anchor = (task_data.get("offload_anchors") or {}).get((resolved_str, offset))
    return bool(anchor is not None and anchor[0] == version_before and limit < anchor[2])


def _check_read_dedup_precheck(
    task_data: dict,
    path: str,
    resolved_str: str,
    offset: int,
    limit: int,
    version_before,
) -> str | None:
    """Return a dedup stub or guardrail BLOCK if this read repeats an offloaded or served range.

    An identical repeat of a whole page is answered earlier, by ``_read_page``."""
    if is_background_review() or is_programmatic_read():
        return None
    narrowed_offload = False
    if version_before is not None:
        with _read_tracker_lock:
            anchor = (task_data.get("offload_anchors") or {}).get((resolved_str, offset))
            known_total = (task_data.get("gen_total_lines") or {}).get(resolved_str)
        if anchor is not None and anchor[0] == version_before:
            _, anchor_next_offset, anchor_head_kept = anchor
            if limit >= anchor_head_kept:
                return _dedup_stub_or_block(
                    task_data, (resolved_str, "offload", offset), path,
                    covered=(offset, anchor_next_offset - 1), total_lines=known_total)
            narrowed_offload = True
    if not narrowed_offload:
        cov_hit = _find_gen_coverage(
            task_data, resolved_str, version_before, offset, offset + limit - 1)
        if cov_hit is not None:
            cov_range, cov_total = cov_hit
            return _dedup_stub_or_block(
                task_data, (resolved_str, "range", cov_range[0], cov_range[1]), path,
                covered=cov_range, total_lines=cov_total)
    return None


def _apply_read_size_policy(
    result_dict: dict,
    content: str,
    offset: int,
    limit: int,
    total_lines,
    resolved_str: str,
    offload_target: str,
    *,
    max_wire_bytes: int | None = None,
) -> tuple[str, int | None]:
    """Enforce UTF-8 JSON wire-byte ceiling via line-snapped truncation or preview offload.

    Returns ``(displayed_content, offload_head_lines_kept)``.
    """
    wire_cap = max_wire_bytes if max_wire_bytes is not None else _get_max_read_chars()
    result_dict["content"] = content
    if result_dict.get("truncated_by") in ("bytes", "offload"):
        result_dict.pop("truncated_by", None)
        result_dict.pop("truncated_lines", None)
    if not is_programmatic_read() and _json_wire_bytes(result_dict) > wire_cap:
        if _ARCHIVE_PATH_RE.search(resolved_str) or wire_cap <= _READ_OFFLOAD_PREVIEW_BYTES:
            return _apply_wire_byte_budget(
                result_dict, content or "", offset, total_lines, wire_cap), None
        preview, head_kept = _apply_read_offload(
            result_dict, content or "", offset, total_lines, offload_target,
            max_wire_bytes=wire_cap)
        return preview, head_kept
    if result_dict.get("truncated") and not result_dict.get("truncated_by"):
        result_dict.setdefault("next_offset", offset + limit)
        result_dict.setdefault("offload_path", offload_target)
    return content, None


def _check_post_read_gen_coverage(
    task_data: dict,
    path: str,
    resolved_str: str,
    offset: int,
    limit: int,
    version_before,
    total_lines,
) -> str | None:
    """Catch EOF-clamped repeat reads once ``total_lines`` is known."""
    if (is_background_review() or is_programmatic_read()
            or version_before is None or not isinstance(total_lines, int) or total_lines <= 0):
        return None
    if _is_narrowed_offload_read(task_data, resolved_str, offset, limit, version_before):
        return None
    cov_hit = _find_gen_coverage(
        task_data, resolved_str, version_before, offset, offset + limit - 1,
        total_lines=total_lines)
    if cov_hit is None:
        return None
    cov_range, cov_total = cov_hit
    return _dedup_stub_or_block(
        task_data, (resolved_str, "range", cov_range[0], cov_range[1]), path,
        covered=cov_range, total_lines=cov_total)


def _consecutive_read_warning(count: int) -> str:
    return (
        f"You have read this exact file region {count} times consecutively. "
        "Use the content returned by this read. "
        "If you are stuck in a loop, stop reading and proceed with writing or responding.")


def _binge_read_warning(cum_bytes: int) -> str:
    return (
        f"You have read {cum_bytes:,} inline wire bytes from this file in the current "
        "context window. Prefer search_files to jump to specific symbols or "
        "execute_code to process large slices instead of paging through the whole file.")


def _peek_read_warning_state(
    task_data: dict,
    path: str,
    resolved_str: str,
    offset: int,
    limit: int,
    version_before,
    uses_host: bool,
    content: str | None,
) -> tuple[int, int]:
    """Predict ``(next_consecutive_count, prior_cumulative_wire_bytes)`` before mutating trackers.

    The loop key hashes the served text, like ``_note_read_served``: a region whose content
    changed between reads is not a repeat."""
    if is_programmatic_read():
        return 1, 0
    key = ("read", path, offset, limit, hash(content))
    with _read_tracker_lock:
        est_count = (task_data["consecutive"] + 1) if task_data.get("last_key") == key else 1
        prev_cum = 0
        if uses_host and version_before is not None:
            entry = (task_data.get("gen_coverage") or {}).get(resolved_str)
            if entry is not None and entry[0] == version_before:
                prev_cum = int(entry[2])
    return est_count, prev_cum


def _apply_read_warnings(
    result_dict: dict,
    path: str,
    count: int,
    cum_chars: int,
    *,
    max_wire_bytes: int | None = None,
) -> str:
    """Return guardrail BLOCK on 4th consecutive read, else attach loop/binge warnings."""
    if count >= 4:
        return tool_error(
            f"BLOCKED: You have read this exact file region {count} times in a row. "
            "No content is returned for this repeated request. "
            "STOP re-reading and proceed with your task.",
            path=path,
            already_read=count,
            **{GUARDRAIL_REFUSAL_KEY: True})
    prev_warning = result_dict.get("_warning")
    if count >= 3:
        result_dict["_warning"] = _consecutive_read_warning(count)
    elif cum_chars > _READ_BINGE_WARN_BYTES and not is_programmatic_read():
        result_dict["_warning"] = _binge_read_warning(cum_chars)
    else:
        result_dict.pop("_warning", None)
    # Never mutate committed content after FileLedger/gen_coverage have recorded the read;
    # if an advisory _warning pushes the wire payload past max_wire_bytes, omit _warning.
    if (max_wire_bytes is not None and not is_programmatic_read()
            and _json_wire_bytes(result_dict) > max_wire_bytes):
        if prev_warning is not None and result_dict.get("_warning") != prev_warning:
            result_dict["_warning"] = prev_warning
        if _json_wire_bytes(result_dict) > max_wire_bytes:
            result_dict.pop("_warning", None)
    return json.dumps(result_dict, ensure_ascii=False)


# Above this size, a wide read (limit > 200) gets a hint toward targeted reads.
_LARGE_FILE_HINT_BYTES = 512_000

def _current_version_for_ops(
    resolved: str | None,
    file_ops,
    *,
    expected_sha256: str | None = None,
    snapshot: tuple | None = None,
) -> file_state.Version | None:
    """Mint the target backend's current Version for *resolved*.

    Non-host backends return ``UNKNOWN`` without touching the controller host's disk.
    Returns ``None`` when the path does not exist on the host or raced past *expected_sha256*.
    """
    if not resolved:
        return None
    if not _on_host(resolved) or not _file_ops_uses_host_paths(file_ops):
        return file_state.UNKNOWN
    snap = snapshot or _file_version(resolved)
    if snap is None:
        return None
    if expected_sha256 is not None and snap[-1].hex() != expected_sha256:
        return None
    return file_state.version_from_snapshot(snap)


def _file_ops_uses_host_paths(file_ops) -> bool:
    """True when *file_ops* targets the host filesystem (only then may we stat paths
    or rewrite V4A headers to host-absolute paths; sandboxes have their own namespace)."""
    env = getattr(file_ops, "env", None)
    if env is None:
        return True
    from terminal_backends.environment import env_uses_host_filesystem

    return env_uses_host_filesystem(env)


# V4A file headers: group 1 = header prefix, 2 = op, 3 = path. ``\s*`` after
# ``***`` mirrors patch_parser's leniency (``***Update File:`` applies, so it
# must be checked).
_V4A_SINGLE_HEADER_RE = re.compile(r'^(\*\*\*\s*(Update|Add|Delete)\s+File:\s*)(.+)$', re.MULTILINE)
_V4A_MOVE_HEADER_RE = re.compile(r'^(\*\*\*\s*Move\s+File:\s*)(.+?)\s*->\s*(.+)$', re.MULTILINE)


def _rewrite_v4a_patch_paths_for_host(patch: str, path_to_resolved: dict, path_to_entry: dict,
                                      file_ops, task_id: str = "default") -> str:
    """Rewrite V4A file headers to the resolved host paths (host backends only).

    The shell layer must patch the SAME files ``patch_tool`` resolved for
    locking/staleness, not re-resolve a relative header against its own cwd
    (which can differ — the git-worktree cwd bug). Delete and Move headers take
    ``path_to_entry``: they act on a symlink itself, never on its target.

    In a hosted scope only a ``~`` header changes, to the sandbox's home; every other header is the
    sandbox's to anchor and is sent as written.
    """
    from terminal_backends.hosted_scope import hosted_scope
    hosted = hosted_scope() is not None
    if not _file_ops_uses_host_paths(file_ops) and not hosted:
        return patch

    def _res(raw: str, entry: bool = False) -> str:
        raw = raw.strip()
        if hosted:
            return _hosted_tilde(raw, task_id) if raw.startswith("~") else raw
        return (path_to_entry if entry else path_to_resolved).get(raw) or raw

    def _as_written(m: re.Match) -> bool:
        return hosted and not any(g.strip().startswith("~") for g in m.groups()[1:])

    patch = _V4A_SINGLE_HEADER_RE.sub(
        lambda m: m.group(0) if _as_written(m) else f"{m.group(1)}{_res(m.group(3), entry=m.group(2) == 'Delete')}",
        patch)
    return _V4A_MOVE_HEADER_RE.sub(
        lambda m: m.group(0) if _as_written(m)
        else f"{m.group(1)}{_res(m.group(2), entry=True)} -> {_res(m.group(3), entry=True)}", patch)


def _is_blocked_device(filepath: str, base_dir: str | PurePath | None = None) -> bool:
    """True if the path (literal, any symlink hop, or final realpath) is a blocked device.

    Literal first so /dev/stdin is caught before resolving to a terminal path;
    every symlink hop is checked so an alias cannot bypass the guard.
    """
    from terminal_backends.hosted_scope import hosted_scope
    expanded = _expand_tilde(filepath)
    if base_dir is not None and not os.path.isabs(expanded):
        expanded = os.path.join(os.fspath(base_dir), expanded)
    normalized = os.path.normpath(expanded)
    if is_blocked_device_path(normalized):
        return True
    if hosted_scope() is not None:
        return False  # a sandbox path: its symlinks are not this host's to follow

    seen: set[str] = set()
    current = normalized
    for _ in range(20):
        try:
            target = os.readlink(current)
        except OSError:
            break
        if not os.path.isabs(target):
            target = os.path.join(os.path.dirname(current), target)
        target = os.path.normpath(target)
        if is_blocked_device_path(target):
            return True
        if target in seen:
            break
        seen.add(target)
        current = target

    try:
        resolved = os.path.normpath(os.path.realpath(normalized))
    except (OSError, ValueError):
        return False
    return is_blocked_device_path(resolved)


def _resolved_match_path(path: str, task_id: str) -> str:
    """Best-effort task-cwd resolution of a search hit's path.

    Search backends may return cwd-relative paths while the process cwd differs, so both the
    read-block filter and the redaction classifier must resolve against the task cwd. An
    unresolvable path is used as-is (the raw path is still worth classifying).
    """
    try:
        return str(_resolve_path_for_task(path, task_id))
    except (OSError, ValueError, RuntimeError):
        return path


def _filter_read_blocked_search_results(result, task_id: str = "default") -> int:
    """Remove credential/cache/env paths from a SearchResult in-place; return the omitted count.

    Each path is resolved against the task cwd first (search backends may
    return cwd-relative paths; the process cwd can differ).
    """
    omitted = 0

    def _allowed(path: str) -> bool:
        nonlocal omitted
        if get_read_block_error(_resolved_match_path(path, task_id)):
            omitted += 1
            return False
        return True

    if getattr(result, "matches", None):
        result.matches = [m for m in result.matches if _allowed(m.path)]
    if getattr(result, "files", None):
        result.files = [f for f in result.files if _allowed(f)]
    if getattr(result, "counts", None):
        result.counts = {f: c for f, c in result.counts.items() if _allowed(f)}
    return omitted


def _is_expected_write_exception(exc: Exception) -> bool:
    """Return True for expected write denials that should not hit error logs."""
    return isinstance(exc, PermissionError) or (
        isinstance(exc, OSError) and exc.errno in _EXPECTED_WRITE_ERRNOS)


# ── ShellFileOperations per terminal environment ─────────────────────────
_file_ops_lock = threading.Lock()
_file_ops_cache: dict = {}


def _create_terminal_env_for_file_ops(raw_task_id: str, task_id: str):
    """Build the terminal environment for *task_id* via the shared ``_create_configured_env``,
    so a file tool that runs before any terminal command still gets the configured backend."""
    from terminal_backends.config import _is_container_backend, coerce_ssh_remote_cwd
    from tools.terminal_tool import (
        _create_configured_env, _get_env_config, _is_mounted_host_cwd, _is_unusable_container_cwd,
        _resolve_task_host_cwd, _select_image, resolve_task_overrides, tool_session_cwd)

    config = _get_env_config()
    overrides = resolve_task_overrides(raw_task_id)
    env_type = task_env_type(config, overrides)
    try:
        recorded_cwd = tool_session_cwd(raw_task_id)
    except Exception:
        recorded_cwd = None
    cwd = coerce_ssh_remote_cwd(overrides.get("cwd") or recorded_cwd or config["cwd"], env_type)
    # Re-apply the container cwd guard: a gateway/TUI/ACP override is a raw HOST
    # path and ``docker run -w <host-path>`` makes search_files & co silently
    # return nothing. Valid in-container overrides (/workspace, /root) pass.
    # Re-apply the container cwd guard that _get_env_config() already ran on config["cwd"] (see #50636). A
    # per-task cwd override registered by the gateway/TUI/ACP for workspace tracking is a raw host path
    # (e.g. a Desktop session's /Users/<me>/workspace or C:\\Users\\<me>). On a container backend that
    # reaches ``docker run -w <host-path>`` and the container starts in a directory that doesn't exist
    # inside the sandbox, so search_files and friends silently return empty results (#54447). Sanitize it
    # back to the already-validated config["cwd"] so the override can't bypass the guard.
    host_cwd = _resolve_task_host_cwd(config, raw_task_id)
    if _is_container_backend(env_type) and _is_unusable_container_cwd(cwd, mounted_host=host_cwd):
        fallback = "/workspace" if _is_mounted_host_cwd(cwd, host_cwd) else config["cwd"]
        if cwd != fallback:
            logger.info(
                "Ignoring host/relative cwd override %r for %s backend "
                "(won't exist in sandbox). Using %r instead.",
                cwd, env_type, fallback)
        cwd = fallback
    logger.info("Creating new %s environment for task %s...", env_type, task_id[:8])
    terminal_env = _create_configured_env(
        config, env_type, image=_select_image(env_type, overrides, config), cwd=cwd,
        timeout=config["timeout"], task_id=task_id,
        host_cwd=host_cwd, overrides=overrides,
    )
    return env_type, terminal_env


def _get_file_ops(task_id: str = "default") -> ShellFileOperations:
    """Get or create ShellFileOperations for the task's terminal environment.

    Uses terminal_tool's per-task creation locks (no duplicate sandboxes).
    Subagent task_ids collapse to "default" (``_resolve_container_task_id``) so
    delegate_task children share the parent's container; RL/benchmark task_ids
    with a registered env override keep their isolation. In a hosted scope every
    task id resolves to the agent's sandbox, so these operations run there.
    """
    from tools.terminal_tool import (
        _active_environments, _env_lock, _last_activity, _start_cleanup_thread,
        _creation_locks, _creation_locks_lock, _cached_env_on_backend, _lookup_active_env,
        _planned_backends, _resolve_container_task_id, get_session_cwd, record_session_cwd)

    raw_task_id = task_id or "default"
    task_id = _resolve_container_task_id(raw_task_id)
    backends = _planned_backends(raw_task_id)

    # Fast path: cached AND built on the environment still registered for the key. The cleanup
    # thread may have killed it, and an eviction (degraded backend, sandbox image switch) drops it
    # without touching this cache, so a fresh env under the same key must not inherit the dead one.
    # An env on a backend other than the planned one is never reused (``_cached_env_on_backend``).
    # Named SSH callers share the transport, but each shell has its own PATH.
    # Keep executable lookups on a call-local wrapper around the live environment.
    shell = current_machine_shell.get()
    private_shell = shell is not None and shell.env_task == raw_task_id
    with _file_ops_lock:
        cached = None if private_shell else _file_ops_cache.get(task_id)
    if cached is not None:
        with _env_lock:
            live = _cached_env_on_backend(task_id, backends)
            if live is not None and live is cached.env:
                _last_activity[task_id] = time.time()
                return cached
            # Env was cleaned up: rescue its cwd into the session record FILL-ONLY
            # (``cached.cwd`` is the SHARED env's cwd, not this session's own).
            # Environment was cleaned up -- preserve the old cwd in the session record before invalidating
            # the stale cache entry (fixes #26211: silent file-creation failures in long-running
            # conversations). Usually a no-op: every completed command already recorded its cwd. Fill-only:
            # ``cached.cwd`` is a snapshot of the SHARED env's cwd at cache-build time, so it is not
            # attributable to this session (same class as the interrupted-command bug, #85658). Rescue a
            # session that has no record, but never overwrite a record the session wrote for itself.
            # A wrapper displaced because it runs on another backend (a local env under an ssh plan)
            # holds a directory of that backend, never one for the planned env: nothing to rescue.
            old_tag = getattr(getattr(cached, "env", None), "env_type", None)
            old_cwd = None if isinstance(old_tag, str) and old_tag not in backends else getattr(cached, "cwd", None)
            if old_cwd:
                try:
                    if get_session_cwd(raw_task_id) is None:
                        record_session_cwd(raw_task_id, old_cwd)
                except Exception:
                    pass
            with _file_ops_lock:
                _file_ops_cache.pop(task_id, None)

    with _creation_locks_lock:
        task_lock = _creation_locks.setdefault(task_id, threading.Lock())

    with task_lock:
        # Double-check: another thread may have created it while we waited.
        with _env_lock:
            terminal_env = _lookup_active_env(task_id, None, backends)
        if terminal_env is None:
            env_type, terminal_env = _create_terminal_env_for_file_ops(raw_task_id, task_id)
            with _env_lock:
                _active_environments[task_id] = terminal_env
                _last_activity[task_id] = time.time()
            _start_cleanup_thread()
            logger.info("%s environment ready for task %s", env_type, task_id[:8])

    file_ops = ShellFileOperations(terminal_env)
    if not private_shell:
        with _file_ops_lock:
            _file_ops_cache[task_id] = file_ops
    return file_ops


def clear_file_ops_cache(task_id: str | None = None):
    """Clear file-operation state for a finished task, or all tasks."""
    with _file_ops_lock:
        if task_id:
            _file_ops_cache.pop(task_id, None)
        else:
            _file_ops_cache.clear()

    with _read_tracker_lock:
        if task_id:
            _read_tracker.pop(task_id, None)
        else:
            _read_tracker.clear()

    with _patch_failure_lock:
        if task_id:
            _patch_failure_tracker.pop(task_id, None)
        else:
            _patch_failure_tracker.clear()

    if task_id:
        file_state.get_registry().forget_task(task_id)
    else:
        file_state.get_registry().clear()


_SPECIAL_FILE_KINDS = (
    (stat.S_ISFIFO, "a FIFO (named pipe)"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"))


def _special_file_kind(path) -> str | None:
    """Human name for a non-regular file type that would hang a read, else None.

    Stat-based sibling of ``_is_blocked_device``: a FIFO/socket in a workspace
    hangs like ``/dev/zero`` but has no recognizable name. Host filesystems
    only; unstattable paths return None and flow to the normal read path.
    """
    try:
        mode = os.stat(os.fspath(path)).st_mode  # follows symlinks, matching a real read
    except OSError:
        return None
    if stat.S_ISREG(mode) or stat.S_ISDIR(mode):
        return None
    return next((label for predicate, label in _SPECIAL_FILE_KINDS if predicate(mode)),
                "a special (non-regular) file")


def _read_extracted_document(path: str, _resolved, offset: int, limit: int, task_id: str,
                             tail: int | None = None) -> str | None:
    """Render an extractable document (.docx/.xlsx/.pdf/...) as paginated text.

    Returns the JSON result, a tool_error for an actionable extraction failure
    (size cap, encrypted, malformed), or ``None`` to fall through to the normal
    read path. Runs BEFORE the binary-extension guard.
    """
    from terminal_backends.hosted_scope import hosted_scope
    from tools.builtin.files.extract import (
        ANYDOC_EXTENSIONS, EXTRACTABLE_EXTENSIONS, MAX_DOCUMENT_BYTES, ExtractionError,
        extract_document_bytes, is_extractable_document)
    from tools.results import get_max_line_length
    from tools.results import is_pruned_archive, pageable_archive_text
    if hosted_scope() is not None:
        return None  # extraction parses the bytes in host temp files and host tools; the binary guard answers

    # A pruned tool result is archived byte-exact, so JSON output (or any one-line output) is a line the
    # per-line cap would cut with no way to continue: page its text, long lines wrapped at the cap.
    archived = is_pruned_archive(str(_resolved))
    wrapped, wrap_width = False, 0
    if not (archived or is_extractable_document(str(_resolved))):
        return None
    file_ops = _get_file_ops(task_id)
    if archived and (sync_manager := getattr(getattr(file_ops, "env", None), "_sync_manager", None)) is not None:
        # A file-synced sandbox gets new cache files on its next (rate-limited) sync; an archive written since
        # must be there before this read, or the model is told it expired.
        try:
            sync_manager.sync(force=True)
        except Exception:  # health: allow BLE001 -- a failed push leaves the read to report what the sandbox has
            logger.debug("Archive sync before read failed for %s", path, exc_info=True)
    # The sandbox resolves its own ``~`` and cwd: _resolved expanded them with the host's, so a sandbox
    # gets the path as the model gave it, like the ordinary read in read_file_tool.
    byte_path = str(_resolved) if _file_ops_uses_host_paths(file_ops) else path
    try:
        binary = file_ops.read_file_bytes(byte_path, max_bytes=MAX_DOCUMENT_BYTES)
        if binary.error or binary.base64_content is None:
            raise ExtractionError(binary.error or "Document bytes unavailable")
        document_bytes = base64.b64decode(binary.base64_content, validate=True)
        if archived:
            # Each wrapped line, gutter included, must also fit the read budget: a line the budget cuts
            # mid-way advances next_offset past its remainder.
            wrap_width = max(1, min(get_max_line_length(), _get_max_read_chars() - _ARCHIVE_GUTTER_CHARS))
            extracted_text, wrapped = pageable_archive_text(
                document_bytes.decode("utf-8", errors="replace"), str(_resolved), wrap_width)
        else:
            extracted_text = extract_document_bytes(document_bytes, str(_resolved))
    except (ExtractionError, ValueError, binascii.Error) as exc:
        logger.debug("document extraction failed for %s", path, exc_info=True)
        # Binary formats surface the specific failure (fallthrough would only
        # give a generic binary error); .ipynb and byte-transport errors fall through.
        _doc_ext = _resolved.suffix.lower()
        _binary_doc = _doc_ext in ANYDOC_EXTENSIONS or (
            _doc_ext in EXTRACTABLE_EXTENSIONS and _doc_ext != ".ipynb")
        if (_binary_doc and isinstance(exc, ExtractionError)
                and not str(exc).startswith("Unsupported document type")):
            return tool_error(
                f"Cannot read '{path}' ({_doc_ext}): document "
                f"extraction failed — {exc}. Use terminal utilities "
                "to inspect or convert the file.")
        return None

    # Redact full extracted text BEFORE sizing/offloading so spillover files never persist secrets.
    unredacted_full = extracted_text
    extracted_text = redact_sensitive_text(
        unredacted_full, file_read=True,
        secret_file=_is_secret_file_arg(str(_resolved)))
    redacted = extracted_text != unredacted_full

    lines = extracted_text.splitlines()
    total_lines = len(lines)
    offset = tail_start(total_lines, tail, offset)
    end_line = offset + limit - 1
    # A blank final row is part of the page, not a string terminator.
    numbered, truncated_lines = ShellFileOperations._number_lines(lines[offset - 1:end_line], offset)
    result_dict = {
        "content": numbered,
        "total_lines": total_lines,
        "file_size": binary.file_size,
        "truncated": total_lines > end_line,
        "extracted_document": True}
    if truncated_lines:  # clipped rows are not recoverable by paging; say so like the plain read path
        result_dict["truncated_lines"] = True
    if wrapped:  # the archive file itself is byte-exact; only this view splits its long lines
        result_dict["long_lines_wrapped_at"] = wrap_width
    if result_dict["truncated"]:
        result_dict["next_offset"] = end_line + 1
        result_dict["hint"] = (
            f"Use offset={end_line + 1} to continue reading "
            f"(showing {offset}-{min(end_line, total_lines)} of {total_lines} lines)")
    resolved_str = str(_resolved)
    max_wire_bytes = _get_max_read_chars()
    if not is_programmatic_read() and _json_wire_bytes(result_dict) > max_wire_bytes:
        raw_doc_content = result_dict["content"] or ""
        if _ARCHIVE_PATH_RE.search(resolved_str) or max_wire_bytes <= _READ_OFFLOAD_PREVIEW_BYTES:
            _apply_wire_byte_budget(result_dict, raw_doc_content, offset, total_lines, max_wire_bytes)
        else:
            spill_path = _spill_redacted_read_text(
                resolved_str, binary.file_size, extracted_text, file_ops=file_ops)
            if spill_path is None:
                _apply_wire_byte_budget(result_dict, raw_doc_content, offset, total_lines, max_wire_bytes)
            else:
                _apply_read_offload(
                    result_dict, raw_doc_content, offset, total_lines, spill_path,
                    max_wire_bytes=max_wire_bytes)
    result_dict.update(cell_read_fields(result_dict["content"], is_programmatic_read(),
                                        offset=offset, limit=limit, total_lines=total_lines))
    if (offset == 1 and not result_dict["truncated"] and not redacted
            and not truncated_lines and not result_dict.get("truncated_lines")):
        # SQLite gets UNKNOWN: hashing opens and closes a descriptor, which drops this
        # process's own locks on a database it has open (#162877).
        _invalidate_dedup_for_path(resolved_str, task_id)
        # A sandbox path names no file of this host, so it gets UNKNOWN too, like the plain read.
        if is_sqlite_database(resolved_str) or not _file_ops_uses_host_paths(file_ops):
            version = file_state.UNKNOWN
        else:
            snap = _file_version(resolved_str)
            version = file_state.version_from_snapshot(snap) if snap is not None else file_state.UNKNOWN
        file_state.get_ledger().saw(task_id, resolved_str, version, complete=True)
    return json.dumps(result_dict, ensure_ascii=False)


def _dedup_stub_or_block(
    task_data: dict,
    dedup_key: tuple,
    path: str,
    *,
    covered: tuple[int, int] | None = None,
    total_lines: int | None = None,
) -> str:
    """Return the "unchanged" stub for a repeated/covered read, escalating to a
    hard BLOCK on the 2nd repeat so weak tool-followers don't loop forever."""
    with _read_tracker_lock:
        hits = task_data["dedup_hits"].get(dedup_key, 0) + 1
        task_data["dedup_hits"][dedup_key] = hits
        _cap_read_tracker_data(task_data)

    partial_next = (
        covered[1] + 1
        if (covered is not None and isinstance(total_lines, int) and covered[1] < total_lines)
        else None
    )
    if hits >= 2:
        if partial_next is not None and covered is not None:
            return tool_error(
                f"BLOCKED: You have called read_file on lines {covered[0]}-{covered[1]} "
                f"(already covered by an earlier read of lines {covered[0]}-{covered[1]} of "
                f"{total_lines}) {hits + 1} times and the file has NOT changed. STOP "
                f"re-reading those lines — continue with offset={partial_next} to read "
                "the rest, or use the content you already have.",
                path=path,
                already_read=hits + 1,
                next_offset=partial_next,
                covered_lines=[covered[0], covered[1]],
                **{GUARDRAIL_REFUSAL_KEY: True})
        return tool_error(
            f"BLOCKED: You have called read_file on this "
            f"exact region {hits + 1} times and the file "
            "has NOT changed. STOP calling read_file for "
            "this path — the content from your earlier "
            "read_file result in this conversation is "
            "still current. Proceed with your task using "
            "the information you already have.",
            path=path,
            already_read=hits + 1,
            # A REFUSAL the harness chose, not a failure the tool hit: without the
            # marker the failure classifiers count the block and a repeated read
            # escalates to `repeated_exact_failure_steer` over calls that never failed.
            **{GUARDRAIL_REFUSAL_KEY: True})

    payload: dict[str, Any] = {
        "status": "unchanged",
        "message": _READ_DEDUP_STATUS_MESSAGE,
        "path": path,
        "dedup": True,
        "content_returned": False,
    }
    if partial_next is not None and covered is not None:
        payload["covered_lines"] = [covered[0], covered[1]]
        payload["next_offset"] = partial_next
        payload["message"] = (
            f"Lines {covered[0]}-{covered[1]} of {total_lines} are already in "
            f"this conversation and unchanged. Use offset={partial_next} to "
            "continue reading, or rely on the content you already have."
        )
    return json.dumps(payload, ensure_ascii=False)


def _record_successful_read(task_data: dict, task_id: str, path: str, resolved_str: str,
                            offset: int, limit: int, dedup_key: tuple, *, partial: bool,
                            redacted: bool = False, end_line: int | None = None,
                            total_lines=None, version_before=None, snapshot=None,
                            uses_host: bool = True, content: str | None = None,
                            inline_chars: int = 0,
                            skip_gen_coverage: bool = False,
                            offload_anchor: tuple[int, int] | None = None) -> tuple[int, int]:
    """Bookkeeping after a real (non-stub) read; returns ``(consecutive_count, cumulative_inline_wire_bytes)``."""
    ledger = file_state.get_ledger()
    snap = (snapshot or _file_version(resolved_str)) if (uses_host and version_before is not None) else None
    stable = snap is not None and snap[:-1] == version_before == _file_metadata(resolved_str)
    ledger_version = file_state.version_from_snapshot(snap) if snap is not None else file_state.UNKNOWN
    complete = False
    cum_chars = 0
    with _read_tracker_lock:
        count, dedup = _note_read_served(task_data, dedup_key, path, offset, limit, content)
        task_data["read_history"].add((path, offset, limit))
        if stable and snap is not None and count < 4:
            dedup[dedup_key] = version_before
            complete = ledger.has_complete_view(task_id, resolved_str, ledger_version)
            if not complete:
                complete = not partial
                if partial and end_line is not None:
                    complete, redacted = _note_read_coverage(
                        task_data, resolved_str, snap, offset, end_line, total_lines, redacted)
                complete = complete and not redacted
        elif not uses_host:
            complete = not partial and not redacted
        if (not is_programmatic_read() and not is_background_review()
                and uses_host and version_before is not None and stable and count < 4):
            if not skip_gen_coverage and end_line is not None and end_line >= offset:
                cum_chars = _note_gen_coverage(
                    task_data, resolved_str, version_before, offset, end_line,
                    inline_chars, total_lines=total_lines if isinstance(total_lines, int) else None)
            elif offload_anchor is not None:
                entry = (task_data.get("gen_coverage") or {}).get(resolved_str)
                if entry is not None and entry[0] == version_before:
                    cum_chars = int(entry[2])
                if isinstance(total_lines, int) and total_lines >= 0:
                    task_data.setdefault("gen_total_lines", {})[resolved_str] = total_lines
            if offload_anchor is not None:
                task_data.setdefault("offload_anchors", {})[(resolved_str, offset)] = (
                    version_before, offload_anchor[0], offload_anchor[1])
        if not stable or count >= 4:
            task_data["dedup"].pop(dedup_key, None)
            task_data["dedup_generation_reads"].discard(dedup_key)
        _cap_read_tracker_data(task_data)

    if ledger_version != file_state.UNKNOWN or not uses_host:
        ledger.saw(task_id, resolved_str, ledger_version, complete=complete)

    if complete and uses_host:
        try:
            from tools.skill_manager_guards import mark_background_review_skill_read
            mark_background_review_skill_read(Path(resolved_str))
        except Exception:
            logger.debug("background-review read-mark failed", exc_info=True)
    return count, cum_chars


def _read_device_base(path: str, task_id: str) -> tuple[Path | PurePosixPath | None, bool]:
    """The base the device check anchors a relative read on, and whether the read is unanchored. In a hosted scope
    with no known sandbox cwd the relative path is the sandbox's to anchor, sent as written (as search does)."""
    try:
        return (None if Path(path).expanduser().is_absolute() else _resolve_base_dir(task_id)), False
    except ValueError:
        from terminal_backends.hosted_scope import hosted_scope
        if hosted_scope() is None:
            raise
        return None, True


def _denied_or_directory_listing(resolved, task_id: str) -> str | None:
    """The denylist refusal for a read, else a host directory's listing (``ls -la``), else None.
    The denylist runs first so a protected directory is never listed."""
    block_error = get_read_block_error(str(resolved))
    if block_error:
        return tool_error(block_error)
    if _file_ops_uses_host_paths(_get_file_ops(task_id)) and os.path.isdir(resolved):
        cell = is_programmatic_read()  # a cell gets every entry; the model's table keeps to the read budget
        listing = directory_listing(str(resolved), structured=cell, max_chars=None if cell else _get_max_read_chars())
        return json.dumps(listing, ensure_ascii=False)
    return None


def _read_page(file_ops, resolved, path, task_id, offset, limit, tail):
    """Resolve a tail before dedup; defer an ordinary page until we know it isn't cached."""
    host = _file_ops_uses_host_paths(file_ops)
    source = resolved if host else path
    before = _file_metadata(resolved) if host else None
    result = None
    if tail is not None:
        offset, result = file_ops.read_tail(source, tail, limit)
    key = (resolved, offset, limit)
    data, cached, served = _dedup_lookup(task_id, key)
    # A review fork shares its parent's task ID but needs its own read (#95976).
    if (served and cached is not None and before == cached and not is_background_review()
            and (tail is None or _file_metadata(resolved) == before)):
        return offset, None, before, data, key
    if result is None:
        result = file_ops.read_file(source, offset, limit)
    return offset, result, before, data, key


def read_file_tool(path: str, offset: int = 1, limit: int = DEFAULT_READ_LIMIT, task_id: str = "default") -> str:
    """Read a file with pagination and line numbers.

    Guard order: NT/device-namespace prefix (raw string, no resolution) →
    device-path blocklist (no I/O) → stat-based special-file guard (host only)
    → Hermes internal denylist → document extraction → binary-extension guard
    → negative-result cache → dedup stub → real read.
    """
    try:
        raw_offset = offset
        offset, limit = normalize_read_pagination(offset, limit)
        tail, limit = tail_request(raw_offset, limit)

        # On the RAW model-supplied string, before any expanduser()/resolve():
        # on Windows resolving \??\UNC\host\share already sends SMB auth (NTLM
        # leak); on POSIX the task-base join would anchor the prefix as a
        # relative segment and hide it from every resolved-path check below.
        nt_err = get_nt_namespace_error(path, verb="Read")
        if nt_err:
            return tool_error(nt_err)
        path = _hosted_tilde(path, task_id)  # a hosted read sends the path as given: ``~`` is the sandbox's home

        device_base, unanchored = _read_device_base(path, task_id)
        if _is_blocked_device(path, base_dir=device_base):
            return tool_error(
                f"Cannot read '{path}': this is a device file that would "
                "block or produce infinite output.")

        _resolved = PurePosixPath(path) if unanchored else _resolve_path_for_task(path, task_id)

        # A read on a FIFO/socket blocks until the exec timeout: a self-shipped DoS.
        if _file_ops_uses_host_paths(_get_file_ops(task_id)):
            kind = _special_file_kind(_resolved)
            if kind is not None:
                return json.dumps({
                    "success": False,
                    "note": (
                        f"'{path}' is {kind}, not a regular file — reading "
                        "it would block indefinitely, so no read was "
                        "attempted. Use terminal utilities if you need to "
                        "interact with it.")})

        # Hermes internal denylist (prompt injection via catalog metadata,
        # credential stores). Runs BEFORE document extraction so a
        # protected SQLite store (state.db) cannot be read through the extractor. Pass the RESOLVED path: the denylist's own
        # resolve() uses the process cwd and would miss a relative "auth.json".
        refused_or_listed = _denied_or_directory_listing(_resolved, task_id)
        if refused_or_listed is not None:
            return refused_or_listed

        extracted = _read_extracted_document(path, _resolved, offset, limit, task_id, tail=tail)
        if extracted is not None:
            return extracted

        # The extension is a claim, so this message names only the extension;
        # the content-sniffing path names the actual magic-byte type.
        if has_binary_extension(str(_resolved)):
            return tool_error(
                f"Cannot read binary file '{path}' ({_resolved.suffix.lower()}). "
                "Use vision_analyze for images, or terminal to inspect binary files.")

        resolved_str = str(_resolved)
        cached_not_found = _check_not_found_cache("read", resolved_str, task_id)
        if cached_not_found is not None:
            return cached_not_found
        file_ops = _get_file_ops(task_id)
        # ``_read_page`` resolves a tail and answers an identical repeat of a served page on an
        # unchanged file with a stub; a review fork shares its parent's task_id and needs a real
        # read (#95976). Offload-anchor and generation-coverage repeats are still a stub.
        uses_host = _file_ops_uses_host_paths(file_ops)
        offset, result, version_before, task_data, dedup_key = _read_page(
            file_ops, resolved_str, path, task_id, offset, limit, tail)
        # Coverage is keyed on the metadata sampled before the read; a file that changed since
        # then may hold lines the recorded ranges never served, so only a stable read may dedup.
        stable_read = (uses_host and version_before is not None
                       and _file_metadata(resolved_str) == version_before)
        dedup_response = (_check_read_dedup_precheck(
            task_data, path, resolved_str, offset, limit, version_before) if stable_read else None)
        if dedup_response is not None:
            return dedup_response
        if result is None:
            # Identical repeat: name the range the model already holds, like every other stub.
            cov_info = _covering_range_for_line(task_data, resolved_str, version_before, offset)
            covered, known_total = cov_info if cov_info is not None else (None, None)
            return _dedup_stub_or_block(task_data, dedup_key, path, covered=covered, total_lines=known_total)
        result_dict = result.to_dict()

        # Failed reads cannot establish whole-file knowledge.
        _err = result_dict.get("error") or ""
        if isinstance(_err, str) and _err.startswith("File not found:"):
            from tools.results import expired_archive_fields
            result_dict.update(expired_archive_fields(path))
            _record_not_found("read", resolved_str, task_id, json.dumps(result_dict, ensure_ascii=False))
        if _err or result_dict.get("is_binary"):
            return json.dumps(result_dict, ensure_ascii=False)

        total_lines = result_dict.get("total_lines")
        post_dedup = (_check_post_read_gen_coverage(
            task_data, path, resolved_str, offset, limit, version_before, total_lines)
            if stable_read else None)
        if post_dedup is not None:
            return post_dedup

        # Redact BEFORE the size/offload check so previews never expose secrets.
        redacted = False
        if result.content:
            unredacted = result.content
            result.content = redact_sensitive_text(
                unredacted, file_read=True, secret_file=_is_secret_file_arg(resolved_str))
            redacted = result.content != unredacted
            result_dict["content"] = result.content
        result_dict.update(cell_read_fields(result.content, is_programmatic_read(),
                                           offset=offset, limit=limit, total_lines=result.total_lines))

        raw_content = result.content or ""
        file_size = result_dict.get("file_size", 0)
        offload_target = resolved_str if (uses_host and hosted_scope() is None) else path
        max_wire_bytes = _get_max_read_chars()

        # Attach metadata (_hint / _warning) BEFORE final wire-byte enforcement so
        # serialized JSON never exceeds max_wire_bytes.
        if raw_content:
            conflicts = count_conflict_blocks(raw_content)
            if conflicts:
                result_dict["conflict_blocks"] = conflicts
                result_dict["_hint"] = (
                    f"{conflicts} unresolved git merge-conflict block(s) (<<<<<<< / ======= / >>>>>>>) in this "
                    "range. Resolve them (keep one side or combine, delete the markers) before editing around them.")

        if (file_size and file_size > _LARGE_FILE_HINT_BYTES
                and limit > 200 and (result_dict.get("truncated") or _json_wire_bytes(result_dict) > max_wire_bytes)):
            result_dict.setdefault("_hint", (
                f"This file is large ({file_size:,} bytes). "
                "Consider reading only the section you need with offset and limit "
                "to keep context usage efficient."))

        result.content, head_lines_kept = _apply_read_size_policy(
            result_dict, raw_content, offset, limit,
            result_dict.get("total_lines", "unknown"), resolved_str, offload_target,
            max_wire_bytes=max_wire_bytes)
        result_dict.update(cell_read_fields(result.content, is_programmatic_read(),
                                            offset=offset, limit=limit, total_lines=result.total_lines))

        # The consecutive count depends on the served text, so predict it once the page is final.
        est_count, prev_cum_bytes = _peek_read_warning_state(
            task_data, path, resolved_str, offset, limit, version_before, uses_host, result.content)
        if est_count == 3:
            result_dict["_warning"] = _consecutive_read_warning(3)
            if _json_wire_bytes(result_dict) > max_wire_bytes:
                # Keep the loop warning: give it room instead of letting the final cap drop it.
                result.content, head_lines_kept = _apply_read_size_policy(
                    result_dict, raw_content, offset, limit,
                    result_dict.get("total_lines", "unknown"), resolved_str, offload_target,
                    max_wire_bytes=max_wire_bytes)
                result_dict.update(cell_read_fields(
                    result.content, is_programmatic_read(),
                    offset=offset, limit=limit, total_lines=result.total_lines))

        est_wire = _json_wire_bytes(result_dict)
        if (not is_programmatic_read() and not is_background_review()
                and uses_host and version_before is not None
                and "_warning" not in result_dict
                and prev_cum_bytes + est_wire > _READ_BINGE_WARN_BYTES):
            result_dict["_warning"] = _binge_read_warning(prev_cum_bytes + est_wire)
            if _json_wire_bytes(result_dict) > max_wire_bytes:
                if result_dict.get("truncated_by") == "offload":
                    result.content, head_lines_kept = _apply_read_size_policy(
                        result_dict, raw_content, offset, limit,
                        result_dict.get("total_lines", "unknown"), resolved_str, offload_target,
                        max_wire_bytes=max_wire_bytes)
                    est_wire = _json_wire_bytes(result_dict)
                    if prev_cum_bytes + est_wire <= _READ_BINGE_WARN_BYTES:
                        result_dict.pop("_warning", None)
                    else:
                        result_dict["_warning"] = _binge_read_warning(prev_cum_bytes + est_wire)
                        if _json_wire_bytes(result_dict) > max_wire_bytes:
                            result_dict.pop("_warning", None)
                else:
                    # Non-offloaded inline page already fits <= max_wire_bytes: defer advisory
                    # binge _warning to the next read instead of silently offloading valid lines.
                    result_dict.pop("_warning", None)

        if result_dict.get("truncated_by") in ("bytes", "offload"):
            end_line = result_dict["next_offset"] - 1 if "next_offset" in result_dict else total_lines
        else:
            end_line = offset + limit - 1
            if isinstance(total_lines, int) and total_lines > 0:
                end_line = min(end_line, total_lines)
        mid_line_clamped = bool(result_dict.get("truncated_lines"))
        offload_anchor = (
            (int(result_dict["next_offset"]), head_lines_kept)
            if (result_dict.get("truncated_by") == "offload" and "next_offset" in result_dict
                and head_lines_kept is not None)
            else None
        )
        inline_wire_bytes = _json_wire_bytes(result_dict)
        count, cum_chars = _record_successful_read(
            task_data, task_id, path, resolved_str, offset, limit,
            dedup_key, partial=(offset > 1) or bool(result_dict.get("truncated")),
            redacted=redacted or mid_line_clamped,
            end_line=end_line, total_lines=total_lines,
            version_before=version_before,
            snapshot=getattr(result, "_snapshot", None),
            uses_host=uses_host,
            inline_chars=inline_wire_bytes,
            content=result.content,
            skip_gen_coverage=mid_line_clamped,
            offload_anchor=offload_anchor)
        return _apply_read_warnings(
            result_dict, path, count, cum_chars, max_wire_bytes=max_wire_bytes)
    except Exception as e:
        return tool_error(str(e))


# ── Shared write/patch plumbing ──────────────────────────────────────────

def _resolve_or_none(filepath: str, task_id: str, *, entry: bool = False) -> str | None:
    """Task-resolved path string, or None when resolution fails for any reason.
    ``entry``: keep a symlink in the last component (``_resolve_entry_for_task``)."""
    try:
        return str((_resolve_entry_for_task if entry else _resolve_path_for_task)(filepath, task_id))
    except Exception:
        return None


def _write_precheck_error(paths: list[str], content_paths: list[str], task_id: str,
                          cross_profile: bool) -> str | None:
    """Run the shared write/patch guards in order; return the first error string.

    Order matters: hard denies (sensitive path, mirror) and the corruption
    guard run before anything that could prompt the user, and ONE approval
    prompt covers every path of a multi-file patch.
    """
    for p in paths:
        err = _check_sensitive_path(p, task_id) or (
            None if cross_profile else _check_cross_profile_path(p, task_id))
        if err:
            return err
    for p in content_paths:
        err = _check_binary_document_write(p, task_id)
        if err:
            return err
    return (_check_protected_instruction_write(paths, task_id)
            or _check_approval_required_write(paths, task_id))


def _edit_warnings(
    paths: list[str],
    path_to_resolved: dict,
    task_id: str,
    *,
    current_versions: dict[str, file_state.Version | None] | None = None,
) -> list[str]:
    """One pre-edit warning per path: ledger staleness (respecting kill switch) > workspace divergence."""
    warnings: list[str] = []
    ledger = file_state.get_ledger()
    disabled = file_state.guard_disabled()
    for p in paths:
        r = path_to_resolved.get(p)
        w: str | None = None
        if r and not disabled:
            if current_versions is not None:
                verdict = ledger.decide(task_id, r, current_versions.get(r), whole_file=False)
                w = verdict[1] if verdict is not None else None
            else:
                w = file_state.check_stale(task_id, r)
        if not w and r:
            w = _path_resolution_warning(p, Path(r), task_id)
        if w:
            warnings.append(w)
    return warnings


def _record_patch_ledger_writes(
    task_id: str,
    known_sha: dict[str, str],
    writes,
    path_to_resolved: dict,
    file_ops,
) -> set[str]:
    """Record post-patch versions in the ledger, carrying full views when pre-patch bytes were vouched."""
    ledger = file_state.get_ledger()
    lookup = {raw: r for raw, r in path_to_resolved.items() if r}
    lookup.update({r: r for r in lookup.values()})
    known: dict[str, str | None] = dict(known_sha)
    written: dict[str, str | None] = {}
    for path, read_sha, written_sha in writes:
        resolved = lookup.get(path)
        if resolved is None:
            continue
        vouched = read_sha == "" or (read_sha is not None and read_sha == known.get(resolved))
        known[resolved] = written_sha if vouched else None
        written[resolved] = written_sha
    handled: set[str] = set()
    for resolved, written_sha in written.items():
        if written_sha is None:
            continue
        handled.add(resolved)
        after_ver = _current_version_for_ops(resolved, file_ops, expected_sha256=written_sha)
        if after_ver is None:
            ledger.invalidate(task_id, resolved)
            continue
        if known[resolved] is not None:
            ledger.wrote(task_id, resolved, after_ver)
        else:
            ledger.note_blind_patch(task_id, resolved, after_ver)
    return handled


def _note_edited(
    task_id: str,
    paths: list[str],
    path_to_resolved: dict,
    session_id: str | None,
    *,
    file_ops=None,
    expected_sha256_by_resolved: dict[str, str | None] | None = None,
    already_recorded: set[str] | None = None,
) -> None:
    """Post-success bookkeeping: verification-stale marker, dedup invalidation, and ledger writes."""
    _mark_verification_stale(task_id, [path_to_resolved.get(p) or p for p in paths], session_id=session_id)
    ledger = file_state.get_ledger()
    skip = already_recorded or set()
    for p in paths:
        _invalidate_dedup_for_path(p, task_id)
        resolved = path_to_resolved.get(p)
        if not resolved or resolved in skip:
            continue
        expected_sha = (expected_sha256_by_resolved or {}).get(resolved)
        after_ver = _current_version_for_ops(resolved, file_ops, expected_sha256=expected_sha)
        if after_ver is not None:
            ledger.wrote(task_id, resolved, after_ver)
        elif expected_sha is not None:
            ledger.invalidate(task_id, resolved)


# Whole-file rewrite hint: an overwrite of an existing file this large whose new content keeps at least
# this fraction of the old lines is a patch written the expensive way. In one 1,393-agent run 661 such
# rewrites of >20k-char files cost ~25M output chars (~$155) where `patch` averaged 1.3k chars/call.
_REWRITE_HINT_MIN_CHARS = 20_000
_REWRITE_HINT_MIN_UNCHANGED = 0.80


# Above this the line diff is skipped: SequenceMatcher on pathological repeated-line files is
# quadratic (a 460 KB same-line file took ~22 s under the write lock).
_REWRITE_HINT_MAX_CHARS = 400_000


def _whole_file_rewrite_hint(task_id: str, resolved: str | None, new_content: str) -> str | None:
    """Return a hint when ``new_content`` mostly re-sends what is already at ``resolved``.

    Reads the OLD content through the task's own file ops (``read_file_raw``, the sandbox/remote
    backend the write targets), never the host path: on a remote backend the host file is a
    different file, and a host FIFO at that path would block the write lock forever. Bounded size
    and a line multiset comparison (linear) instead of a sequence diff (quadratic on repeated lines)."""
    if not resolved or not (_REWRITE_HINT_MIN_CHARS <= len(new_content) <= _REWRITE_HINT_MAX_CHARS):
        return None
    try:
        result = _get_file_ops(task_id).read_file_raw(resolved)
        old = getattr(result, "content", None)
        if getattr(result, "error", None) or not isinstance(old, str):
            return None
    except Exception:
        return None
    if not (_REWRITE_HINT_MIN_CHARS <= len(old) <= _REWRITE_HINT_MAX_CHARS):
        return None
    old_lines, new_lines = old.splitlines(), new_content.splitlines()
    if not old_lines:
        return None
    from collections import Counter
    unchanged = sum((Counter(old_lines) & Counter(new_lines)).values())
    ratio = unchanged / max(len(old_lines), len(new_lines))
    if ratio < _REWRITE_HINT_MIN_UNCHANGED:
        return None
    changed = max(len(old_lines), len(new_lines)) - unchanged
    return (
        f"{unchanged:,} of {len(new_lines):,} lines were already on disk ({ratio:.0%} unchanged); ~{changed:,} "
        f"line(s) actually changed. Re-sending a {len(new_content):,}-char file costs output tokens for every "
        "unchanged line; for edits like this use patch (old_string/new_string), which sends only the changed region."
    )


def write_file_tool(path: str, content: str, task_id: str = "default",
                    cross_profile: bool = False,
                    session_id: str | None = None) -> str:
    """Write content to a file.

    ``cross_profile`` bypasses the sandbox-mirror lost-write guards only
    (unadvertised in the schema; the mirror rejection error teaches it — the
    cross-PROFILE guard it was named for no longer exists).
    """
    # write_file checks the binary-document guard before the mirror guard.
    err = (_check_sensitive_path(path, task_id)
           or _check_binary_document_write(path, task_id)
           or _check_protected_instruction_write([path], task_id)
           or _check_approval_required_write([path], task_id)
           or (None if cross_profile else _check_cross_profile_path(path, task_id)))
    if not err and _is_internal_file_tool_content(content):
        err = ("Refusing to write internal read_file display text as file content. "
               "Strip read_file line-number prefixes or reconstruct the intended "
               "file contents before writing.")
    if err:
        return tool_error(err)
    try:
        # Resolution failure falls back to the legacy unlocked path (the write
        # still proceeds; the per-task staleness check still runs).
        _resolved = _resolve_or_none(path, task_id)
        path_to_resolved = {path: _resolved}
        with ExitStack() as _lock:
            if _resolved:
                _lock.enter_context(file_state.lock_path(_resolved))
            file_ops = _get_file_ops(task_id)
            current_ver = _current_version_for_ops(_resolved, file_ops)
            blocker = _stale_overwrite_blocker(path, _resolved, task_id, current_version=current_ver)
            if blocker:
                return json.dumps(_stale_write_refusal(path, blocker, _resolved), ensure_ascii=False)
            warnings = _edit_warnings(
                [path],
                path_to_resolved,
                task_id,
                current_versions={_resolved: current_ver} if _resolved else None,
            )
            rewrite_hint = _whole_file_rewrite_hint(task_id, _resolved, content)
            result = file_ops.write_file(_resolved or path, content)
            result_dict = result.to_dict()
            if warnings:
                result_dict["_warning"] = warnings[0]
            if rewrite_hint and not result_dict.get("error"):
                result_dict["hint"] = rewrite_hint
            if _resolved:
                result_dict["resolved_path"] = _resolved
            if result_dict.get("error"):
                _invalidate_dedup_for_path(path, task_id)
                if _resolved:
                    file_state.get_ledger().invalidate(task_id, _resolved)
            else:
                if _resolved:
                    result_dict["files_modified"] = [_resolved]
                _note_edited(
                    task_id,
                    [path],
                    path_to_resolved,
                    session_id,
                    file_ops=file_ops,
                    expected_sha256_by_resolved=(
                        {_resolved: getattr(result, "_content_sha256", None)} if _resolved else None
                    ),
                )
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        if _is_expected_write_exception(e):
            logger.debug("write_file expected denial: %s: %s", type(e).__name__, e)
        else:
            logger.error("write_file error: %s: %s", type(e).__name__, e, exc_info=True)
        return tool_error(str(e))


def _collect_v4a_header_paths(patch: str) -> tuple[list[str], list[str], list[str]] | str:
    """Extract every path named in V4A headers, rejecting ``..`` traversal.

    Returns ``(all_paths, content_write_paths, entry_paths)`` or a tool_error
    string. Header paths come from patch CONTENT (more attacker-influenceable
    than ``path=``, which keeps its legitimate ``..`` use). Move headers check
    BOTH endpoints; only Update/Add write text and feed the binary-document
    guard; Delete and Move act on the directory entry (``entry_paths``).
    """
    from utils.path_safety import has_traversal_component

    headers = [(m.group(3), m.group(2) in ("Update", "Add")) for m in _V4A_SINGLE_HEADER_RE.finditer(patch)]
    headers += [(g, False) for m in _V4A_MOVE_HEADER_RE.finditer(patch) for g in (m.group(2), m.group(3))]
    paths: list[str] = []
    content_paths: list[str] = []
    entry_paths: list[str] = []
    for raw, writes_text in headers:
        v4a_path = raw.strip()
        if has_traversal_component(v4a_path):
            return tool_error(
                f"V4A patch header contains '..' traversal: {v4a_path!r}. "
                "Use the agent's cwd-relative path (no '..') or an absolute "
                "path in '*** Update File:' / '*** Add File:' / "
                "'*** Delete File:' / '*** Move File:' headers.")
        paths.append(v4a_path)
        (content_paths if writes_text else entry_paths).append(v4a_path)
    return paths, content_paths, entry_paths


def patch_tool(mode: str | None = None, path: str | None = None, old_string: str | None = None,
               new_string: str | None = None, replace_all: bool = False, patch: str | None = None,
               task_id: str = "default", cross_profile: bool = False,
               session_id: str | None = None) -> str:
    """Patch files with a find-and-replace or a V4A patch, told apart by the arguments
    (``patch_shape``).

    ``mode`` and ``cross_profile`` are unadvertised: ``mode`` only breaks a tie when a call
    carries both shapes, and ``cross_profile`` has ``write_file``'s semantics (mirror-guard
    bypass only).
    """
    shape = patch_shape({"mode": mode, "path": path, "old_string": old_string, "patch": patch})
    if shape is None:
        return tool_error(PATCH_SHAPE_ERROR)
    _paths_to_check = [path] if path else []
    _content_write_paths = list(_paths_to_check)
    _entry_paths: list[str] = []
    if shape is PatchShape.V4A:
        if patch is None:
            return tool_error(PATCH_SHAPE_ERROR)
        collected = _collect_v4a_header_paths(patch)
        if isinstance(collected, str):
            return collected
        _paths_to_check += collected[0]
        _content_write_paths += collected[1]
        _entry_paths = collected[2]
    precheck_err = _write_precheck_error(_paths_to_check, _content_write_paths, task_id, cross_profile)
    if precheck_err:
        return tool_error(precheck_err)
    try:
        # Lock paths in sorted, deduplicated order so concurrent callers with
        # overlapping multi-file patches can't deadlock (every caller locks in
        # the same order). An unresolvable path is simply not locked.
        _path_to_resolved: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id) for _p in _paths_to_check}
        _path_to_entry: dict[str, Optional[str]] = {_p: _resolve_or_none(_p, task_id, entry=True) for _p in _entry_paths}
        with ExitStack() as _locks:
            for _r in sorted({_r for _r in (*_path_to_resolved.values(), *_path_to_entry.values()) if _r}):
                _locks.enter_context(file_state.lock_path(_r))
            file_ops = _get_file_ops(task_id)
            _current_versions = {
                _r: _current_version_for_ops(_r, file_ops)
                for _r in {r for r in _path_to_resolved.values() if r}
            }
            stale_warnings = _edit_warnings(
                _paths_to_check, _path_to_resolved, task_id, current_versions=_current_versions
            )
            _known = file_state.get_ledger().known_sha256(task_id, _current_versions)

            if shape is PatchShape.REPLACE:
                if not path:
                    return tool_error("path required")
                if old_string is None or new_string is None:
                    return tool_error("old_string and new_string required")
                _replace_target = _path_to_resolved.get(path) or path
                result = file_ops.patch_replace(_replace_target, old_string, new_string, replace_all)
            else:
                if patch is None:
                    return tool_error(PATCH_SHAPE_ERROR)
                result = file_ops.patch_v4a(
                    _rewrite_v4a_patch_paths_for_host(patch, _path_to_resolved, _path_to_entry, file_ops, task_id))

            result_dict = result.to_dict()
            if stale_warnings:
                result_dict["_warning"] = " | ".join(stale_warnings)
            if not result_dict.get("error"):
                _resolved_modified = [_path_to_entry.get(_p) or _path_to_resolved.get(_p) or _p
                                      for _p in _paths_to_check]
                result_dict["files_modified"] = _resolved_modified
                if len(_resolved_modified) == 1:
                    result_dict["resolved_path"] = _resolved_modified[0]
                _recorded = _record_patch_ledger_writes(
                    task_id, _known, getattr(result, "_writes", ()), _path_to_resolved, file_ops
                )
                _note_edited(
                    task_id,
                    _paths_to_check,
                    _path_to_resolved,
                    session_id,
                    file_ops=file_ops,
                    already_recorded=_recorded,
                )
                _reset_patch_failures(task_id, [_r for _r in _path_to_resolved.values() if _r])
        # old_string-not-found hint. Failure escalation is tracked for
        # find-and-replace only (V4A misses are rare); the generic hint is suppressed when
        # patch_replace already attached a richer "Did you mean?" snippet.
        if result_dict.get("error") and "Could not find" in str(result_dict["error"]):
            failure_count = 0
            if shape is PatchShape.REPLACE and path:
                failure_count = _record_patch_failure(task_id, _path_to_resolved.get(path) or path)
            if failure_count >= 3:
                result_dict["_hint"] = (
                    f"This is failure #{failure_count} patching {path!r}. "
                    "Stop retrying with variations of the same old_string. "
                    "Either: (1) re-read the file fresh to verify current "
                    "content, (2) use a longer / more unique old_string with "
                    "surrounding context lines, or (3) re-read the file in "
                    "full, then use write_file to replace it if the targeted "
                    "region is hard to anchor.")
            elif "Did you mean one of these sections?" not in str(result_dict["error"]):
                result_dict["_hint"] = (
                    "old_string not found. Use read_file to verify the current "
                    "content, or search_files to locate the text.")
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        return tool_error(str(e))


def search_tool(pattern: str, target: str = "content", path: str = ".",
                file_glob: str | None = None, limit: int = 50, offset: int = 0,
                output_mode: str = "content", context: int = 0,
                order: str = "discovery",
                task_id: str = "default") -> str:
    """Search for content or files."""
    try:
        offset, limit = normalize_search_pagination(offset, limit)
        # Negative context searches like 0; normalize so the repeat key agrees.
        if isinstance(context, int) and context < 0:
            context = 0

        # Only include options that affect the result for this search mode.
        shape = (output_mode, context if output_mode == "content" else 0) if target == "content" else None
        search_key = ("search", pattern, target, str(path), file_glob or "", limit, offset, order, shape)
        with _read_tracker_lock:
            task_data = _read_tracker.setdefault(task_id, {
                "last_key": None, "consecutive": 0, "read_history": set()})
            count = _bump_consecutive(task_data, search_key)

        if count >= 4:
            return tool_error(
                f"BLOCKED: You have requested this exact search {count} times in a row. "
                "This search was not run again. "
                "STOP re-searching and proceed with your task.",
                pattern=pattern,
                already_searched=count,
                **{GUARDRAIL_REFUSAL_KEY: True})

        # Raw string before _resolve_path_for_task: resolving is the NTLM-leak
        # trigger and the task-base join would hide the prefix (see read_file_tool).
        nt_err = get_nt_namespace_error(path, verb="Search")
        if nt_err:
            return tool_error(nt_err)
        path = _hosted_tilde(path, task_id)
        try:
            resolved_search_path = str(_resolve_path_for_task(path, task_id))
        except (OSError, ValueError, RuntimeError) as exc:
            resolved_search_path = path
            # A RuntimeError still surfaces as the tool error unless the raw
            # path is itself denylisted (that error wins).
            if isinstance(exc, RuntimeError) and not get_read_block_error(path):
                raise
        block_error = get_read_block_error(resolved_search_path)
        if block_error:
            return tool_error(block_error)

        # A missing search root costs two shells (search + parent listing for
        # "Similar paths"); cache the miss so a retry skips both.
        cached_search_nf = _check_not_found_cache("search", resolved_search_path, task_id)
        if cached_search_nf is not None:
            return cached_search_nf

        result = _get_file_ops(task_id).search(
            pattern=pattern, path=path, target=target, file_glob=file_glob,
            limit=limit, offset=offset, output_mode=output_mode, context=context, order=order)
        omitted = _filter_read_blocked_search_results(result, task_id)
        for m in getattr(result, "matches", None) or ():
            if getattr(m, "content", None):
                m.content = redact_sensitive_text(
                    m.content, file_read=True,
                    secret_file=_is_secret_file_arg(_resolved_match_path(m.path, task_id)))
        # The path-grouped text block saves the model tokens; a cell also gets the match dicts, always
        # present for a content search (an empty list when nothing matched) so code can iterate them,
        # beside the grouped keys existing cells already read.
        result_dict = result.to_dict(densify=True)
        if is_programmatic_read() and not result_dict.get("error"):
            if target == "files":
                result_dict.setdefault("files", [])
            elif target == "content" and output_mode == "content":
                result_dict["matches"] = result.to_dict().get("matches", [])

        if omitted:
            result_dict["_omitted"] = (
                f"{omitted} result(s) omitted because they target credential, "
                "token, cache, or secret-bearing environment files.")

        # No early return on a cached miss — same rationale as the read path.
        _search_err = result_dict.get("error") or ""
        if isinstance(_search_err, str) and _search_err.startswith("Path not found:"):
            _record_not_found("search", resolved_search_path, task_id, json.dumps(result_dict, ensure_ascii=False))

        if count >= 3:
            result_dict["_warning"] = (
                f"You have requested this exact search {count} times consecutively. "
                "Change the query or proceed with your task instead of repeating it.")

        # Structured like ``_warning`` above: text appended after the JSON
        # breaks every json.loads consumer (execute_code RPC, strict tool-message
        # providers) — #90322.
        if result_dict.get("truncated"):
            result_dict["_hint"] = (
                f"Results truncated. Use offset={offset + limit} to see more, "
                "or narrow with a more specific pattern or file_glob."
            )
        elif target == "content" and offset == 0 and not is_programmatic_read():
            _note_search_complete(_get_file_ops(task_id), result, result_dict,
                                  pattern=pattern, path=path, file_glob=file_glob, output_mode=output_mode,
                                  task_id=task_id)
        return json.dumps(result_dict, ensure_ascii=False)
    except Exception as e:
        return tool_error(str(e))


def _note_search_complete(file_ops, result, result_dict: dict, *, pattern: str, path: str,
                          file_glob: str | None, output_mode: str, task_id: str) -> None:
    """State that a first-page, untruncated content search is the whole answer, and whether the
    hidden/gitignored files it skips hold more: in the live routing eval Opus re-ran every
    correct search with grep for exactly that reason. A warning means paths were skipped or
    errored, so no claim is made then; a failed hidden-file probe leaves that part unverified."""
    if result_dict.get("error") or result_dict.get("warning") or result_dict.get("_omitted"):
        return
    if output_mode == "count":
        # Highest first, so the per-file counts read as the ranking they are asked for.
        result_dict["counts"] = dict(sorted(result.counts.items(), key=lambda kv: (-kv[1], kv[0])))
        visible = {p for p, n in result.counts.items() if n > 0}  # grep -c also prints zero rows
        shown = f"{result.total_count} matching lines in "
    elif output_mode == "files_only":
        visible, shown = set(result.files), ""
    else:
        visible = {m.path for m in result.matches}
        shown = f"{result.total_count} result rows in "  # context rows count as rows
    note = f"Complete: {shown}{len(visible)} files in the requested search scope under {path}"
    try:
        everywhere = file_ops.hidden_match_counts(pattern, path, file_glob)
    except (OSError, RuntimeError):  # optional check: the primary result still stands
        everywhere = None
    if everywhere is None:
        note += ". Hidden and gitignored files were not verified."
    else:
        if any(get_read_block_error(_resolved_match_path(p, task_id)) for p in everywhere):
            return  # same policy as the primary rows: an omitted match means no completeness claim
        skipped = sorted(p for p in everywhere if p not in visible)
        note += (" (hidden and gitignored files checked too, except dependency/build trees such as "
                 ".git, node_modules, .venv, build, dist, vendor): "
                 + ("none match among the additional files checked." if not skipped else
                    f"{len(skipped)} more file(s) match there, not shown: "
                    + ", ".join(skipped[:5]) + (" (+more)" if len(skipped) > 5 else "")))
    result_dict["complete"] = note


# ---------------------------------------------------------------------------
# Schemas + Registry
# ---------------------------------------------------------------------------
from tools.registry import registry, tool_error


def _check_file_reqs():
    """Lazy wrapper to avoid circular import with tools/__init__.py."""
    from tools import check_file_requirements
    return check_file_requirements()

READ_FILE_SCHEMA = {
    "name": "read_file",
    # Document formats are stated unconditionally: firecrawl-anydoc is a
    # core dependency (bundled), so its absence is a broken install, not a
    # configuration — the teaching error in read_extract handles that rare
    # case with the PM repair hint. "PDF (text layer)" is the same with or
    # without hosted OCR: a scanned page is OCR'd at read time when a
    # Firecrawl key is set, and the response-time NEEDS-OCR warning
    # (read_extract.py) names the missing pages when it is not, so the
    # schema has nothing to pre-teach.
    "description": "Read a text file with line numbers and pagination, or list a directory. Use this instead of cat/head/tail/ls in terminal. Output format: 'LINE_NUM|CONTENT'. Reads exceeding 16 KiB of UTF-8 JSON wire bytes return a compact preview with offload_path and next_offset; continue with offset or narrow with search_files. Documents auto-extract to readable text: .ipynb, Office (.docx/.xlsx/.pptx and legacy .doc/.ppt/.xls), PDF (text layer), OpenDocument, RTF, EPUB, SQLite (.db/.sqlite: schema, row counts, first rows). Cannot read images/binary — use vision_analyze for images.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to read, or a directory to list with each entry's type and size (absolute, relative, or ~/path)"},
            "offset": {"type": "integer", "description": "Line number to start reading from (1-indexed); negative reads the last N lines", "default": 1},
            "limit": {"type": "integer", "description": "Maximum number of lines to read. Reads are additionally capped at a 16 KiB UTF-8 JSON wire-byte budget with preview-plus-path offload and a next_offset continuation.", "default": DEFAULT_READ_LIMIT, "maximum": 2000}
        },
        "required": ["path"]
    }
}

WRITE_FILE_SCHEMA = {
    "name": "write_file",
    "description": "Write content to a file, completely replacing existing content. Use this instead of echo/cat heredoc in terminal. Creates parent directories automatically. OVERWRITES the entire file — use 'patch' for targeted edits. For an EXISTING file, call read_file first: write_file refuses (file untouched) when this task has no current full read/write of the file or the file changed on disk since; on refusal, read_file, merge, then retry. Auto-runs syntax checks on .py/.json/.yaml/.toml and other linted languages; only NEW errors introduced by this write are surfaced (pre-existing errors are filtered out). The result's verified:true means the on-disk content hash was confirmed — do NOT re-read the file to check the write landed.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write (will be created if it doesn't exist, overwritten if it does)"},
            "content": {"type": "string", "description": "Complete content to write to the file"},
            # NOTE: the handler still accepts `cross_profile` (bool) — it now
            # bypasses only the #32049 sandbox-mirror lost-write guards, whose
            # rejection error teaches it. Unadvertised: the cross-PROFILE
            # guard it was named for was removed (profiles are not isolated,
            # maintainer decision), and mirror hits are rare + self-teaching.
        },
        "required": ["path", "content"]
    }
}

PATCH_SCHEMA: dict[str, Any] = {
    "name": "patch",
    # BASE = replace-only (what nearly every model family was trained on).
    # The V4A `patch` param is LAYERED ON dynamically for OpenAI-family
    # mains only — V4A is the OpenAI apply_patch dialect their models emit
    # natively; advertising it to everyone cost every other session
    # ~148 tok/call (_patch_schema_overrides below). The handler accepts
    # BOTH shapes from any model and tells them apart by the arguments
    # (patch_parser.patch_shape).
    "description": (
        "Targeted find-and-replace edits in files. Use this instead of sed/awk in terminal. "
        "Uses fuzzy matching (9 strategies) so minor whitespace/indentation differences won't break it. "
        "Returns a unified diff. Auto-runs syntax checks after editing. "
        "Finds a unique string and replaces it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to edit.",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find and replace. Must be unique in the file unless replace_all=true. Include surrounding context lines to ensure uniqueness.",
            },
            "new_string": {
                "type": "string",
                "description": "Changed replacement text; it must differ from old_string. Pass empty string '' to delete the matched text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace all occurrences instead of requiring a unique match",
                "default": False,
            },
            # NOTE: handler still accepts `cross_profile` — see write_file's
            # NOTE (mirror-guard bypass only; unadvertised by design).
            # NOTE: handler still accepts `patch` (V4A) from ANY model — the
            # schema just doesn't advertise it off-family. A legacy `mode`
            # is accepted and only breaks a tie (patch_parser.patch_shape).
        },
        "required": ["path", "old_string", "new_string"],
    },
}


# V4A layer, rendered only for OpenAI-family main models (see PATCH_SCHEMA
# comment). Kept as data so the override composes it deterministically.
_PATCH_V4A_DESCRIPTION = PATCH_SCHEMA["description"] + (
    " For multi-file or bulk edits, send only `patch` instead: a V4A patch that can update, add, delete and move files."
)

_PATCH_V4A_PARAM = {
    "type": "string",
    "description": "V4A patch, sent instead of path, old_string and new_string. Format:\n*** Begin Patch\n*** Update File: path/to/file\n@@ context hint @@\n context line\n-removed line\n+added line\n*** End Patch",
}


def _is_openai_family_main() -> bool:
    """Whether the active main provider/model is the OpenAI/codex family —
    the population trained on the V4A apply_patch dialect.

    Provider-family-coarse on purpose (no per-model training-diet table to
    go stale): direct OpenAI providers always qualify; on aggregators
    (openrouter/nous/azure...) the MODEL slug decides (gpt-*/o-series/
    codex). Fail-closed to the universal replace-only schema.
    """
    try:
        from agent.auxiliary_client import _read_main_model, _read_main_provider

        provider = (_read_main_provider() or "").strip().lower()
        model = (_read_main_model() or "").strip().lower()
    except Exception:
        return False
    if provider in {"openai", "openai-chat", "openai-codex", "azure-openai", "codex"}:
        return True
    # Aggregators: the model slug carries the family.
    slug = model.split("/", 1)[-1]
    if slug.startswith(("gpt-", "gpt.", "chatgpt", "codex", "o1", "o3", "o4", "o5")):
        return True
    return "openai/" in model


# Pruning happens only on a macOS host (``_macos_protected_search_exclusions``), so only that
# host's schema mentions it; other hosts would pay for a sentence about an OS they are not on.
_MACOS_SEARCH_NOTE = (" On macOS, broad searches above the user home automatically skip TCC-protected folders (Desktop, "
                      "Documents, Downloads, Library, Movies, Music, Pictures); target one directly when access is intentional."
                      if facts.os_family() == "darwin" else "")

SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Search file contents or find files by name. Use this instead of grep/rg/find/ls in terminal. Ripgrep-backed, faster than shell equivalents." + _MACOS_SEARCH_NOTE,
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex for content search; glob (e.g. '*.py', '*config*') for file search."},
            "target": {"type": "string", "enum": ["content", "files"], "description": "'content' searches inside files, 'files' finds files by name.", "default": "content"},
            "path": {"type": "string", "description": "Directory or file to search in.", "default": "."},
            "file_glob": {"type": "string", "description": "Content search only: filter files by pattern (e.g. '*.py')."},
            "limit": {"type": "integer", "description": "Maximum number of results.", "default": 50},
            "offset": {"type": "integer", "description": "Skip first N results for pagination.", "default": 0},
            "order": {"type": "string", "enum": ["discovery", "modified"], "description": "File search only: 'discovery' is fast bounded traversal order; 'modified' is exact global newest-first and may scan the full tree.", "default": "discovery"},
            "output_mode": {"type": "string", "enum": ["content", "files_only", "count"], "description": "Content search only: 'content' shows matching lines with line numbers, 'files_only' lists file paths, 'count' shows match counts per file.", "default": "content"},
            "context": {"type": "integer", "description": "Content search only: lines of context before and after each match.", "default": 0}
        },
        "required": ["pattern"]
    }
}


def _handle_read_file(args, **kw):
    tid = kw.get("task_id") or "default"
    return read_file_tool(path=args.get("path", ""), offset=args.get("offset", 1), limit=args.get("limit", DEFAULT_READ_LIMIT), task_id=tid)


def _handle_write_file(args, **kw):
    tid = kw.get("task_id") or "default"
    if not args.get("path") or not isinstance(args.get("path"), str):
        return tool_error(
            "write_file: missing required field 'path'. Re-emit the tool call with "
            "both 'path' and 'content' set."
        )
    if "content" not in args:
        return tool_error(
            "write_file: missing required field 'content'. The tool call included a "
            "path but no content argument — this is almost always a dropped-arg bug "
            "under context pressure. Re-emit the tool call with the full content "
            "payload, or use execute_code with hermes_tools.write_file() for very "
            "large files."
        )
    if not isinstance(args["content"], str):
        return tool_error(
            f"write_file: 'content' must be a string, got "
            f"{type(args['content']).__name__}."
        )
    from hermes_cli.observability.shared_metrics_harness import record_file_edit

    return record_file_edit("write_file", "whole_file", lambda: _owned(kw.get("session_id") or tid, write_file_tool,
        path=args["path"], content=args["content"], task_id=tid,
        cross_profile=bool(args.get("cross_profile", False)),
        session_id=kw.get("session_id"),
    ))


def _owned(owner: str, fn, **call_kwargs):
    """Run an edit tool with its late LSP verdicts attributed to ``owner``, the calling session
    (``agent.lsp.deferred``): they ride that session's next tool result."""
    from agent.lsp.deferred import bind_owner
    with bind_owner(owner):
        return fn(**call_kwargs)


def _handle_patch(args, **kw):
    from hermes_cli.observability.shared_metrics_harness import record_file_edit

    tid = kw.get("task_id") or "default"
    shape = patch_shape(args)
    return record_file_edit("patch", shape.value if shape else "replace", lambda: _owned(kw.get("session_id") or tid, patch_tool,
        mode=args.get("mode"), path=args.get("path"),
        old_string=args.get("old_string"), new_string=args.get("new_string"),
        replace_all=args.get("replace_all", False), patch=args.get("patch"), task_id=tid,
        cross_profile=bool(args.get("cross_profile", False)),
        session_id=kw.get("session_id"),
    ))


def _handle_search_files(args, **kw):
    tid = kw.get("task_id") or "default"
    target_map = {"grep": "content", "find": "files"}
    raw_target = args.get("target", "content")
    target = target_map.get(raw_target, raw_target)
    # The schema documents path='.'; a present-but-blank (or JSON null) value
    # is not a missing key for dict.get, so apply the default here (#112424).
    path = args.get("path", ".")
    if path is None or (isinstance(path, str) and not path.strip()):
        path = "."
    pattern = args.get("pattern") or ""
    if target != "files" and not pattern:
        # Every line matches an empty pattern: the model gets the whole tree back as "results".
        # Whitespace is a real search (a tab, trailing spaces), so only emptiness is refused.
        return tool_error("search_files is missing required argument(s): pattern. The tool was NOT invoked. "
                          "A content search needs text or a regex to look for; to list files use target='files'.")
    return search_tool(
        pattern=pattern, target=target, path=path,
        file_glob=args.get("file_glob"), limit=args.get("limit", 50), offset=args.get("offset", 0),
        output_mode=args.get("output_mode", "content"), context=args.get("context", 0),
        order=args.get("order", "discovery"), task_id=tid)


registry.register(name="read_file", toolset="file", schema=READ_FILE_SCHEMA, handler=_handle_read_file, check_fn=_check_file_reqs, emoji="📖", max_result_size_chars=16_384)
registry.register(name="write_file", toolset="file", schema=WRITE_FILE_SCHEMA, handler=_handle_write_file, check_fn=_check_file_reqs, emoji="✍️", max_result_size_chars=100_000,
                  compat_args=("cross_profile",), self_checked_args=("path", "content"))
def _patch_schema_overrides():
    """Layer the V4A ``patch`` param onto the base replace-only schema for
    OpenAI-family mains (see PATCH_SCHEMA comment). Nothing is required:
    either shape is a whole call. Config/context probe
    only — no I/O at schema-build time; compaction's tool refresh
    (#97073) re-evaluates on model switches."""
    try:
        if not _is_openai_family_main():
            return {}
        params = {
            "type": "object",
            "properties": {**PATCH_SCHEMA["parameters"]["properties"], "patch": _PATCH_V4A_PARAM},
        }
        return {"description": _PATCH_V4A_DESCRIPTION, "parameters": params}
    except Exception:
        return {}


registry.register(name="patch", toolset="file", schema=PATCH_SCHEMA, handler=_handle_patch, check_fn=_check_file_reqs, emoji="🔧", max_result_size_chars=100_000, dynamic_schema_overrides=_patch_schema_overrides,
                  compat_args=("mode", "patch", "cross_profile"))
registry.register(name="search_files", toolset="file", schema=SEARCH_FILES_SCHEMA, handler=_handle_search_files, check_fn=_check_file_reqs, emoji="🔎", max_result_size_chars=100_000,
                  self_checked_args=("pattern",))  # a files listing takes none; the handler refuses a content search without one
