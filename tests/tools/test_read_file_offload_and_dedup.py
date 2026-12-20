"""Tests for Slice 21: read_file context-rot cap, preview-plus-path offload, and repeat-read guardrail."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.builtin.files import state as file_state, tracking
from tools.builtin.files.models import DEFAULT_READ_LIMIT, ReadResult, normalize_read_pagination
from tools.builtin.files.tool import (
    READ_FILE_SCHEMA,
    _DEFAULT_MAX_READ_CHARS,
    _READ_OFFLOAD_PREVIEW_CHARS,
    _build_read_offload_preview,
    _handle_read_file,
    patch_tool,
    read_file_tool,
    write_file_tool,
)
from tools.results import GUARDRAIL_REFUSAL_KEY, PINNED_THRESHOLDS


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path: Path) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def _clean_state(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    tracking.reset_file_dedup()
    file_state.get_ledger().clear() if hasattr(file_state.get_ledger(), "clear") else None
    yield
    tracking.reset_file_dedup()


def test_defaults_and_pinned_threshold():
    assert DEFAULT_READ_LIMIT == 200
    assert _DEFAULT_MAX_READ_CHARS == 16_384
    assert READ_FILE_SCHEMA["parameters"]["properties"]["limit"]["default"] == 200
    assert READ_FILE_SCHEMA["parameters"]["properties"]["limit"]["maximum"] == 2000
    assert normalize_read_pagination() == (1, 200)
    assert normalize_read_pagination(1, 2000) == (1, 2000)
    assert normalize_read_pagination(1, 5000) == (1, 2000)
    assert PINNED_THRESHOLDS["read_file"] == float("inf")

    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["file_read_max_chars"] == 16384


def test_omitted_limit_defaults_to_200_and_inline_pagination_sets_offload_path(tmp_path):
    target = tmp_path / "lines.txt"
    # 350 short lines: 200-line window stays well under 16,384 bytes.
    target.write_text("".join(f"row-{i:03d}\n" for i in range(1, 351)), encoding="utf-8")

    res = _j(_handle_read_file({"path": str(target)}, task_id="t-def"))
    assert not res.get("error")
    assert res["truncated"] is True
    assert res.get("truncated_by") is None
    assert res["next_offset"] == 201
    assert res["offload_path"] == str(target.resolve())
    lines = res["content"].splitlines()
    assert len(lines) == 200
    assert lines[0] == "1|row-001"
    assert lines[-1] == "200|row-200"


def test_large_host_file_offloads_in_place_without_spill_and_blocks_write_file(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    target = tmp_path / "big.txt"
    # 200 lines * ~120 chars = ~24 KB (> 16,384 bytes).
    target.write_text(
        "".join(f"line-{i:03d} " + ("x" * 110) + "\n" for i in range(1, 221)),
        encoding="utf-8",
    )

    res = _j(read_file_tool(str(target), task_id="t-host-offload"))
    assert not res.get("error")
    assert res["truncated"] is True
    assert res["truncated_by"] == "offload"
    assert res["offload_path"] == str(target.resolve())
    assert len(res["content"]) <= _READ_OFFLOAD_PREVIEW_CHARS
    assert "omitted" in res["content"]
    assert res["next_offset"] > 1
    assert "search_files" in res["hint"]
    assert "read_file(" in res["hint"]

    # Zero duplicate spill write for host regular text files.
    spill_dir = home / "cache" / "spillover"
    assert not spill_dir.exists() or list(spill_dir.glob("read_extract_*.txt")) == []

    # FileLedger must record only the contiguous head lines shown, so write_file is refused.
    resolved = str(target.resolve())
    snap = tracking._file_version(resolved)
    ver = file_state.version_from_snapshot(snap)
    assert file_state.get_ledger().has_complete_view("t-host-offload", resolved, ver) is False

    wf = _j(write_file_tool(str(target), "overwrite attempt\n", task_id="t-host-offload"))
    assert wf.get("error") or wf.get("success") is False

    # Targeted patch still works.
    pf = _j(patch_tool(
        path=str(target),
        old_string="line-001 " + ("x" * 110),
        new_string="line-001 patched",
        task_id="t-host-offload",
    ))
    assert not pf.get("error"), pf
    assert "line-001 patched" in target.read_text(encoding="utf-8")


def test_extracted_doc_spills_redacted_text_and_spill_read_never_loops(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    doc = tmp_path / "report.pdf"
    doc.write_bytes(b"%PDF-fake")

    secret = "sk-ant-api03-1234567890abcdef1234567890abcdef1234567890abcdef"
    big_extracted = "\n".join(
        [f"secret_line: {secret}"] + [f"paragraph {i:03d} " + ("y" * 120) for i in range(1, 220)]
    )

    with patch("tools.builtin.files.extract.extract_document_bytes", return_value=big_extracted):
        res = _j(read_file_tool(str(doc), task_id="t-doc"))

    assert not res.get("error"), res
    assert res["truncated"] is True
    assert res["truncated_by"] == "offload"
    assert len(res["content"]) <= _READ_OFFLOAD_PREVIEW_CHARS
    assert secret not in res["content"]

    expected_hash = hashlib.sha256(f"{doc.resolve()}:{doc.stat().st_size}".encode()).hexdigest()[:16]
    spill_path = Path(res["offload_path"])
    assert spill_path == home / "cache" / "spillover" / f"read_extract_{expected_hash}.txt"
    assert spill_path.is_file()
    spilled = spill_path.read_text(encoding="utf-8")
    assert secret not in spilled
    # Spill file has no N| gutter.
    assert not spilled.startswith("1|")

    # Paging the spill path itself must NOT loop or create a second spill file.
    before = set((home / "cache" / "spillover").iterdir())
    paged = _j(read_file_tool(str(spill_path), offset=1, limit=200, task_id="t-doc"))
    after = set((home / "cache" / "spillover").iterdir())
    assert not paged.get("error"), paged
    assert before == after
    assert paged.get("truncated_by") == "bytes"
    assert paged.get("next_offset", 0) > 1
    assert len(paged["content"]) <= _DEFAULT_MAX_READ_CHARS


def test_non_host_backend_offloads_in_place_without_controller_host_spill(tmp_path):
    home = tmp_path / ".hermes"
    secret = "sk-ant-api03-abcdef1234567890abcdef1234567890abcdef1234567890"
    big_content = "\n".join(
        [f"5|token={secret}"] + [f"{i}|remote line " + ("z" * 115) for i in range(6, 205)]
    )

    class _FakeRemoteOps:
        env = object()

        def read_file(self, path, offset=1, limit=200):
            return ReadResult(content=big_content, total_lines=250, file_size=len(big_content), truncated=True)

    with (
        patch("tools.builtin.files.tool._get_file_ops", return_value=_FakeRemoteOps()),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=False),
    ):
        res = _j(read_file_tool("/remote/app.log", offset=5, limit=200, task_id="t-remote"))

    assert not res.get("error"), res
    assert res["truncated"] is True
    assert res["truncated_by"] == "offload"
    assert res["offload_path"] == "/remote/app.log"
    assert res["next_offset"] > 5
    assert "offset=" in res["hint"]
    assert len(res["content"]) <= _READ_OFFLOAD_PREVIEW_CHARS
    assert secret not in res["content"]
    spill_dir = home / "cache" / "spillover"
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []


def test_hosted_scope_offload_never_discloses_host_path_or_writes_host_spill(tmp_path):
    from types import SimpleNamespace

    home = tmp_path / ".hermes"
    secret = "sk-ant-api03-9999999999abcdef9999999999abcdef9999999999abcdef"
    big_content = "\n".join(
        [f"1|token={secret}"] + [f"{i}|hosted line " + ("h" * 115) for i in range(2, 210)]
    )

    class _FakeHostedOps:
        env = object()

        def read_file(self, path, offset=1, limit=200):
            return ReadResult(content=big_content, total_lines=210, file_size=len(big_content), truncated=True)

    fake_scope = SimpleNamespace(tenant="tenant-a", agent="agent-a", is_local=False)
    with (
        patch("tools.builtin.files.tool._get_file_ops", return_value=_FakeHostedOps()),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=False),
        patch("terminal_backends.hosted_scope.hosted_scope", return_value=fake_scope),
        patch("tools.builtin.files.tool.hosted_scope", return_value=fake_scope),
        patch("terminal_backends.hosted_scope.current_sandbox_key", return_value="sandbox:tenant-a/agent-a"),
    ):
        res = _j(read_file_tool("app.log", offset=1, limit=200, task_id="t-hosted"))

    assert not res.get("error"), res
    assert res["truncated_by"] == "offload"
    assert res["offload_path"] == "app.log"
    assert str(tmp_path) not in json.dumps(res)
    assert secret not in res["content"]
    spill_dir = home / "cache" / "spillover"
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []


def test_non_host_extracted_doc_falls_back_to_char_budget_without_host_spill(tmp_path):
    home = tmp_path / ".hermes"
    big_extracted = "\n".join(f"doc row {i:03d} " + ("d" * 120) for i in range(1, 220))
    import base64

    class _FakeDocOps:
        env = object()

        def read_file_bytes(self, path, max_bytes=None):
            return ReadResult(
                base64_content=base64.b64encode(b"%PDF-fake").decode("ascii"),
                file_size=9,
            )

        def _add_line_numbers(self, text, start):
            return "\n".join(f"{start + i}|{line}" for i, line in enumerate(text.splitlines()))

    with (
        patch("tools.builtin.files.tool._get_file_ops", return_value=_FakeDocOps()),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=False),
        patch("tools.builtin.files.extract.extract_document_bytes", return_value=big_extracted),
        patch("tools.builtin.files.tool._write_to_sandbox", return_value=False),
    ):
        res = _j(read_file_tool("/remote/report.pdf", offset=1, limit=200, task_id="t-remdoc"))

    assert not res.get("error"), res
    assert res["truncated"] is True
    assert res["truncated_by"] == "bytes"
    assert "offload_path" not in res
    assert len(res["content"]) <= _DEFAULT_MAX_READ_CHARS
    spill_dir = home / "cache" / "spillover"
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []


def test_external_edit_evicts_stale_range_dedup_hits(tmp_path):
    import os

    target = tmp_path / "ext.txt"
    target.write_text("".join(f"line-{i}\n" for i in range(1, 51)), encoding="utf-8")

    # Serve v1, then repeat to populate dedup_hits for (resolved, "range", 1, 50).
    assert not _j(read_file_tool(str(target), offset=1, limit=50, task_id="t-ext")).get("error")
    stub = _j(read_file_tool(str(target), offset=1, limit=50, task_id="t-ext"))
    assert stub.get("status") == "unchanged"
    with tracking._read_tracker_lock:
        assert any(k[0] == str(target.resolve()) for k in tracking._task_data("t-ext")["dedup_hits"])

    # External edit (bump mtime ns so version tuple changes reliably).
    target.write_text("".join(f"updated-{i}\n" for i in range(1, 61)), encoding="utf-8")
    os.utime(target, ns=(2_000_000_000, 2_000_000_000))

    r_new = _j(read_file_tool(str(target), offset=1, limit=60, task_id="t-ext"))
    assert "1|updated-1" in r_new["content"]

    # Repeating the new version must start fresh at a stub (NOT jump straight to BLOCKED).
    r_stub2 = _j(read_file_tool(str(target), offset=1, limit=60, task_id="t-ext"))
    assert r_stub2.get("status") == "unchanged"
    assert not r_stub2.get("error")


def test_mid_line_clamp_and_background_review_skip_gen_coverage(tmp_path):
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

    # Mid-line clamped first line must NOT record gen_coverage.
    huge_line = tmp_path / "one_huge.txt"
    huge_line.write_text(("A" * 20_000) + "\nline2\n", encoding="utf-8")
    res = _j(read_file_tool(str(huge_line), offset=1, limit=200, task_id="t-clamp"))
    assert res.get("truncated_lines") is True
    with tracking._read_tracker_lock:
        assert str(huge_line.resolve()) not in tracking._task_data("t-clamp")["gen_coverage"]

    # Background review fork must NOT record gen_coverage or cum_chars.
    normal = tmp_path / "normal.txt"
    normal.write_text("hello\nworld\n", encoding="utf-8")
    tok = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        rf = _j(read_file_tool(str(normal), offset=1, limit=200, task_id="t-bg"))
        assert "1|hello" in rf["content"]
    finally:
        reset_current_write_origin(tok)
    with tracking._read_tracker_lock:
        assert str(normal.resolve()) not in tracking._task_data("t-bg")["gen_coverage"]


def test_multibyte_utf8_read_gates_on_char_count_not_bytes(tmp_path):
    # 10,000 CJK chars => ~30,000 UTF-8 bytes, but well under 16,384 chars.
    target = tmp_path / "cjk.txt"
    lines = [("漢" * 100) + "\n" for _ in range(100)]
    target.write_text("".join(lines), encoding="utf-8")
    assert target.stat().st_size > 16_384

    res = _j(read_file_tool(str(target), offset=1, limit=200, task_id="t-cjk"))
    assert not res.get("error"), res
    assert res.get("truncated") is False
    assert res.get("truncated_by") is None
    assert len(res["content"]) < _DEFAULT_MAX_READ_CHARS
    assert "next_offset" not in res


def test_repeat_read_survives_intervening_tool_and_limit_change_blocks_with_next_offset(tmp_path):
    # Case A: multi-page file (300 lines), read_file -> search_files (notify_other_tool_call) -> read_file -> read_file.
    big = tmp_path / "pages.txt"
    big.write_text("".join(f"item-{i:03d}\n" for i in range(1, 301)), encoding="utf-8")

    r1 = _j(read_file_tool(str(big), offset=1, limit=200, task_id="t-rep-a"))
    assert "1|item-001" in r1["content"]

    tracking.notify_other_tool_call("t-rep-a")

    r2 = _j(read_file_tool(str(big), offset=1, limit=200, task_id="t-rep-a"))
    assert r2.get("status") == "unchanged"
    assert r2.get("dedup") is True
    assert r2.get("next_offset") == 201
    assert "1-200" in r2["message"]

    tracking.notify_other_tool_call("t-rep-a")

    r3 = _j(read_file_tool(str(big), offset=10, limit=20, task_id="t-rep-a"))
    assert "BLOCKED" in (r3.get("error") or "")
    assert r3.get(GUARDRAIL_REFUSAL_KEY) is True
    assert r3.get("already_read") == 3
    assert r3.get("next_offset") == 201
    assert "1-200" in r3["error"]

    # Case B: short file (50 lines), limit=200 -> limit=250 -> limit=250.
    short = tmp_path / "short.txt"
    short.write_text("".join(f"s-{i}\n" for i in range(1, 51)), encoding="utf-8")

    s1 = _j(read_file_tool(str(short), offset=1, limit=200, task_id="t-rep-b"))
    assert "1|s-1" in s1["content"]
    s2 = _j(read_file_tool(str(short), offset=1, limit=250, task_id="t-rep-b"))
    assert s2.get("status") == "unchanged"
    assert s2.get("dedup") is True
    s3 = _j(read_file_tool(str(short), offset=1, limit=250, task_id="t-rep-b"))
    assert "BLOCKED" in (s3.get("error") or "")
    assert s3.get(GUARDRAIL_REFUSAL_KEY) is True
    assert s3.get("already_read") == 3


def test_soft_binge_paging_warning_fires_over_32k_chars(tmp_path):
    target = tmp_path / "long_readable.txt"
    # 600 lines * ~78 chars => each 200-line page is ~15.8 KB (under 16,384 cap);
    # 3 distinct pages cross 32,768 cumulative inline chars!
    target.write_text(
        "".join(f"p-{i:03d} " + ("w" * 70) + "\n" for i in range(1, 601)),
        encoding="utf-8",
    )

    p1 = _j(read_file_tool(str(target), offset=1, limit=200, task_id="t-binge"))
    assert not p1.get("truncated_by")
    assert "_warning" not in p1

    p2 = _j(read_file_tool(str(target), offset=201, limit=200, task_id="t-binge"))
    assert not p2.get("truncated_by")
    assert "_warning" not in p2

    p3 = _j(read_file_tool(str(target), offset=401, limit=200, task_id="t-binge"))
    assert not p3.get("truncated_by")
    assert "_warning" in p3
    assert "search_files" in p3["_warning"]
    assert "execute_code" in p3["_warning"]


def test_notify_other_tool_call_clears_only_not_found_and_reset_clears_gen_coverage(tmp_path):
    target = tmp_path / "nf.txt"
    target.write_text("hello\n", encoding="utf-8")
    _j(read_file_tool(str(target), task_id="t-nf"))
    _j(read_file_tool(str(target), task_id="t-nf"))  # sets dedup_hits

    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        td.setdefault("not_found", {})[("read", "/missing")] = (0.0, "{}")
        assert td["dedup_hits"]
        assert td["gen_coverage"]

    tracking.notify_other_tool_call("t-nf")
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        assert td.get("not_found") == {}
        assert td["dedup_hits"]  # preserved!
        assert td["last_key"] is None
        assert td["consecutive"] == 0

    tracking.reset_file_dedup("t-nf")
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        assert td["gen_coverage"] == {}
        assert td["dedup_hits"] == {}


def test_build_read_offload_preview_snaps_lines_and_respects_budget():
    body = "\n".join(f"{i}|" + ("a" * 80) for i in range(1, 400))
    preview, head_kept, clamped = _build_read_offload_preview(
        body, max_preview_chars=2_048, offload_path="/tmp/example.txt")
    assert len(preview) <= 2_048
    assert head_kept >= 1
    assert clamped is False
    assert "omitted" in preview
    assert "/tmp/example.txt" in preview
    assert preview.startswith("1|")
    assert preview.endswith("399|" + ("a" * 80))
