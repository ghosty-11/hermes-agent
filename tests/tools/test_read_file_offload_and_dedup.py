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
    assert DEFAULT_READ_LIMIT == 600
    assert _DEFAULT_MAX_READ_CHARS == 16_384
    assert READ_FILE_SCHEMA["parameters"]["properties"]["limit"]["default"] == 600
    assert READ_FILE_SCHEMA["parameters"]["properties"]["limit"]["maximum"] == 2000
    assert normalize_read_pagination() == (1, 600)
    assert normalize_read_pagination(1, 2000) == (1, 2000)
    assert normalize_read_pagination(1, 5000) == (1, 2000)
    assert PINNED_THRESHOLDS["read_file"] == float("inf")

    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["file_read_max_chars"] == 16384


def test_default_window_is_600_lines_single_turn_for_500_line_file(tmp_path):
    target = tmp_path / "module_500.py"
    # 500 lines, ~12 KB total: fits in one 600-line default window under 16,384 wire bytes.
    target.write_text(
        "".join(f"def fn_{i:03d}(): return {i}\n" for i in range(1, 501)),
        encoding="utf-8",
    )
    assert 10_000 <= target.stat().st_size <= 13_500

    raw = _handle_read_file({"path": str(target)}, task_id="t-500")
    assert len(raw.encode("utf-8")) <= 16_384
    res = _j(raw)
    assert not res.get("error"), res
    assert res["truncated"] is False
    assert res.get("truncated_by") is None
    lines = res["content"].splitlines()
    assert len(lines) == 500
    assert lines[0].startswith("1|def fn_001()")
    assert lines[-1].startswith("500|def fn_500()")

    resolved = str(target.resolve())
    ver = file_state.version_from_snapshot(tracking._file_version(resolved))
    assert file_state.get_ledger().has_complete_view("t-500", resolved, ver) is True


def test_omitted_limit_defaults_to_600_and_inline_pagination_sets_offload_path(tmp_path):
    target = tmp_path / "lines.txt"
    # 750 short lines: 600-line default window stays well under 16,384 wire bytes.
    target.write_text("".join(f"row-{i:03d}\n" for i in range(1, 751)), encoding="utf-8")

    raw = _handle_read_file({"path": str(target)}, task_id="t-def")
    assert len(raw.encode("utf-8")) <= 16_384
    res = _j(raw)
    assert not res.get("error")
    assert res["truncated"] is True
    assert res.get("truncated_by") is None
    assert res["next_offset"] == 601
    assert res["offload_path"] == str(target.resolve())
    lines = res["content"].splitlines()
    assert len(lines) == 600
    assert lines[0] == "1|row-001"
    assert lines[-1] == "600|row-600"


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


def test_wire_byte_cap_enforced_on_multibyte_utf8_and_json_escaped_content(tmp_path):
    # 1. 10,000 CJK chars => ~30,000 UTF-8 bytes (<16,384 Python codepoints) MUST offload.
    cjk = tmp_path / "cjk.txt"
    cjk.write_text("".join(("漢" * 100) + "\n" for _ in range(100)), encoding="utf-8")
    assert cjk.stat().st_size > 16_384

    raw_cjk = read_file_tool(str(cjk), offset=1, limit=200, task_id="t-cjk")
    assert len(raw_cjk.encode("utf-8")) <= 16_384
    res_cjk = _j(raw_cjk)
    assert not res_cjk.get("error"), res_cjk
    assert res_cjk["truncated"] is True
    assert res_cjk["truncated_by"] == "offload"
    assert res_cjk["next_offset"] > 1
    assert "limit=80)" in res_cjk["hint"]

    # 2. ~14,000 chars of quotes/backslashes/newlines (<16,384 codepoints, >25 KB JSON wire bytes) MUST offload.
    escaped = tmp_path / "escaped.json.txt"
    escaped.write_text("".join(('"\\' * 35) + "\n" for _ in range(200)), encoding="utf-8")
    assert len(escaped.read_text(encoding="utf-8")) < 16_384

    raw_esc = read_file_tool(str(escaped), offset=1, limit=200, task_id="t-esc")
    assert len(raw_esc.encode("utf-8")) <= 16_384
    res_esc = _j(raw_esc)
    assert not res_esc.get("error"), res_esc
    assert res_esc["truncated"] is True
    assert res_esc["truncated_by"] == "offload"

    # 3. Medium-width (~45 B/line) 600-line file computes dynamic suggested_limit > 200 (not hardcoded 120).
    medium = tmp_path / "medium.py"
    medium.write_text("".join(f"val_{i:03d} = '{'m' * 30}'\n" for i in range(1, 601)), encoding="utf-8")
    raw_med = read_file_tool(str(medium), task_id="t-med")
    assert len(raw_med.encode("utf-8")) <= 16_384
    res_med = _j(raw_med)
    assert res_med["truncated_by"] == "offload"
    assert "limit=120)" not in res_med["hint"]
    import re
    m = re.search(r"limit=(\d+)\)", res_med["hint"])
    assert m is not None and 200 <= int(m.group(1)) <= 600, res_med["hint"]

    # 4. Directory listing with multi-byte UTF-8 filenames (<16,384 chars, >24 KB UTF-8 JSON) caps wire bytes.
    cjk_dir = tmp_path / "cjk_dir"
    cjk_dir.mkdir()
    for i in range(140):
        (cjk_dir / f"檔案_{'漢' * 40}_{i:03d}.txt").write_text("x", encoding="utf-8")
    raw_dir = read_file_tool(str(cjk_dir), task_id="t-dir-wire")
    assert len(raw_dir.encode("utf-8")) <= 16_384
    res_dir = _j(raw_dir)
    assert res_dir["is_directory"] is True
    assert res_dir["truncated"] is True

    # 5. Extracted document (.pdf) with <16,384 CJK chars (>30 KB UTF-8 wire bytes) also offloads under cap.
    cjk_pdf = tmp_path / "cjk_report.pdf"
    cjk_pdf.write_bytes(b"%PDF-fake")
    cjk_extracted = "\n".join(("漢" * 100) for _ in range(100))
    with patch("tools.builtin.files.extract.extract_document_bytes", return_value=cjk_extracted):
        raw_pdf = read_file_tool(str(cjk_pdf), offset=1, limit=200, task_id="t-cjk-pdf")
    assert len(raw_pdf.encode("utf-8")) <= 16_384
    res_pdf = _j(raw_pdf)
    assert res_pdf["extracted_document"] is True
    assert res_pdf["truncated"] is True
    assert res_pdf["truncated_by"] == "offload"


def test_wire_byte_post_clamp_holds_with_long_paths_and_warnings(tmp_path):
    # Tight wire cap (2,400 bytes > 2,048 preview threshold) + deeply nested path + conflict _hint + binge _warning.
    home = tmp_path / ".hermes"
    (home / "config.yaml").write_text("file_read_max_chars: 2400\n", encoding="utf-8")

    deep_dir = tmp_path
    for idx in range(6):
        deep_dir = deep_dir / f"deeply_nested_segment_{idx}_{'p' * 35}"
    deep_dir.mkdir(parents=True)
    target = deep_dir / ("very_long_filename_" + ("f" * 60) + ".py")
    conflict_block = (
        "<<<<<<< HEAD\n"
        "alpha = '" + ("漢" * 30) + "'\n"
        "=======\n"
        "alpha = '" + ("字" * 30) + "'\n"
        ">>>>>>> branch\n"
    )
    body_lines = [conflict_block] + [f"row_{i:03d} = '\"\\\\" + ("漢" * 35) + "'\n" for i in range(1, 260)]
    target.write_text("".join(body_lines), encoding="utf-8")

    # Pre-seed cumulative inline wire bytes past 32,768 so _warning fires on this read too.
    resolved = str(target.resolve())
    ver_meta = tracking._file_metadata(resolved)
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-clamp-wire")
        td["gen_coverage"][resolved] = (ver_meta, [(500, 510)], 33_000)

    raw = read_file_tool(str(target), offset=1, limit=200, task_id="t-clamp-wire")
    assert len(raw.encode("utf-8")) <= 2_400, f"wire bytes {len(raw.encode('utf-8'))} > 2400"
    res = _j(raw)
    assert not res.get("error"), res
    assert res["truncated"] is True
    assert res["truncated_by"] == "offload"
    assert "_warning" in res
    assert res.get("conflict_blocks") == 1


def test_offload_records_only_head_lines_and_blocks_blind_write_file(tmp_path):
    target = tmp_path / "six_hundred.py"
    # 600 lines (~56 B/line => ~34 KB > 16,384 wire bytes; head preview keeps ~24 lines).
    target.write_text(
        "".join(f"item_{i:03d} = '{'v' * 42}'\n" for i in range(1, 601)),
        encoding="utf-8",
    )

    raw = read_file_tool(str(target), task_id="t-head-only")
    assert len(raw.encode("utf-8")) <= 16_384
    res = _j(raw)
    assert res["truncated"] is True
    assert res["truncated_by"] == "offload"
    next_off = res["next_offset"]
    assert 15 <= next_off <= 40

    resolved = str(target.resolve())
    ver = file_state.version_from_snapshot(tracking._file_version(resolved))
    assert file_state.get_ledger().has_complete_view("t-head-only", resolved, ver) is False

    # Blind write_file must be refused because only head lines 1..(next_offset-1) were served.
    wf = _j(write_file_tool(str(target), "clobbered\n", task_id="t-head-only"))
    assert wf.get("error") or wf.get("success") is False

    # Continuation from next_offset must NOT false-dedup against the omitted middle or tail sample.
    cont_raw = read_file_tool(str(target), offset=next_off, limit=200, task_id="t-head-only")
    assert len(cont_raw.encode("utf-8")) <= 16_384
    cont = _j(cont_raw)
    assert not cont.get("error"), cont
    assert cont.get("status") != "unchanged"
    assert cont["content"].startswith(f"{next_off}|item_{next_off:03d}")


def test_offload_anchor_blocks_same_offset_limit_escalation_thrash(tmp_path):
    target = tmp_path / "thrash.py"
    target.write_text(
        "".join(f"entry_{i:03d} = '{'q' * 42}'\n" for i in range(1, 601)),
        encoding="utf-8",
    )

    r1 = _j(read_file_tool(str(target), offset=1, limit=600, task_id="t-anchor"))
    assert r1["truncated_by"] == "offload"
    next_off = r1["next_offset"]
    head_kept = next_off - 1
    assert head_kept > 15

    # Repeat 1 at same offset=1 with escalated limit=2000 -> "unchanged" stub pointing to next_offset.
    tracking.notify_other_tool_call("t-anchor")
    r2 = _j(read_file_tool(str(target), offset=1, limit=2000, task_id="t-anchor"))
    assert r2.get("status") == "unchanged"
    assert r2.get("dedup") is True
    assert r2.get("next_offset") == next_off
    assert r2.get("covered_lines") == [1, head_kept]

    # Repeat 2 at same offset=1 with another large limit -> hard BLOCKED guardrail refusal.
    tracking.notify_other_tool_call("t-anchor")
    r3 = _j(read_file_tool(str(target), offset=1, limit=1500, task_id="t-anchor"))
    assert "BLOCKED" in (r3.get("error") or "")
    assert r3.get(GUARDRAIL_REFUSAL_KEY) is True
    assert r3.get("next_offset") == next_off

    # Narrowing below head_lines_kept (limit=15 < head_kept) succeeds cleanly.
    r_narrow = _j(read_file_tool(str(target), offset=1, limit=15, task_id="t-anchor"))
    assert not r_narrow.get("error"), r_narrow
    assert r_narrow.get("status") != "unchanged"
    assert len(r_narrow["content"].splitlines()) == 15
    assert r_narrow["content"].startswith("1|entry_001")

    # Advancing to offset=next_offset succeeds cleanly.
    r_adv = _j(read_file_tool(str(target), offset=next_off, limit=200, task_id="t-anchor"))
    assert not r_adv.get("error"), r_adv
    assert r_adv.get("status") != "unchanged"
    assert r_adv["content"].startswith(f"{next_off}|entry_{next_off:03d}")


def test_programmatic_read_bypasses_wire_cap_and_dedup(tmp_path):
    target = tmp_path / "data_40k.txt"
    # 400 lines * 100 chars = ~40 KB (> 16,384 wire bytes, <= 600 default line limit).
    target.write_text(
        "".join(f"rec-{i:03d}:" + ("p" * 92) + "\n" for i in range(1, 401)),
        encoding="utf-8",
    )
    assert target.stat().st_size >= 40_000

    with tracking.programmatic_file_read():
        raw1 = read_file_tool(str(target), task_id="t-prog")
        raw2 = read_file_tool(str(target), task_id="t-prog")

    assert len(raw1.encode("utf-8")) > 16_384
    r1 = _j(raw1)
    r2 = _j(raw2)
    for res in (r1, r2):
        assert not res.get("error"), res
        assert res.get("status") != "unchanged"
        assert res.get("truncated") is False
        assert res.get("truncated_by") is None
        assert len(res["content"].splitlines()) == 400
        assert "text" in res
        assert res["text"].startswith("rec-001:")
        assert len(res["text"].splitlines()) == 400

    # Programmatic directory listing also bypasses the 16 KiB wire cap and returns structured entries.
    prog_dir = tmp_path / "prog_cjk_dir"
    prog_dir.mkdir()
    for i in range(140):
        (prog_dir / f"項目_{'漢' * 40}_{i:03d}.txt").write_text("x", encoding="utf-8")
    with tracking.programmatic_file_read():
        raw_prog_dir = read_file_tool(str(prog_dir), task_id="t-prog")
    assert len(raw_prog_dir.encode("utf-8")) > 16_384
    res_prog_dir = _j(raw_prog_dir)
    assert not res_prog_dir.get("truncated")
    assert len(res_prog_dir["entries"]) == 140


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
    # 600 lines * ~73 chars => each 200-line page is ~15.5 KB JSON wire bytes (under 16,384 cap);
    # 3 distinct pages cross 32,768 cumulative inline wire bytes!
    target.write_text(
        "".join(f"p-{i:03d} " + ("w" * 65) + "\n" for i in range(1, 601)),
        encoding="utf-8",
    )

    raw1 = read_file_tool(str(target), offset=1, limit=200, task_id="t-binge")
    assert len(raw1.encode("utf-8")) <= 16_384
    p1 = _j(raw1)
    assert not p1.get("truncated_by")
    assert "_warning" not in p1

    raw2 = read_file_tool(str(target), offset=201, limit=200, task_id="t-binge")
    assert len(raw2.encode("utf-8")) <= 16_384
    p2 = _j(raw2)
    assert not p2.get("truncated_by")
    assert "_warning" not in p2

    raw3 = read_file_tool(str(target), offset=401, limit=200, task_id="t-binge")
    assert len(raw3.encode("utf-8")) <= 16_384
    p3 = _j(raw3)
    assert not p3.get("truncated_by")
    assert "_warning" in p3
    assert "search_files" in p3["_warning"]
    assert "execute_code" in p3["_warning"]


def test_notify_other_tool_call_clears_only_not_found_and_reset_clears_gen_coverage(tmp_path):
    target = tmp_path / "nf.txt"
    target.write_text("".join(f"row-{i:03d}-{'z' * 80}\n" for i in range(1, 300)), encoding="utf-8")
    _j(read_file_tool(str(target), task_id="t-nf"))  # offloads & sets offload_anchors
    _j(read_file_tool(str(target), offset=1, limit=2000, task_id="t-nf"))  # sets dedup_hits

    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        td.setdefault("not_found", {})[("read", "/missing")] = (0.0, "{}")
        assert td["dedup_hits"]
        assert td["gen_coverage"]
        assert td["offload_anchors"]

    tracking.notify_other_tool_call("t-nf")
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        assert td.get("not_found") == {}
        assert td["dedup_hits"]  # preserved!
        assert td["offload_anchors"]  # preserved!
        assert td["last_key"] is None
        assert td["consecutive"] == 0

    tracking.reset_file_dedup("t-nf")
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-nf")
        assert td["gen_coverage"] == {}
        assert td["dedup_hits"] == {}
        assert td["offload_anchors"] == {}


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


def test_borderline_binge_warning_defers_advisory_warning_without_offloading_or_slicing(tmp_path):
    from tools.builtin.files.tool import _apply_read_warnings

    target = tmp_path / "borderline.txt"
    resolved_guess = str((tmp_path / "borderline.txt").resolve())
    # Aim for ~16,280 wire bytes without _warning (<= 16,384), so adding ~225 B _warning would cross 16,384.
    avail_chars = 16_280 - (1_270 + len(resolved_guess.encode("utf-8")))
    base_w, extra = divmod(avail_chars, 200)
    lines = [
        ("b" * (base_w + (1 if idx < extra else 0))) + "\n"
        for idx in range(200)
    ] + [f"tail-{i}\n" for i in range(1, 11)]
    target.write_text("".join(lines), encoding="utf-8")

    resolved = str(target.resolve())
    ver_meta = tracking._file_metadata(resolved)
    with tracking._read_tracker_lock:
        td = tracking._task_data("t-borderline-binge")
        td["gen_coverage"][resolved] = (ver_meta, [(205, 210)], 20_000)

    raw = read_file_tool(str(target), offset=1, limit=200, task_id="t-borderline-binge")
    assert len(raw.encode("utf-8")) <= 16_384
    res = _j(raw)
    assert not res.get("error"), res
    # Must NOT silently offload 180+ valid lines or slice line 200 mid-line!
    assert res.get("truncated_by") is None
    served_lines = res["content"].splitlines()
    assert len(served_lines) == 200
    assert served_lines[-1] == f"200|{'b' * base_w}"
    assert "_warning" not in res

    # Next smaller read has wire headroom and surfaces the deferred binge warning.
    raw_next = read_file_tool(str(target), offset=201, limit=4, task_id="t-borderline-binge")
    assert len(raw_next.encode("utf-8")) <= 16_384
    res_next = _j(raw_next)
    assert "_warning" in res_next

    # Direct _apply_read_warnings check: never slice committed content when _warning pushes past max_wire_bytes.
    intact_content = "1|" + ("x" * 16_240)
    payload = {"content": intact_content, "total_lines": 1, "file_size": 16_240, "truncated": False}
    out_raw = _apply_read_warnings(payload, "/tmp/intact.txt", count=1, cum_chars=40_000, max_wire_bytes=16_384)
    assert len(out_raw.encode("utf-8")) <= 16_384
    out_parsed = _j(out_raw)
    assert out_parsed["content"] == intact_content
    assert "_warning" not in out_parsed


def test_concurrent_est_count_drift_enforces_wire_cap_and_drops_stale_warning(tmp_path):
    target = tmp_path / "drift.txt"
    target.write_text(
        "".join(f"drift-{i:03d}-{'d' * 95}\n" for i in range(1, 301)),
        encoding="utf-8",
    )

    # Simulate _peek_read_warning_state seeing est_count=4 before a concurrent tool call resets consecutive->0.
    with patch("tools.builtin.files.tool._peek_read_warning_state", return_value=(4, 0)):
        raw4 = read_file_tool(str(target), offset=1, limit=300, task_id="t-drift-4")
    assert len(raw4.encode("utf-8")) <= 16_384
    res4 = _j(raw4)
    assert not res4.get("error"), res4
    assert res4["truncated_by"] == "offload"
    assert "_warning" not in res4

    # Simulate est_count=3 racing down to actual count=1 on a short read: stale consecutive _warning must be dropped.
    small = tmp_path / "small_drift.txt"
    small.write_text("alpha\nbeta\n", encoding="utf-8")
    with patch("tools.builtin.files.tool._peek_read_warning_state", return_value=(3, 0)):
        res3 = _j(read_file_tool(str(small), offset=1, limit=10, task_id="t-drift-3"))
    assert not res3.get("error"), res3
    assert "_warning" not in res3


@pytest.mark.platforms("linux")
def test_surrogateescape_filenames_and_paths_do_not_raise_unicode_encode_error(tmp_path):
    import os
    from tools.builtin.files.models import directory_listing

    bad_dir_bytes = os.fsencode(tmp_path) + b"/surr_dir_\xff"
    os.mkdir(bad_dir_bytes)
    for idx in range(25):
        p_bytes = bad_dir_bytes + f"/item_{idx:02d}_".encode("ascii") + b"\xfe.txt"
        with open(p_bytes, "wb") as fh:
            fh.write(b"ok\n")

    bad_dir_str = os.fsdecode(bad_dir_bytes)
    listed = directory_listing(bad_dir_str, structured=False, max_chars=600)
    assert listed["is_directory"] is True
    assert listed["truncated"] is True

    listed_struct = directory_listing(bad_dir_str, structured=True, max_chars=600)
    assert listed_struct["is_directory"] is True
    assert isinstance(listed_struct["entries"], list)

    big_bad_bytes = bad_dir_bytes + b"/big_\xff.txt"
    with open(big_bad_bytes, "wb") as fh:
        fh.write(("".join(f"row-{i:03d}-{'s' * 95}\n" for i in range(1, 260))).encode("utf-8"))
    raw = read_file_tool(os.fsdecode(big_bad_bytes), task_id="t-surr")
    assert len(raw.encode("utf-8", errors="replace")) <= 16_384
    res = _j(raw)
    assert not res.get("error"), res
    assert res["truncated_by"] == "offload"


def test_apply_read_size_policy_clears_both_stale_truncated_by_and_truncated_lines():
    from tools.builtin.files.tool import _apply_read_size_policy

    result_dict = {
        "content": "1|short",
        "total_lines": 1,
        "file_size": 5,
        "truncated": False,
        "truncated_by": "offload",
        "truncated_lines": True,
    }
    _apply_read_size_policy(
        result_dict, "1|short", 1, 10, 1, "/tmp/short.txt", "/tmp/short.txt", max_wire_bytes=16_384
    )
    assert "truncated_by" not in result_dict
    assert "truncated_lines" not in result_dict


def test_build_read_offload_preview_small_budget_with_intact_first_line_sets_clamped_false():
    # Budget 30 is smaller than marker_probe_bytes, while line 0 ("1|short", 7 B) fits intact.
    preview, head_kept, clamped = _build_read_offload_preview(
        "1|short\n2|" + ("x" * 200), max_preview_bytes=30
    )
    assert preview == "1|short"
    assert head_kept == 1
    assert clamped is False

    # When line 0 itself exceeds budget 30, clamped must be True.
    preview_c, head_kept_c, clamped_c = _build_read_offload_preview(
        "1|" + ("x" * 100) + "\n2|end", max_preview_bytes=30
    )
    assert len(preview_c) <= 30
    assert head_kept_c == 1
    assert clamped_c is True
