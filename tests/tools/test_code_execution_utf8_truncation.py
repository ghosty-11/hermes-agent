"""UTF-8 multibyte boundary safety for execute_code stdout truncation and _BoundedBuffer."""

import pytest

from tools import code_execution_tool
from tools.code_kernel import _BoundedBuffer
from tools.results import head_tail_split

CJK_3B = "龍"    # U+9F8D, 3 UTF-8 bytes
EMOJI_4B = "🐉"  # U+1F409, 4 UTF-8 bytes


@pytest.fixture
def patched_stdout(monkeypatch):
    monkeypatch.setattr(code_execution_tool, "_spill_full_stdout", lambda _text, _env=None: None)
    return code_execution_tool


@pytest.mark.parametrize("char", [CJK_3B, EMOJI_4B])
@pytest.mark.parametrize("cut_side", ["head", "tail"])
@pytest.mark.parametrize("delta", [0, 1, 2, 3])
def test_truncate_stdout_text_utf8_boundaries(patched_stdout, monkeypatch, char, cut_side, delta):
    cap = 100
    monkeypatch.setattr(patched_stdout, "MAX_STDOUT_BYTES", cap)
    head_bytes, tail_bytes = head_tail_split(cap)
    ch_len = len(char.encode("utf-8"))
    total_target = cap + 64
    cut = head_bytes if cut_side == "head" else (total_target - tail_bytes)
    prefix_len = max(0, cut - delta)
    rem = total_target - prefix_len
    repeat, extra = divmod(rem, ch_len)
    payload = ("a" * prefix_len) + (char * repeat) + ("a" * extra)
    assert len(payload.encode("utf-8")) == total_target

    text, meta = patched_stdout._truncate_stdout_text(payload)

    assert "\ufffd" not in text
    assert meta["stdout_truncated"] is True
    assert meta["stdout_bytes_total"] == total_target
    assert meta["stdout_bytes_captured"] <= cap
    assert meta["stdout_bytes_captured"] + meta["stdout_bytes_omitted"] == total_target
    assert "OUTPUT TRUNCATED" in text
    assert f"{meta['stdout_bytes_omitted']:,} bytes omitted" in text


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_truncate_stdout_text_exact_ascii_bounds(patched_stdout, monkeypatch, offset):
    cap = 100
    monkeypatch.setattr(patched_stdout, "MAX_STDOUT_BYTES", cap)
    payload = "x" * (cap + offset)
    text, meta = patched_stdout._truncate_stdout_text(payload)
    if offset <= 0:
        assert text == payload
        assert meta["stdout_truncated"] is False
        assert meta["stdout_bytes_captured"] == len(payload)
        assert meta["stdout_bytes_omitted"] == 0
    else:
        assert meta["stdout_truncated"] is True
        assert meta["stdout_bytes_captured"] == cap
        assert meta["stdout_bytes_omitted"] == 1
        assert "OUTPUT TRUNCATED" in text


def test_truncate_stdout_text_nul_ansi_and_surrogate(patched_stdout, monkeypatch):
    monkeypatch.setattr(patched_stdout, "MAX_STDOUT_BYTES", 100)
    nul_payload = "A\x00B\x01\x1b[31merr\x1b[0m\n" * 20
    text, meta = patched_stdout._truncate_stdout_text(nul_payload)
    assert "\ufffd" not in text
    assert meta["stdout_bytes_captured"] <= 100
    assert text.startswith("A\x00B")

    surrogate_payload = ("a" * 39) + "\udcff" + ("b" * 120)
    text_s, meta_s = patched_stdout._truncate_stdout_text(surrogate_payload)
    assert isinstance(text_s, str)
    assert meta_s["stdout_bytes_captured"] <= 100


@pytest.mark.parametrize("char", [CJK_3B, EMOJI_4B])
@pytest.mark.parametrize("delta", [0, 1, 2, 3])
def test_bounded_buffer_utf8_boundaries(char, delta):
    cap = 32
    ch_bytes = char.encode("utf-8")
    prefix = b"a" * (cap - delta)
    payload = prefix + ch_bytes * 4

    buf = _BoundedBuffer()
    buf.append(payload, cap)
    assert len(buf.head) <= cap
    out = buf.drain()

    assert "\ufffd" not in out
    assert out.startswith("a" * (cap - delta))


def test_bounded_buffer_streaming_chunks_and_reuse():
    # Split cleanly below cap: full multibyte sequence must survive intact.
    emoji = EMOJI_4B.encode("utf-8")
    buf = _BoundedBuffer()
    buf.append(b"hi" + emoji[:2], 32)
    buf.append(emoji[2:] + b"!", 32)
    assert buf.drain() == f"hi{EMOJI_4B}!"

    # Truncated mid-character before cap: follow-up continuation bytes must be dropped.
    buf.append(b"a" * 9 + emoji[:3], 10)
    assert len(buf.head) <= 10
    buf.append(emoji[3:] + b"tail", 10)
    assert len(buf.head) <= 10
    drained = buf.drain()
    assert "\ufffd" not in drained
    assert drained.startswith("a" * 9)

    # Chunk ends exactly at cap with incomplete sequence, then next chunk arrives.
    buf.append(b"b" * 8 + emoji[:2], 10)
    buf.append(emoji[2:] + b"more", 10)
    drained = buf.drain()
    assert "\ufffd" not in drained
    assert drained.startswith("b" * 8)

    # Buffer resets cleanly after drain.
    buf.append(b"ok", 10)
    assert buf.drain() == "ok"


def test_bounded_buffer_invalid_raw_bytes():
    buf = _BoundedBuffer()
    raw = b"ok\x00\xff\xfe" + b"x" * 64
    buf.append(raw, 32)
    assert len(buf.head) <= 32
    drained = buf.drain()
    assert drained.startswith("ok\x00")
    assert "\ufffd" in drained

    # Short invalid bytes (below cap) remain untouched and decode safely.
    short_raw = b"ok\x00\xff\xfe"
    buf.append(short_raw, 32)
    assert len(buf.head) == len(short_raw)
    assert buf.drain() == "ok\x00\ufffd\ufffd"
