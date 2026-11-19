"""Unknown acknowledgements retain model text and cannot authorize another inline effect.

A fake server knowing that a request landed is not evidence available to the consumer. The
canonical handoff remains unresolved; legacy delivery flags never confirm guessed bytes.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import DEFAULT_STREAMING_CURSOR
from gateway.platforms.base import SendResult
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.waiting import async_wait_until

_TIMED_OUT = SendResult(success=False, error="Timed out", retryable=False)
_RESET = SendResult(success=False, retryable=False,
    error="Server disconnected without sending a response.",
    raw_response={"delivery_uncertain": True})


def _landing_adapter(delivered: list, *, fail_first: bool = True, failure=_TIMED_OUT) -> MagicMock:
    async def send(**kwargs):
        delivered.append(kwargs["content"])
        if fail_first and len(delivered) == 1:
            return failure
        return SendResult(success=True, message_id=f"m{len(delivered)}")

    adapter = MagicMock()
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.send = AsyncMock(side_effect=send)
    adapter.edit_message = AsyncMock(return_value=SendResult(success=True, message_id="m1"))
    adapter.delete_message = AsyncMock(return_value=True)
    return adapter


def _assert_unknown(consumer, final, *, owed=None):
    owner = consumer.delivery_handoff_for_final(final)
    assert owner is not None and owner.ambiguous and not owner.complete
    assert owner.source_content == final
    assert owner.owed == (final if owed is None else owed)
    return owner


def _telegram_flagged(adapter):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    for flag in ("RESEND_FINAL_ON_EMPTY_STREAM_FALLBACK", "FALLBACK_ON_FINAL_EDIT_FLOOD"):
        setattr(adapter, flag, getattr(TelegramAdapter, flag))
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [_TIMED_OUT, _RESET], ids=["timeout", "reset_after_write"])
@pytest.mark.parametrize("shape", ["short_final", "streamed_preview"])
async def test_unknown_first_send_retains_the_whole_final_without_continuing(shape, failure):
    delivered = []
    consumer = GatewayStreamConsumer(_landing_adapter(delivered, failure=failure), "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    if shape == "short_final":
        final = "Short answer."
        consumer.on_delta(final)
        consumer.finish()
        await asyncio.wait_for(consumer.run(), 10)
        assert delivered == [final]
    else:
        consumer.on_delta("first part ")
        task = asyncio.create_task(consumer.run())
        await async_wait_until(lambda: delivered, timeout=5)
        consumer.on_delta("second part.")
        consumer.finish()
        await asyncio.wait_for(task, 10)
        final = "first part second part."
        assert delivered == ["first part "]
    _assert_unknown(consumer, final)
    before = list(delivered)
    await consumer._send_fallback_final(final)
    assert delivered == before


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True], ids=["returned", "raised"])
async def test_unknown_fresh_final_never_rewrites_or_deletes_the_known_preview(raises):
    delivered = []
    adapter = _landing_adapter(delivered, fail_first=False)
    consumer = GatewayStreamConsumer(adapter, "chat", StreamConsumerConfig(edit_interval=0.01))
    await consumer._send_or_edit("Here is the")

    async def lost_ack(**kwargs):
        delivered.append(kwargs["content"])
        if raises:
            raise TimeoutError("Timed out")
        return _TIMED_OUT

    adapter.send.side_effect = lost_ack
    adapter.prefers_fresh_final_streaming = MagicMock(return_value=True)
    final = "Here is the full answer."
    await consumer._send_or_edit(final, finalize=True)
    owner = _assert_unknown(consumer, final)
    assert owner.to_record()["acknowledged_carriages"] == [{"message_id": "m1", "text": "Here is the"}]
    await consumer._send_or_edit(final, finalize=True)
    assert delivered == ["Here is the", final]
    adapter.edit_message.assert_not_called()
    adapter.delete_message.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_complete_preview_is_not_confirmed_or_repeated_on_finish():
    delivered = []
    consumer = GatewayStreamConsumer(_telegram_flagged(_landing_adapter(delivered)), "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    final = "The whole answer."
    consumer.on_delta(final)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: delivered, timeout=5)
    consumer.finish()
    await asyncio.wait_for(task, 10)
    assert delivered == [final]
    _assert_unknown(consumer, final)


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["", DEFAULT_STREAMING_CURSOR], ids=["no_cursor", "default_cursor"])
@pytest.mark.parametrize("rest", ["y = 2\n```\nDone.", "```", ""], ids=["more-code", "closing-fence", "no-tail"])
async def test_unknown_open_code_preview_retains_model_text_without_display_decorations(rest, cursor):
    delivered = []
    consumer = GatewayStreamConsumer(_telegram_flagged(_landing_adapter(delivered)), "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=cursor))
    first = "Code:\n```python\nx = 1\n"
    consumer.on_delta(first)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: delivered, timeout=5)
    first_attempt = list(delivered)
    consumer.on_delta(rest)
    consumer.finish()
    await asyncio.wait_for(task, 10)
    assert delivered == first_attempt
    _assert_unknown(consumer, first + rest)


@pytest.mark.asyncio
@pytest.mark.parametrize("preview,rest", [
    ("Code:\n```python\ndef f():\n    result = fo", "o()\n    return result\n```"),
    ("Code:\n```python\ndef f():\n", "    return 1\n```"),
    ("```python\nx = fo", "o(1)\n```"),
], ids=["indented-identifier", "line-start", "first-code-line"])
async def test_unknown_code_prefix_cannot_authorize_a_repeated_line(preview, rest):
    delivered = []
    consumer = GatewayStreamConsumer(_telegram_flagged(_landing_adapter(delivered)), "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta(preview)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: delivered, timeout=5)
    first_attempt = list(delivered)
    consumer.on_delta(rest)
    consumer.finish()
    await asyncio.wait_for(task, 10)
    assert delivered == first_attempt
    _assert_unknown(consumer, preview + rest)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_raises", [False, True], ids=["returned", "raised"])
async def test_unknown_continuation_keeps_the_known_head_and_only_the_unresolved_tail(tail_raises):
    delivered = []
    adapter = _telegram_flagged(_landing_adapter(delivered, fail_first=False))
    adapter.edit_message = AsyncMock(return_value=SendResult(success=False, error="message cannot be edited"))

    def transport(**kwargs):
        delivered.append(kwargs["content"])
        if len(delivered) == 1:
            return SendResult(success=True, message_id="known-head")
        if tail_raises:
            raise TimeoutError("Timed out")
        return _TIMED_OUT

    adapter.send.side_effect = transport
    consumer = GatewayStreamConsumer(adapter, "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta("first part ")
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: delivered, timeout=5)
    consumer.on_delta("second part.")
    consumer.finish()
    await asyncio.wait_for(task, 10)
    owner = _assert_unknown(consumer, "first part second part.", owed="second part.")
    assert owner.to_record()["acknowledged_carriages"] == [{"message_id": "known-head", "text": "first part "}]
    await consumer._send_fallback_final("first part second part.")
    assert delivered == ["first part ", "second part."]


def _timing_out_telegram(delivered, *, confirmed_head=False):
    """Real Telegram send path; the owned bot loses acknowledgements after the optional known head."""
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from telegram.error import TimedOut

    def transport(text):
        delivered.append(text)
        if confirmed_head and len(delivered) == 1:
            return SimpleNamespace(message_id=101)
        raise TimedOut("Timed out")

    telegram = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"rich_messages": True}))
    telegram._telegram_chat_outbound_slot_secs = 0
    bot = telegram._bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=lambda **kwargs: transport(kwargs["text"]))
    bot.do_api_request = AsyncMock(side_effect=lambda method, api_kwargs: transport(api_kwargs["rich_message"]["markdown"]))
    adapter = _telegram_flagged(_landing_adapter(delivered))
    adapter.format_message = telegram.format_message
    adapter._resume_partial_send = telegram._resume_partial_send
    adapter.edit_message = AsyncMock(return_value=SendResult(success=False, error="message cannot be edited"))

    async def send(*, chat_id, content, reply_to=None, metadata=None):
        return await telegram.send(chat_id, content, reply_to, metadata)

    adapter.send.side_effect = send
    return adapter


async def _stream_then_tail(adapter, delivered, tail):
    consumer = GatewayStreamConsumer(adapter, "123",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta("first part ")
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: delivered, timeout=5)
    consumer.on_delta(tail)
    consumer.finish()
    await asyncio.wait_for(task, 10)
    return consumer


_SPLIT = "." * 3000
_SITES = ["short_final", "preview", "fallback_final", "fresh_final", "empty_fallback"]


async def _send_split_answer(site, adapter, delivered):
    if site == "fallback_final":
        return await _stream_then_tail(adapter, delivered, _SPLIT)
    consumer = GatewayStreamConsumer(adapter, "123",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    if site == "short_final":
        consumer.on_delta(_SPLIT)
        consumer.finish()
        await asyncio.wait_for(consumer.run(), 10)
    elif site == "preview":
        consumer.on_delta(_SPLIT)
        task = asyncio.create_task(consumer.run())
        await async_wait_until(lambda: delivered, timeout=5)
        consumer.on_delta(" tail")
        consumer.finish()
        await asyncio.wait_for(task, 10)
    elif site == "fresh_final":
        await consumer._try_fresh_final(_SPLIT)
    else:
        await consumer._send_empty_fallback_final(_SPLIT)
    return consumer


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_unknown_telegram_split_retains_every_unconfirmed_source_byte_without_repeating(site):
    delivered = []
    adapter = _timing_out_telegram(delivered, confirmed_head=site == "fallback_final")
    consumer = await _send_split_answer(site, adapter, delivered)
    final = "first part " + _SPLIT if site == "fallback_final" else _SPLIT + " tail" if site == "preview" else _SPLIT
    _assert_unknown(consumer, final, owed=_SPLIT if site == "fallback_final" else final)
    assert sum(body.count(".") for body in delivered) <= len(_SPLIT)
    first_attempts = list(delivered)
    await consumer._send_fallback_final(final)
    assert delivered == first_attempts


@pytest.mark.asyncio
async def test_unknown_rich_continuation_never_confirms_the_table_or_repeats_the_known_head():
    delivered = []
    tail = "| a | b |\n|---|---|\n| 1 | 2 |\n\n" + "." * 3000
    adapter = _timing_out_telegram(delivered, confirmed_head=True)
    consumer = await _stream_then_tail(adapter, delivered, tail)
    owner = _assert_unknown(consumer, "first part " + tail, owed=tail)
    assert owner.to_record()["acknowledged_carriages"] == [{"message_id": "101", "text": "first part "}]
    first_attempts = list(delivered)
    await consumer._send_fallback_final("first part " + tail)
    assert delivered == first_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [_TIMED_OUT, _RESET], ids=["timeout", "reset_after_write"])
async def test_unknown_oversized_head_retains_the_full_model_without_sending_the_tail(failure):
    delivered = []
    adapter = _landing_adapter(delivered, failure=failure)
    adapter.MAX_MESSAGE_LENGTH = 650
    adapter.truncate_message = MagicMock(side_effect=lambda text, limit: [text[:limit], text[limit:]])
    answer = "H" * 550 + "T" * 250
    consumer = GatewayStreamConsumer(adapter, "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta(answer)
    consumer.finish()
    await asyncio.wait_for(consumer.run(), 10)
    assert delivered == ["H" * 550]
    _assert_unknown(consumer, answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks,first_attempt", [
    (["Here:\n```python\nprint(1)"], "Here:\n```python\nprint(1)\n```"),
    (["```pyt", "hon\nx = 1\n```"], "```pyt\n```"),
], ids=["final-open-code", "split-language-tag"])
async def test_unknown_code_display_closure_never_enters_the_canonical_model(chunks, first_attempt):
    delivered = []
    adapter = _telegram_flagged(_landing_adapter(delivered))
    adapter.REQUIRES_EDIT_FINALIZE = True
    consumer = GatewayStreamConsumer(adapter, "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta(chunks[0])
    task = asyncio.create_task(consumer.run())
    for rest in chunks[1:]:
        await async_wait_until(lambda: delivered, timeout=5)
        consumer.on_delta(rest)
    consumer.finish()
    await asyncio.wait_for(task, 10)
    assert delivered == [first_attempt]
    _assert_unknown(consumer, "".join(chunks))
