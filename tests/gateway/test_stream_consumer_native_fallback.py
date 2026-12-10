"""Tests for the stream consumer's native-streaming fallback closing open streams."""

import pytest


class TestNativeFallbackStreamClose:
    """Verify that native streaming fallback closes open streams."""

    @pytest.mark.asyncio
    async def test_seed_success_first_frame_fails_still_finalizes(self):
        """Seed frame opens stream bubble, first content frame fails → finalize called.

        This is the critical edge case: seed frame has length 0 but opens the
        WeCom typing bubble. If the first content frame fails, we must still
        finalize based on _native_stream_opened, not _native_last_pushed_len.
        """
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
        from gateway.platforms.base import BasePlatformAdapter

        class MockAdapter(BasePlatformAdapter):
            MAX_MESSAGE_LENGTH = 4096
            SUPPORTS_MESSAGE_EDITING = False
            SUPPORTS_NATIVE_STREAMING = True

            def __init__(self):
                self._typing_paused = set()
                self.send_stream_frame_calls = []
                self.send_calls = []
                self.should_fail_first_content = True

            def supports_native_streaming(self, chat_type=None, metadata=None):
                return True

            async def send_stream_frame(
                self, text, *, finalize=False, chat_id=None, reply_to=None, **kwargs
            ):
                call_info = {"text_len": len(text), "finalize": finalize, "text_preview": text[:20]}
                self.send_stream_frame_calls.append(call_info)

                # Seed frame (empty) always succeeds
                if len(text) == 0 and not finalize:
                    return True

                # First non-seed, non-finalize frame fails
                if self.should_fail_first_content and len(text) > 0 and not finalize:
                    self.should_fail_first_content = False
                    raise RuntimeError("first content frame failed")

                # Finalize frames and subsequent content frames succeed
                return True

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                self.send_calls.append({"content_preview": content[:20]})
                return type("SendResult", (), {"success": True, "message_id": "msg-1"})()

        MockAdapter.__abstractmethods__ = frozenset()
        adapter = MockAdapter()
        cfg = StreamConsumerConfig(chat_type="dm", cursor="", edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat-1", cfg)

        # Send short content to minimize frame count
        consumer.on_delta("X")

        import asyncio
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)
        consumer.finish()
        await task

        # Verify: seed succeeded, then finalize was attempted (not skipped)
        assert len(adapter.send_stream_frame_calls) >= 2
        # First call: seed (length 0)
        assert adapter.send_stream_frame_calls[0]["text_len"] == 0
        assert not adapter.send_stream_frame_calls[0]["finalize"]

        # At least one finalize call should have been made. This is the core
        # invariant: finalize is driven by _native_stream_opened (the seed
        # opened the bubble), NOT by _native_last_pushed_len — so even though
        # the seed had length 0 and the first content frame failed, finalize
        # must still be attempted to close the typing bubble.
        finalize_calls = [c for c in adapter.send_stream_frame_calls if c["finalize"]]
        assert len(finalize_calls) >= 1, "Finalize should be called even though seed had length 0"

        # Fire-and-forget (14c49c781a): with the throttle removed, the 1-char
        # content "X" is pushed immediately as an intermediate frame instead of
        # being buffered. That frame fails per the mock, so a proactive send()
        # fallback IS expected to deliver the content reliably. (Under the old
        # _MIN_NEW_VISIBLE_CHARS=60 gate this tiny frame was never sent, so the
        # previous assertion of zero send() fallbacks no longer holds.)
        assert len(adapter.send_calls) == 1
        assert adapter.send_calls[0]["content_preview"] == "X"

    @pytest.mark.asyncio
    async def test_native_fallback_closes_stream_on_success(self):
        """When native fails mid-stream, best-effort finalize succeeds."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
        from gateway.platforms.base import BasePlatformAdapter

        import asyncio
        first_content_frame = asyncio.Event()
        failed_content_frame = asyncio.Event()
        class MockAdapter(BasePlatformAdapter):
            MAX_MESSAGE_LENGTH = 4096
            SUPPORTS_MESSAGE_EDITING = False
            SUPPORTS_NATIVE_STREAMING = True

            def __init__(self):
                self._typing_paused = set()
                self.frames = []
                self.frame_count = 0

            def supports_native_streaming(self, chat_type=None, metadata=None):
                return True

            async def send_stream_frame(
                self, text, *, finalize=False, chat_id=None, reply_to=None, **kwargs
            ):
                self.frame_count += 1
                self.frames.append({"text": text, "finalize": finalize})
                if self.frame_count == 2:
                    first_content_frame.set()
                # First 2 frames succeed, 3rd fails (non-expired error)
                if self.frame_count == 3:
                    failed_content_frame.set()
                    raise RuntimeError("network error")
                # 4th frame (finalize in fallback) succeeds
                return True

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                self.frames.append({"send": content})
                return type("SendResult", (), {"success": True, "message_id": "msg-1"})()

        MockAdapter.__abstractmethods__ = frozenset()
        adapter = MockAdapter()
        cfg = StreamConsumerConfig(chat_type="dm", cursor="", edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat-1", cfg)

        # Keep the failing third frame non-final: seed, first content ACK, then failed content.
        task = asyncio.create_task(consumer.run())
        consumer.on_delta("First frame content that exceeds the threshold.")
        await asyncio.wait_for(first_content_frame.wait(), timeout=5)
        consumer.on_delta(" Second frame content also exceeds threshold.")
        await asyncio.wait_for(failed_content_frame.wait(), timeout=5)
        consumer.finish()
        await task

        # Should have: seed, frame1, frame2, (frame3 fails), finalize in fallback
        # After fix #3: best-effort finalize closes the typing bubble but does NOT
        # mark content_delivered. The fallback send() will deliver content reliably.
        assert len([f for f in adapter.frames if f.get("finalize")]) >= 1
        # Fallback send() IS expected to fire (content delivery via proactive send)
        assert len([f for f in adapter.frames if "send" in f]) == 1

    @pytest.mark.asyncio
    async def test_native_fallback_falls_to_send_on_finalize_fail(self):
        """When native fails and finalize also fails, falls through to send()."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
        from gateway.platforms.base import BasePlatformAdapter

        class MockAdapter(BasePlatformAdapter):
            MAX_MESSAGE_LENGTH = 4096
            SUPPORTS_MESSAGE_EDITING = False
            SUPPORTS_NATIVE_STREAMING = True

            def __init__(self):
                self._typing_paused = set()
                self.frames = []
                self.frame_count = 0

            def supports_native_streaming(self, chat_type=None, metadata=None):
                return True

            async def send_stream_frame(
                self, text, *, finalize=False, chat_id=None, reply_to=None, **kwargs
            ):
                self.frame_count += 1
                self.frames.append({"text": text, "finalize": finalize})
                # All frames fail (simulating complete stream failure)
                if self.frame_count >= 2:
                    raise RuntimeError("stream dead")
                return True

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                self.frames.append({"send": content})
                return type("SendResult", (), {"success": True, "message_id": "msg-1"})()

        MockAdapter.__abstractmethods__ = frozenset()
        adapter = MockAdapter()
        cfg = StreamConsumerConfig(chat_type="dm", cursor="", edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat-1", cfg)

        consumer.on_delta("Content that will cause stream to fail.")

        import asyncio
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.1)
        consumer.finish()
        await task

        # Finalize failed → should fall through to send()
        assert len([f for f in adapter.frames if "send" in f]) == 1
