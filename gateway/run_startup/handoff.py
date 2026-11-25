"""The CLI→platform handoff family for GatewayRunner.

Split out of ``gateway/run_startup.py``; ``GatewayStartupMixin`` inherits it, so these stay
bound onto ``GatewayRunner`` through the MRO. ``gateway.run`` internals are imported lazily
inside method bodies (import cycle), so ``patch("gateway.run.X")`` keeps intercepting them at
call time.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Optional

from agent.i18n import t
from gateway.config import Platform
from gateway.delivery import looks_like_telegram_private_chat_id
from gateway.platforms.event import MessageEvent
from gateway.run_shutdown import _send_error
from gateway.session import SessionSource, build_session_key

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")
# What adapters' ``get_chat_info`` reports for a chat every member reads (a handoff home that is no DM).
_HANDOFF_SHARED_CHAT_TYPES = frozenset({"group", "channel", "forum", "room", "supergroup", "thread"})


class GatewayStartupHandoffMixin:
    """Destination resolution, repointing and the synthetic turn of one CLI→platform handoff."""

    @dataclasses.dataclass
    class _HandoffDestination:
        """Resolved destination for one handoff row."""
        platform: Platform
        platform_name: str
        transport: Any
        home: Any
        home_chat_id: str
        effective_thread_id: Optional[str]
        source: SessionSource
        handoff_config: Any

    def _handoff_resolve_scope(self, profile_name: Optional[str]):
        """Return (config, adapters) for the profile that queued the handoff. For a secondary
        profile the watcher already entered _profile_runtime_scope, so a fresh load resolves THAT
        profile's config; fail closed — self.config would deliver to the WRONG chat."""
        from gateway.run import load_gateway_config
        if not profile_name or profile_name == "default":
            return self.config, self.adapters
        secondary = (self._profile_adapters or {}).get(profile_name)
        if not secondary:
            raise RuntimeError(f"profile '{profile_name}' has no live adapters in this gateway")
        try:
            return load_gateway_config(), secondary
        except Exception as exc:
            logger.error(
                "Handoff: could not load config for profile %s; failing the handoff instead of "
                "delivering via the primary's config", profile_name, exc_info=True,
            )
            raise RuntimeError(f"could not load config for profile '{profile_name}': {exc}") from exc

    async def _handoff_resolve_destination(
        self, row: dict[str, Any], profile_name: Optional[str]
    ) -> GatewayStartupHandoffMixin._HandoffDestination:
        """Resolve platform, transport, home channel, thread and destination source for a row."""
        from gateway.delivery import resolve_delivery_transport
        cli_session_id = row["id"]
        platform_name = (row.get("handoff_platform") or "").strip().lower()
        if not platform_name:
            raise RuntimeError("handoff_platform is empty")
        try:
            platform = Platform(platform_name)
        except (ValueError, KeyError):
            raise RuntimeError(f"unknown platform '{platform_name}'")
        handoff_config, handoff_adapters = self._handoff_resolve_scope(profile_name)
        # Alias-aware transport: a relay-fronted gateway registers ONE Platform.RELAY adapter fronting
        # N logical platforms, so a literal adapters.get() would miss a deliverable one.
        transport = resolve_delivery_transport(platform, handoff_config, handoff_adapters)
        if not transport:
            raise RuntimeError(f"platform '{platform_name}' is not active in this gateway")
        home = handoff_config.get_home_channel(platform)
        if not home or not home.chat_id:
            raise RuntimeError(
                f"no home channel configured for {platform_name}; run /sethome on the desired chat first"
            )
        home_chat_id = str(home.chat_id)
        # Fresh thread for the handoff's own scrollback; None when unsupported or creation failed.
        cli_title = row.get("title") or cli_session_id[:8]
        try:
            new_thread_id = await transport.adapter.create_handoff_thread(
                home_chat_id, t("gateway.startup.handoff_thread_title", title=cli_title),
            )
        except Exception as exc:
            logger.debug("Handoff: create_handoff_thread raised on %s: %s", platform_name, exc, exc_info=True)
            new_thread_id = None
        effective_thread_id = new_thread_id or (str(home.thread_id) if home.thread_id else None)
        # Telegram private-chat DM topics use the DM-topic source shape (user_id == chat_id) so the
        # synthetic turn binds the same key later inbound turns arrive on (`dm`, not `thread`).
        is_telegram_private_chat = (
            platform == Platform.TELEGRAM and looks_like_telegram_private_chat_id(home_chat_id)
        )
        is_thread = bool(new_thread_id) and not is_telegram_private_chat
        chat_type = "thread" if is_thread else "dm"
        scope_id = None
        if platform == Platform.TELEGRAM and not is_telegram_private_chat:
            # The Telegram adapter keys forum-topic replies ``group:<chat>:<topic>`` (never
            # ``thread``); bind the handoff on the same slot.
            chat_type = "group"
        if platform == Platform.SLACK:
            # Slack keys a thread reply on the parent channel's type ("dm" for a D… channel, else
            # "group") plus the workspace id — never on a "thread" slot. Mirror the adapter's inbound
            # source shape or the first reply after a restart lands on a different key (#111896).
            chat_type = "dm" if home_chat_id.startswith("D") else "group"
            scope_for_chat = getattr(transport.adapter, "scope_id_for_chat", None)
            scope_id = home.scope_id or (scope_for_chat(home_chat_id) if callable(scope_for_chat) else None)
        if platform == Platform.MATRIX or (not is_thread and platform not in (Platform.TELEGRAM, Platform.SLACK)):
            # Matrix keys replies on the room's type (#112918); a turn in no fresh thread keeps the home's
            # real type on every platform: a group home is not a DM (its DM-only statuses, #101003).
            chat_type = await self._handoff_home_chat_type(transport.adapter, home_chat_id, platform)
        # Discord builds in-thread messages with ``chat_id == thread id``: key on the thread's OWN id.
        dest_source = SessionSource(
            platform=platform,
            chat_id=str(effective_thread_id) if (
                is_thread and platform == Platform.DISCORD and effective_thread_id
            ) else home_chat_id,
            chat_name=home.name,
            chat_type=chat_type,
            user_id=home_chat_id if is_telegram_private_chat else "system:handoff",
            user_name="Handoff", thread_id=effective_thread_id, profile=profile_name,
            scope_id=scope_id,
        )
        # The handoff turn answers through the queuing profile's own bot; naming it keeps the
        # turn's authorization home and the saved receiving bot on that profile, not a primary guess.
        self._canonicalize(dest_source, transport_profile=profile_name)
        return self._HandoffDestination(
            platform=platform, platform_name=platform_name, transport=transport, home=home,
            home_chat_id=home_chat_id, effective_thread_id=effective_thread_id, source=dest_source,
            handoff_config=handoff_config,
        )

    @staticmethod
    async def _handoff_home_chat_type(adapter, home_chat_id: str, platform: Platform) -> str:
        """The home chat's type by the adapter's own ``get_chat_info``. Matrix and Discord key a room or
        guild channel ``group`` (unknown/failed → ``group``, the common handoff target); elsewhere the
        reported shared label is kept, and an unclassifiable home keeps ``dm``."""
        try:
            info = await adapter.get_chat_info(home_chat_id)
        except Exception:
            logger.debug("Handoff: get_chat_info failed for %s", home_chat_id, exc_info=True)
            info = None
        kind = str(info.get("type") or "").strip().lower() if isinstance(info, dict) else ""
        if platform in (Platform.MATRIX, Platform.DISCORD):
            return "dm" if kind == "dm" else "group"
        return kind if kind in _HANDOFF_SHARED_CHAT_TYPES else "dm"

    def _handoff_session_key(self, dest, profile_name: Optional[str]) -> str:
        """Destination session_key by the adapters' own rules. Thread keys omit user_id so the next
        message shares it. Namespaced to the queuing profile (else a multiplexed gateway builds
        ``agent:main:...`` while the profile's adapter routes on ``agent:<profile>:...``); the store
        resolver is only the root fallback. The isinstance check is load-bearing: a Mock store returns
        a truthy MagicMock."""
        platform_cfg = dest.handoff_config.platforms.get(dest.platform)
        extra = platform_cfg.extra if platform_cfg else {}
        handoff_profile = profile_name if (profile_name and profile_name != "default") else None
        if handoff_profile is None:
            try:
                store = getattr(self.async_session_store, "_store", self.async_session_store)
                resolver = getattr(store, "_resolve_profile_for_key", None)
                # Resolve the bound text channel's channel_prompt so voice input gets the same per-channel
                # context as typed messages (#50149).
                if callable(resolver):
                    resolved = resolver(dest.source)
                    if isinstance(resolved, str) and resolved.strip():
                        handoff_profile = resolved
            except Exception:
                logger.debug("Handoff: could not resolve profile namespace", exc_info=True)
        from gateway.session_dm_threads import dm_thread_key_source, session_db_for_source
        store = getattr(self.async_session_store, "_store", self.async_session_store)
        return build_session_key(
            dm_thread_key_source(dest.source, extra, lambda: session_db_for_source(store, dest.source)),
            group_sessions_per_user=extra.get("group_sessions_per_user", True),
            thread_sessions_per_user=extra.get("thread_sessions_per_user", False), profile=handoff_profile,
        )

    async def _handoff_repoint(self, dest, session_key: str, cli_session_id: str):
        """Point the destination route at the handed-off conversation; ``switch_session`` ends the
        route's prior session and reopens this one. A handoff carries the conversation the user is
        looking at: a local chat's latest ``/new`` segment, then that segment's compression tip
        (``handoff_head``), so its whole chain moves onto the lane together with the local receipt
        that guards it, and a viewer still holding it open (the Desktop that ran /handoff) follows
        it (#143286)."""
        from gateway.session_route_recovery import conversation_head, follow_hand_off, settled_handoff_db
        authority, local_owner, target = await conversation_head(self, cli_session_id)
        await settled_handoff_db(self, authority, cli_session_id)  # unresolved work keeps the route
        await self.async_session_store.get_or_create_session(dest.source)
        switched = await self.async_session_store.switch_session(session_key, target, preserve_prompt_pin=False)
        if switched is None:
            raise RuntimeError(f"could not switch session key {session_key} → {target}")
        if authority is not None:
            follow_hand_off(authority, dest.source, session_key, authority.logical_owner(target), local_owner)
        return switched

    async def _process_handoff(self, row: dict[str, Any], profile_name: Optional[str] = None) -> None:
        """Execute one handoff row; raises on failure (caller marks failed). ``profile_name`` (None =
        root) is the profile whose store queued it — load-bearing under multiplex: secondaries live in
        ``_profile_adapters`` and the key must be namespaced ``agent:<profile>:...`` or nobody reads it."""
        cli_session_id = await self._handoff_source_session_id(row, profile_name)  # before any topic opens
        dest = await self._handoff_resolve_destination(row, profile_name)
        session_key = self._handoff_session_key(dest, profile_name)
        await self._handoff_repoint_with_topic_binding(dest, session_key, cli_session_id)
        # Evict the cached AIAgent (rebuild against the CLI session_id, like /resume) and clear stale
        # running-agent state so the synthetic turn isn't queued behind it.
        self._evict_cached_agent(session_key)
        self._release_running_agent_state(session_key)
        cli_title = row.get("title") or cli_session_id[:8]
        synthetic_event = MessageEvent(
            text=(
                f"[Session was just handed off from CLI (\"{cli_title}\") to this "
                f"channel. The full prior conversation history is loaded above. "
                f"Briefly confirm you're working here and summarize what we were "
                f"working on, so the user can continue from this device.]"
            ),
            source=dest.source,
            internal=True,
        )
        logger.info(
            "Handoff: dispatching synthetic turn for CLI session %s → %s "
            "(home=%s, thread=%s, session_key=%s)",
            cli_session_id, dest.platform_name, dest.home.chat_id, dest.effective_thread_id, session_key,
        )
        # Inline _handle_message keeps success/failure observable (handle_message would detach it).
        response_text = await self._handle_message(synthetic_event)
        if not response_text:
            # Streaming may have delivered inline; the agent ran without raising — success.
            return
        # Reply into the new thread (else the home channel) via the resolved transport, so a relay-fronted
        # logical platform is stamped on the outbound frame.
        send_metadata = {"thread_id": dest.effective_thread_id} if dest.effective_thread_id else None
        try:
            result = await dest.transport.send(
                dest.platform, str(dest.home.chat_id), response_text, send_metadata,
            )
        except Exception as exc:
            raise RuntimeError(f"adapter.send failed: {exc}") from exc
        if not getattr(result, "success", True):
            raise RuntimeError(f"adapter.send failed: {_send_error(result)}")
