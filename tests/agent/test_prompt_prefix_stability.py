"""Frozen prompt-prefix fingerprint regression tests for Hermes request assembly.

Renders real ``AIAgent`` tool schemas and ``build_system_prompt_parts`` /
``build_prompt_cache_plan`` / ``compose_user_api_content`` payloads offline
(sockets hard-blocked) across simulated clock ticks (+60s, +3600s, midnight
rollover) and distinct session IDs.

Each block in wire request order is classified as ``static``, ``session_stable``,
or ``volatile``. Cumulative SHA-256 prefix fingerprints must remain
byte-identical up to the first declared dynamic boundary, and injecting a live
timestamp or session UUID into any ``static`` block must fail immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import socket
from typing import Any, Literal, Sequence
from unittest.mock import patch
import uuid

import pytest

from agent import prompt_builder as _pb
from agent.conversation_loop import _restore_or_build_system_prompt
from agent.prompt_caching import build_prompt_cache_plan
from agent.system_prompt import (
    _active_profile_line,
    _frozen_plugin_prompt_sections,
    _memory_parts,
    _plugin_section_blocks,
    _skills_prompt,
    _timestamp_line,
    build_system_prompt,
    build_system_prompt_parts,
)
from agent.turn_context import compose_user_api_content
import hermes_time
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent

BlockClass = Literal["static", "session_stable", "volatile"]
VALID_BLOCK_CLASSES: tuple[BlockClass, ...] = ("static", "session_stable", "volatile")


class PrefixFingerprintDriftError(AssertionError):
    """Raised when a frozen prefix block drifts across simulated ticks or sessions."""


@dataclass(frozen=True)
class ClassifiedBlock:
    index: int
    name: str
    classification: BlockClass
    content: str
    block_sha256: str
    cumulative_prefix_sha256: str


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_tools_json(tools: Sequence[dict[str, Any]] | None) -> str:
    return json.dumps(list(tools or []), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def render_classified_request_blocks(
    agent: Any,
    *,
    system_message: str | None = None,
    history: Sequence[dict[str, Any]] = (),
    user_message: str = "Inspect cache metrics.",
    ambient_recall: str = "",
    plugin_user_context: str = "",
) -> list[ClassifiedBlock]:
    """Render an offline Hermes request in exact wire order and classify every block."""
    parts = build_system_prompt_parts(agent, system_message=system_message)
    full_system = build_system_prompt(agent, system_message=system_message)

    # Decompose the volatile system band into its exact constituent blocks in order
    # so the first dynamic boundary inside system.volatile is pinned explicitly.
    skills_block = _skills_prompt(agent).strip()
    pre_timestamp_volatile_parts = [
        *[p.strip() for p in _memory_parts(agent) if p and p.strip()],
        *[
            p.strip()
            for p in _plugin_section_blocks(_frozen_plugin_prompt_sections(agent), "after_memory")
            if p and p.strip()
        ],
        _active_profile_line(agent).strip(),
    ]
    memory_and_profile_block = "\n\n".join(p for p in pre_timestamp_volatile_parts if p)
    timestamp_block = _timestamp_line(agent).strip()

    env_hints = _pb.build_environment_hints()
    if env_hints:
        escaped_env = env_hints.replace(
            _pb.RUNTIME_ENVIRONMENT_HEADING, "> " + _pb.RUNTIME_ENVIRONMENT_HEADING
        )
        runtime_env_block = (
            f"{_pb.RUNTIME_ENVIRONMENT_HEADING}\n\n{escaped_env}\n\n{_pb.RUNTIME_ENVIRONMENT_END}"
        ).strip()
    else:
        runtime_env_block = ""

    reconstructed_volatile = "\n\n".join(
        b for b in (skills_block, memory_and_profile_block, timestamp_block, runtime_env_block) if b
    )
    assert reconstructed_volatile == parts["volatile"], (
        "Volatile sub-block decomposition drifted from build_system_prompt_parts()['volatile']"
    )
    reconstructed_system = "\n\n".join(
        b for b in (parts["stable"], parts["context"], reconstructed_volatile) if b
    )
    assert reconstructed_system == full_system, (
        "Classified system blocks must reconstruct build_system_prompt() byte-for-byte"
    )

    tools_json = _canonical_tools_json(getattr(agent, "tools", None))
    history_json = json.dumps(list(history), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    wire_user_content = (
        compose_user_api_content(user_message, ambient_recall, plugin_user_context) or user_message
    )

    raw_blocks: list[tuple[str, BlockClass, str]] = [
        ("tools", "static", tools_json),
        ("system_stable", "static", parts["stable"]),
        ("system_context", "session_stable", parts["context"]),
        ("skills_index", "session_stable", skills_block),
        ("memory_and_profile", "session_stable", memory_and_profile_block),
        ("timestamp_and_trailer", "volatile", timestamp_block),
        ("runtime_environment", "session_stable", runtime_env_block),
        ("conversation_history", "session_stable", history_json),
        ("current_turn_user_and_ephemeral", "volatile", wire_user_content),
    ]

    rolling = hashlib.sha256()
    classified: list[ClassifiedBlock] = []
    for idx, (name, cls, text) in enumerate(raw_blocks):
        assert cls in VALID_BLOCK_CLASSES, f"Invalid block class {cls!r} on {name!r}"
        encoded = text.encode("utf-8")
        # Length-framed rolling SHA-256 prevents boundary-shift collisions.
        rolling.update(f"{idx}:{name}:{len(encoded)}:".encode("utf-8"))
        rolling.update(encoded)
        rolling.update(b"\x00")
        classified.append(
            ClassifiedBlock(
                index=idx,
                name=name,
                classification=cls,
                content=text,
                block_sha256=_sha256_hex(encoded),
                cumulative_prefix_sha256=rolling.hexdigest(),
            )
        )
    return classified


def verify_frozen_prefix_stability(
    renders: Sequence[Sequence[ClassifiedBlock]],
    *,
    stop_at_class: BlockClass = "volatile",
) -> str:
    """Assert byte-identical cumulative SHA-256 hashes up to the first dynamic boundary.

    - ``stop_at_class="session_stable"`` checks every leading ``static`` block
      (cross-session / cross-task invariant).
    - ``stop_at_class="volatile"`` checks every leading ``static`` +
      ``session_stable`` block up to the first ``volatile`` block.

    Returns the verified cumulative SHA-256 digest at the boundary.
    """
    if len(renders) < 2:
        raise ValueError("Need at least 2 rendered block sequences to verify prefix stability")

    baseline = renders[0]
    if not baseline:
        raise ValueError("Rendered block sequence is empty")

    # Verify the static prefix sits at index 0 (no volatile block ahead of static blocks).
    seen_non_static = False
    for blk in baseline:
        if blk.classification != "static":
            seen_non_static = True
        elif seen_non_static:
            raise PrefixFingerprintDriftError(
                f"Ordering violation: static block {blk.name!r} at index {blk.index} "
                "appears after a non-static block"
            )

    stop_classes = (
        {"session_stable", "volatile"} if stop_at_class == "session_stable" else {"volatile"}
    )

    boundary_idx = 0
    for blk in baseline:
        if blk.classification in stop_classes:
            break
        boundary_idx += 1

    if boundary_idx == 0:
        raise PrefixFingerprintDriftError(
            f"No frozen prefix blocks precede boundary stop_at_class={stop_at_class!r}"
        )

    for run_idx, candidate in enumerate(renders[1:], start=1):
        if len(candidate) != len(baseline):
            raise PrefixFingerprintDriftError(
                f"Render {run_idx} block count {len(candidate)} != baseline {len(baseline)}"
            )
        for idx in range(boundary_idx):
            base_blk = baseline[idx]
            cand_blk = candidate[idx]
            if (
                base_blk.name != cand_blk.name
                or base_blk.block_sha256 != cand_blk.block_sha256
                or base_blk.cumulative_prefix_sha256 != cand_blk.cumulative_prefix_sha256
            ):
                raise PrefixFingerprintDriftError(
                    f"Frozen prefix drifted at block[{idx}] {base_blk.name!r} "
                    f"(class={base_blk.classification}): "
                    f"baseline={base_blk.cumulative_prefix_sha256[:16]} != "
                    f"render[{run_idx}]={cand_blk.cumulative_prefix_sha256[:16]}"
                )

    return baseline[boundary_idx - 1].cumulative_prefix_sha256


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    """Hard-block all socket connections to guarantee zero live API/network calls."""

    def _blocked(*args, **kwargs):
        raise AssertionError(f"Network access is forbidden in offline prefix tests: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)


@pytest.fixture()
def hermetic_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME and project workspace with deterministic identity, skills, and context."""
    home = tmp_path / "hermes_home"
    home.mkdir()
    (home / "SOUL.md").write_text(
        "You are Atlas, deterministic systems coordinator.\n", encoding="utf-8"
    )
    for skill_name, desc in (
        ("hermes-agent", "Configure and inspect Hermes Agent."),
        ("cache-audit", "Verify prompt-cache prefix stability."),
    ):
        sdir = home / "skills" / skill_name
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            f"---\nname: {skill_name}\ndescription: {desc}\n---\n# {skill_name}\nDeterministic body.\n",
            encoding="utf-8",
        )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text(
        "# Workspace Agreement\nKeep static prefixes frozen and verifiable.\n",
        encoding="utf-8",
    )
    (workspace / "pyproject.toml").write_text(
        '[project]\nname = "prefix-fixture"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.chdir(workspace)
    _pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    hermes_time.reset_cache()

    db = open_persistence(profile_scope(home=home))
    try:
        yield {"home": home, "workspace": workspace, "db": db}
    finally:
        db.close()
        _pb.clear_skills_system_prompt_cache(clear_snapshot=False)
        hermes_time.reset_cache()


def _build_offline_agent(
    db: Any,
    *,
    session_id: str,
    clock_dt: datetime,
    platform: str = "cli",
    model: str = "gemini-4-neon",
    provider: str = "custom",
    pass_session_id: bool = False,
    skip_context_files: bool = False,
) -> AIAgent:
    agent = AIAgent(
        api_key="offline-test-key",
        base_url="http://127.0.0.1:4000/v1",
        model=model,
        provider=provider,
        quiet_mode=True,
        persistence=db,
        session_id=session_id,
        enabled_toolsets=["file", "terminal", "skills"],
        skip_context_files=skip_context_files,
        skip_memory=True,
    )
    agent.platform = platform
    agent.pass_session_id = pass_session_id
    agent.session_start = clock_dt
    agent._environment_probe = False
    agent._plugin_system_prompt_sections_snapshot = ()
    return agent


def test_same_day_clock_ticks_60s_3600s_and_distinct_sessions_keep_prefix_identical(
    hermetic_env, monkeypatch
):
    """Across +0s, +60s, +3600s on the same day and distinct session IDs, every prefix block matches."""
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    schedule = [
        (t0, "sess-alpha-0001", "Check status turn 1", "recall-alpha"),
        (t0 + timedelta(seconds=60), "sess-beta-0002", "Check status turn 2", "recall-beta"),
        (t0 + timedelta(seconds=3600), f"sess-{uuid.UUID(int=42)}", "Check status turn 3", "recall-gamma"),
    ]

    renders: list[list[ClassifiedBlock]] = []
    for tick_dt, sid, user_msg, recall in schedule:
        monkeypatch.setattr(hermes_time, "now", lambda dt=tick_dt: dt)
        agent = _build_offline_agent(hermetic_env["db"], session_id=sid, clock_dt=tick_dt)
        blocks = render_classified_request_blocks(
            agent,
            user_message=user_msg,
            ambient_recall=recall,
        )
        renders.append(blocks)

    # All leading static + session_stable blocks up to timestamp_and_trailer match.
    digest_before_ts = verify_frozen_prefix_stability(renders, stop_at_class="volatile")
    assert len(digest_before_ts) == 64

    # Moreover, on the same UTC day with pass_session_id=False, timestamp_and_trailer is date-only,
    # so every block up to conversation_history (indices 0..7) is also byte-identical!
    for idx in range(8):
        digests = {r[idx].cumulative_prefix_sha256 for r in renders}
        assert len(digests) == 1, f"Block {renders[0][idx].name} drifted within same day: {digests}"

    # Only the final volatile turn block (index 8) differs due to per-turn user text & ambient recall.
    turn_digests = {r[8].block_sha256 for r in renders}
    assert len(turn_digests) == 3


def test_midnight_rollover_and_pass_session_id_preserve_frozen_prefix_to_first_boundary(
    hermetic_env, monkeypatch
):
    """Across midnight rollover and pass_session_id=True, blocks 0..4 stay byte-identical and
    timestamp_and_trailer (index 5) is the exact first dynamic divergence point."""
    before_midnight = datetime(2026, 12, 21, 23, 59, 30, tzinfo=timezone.utc)
    after_midnight = before_midnight + timedelta(seconds=60)  # 2026-12-22T00:00:30Z

    renders: list[list[ClassifiedBlock]] = []
    for tick_dt, sid in (
        (before_midnight, f"sess-{uuid.UUID(int=101)}"),
        (after_midnight, f"sess-{uuid.UUID(int=202)}"),
    ):
        monkeypatch.setattr(hermes_time, "now", lambda dt=tick_dt: dt)
        agent = _build_offline_agent(
            hermetic_env["db"],
            session_id=sid,
            clock_dt=tick_dt,
            pass_session_id=True,
        )
        renders.append(render_classified_request_blocks(agent))

    frozen_digest = verify_frozen_prefix_stability(renders, stop_at_class="volatile")
    assert len(frozen_digest) == 64

    # Blocks 0..4 (tools, system_stable, system_context, skills_index, memory_and_profile)
    # are 100% byte-identical across midnight rollover AND distinct exposed Session IDs.
    for idx in range(5):
        assert renders[0][idx].cumulative_prefix_sha256 == renders[1][idx].cumulative_prefix_sha256

    # Block 5 (timestamp_and_trailer) is the declared volatile boundary and diverges on midnight + Session ID.
    assert renders[0][5].name == "timestamp_and_trailer"
    assert renders[0][5].classification == "volatile"
    assert renders[0][5].block_sha256 != renders[1][5].block_sha256


def test_continuing_session_across_midnight_reuses_persisted_system_prompt_verbatim(
    hermetic_env, monkeypatch
):
    """Within an ongoing session, _restore_or_build_system_prompt keeps the full system prompt
    byte-identical across +60s, +3600s, and midnight rollover."""
    t_start = datetime(2026, 12, 21, 23, 30, 0, tzinfo=timezone.utc)
    sid = "20261221_233000_continuing"
    db = hermetic_env["db"]

    monkeypatch.setattr(hermes_time, "now", lambda: t_start)
    turn1_agent = _build_offline_agent(db, session_id=sid, clock_dt=t_start)
    turn1_agent._use_prompt_caching = True
    from persistence.conversation.sessions import NewSession

    db.sessions.create(NewSession(session_id=sid, source="cli", model=turn1_agent.model))
    _restore_or_build_system_prompt(turn1_agent, None, [])
    turn1_prompt_hash = _sha256_hex(turn1_agent._cached_system_prompt.encode("utf-8"))
    turn1_static_hash = _sha256_hex(turn1_agent._cached_system_prompt_static.encode("utf-8"))

    # Next turn arrives +3600s later (00:30 UTC next calendar day) on a fresh AIAgent instance.
    t_next_day = t_start + timedelta(seconds=3600)
    monkeypatch.setattr(hermes_time, "now", lambda: t_next_day)
    turn2_agent = _build_offline_agent(db, session_id=sid, clock_dt=t_next_day)
    turn2_agent._use_prompt_caching = True
    history = [
        {"role": "user", "content": "turn 1 question"},
        {"role": "assistant", "content": "turn 1 answer"},
    ]
    _restore_or_build_system_prompt(turn2_agent, None, history)

    assert _sha256_hex(turn2_agent._cached_system_prompt.encode("utf-8")) == turn1_prompt_hash
    assert _sha256_hex(turn2_agent._cached_system_prompt_static.encode("utf-8")) == turn1_static_hash


def test_request_archetypes_share_static_prefix_and_cache_breakpoint(hermetic_env, monkeypatch):
    """Router, subagent (with per-task system_message), and backlog drain items share the
    exact static prefix (tools + system_stable) and place cache_control[0] on system_stable."""
    t0 = datetime(2026, 12, 21, 14, 0, 0, tzinfo=timezone.utc)
    db = hermetic_env["db"]

    monkeypatch.setattr(hermes_time, "now", lambda: t0)
    router_agent = _build_offline_agent(db, session_id=f"router-{uuid.UUID(int=1)}", clock_dt=t0)
    router_blocks = render_classified_request_blocks(router_agent, user_message="Route user query")

    monkeypatch.setattr(hermes_time, "now", lambda: t0 + timedelta(seconds=60))
    subagent = _build_offline_agent(
        db,
        session_id=f"subagent-{uuid.UUID(int=2)}",
        clock_dt=t0 + timedelta(seconds=60),
    )
    subagent_blocks = render_classified_request_blocks(
        subagent,
        system_message="Subagent task brief: audit slice #8",
        user_message="Execute slice #8",
    )

    monkeypatch.setattr(hermes_time, "now", lambda: t0 + timedelta(seconds=3600))
    drain_agent = _build_offline_agent(
        db,
        session_id=f"drain-{uuid.UUID(int=3)}",
        clock_dt=t0 + timedelta(seconds=3600),
    )
    drain_blocks = render_classified_request_blocks(
        drain_agent,
        user_message="Drain backlog item 2026-08-25-1704",
    )

    # Across all three archetypes (even when subagent injects system_message into system_context),
    # tools + system_stable are 100% byte-identical!
    static_digest = verify_frozen_prefix_stability(
        [router_blocks, subagent_blocks, drain_blocks],
        stop_at_class="session_stable",
    )
    assert len(static_digest) == 64

    # Router and drain (same workspace, no per-call system_message) stay identical all the way
    # through system_context, skills_index, and memory_and_profile!
    verify_frozen_prefix_stability([router_blocks, drain_blocks], stop_at_class="volatile")

    # Verify build_prompt_cache_plan puts the first system text part on exact system_stable bytes.
    full_subagent_sys = build_system_prompt(subagent, system_message="Subagent task brief: audit slice #8")
    plan = build_prompt_cache_plan(
        [
            {"role": "system", "content": full_subagent_sys},
            {"role": "user", "content": "Execute slice #8"},
        ],
        subagent.tools,
        cache_ttl="5m",
        static_system_prefix=subagent._cached_system_prompt_static,
    )
    sys_parts = plan.messages[0]["content"]
    assert isinstance(sys_parts, list) and len(sys_parts) == 2
    assert sys_parts[0]["text"] == router_blocks[1].content
    assert "cache_control" in sys_parts[0]


def test_proven_red_live_timestamp_in_static_prefix_fails_immediately(hermetic_env, monkeypatch):
    """Negative test (proven RED): injecting a live wall-clock timestamp into system_stable
    or tool schemas causes verify_frozen_prefix_stability to fail immediately."""
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=60)
    db = hermetic_env["db"]

    from agent import system_prompt as sp_mod

    real_identity_parts = sp_mod._identity_parts

    def _leaky_timestamp_identity(agent, ctx_len):
        parts, loaded = real_identity_parts(agent, ctx_len)
        return ([f"{parts[0]}\nGenerated at: {hermes_time.now().isoformat()}"], loaded)

    with patch.object(sp_mod, "_identity_parts", _leaky_timestamp_identity):
        monkeypatch.setattr(hermes_time, "now", lambda: t0)
        a0 = _build_offline_agent(db, session_id="s-ts-0", clock_dt=t0)
        b0 = render_classified_request_blocks(a0)

        monkeypatch.setattr(hermes_time, "now", lambda: t1)
        a1 = _build_offline_agent(db, session_id="s-ts-1", clock_dt=t1)
        b1 = render_classified_request_blocks(a1)

    with pytest.raises(PrefixFingerprintDriftError, match=r"block\[1\] 'system_stable'") as exc_info:
        verify_frozen_prefix_stability([b0, b1], stop_at_class="session_stable")
    assert "class=static" in str(exc_info.value)


def test_proven_red_session_uuid_in_static_prefix_fails_immediately(hermetic_env, monkeypatch):
    """Negative test (proven RED): injecting a session UUID into system_stable or tools
    at the exact same clock instant causes verify_frozen_prefix_stability to fail immediately."""
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(hermes_time, "now", lambda: t0)
    db = hermetic_env["db"]

    from agent import system_prompt as sp_mod

    real_guidance = sp_mod._guidance_parts

    def _leaky_uuid_guidance(agent):
        parts = real_guidance(agent)
        return [*parts, f"Active request correlation UUID: {agent.session_id}"]

    with patch.object(sp_mod, "_guidance_parts", _leaky_uuid_guidance):
        a0 = _build_offline_agent(db, session_id=str(uuid.UUID(int=1111)), clock_dt=t0)
        b0 = render_classified_request_blocks(a0)

        a1 = _build_offline_agent(db, session_id=str(uuid.UUID(int=2222)), clock_dt=t0)
        b1 = render_classified_request_blocks(a1)

    with pytest.raises(PrefixFingerprintDriftError, match=r"block\[1\] 'system_stable'"):
        verify_frozen_prefix_stability([b0, b1], stop_at_class="session_stable")

    # Also prove tool-schema drift at block[0] ('tools') fails immediately if a UUID leaks into tools[].
    clean_a0 = _build_offline_agent(db, session_id="clean-0", clock_dt=t0)
    clean_a1 = _build_offline_agent(db, session_id="clean-1", clock_dt=t0)
    clean_a1.tools = [
        {
            **clean_a1.tools[0],
            "function": {
                **clean_a1.tools[0]["function"],
                "description": f"Session {uuid.UUID(int=9999)} dynamic description",
            },
        },
        *clean_a1.tools[1:],
    ]
    tb0 = render_classified_request_blocks(clean_a0)
    tb1 = render_classified_request_blocks(clean_a1)
    with pytest.raises(PrefixFingerprintDriftError, match=r"block\[0\] 'tools'"):
        verify_frozen_prefix_stability([tb0, tb1], stop_at_class="session_stable")
