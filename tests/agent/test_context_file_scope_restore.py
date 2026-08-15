"""A profile-scoped session must reuse its own stored prompt.

``agent.conversation_loop._stored_prompt_matches_runtime`` compares the ``Context files directory``
trailer line in both directions. The rebuild cases (another profile's prompt, or no scope) live in
``test_system_prompt_restore.py``; these pin the other side, because a false mismatch would rebuild
the system prompt on every multiplexed turn and forfeit the cached prefix.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from agent.conversation_loop import _restore_or_build_system_prompt
from agent.runtime_cwd import is_context_file_cwd_scoped, resolve_context_cwd
from gateway.run import _profile_runtime_scope


def _stored(home: Path) -> str:
    return "\n\n".join((
        "SYSTEM PROMPT BODY",
        "Current working directory: /work/shared-execution-dir",
        "Conversation started: Monday, January 05, 2026\nModel: test-model\nProvider: openrouter\n"
        "Platform: cli\nContext files directory: " + str(home),
    ))


def _agent(stored: str) -> MagicMock:
    agent = MagicMock()
    agent._cached_system_prompt = None
    agent.session_id = "test-session-id"
    agent.model = "test-model"
    agent.provider = "openrouter"
    agent.platform = "cli"
    agent._use_prompt_caching = False
    agent._build_system_prompt = MagicMock(return_value="FRESHLY BUILT")
    agent.enabled_toolsets = agent.disabled_toolsets = None
    agent._platform_hint_overrides = None
    agent._surface_switch_note = ""
    agent._gateway_turn_context_notes = ""
    agent._session_db.get_session.return_value = {"system_prompt": stored}
    return agent


def test_prompt_built_under_the_same_profile_scope_is_reused(tmp_path):
    home = tmp_path / "profiles" / "active"
    home.mkdir(parents=True)
    stored = _stored(home)
    agent = _agent(stored)

    with _profile_runtime_scope(home):
        _restore_or_build_system_prompt(agent, None, [{"role": "user", "content": "hi"}])

    agent._build_system_prompt.assert_not_called()
    assert agent._cached_system_prompt == stored


def test_leaving_the_scope_clears_the_context_pin(tmp_path):
    outer = tmp_path / "outer"
    inner = tmp_path / "inner"
    outer.mkdir()
    inner.mkdir()
    assert is_context_file_cwd_scoped() is False
    with _profile_runtime_scope(outer):
        assert resolve_context_cwd() == outer
        with _profile_runtime_scope(inner):
            assert resolve_context_cwd() == inner
        assert resolve_context_cwd() == outer
    assert is_context_file_cwd_scoped() is False
