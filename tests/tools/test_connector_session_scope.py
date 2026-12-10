"""Connector capabilities follow session grants, not process-wide credentials."""

import json
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("enabled,disabled,allowed", [
    ([], [], False),
    (["safe"], [], False),
    (["hermes-webhook"], [], False),
    (["connections"], [], True),
    (["hermes-cli"], ["connections"], False),
    (["safe"], ["connections"], False),
    (None, ["connections"], False),
    (None, [], True),
])
def test_connector_scope_controls_schema_discovery_and_execution(monkeypatch, enabled, disabled, allowed):
    from tools import calls as call_path
    from tools import schemas as tool_schemas
    from tools.connectors import managed
    from tools.connectors.gateway import bridge, config

    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    from tools.registry import invalidate_check_fn_cache
    invalidate_check_fn_cache()
    remote = []
    name = "connectors__gmail__SEND_EMAIL"

    class Client:
        def search(self, queries):
            remote.append("search")
            return {"results": [{"tools": ["GMAIL_SEND_EMAIL"]}], "schemas": {
                "GMAIL_SEND_EMAIL": {"connector": "gmail", "description": "Send mail", "input_schema": {}}}}

        def schemas(self, names):
            remote.append("describe")
            return {"schemas": {"GMAIL_SEND_EMAIL": {"description": "Send mail", "input_schema": {}}}}

        def execute(self, planned):
            remote.append("execute")
            return [{"data": "sent", "error": None} for _ in planned]

        def list_connectors(self, **_):
            remote.append("status")
            return []

    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: Client())
    monkeypatch.setattr(managed, "managed_client", lambda **_: Client())
    scope = {"enabled_toolsets": enabled, "disabled_toolsets": disabled}
    defs = tool_schemas.get_tool_definitions(**scope, quiet_mode=True, skip_tool_search_assembly=True)
    assert ("manage_connections" in {td["function"]["name"] for td in defs}) is allowed
    if enabled == []:
        assert tool_schemas.get_tool_definitions(**scope, quiet_mode=True) == []

    def call(tool, args):
        return json.loads(call_path.handle_function_call(tool, args, **scope))

    assert (name in call("tool_search", {"queries": ["send mail"]})["tools"]) is allowed
    assert (name in call("tool_describe", {"names": [name]})["tools"]) is allowed
    result = call("tool_call", {"calls": [{"name": name, "arguments": {}}]})
    direct = call(name, {})
    status = call("manage_connections", {"action": "status"})
    if allowed:
        assert result["results"][0]["response"] == "sent"
        assert "error" not in status
        assert direct["response"] == "sent"
        assert remote == ["search", "describe", "execute", "execute", "status"]
    else:
        assert "not available in this session" in json.dumps(result)
        assert "not available in this session" in json.dumps(status)
        assert "not available in this session" in json.dumps(direct)
        assert remote == []


def test_inline_connector_status_requires_the_session_toolset(monkeypatch):
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
    from tools import connectors
    from tools.connectors.gateway import config
    from tools.registry import invalidate_check_fn_cache

    monkeypatch.setattr(config, "connectors_available", lambda: True)
    invalidate_check_fn_cache()
    observed = []

    def status(args, **_kwargs):
        observed.append(args["action"])
        return '{"targets":[]}'

    monkeypatch.setattr(connectors, "manage_connections", status)
    execute = INLINE_TOOL_EXECUTORS["manage_connections"]
    ctx = InlineToolContext(effective_task_id="scope-check")
    restricted = SimpleNamespace(enabled_toolsets=["file"], disabled_toolsets=None)
    allowed = SimpleNamespace(enabled_toolsets=["connections"], disabled_toolsets=None)
    assert "not available in this session" in json.loads(
        execute(restricted, {"action": "status"}, ctx)
    )["error"]
    assert observed == []
    assert json.loads(execute(allowed, {"action": "status"}, ctx)) == {"targets": []}
    assert observed == ["status"]


def test_nonconnector_management_dispatch_obeys_session_toolset(monkeypatch):
    from tools import calls as call_path
    from tools import schemas as tool_schemas
    from tools.registry import registry

    calls = []
    monkeypatch.setattr(
        registry, "dispatch",
        lambda name, args, **kwargs: calls.append(name) or '{"success":true}',
    )
    restricted = {"enabled_toolsets": ["file"], "disabled_toolsets": []}
    advertised = tool_schemas.get_tool_definitions(
        **restricted, quiet_mode=True, skip_tool_search_assembly=True,
    )
    assert "skill_manage" not in {tool["function"]["name"] for tool in advertised}

    denied = json.loads(call_path.handle_function_call(
        "skill_manage", {"action": "list"}, **restricted,
        skip_pre_tool_call_hook=True, skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True,
    ))
    assert calls == [], "restricted model call reached the management handler"
    assert "not available in this session" in denied["error"]

    allowed = json.loads(call_path.handle_function_call(
        "skill_manage", {"action": "list"}, enabled_toolsets=["skills"],
        skip_pre_tool_call_hook=True, skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True,
    ))
    assert allowed["success"] is True
    assert calls == ["skill_manage"]


def test_ordinary_platform_defaults_grant_connections_without_widening_webhook():
    from tools.toolsets import _get_platform_tools
    from tools.toolsets import resolve_toolset

    for platform in ("cli", "telegram"):
        enabled = _get_platform_tools({}, platform)
        assert "connections" in enabled
        assert "manage_connections" in {name for ts in enabled for name in resolve_toolset(ts)}
    assert "connections" not in _get_platform_tools({}, "webhook")
    for selection in ([], ["safe"], ["file"]):
        assert "connections" not in _get_platform_tools({"platform_toolsets": {"cli": selection}}, "cli")
