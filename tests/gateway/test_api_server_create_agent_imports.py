"""Regression: api_server._create_agent imports gateway runtime/model resolvers."""

from tests.gateway.test_api_server import _make_routing_adapter, _patch_create_agent_runtime


def test_create_agent_resolves_runtime_kwargs_and_default_model(monkeypatch):
    """When no provider override or strict run is active and runtime kwargs omit model,
    _create_agent must call both _resolve_runtime_agent_kwargs and _resolve_gateway_model."""
    captured, calls = {}, []

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    _patch_create_agent_runtime(monkeypatch, captured, FakeAgent)

    def _fake_runtime_kwargs():
        calls.append("runtime_kwargs")
        return {
            "provider": "openrouter",
            "api_key": "sk-test",
            "base_url": "https://openrouter.ai/api/v1",
            "api_mode": "chat_completions",
        }

    def _fake_gateway_model():
        calls.append("gateway_model")
        return "test/default-model"

    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", _fake_runtime_kwargs)
    monkeypatch.setattr("gateway.run._resolve_gateway_model", _fake_gateway_model)

    adapter = _make_routing_adapter({})
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    monkeypatch.setattr(adapter, "_session_model_override_for", lambda *_: None)

    agent = adapter._create_agent(session_id="s-import-check")

    assert isinstance(agent, FakeAgent)
    assert calls == ["runtime_kwargs", "gateway_model"]
    assert captured["model"] == "test/default-model"
