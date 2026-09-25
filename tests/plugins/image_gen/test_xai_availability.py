"""``XAIImageGenProvider.is_available`` is a local probe: no OAuth refresh, and it fails closed."""
import json
from unittest.mock import patch

from plugins.image_gen import xai as xai_mod


def test_availability_never_calls_refresh_capable_resolver(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "sk-xxx")
    with patch.object(
        xai_mod, "resolve_xai_http_credentials",
        side_effect=AssertionError("availability must not refresh OAuth"),
    ):
        assert xai_mod.XAIImageGenProvider().is_available() is True


def test_availability_fails_closed_when_status_probe_raises():
    """``has_xai_credentials``' secret-scope read can raise (unscoped multiplex read);
    availability must report False, never propagate or leak key/exception text."""
    from agent.secret_scope import UnscopedSecretError

    with patch.object(
        xai_mod, "has_xai_credentials",
        side_effect=UnscopedSecretError("XAI_API_KEY", "multiplexing active, no scope"),
    ):
        assert xai_mod.XAIImageGenProvider().is_available() is False


def test_is_available_with_pool_only_credentials(monkeypatch, tmp_path):
    """A credential-pool grant (no XAI_API_KEY, no providers singleton) is enough —
    pool-only multi-account readiness, no network refresh or external request."""
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({
        "credential_pool": {"xai-oauth": [{"access_token": "pool-token"}]},
    }), encoding="utf-8")

    assert xai_mod.XAIImageGenProvider().is_available() is True
