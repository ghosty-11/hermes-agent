"""``unknown_toolsets`` on a cold start, where plugins load (the session owner).

A newly installed plugin's toolset is absent from last launch's persisted plugin cache, so while a
background plugin discovery is still in flight the non-blocking plugin probes answer from that stale
cache (``hermes_cli.plugins._nowait_plugin_set``). The warning must then wait for the discovery that
is about to place the name, and only then judge; it must not run discovery for names it could place
cheaply, nor hide a name discovery still cannot place.
"""
import json
import logging
import threading

import pytest


def _cache_from_last_launch(monkeypatch, keys):
    from hermes_cli import plugins

    path = plugins._plugin_toolset_keys_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"toolset_keys": sorted(keys), "portable_mcp": [],
                                "toolset_default_platforms": {}}), encoding="utf-8")
    return path


@pytest.fixture
def registry_after_discovery(monkeypatch):
    """The plugin toolsets the in-flight sweep registers when it finishes."""
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "get_plugin_toolsets",
                        lambda: [("old_plugin", None, None), ("fresh_plugin", None, None)])


@pytest.fixture
def discovery_in_flight(monkeypatch):
    """A background discovery thread blocked mid-sweep (alive, registry not yet discovered). Driving
    discovery from the calling thread finishes the sweep; the thread alone never does."""
    from hermes_cli import plugins

    manager = plugins.get_plugin_manager()
    monkeypatch.setattr(manager, "_discovered", False)
    release = threading.Event()
    real_discover = plugins.discover_plugins

    def _finish() -> None:
        release.wait(30)
        manager._discovered = True

    thread = threading.Thread(target=_finish, name="plugin-discovery", daemon=True)
    thread.start()

    def discover(*args, **kwargs):
        release.set()
        return real_discover(*args, **kwargs)

    monkeypatch.setattr(plugins, "discover_plugins", discover)
    monkeypatch.setattr(plugins, "_background_discovery_thread", thread)
    yield release
    release.set()
    thread.join(30)


def _unknown(names, config=None):
    from gateway.session_local_inventory import _unknown_toolsets

    return _unknown_toolsets(names, config if config is not None else {})


def test_plugin_installed_since_last_launch_is_not_unknown_while_discovery_is_in_flight(
        monkeypatch, registry_after_discovery, discovery_in_flight):
    _cache_from_last_launch(monkeypatch, {"old_plugin"})

    assert _unknown(["terminal", "old_plugin", "fresh_plugin"]) == []


def test_discovery_never_run_places_the_plugin_toolset(monkeypatch, registry_after_discovery):
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "_background_discovery_thread", None)
    monkeypatch.setattr(plugins.get_plugin_manager(), "_discovered", False)

    assert _unknown(["terminal", "fresh_plugin"]) == []


def test_settled_registry_does_not_rerun_discovery(monkeypatch):
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "_background_discovery_thread", None)
    monkeypatch.setattr(plugins.get_plugin_manager(), "_discovered", True)
    monkeypatch.setattr(plugins, "discover_plugins", lambda *_a, **_k: pytest.fail("ran plugin discovery"))

    assert _unknown(["terminal", "hermes-cli"]) == []


def test_a_name_discovery_cannot_place_is_still_reported(monkeypatch, registry_after_discovery, discovery_in_flight):
    _cache_from_last_launch(monkeypatch, {"old_plugin"})

    assert _unknown(["terminal", "gone_plugin", "fresh_plugin"]) == ["gone_plugin"]


def test_a_failed_discovery_keeps_the_stale_verdict_and_is_logged(
        monkeypatch, caplog, registry_after_discovery, discovery_in_flight):
    from hermes_cli import plugins

    _cache_from_last_launch(monkeypatch, {"old_plugin"})

    def _fails(*_a, **_k):
        discovery_in_flight.set()  # the sweep is over; loading a plugin raised
        raise RuntimeError("plugin import failed")

    monkeypatch.setattr(plugins, "discover_plugins", _fails)

    with caplog.at_level(logging.WARNING):
        assert _unknown(["terminal", "old_plugin", "fresh_plugin"]) == ["fresh_plugin"]
    assert any("plugin discovery failed" in record.getMessage() for record in caplog.records)
