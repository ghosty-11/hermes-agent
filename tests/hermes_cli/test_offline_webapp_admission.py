"""Offline admission must not preserve a stale enabled renderer against a new backend."""
import stat

import pytest

from hermes_cli.source_build import validate_offline_products

pytestmark = pytest.mark.platforms("posix")


def _renderer_case(tmp_path, monkeypatch, *, enabled):
    from pm import plugins_state

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "webapp:\n  enabled: " + ("true" if enabled else "false") + "\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_state, "dependency_homes", lambda: [home])
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    source.mkdir()
    output = installed / "apps/desktop/dist-webapp"
    output.mkdir(parents=True)
    renderer = output / "index.html"
    renderer.write_text("<main>previous renderer</main>\n", encoding="utf-8")
    return home, source, installed, renderer


@pytest.mark.parametrize("configured_by", ["user", "managed", "last-known-good"])
def test_enabled_webapp_without_target_receipt_is_refused_read_only(tmp_path, monkeypatch, capsys, configured_by):
    home, source, installed, renderer = _renderer_case(
        tmp_path, monkeypatch, enabled=configured_by == "user")
    config = home / "config.yaml"
    if configured_by == "managed":
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text(
            "webapp:\n  enabled: true\n  host: ${FIXTURE_WEBAPP_HOST}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        monkeypatch.setenv("FIXTURE_WEBAPP_HOST", "127.0.0.1")
    elif configured_by == "last-known-good":
        backups = home / "backups" / "config"
        backups.mkdir(parents=True)
        (backups / "config.yaml.good.20260101-000000").write_text(
            "webapp:\n  enabled: true\n", encoding="utf-8")
        config.write_text("webapp: [\n", encoding="utf-8")
    snapshot = {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()}
    before = renderer.read_bytes()
    with pytest.raises(RuntimeError, match="(?i)webapp"):
        validate_offline_products(source, installed, prepared_node_root=installed)
    assert renderer.read_bytes() == before
    assert not (renderer.parent / ".hermes-stale").exists()
    assert {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()} == snapshot

    if configured_by == "last-known-good":
        from gateway.webapp_listener import webapp_settings
        from hermes_cli.config_backups import list_config_backups

        # A normal status/launch read still reports the parse failure and preserves the bad file.
        assert webapp_settings(home).enabled
        assert webapp_settings(home).enabled
        assert capsys.readouterr().err.count("Details:") == 1
        (backup,) = list_config_backups(config, "corrupt")
        assert backup.read_bytes() == snapshot[config.relative_to(home)] == config.read_bytes()


def test_disabled_webapp_does_not_initialize_home(tmp_path, monkeypatch):
    from hermes_cli.config import load_config
    from hermes_cli.config_backups import list_config_backups

    home, source, installed, renderer = _renderer_case(tmp_path, monkeypatch, enabled=False)
    home.chmod(0o750)
    config = home / "config.yaml"
    raw = config.read_bytes()
    admitted = validate_offline_products(source, installed, prepared_node_root=installed)
    assert admitted["workspaces"] == ()
    assert admitted["products"] == ()
    assert renderer.read_text(encoding="utf-8-sig") == "<main>previous renderer</main>\n"
    assert not (home / "SOUL.md").exists()
    assert list(home.iterdir()) == [config]
    assert stat.S_IMODE(home.stat().st_mode) == 0o750
    assert config.read_bytes() == raw

    # Inspection must not warm a cache that suppresses initialization during a normal load.
    assert load_config()["webapp"]["enabled"] is False
    assert (home / "SOUL.md").is_file()
    (backup,) = list_config_backups(config, "good")
    assert backup.read_bytes() == raw


def test_webapp_settings_refuses_a_tombstoned_active_profile(tmp_path, monkeypatch):
    from gateway.webapp_listener import webapp_settings
    from hermes_constants import mark_named_profile_deleted

    home = tmp_path / ".hermes" / "profiles" / "retiring"
    home.mkdir(parents=True)
    config = home / "config.yaml"
    config.write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    mark_named_profile_deleted(home, incomplete=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    settings = webapp_settings(home, read_only=True)
    assert not settings.enabled
    assert "Named profile home does not exist" in settings.reason
    assert list(home.iterdir()) == [config]
