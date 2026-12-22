"""``_record_hydrated_sources`` threads its fetch reservation (``attempt``) and the home's ``secrets:``
declarations (``cfg``) from ``_hydrate_profile_secret_sources``.

Regression for a signature change that left the call site on the old arity: every hydrate of a home
with at least one resolved source raised ``NameError`` at the commit fence, and a home whose sources
were all disabled raised it on the empty-report path, so a routed profile never got a snapshot.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_cli import env_loader
from hermes_constants import hermes_home_key

_BITWARDEN_CONFIG = (
    "secrets:\n"
    "  bitwarden:\n"
    "    enabled: {enabled}\n"
    "    project_id: test-project\n"
    "    access_token_env: BWS_ACCESS_TOKEN\n"
)


@pytest.fixture(autouse=True)
def _reset_sources():
    """Each test starts and ends with a clean source map, applied-home guard and fetch fence."""
    env_loader._SECRET_SOURCES.clear()
    env_loader._SOURCE_SUPPLIED_NAMES.clear()
    env_loader.reset_secret_source_cache()
    yield
    env_loader._SECRET_SOURCES.clear()
    env_loader._SOURCE_SUPPLIED_NAMES.clear()
    env_loader.reset_secret_source_cache()


def _profile_with_bitwarden(home: Path, *, enabled: bool) -> None:
    (home / ".env").write_text("BWS_ACCESS_TOKEN=profile-bootstrap\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        _BITWARDEN_CONFIG.format(enabled="true" if enabled else "false"), encoding="utf-8")


def _stub_bitwarden_fetch(monkeypatch) -> None:
    import agent.secret_sources.bitwarden as bw_module
    from agent.secret_sources import registry as reg_module

    monkeypatch.setattr(bw_module, "find_bws", lambda **_kw: Path("/fake/bws"))
    monkeypatch.setattr(
        bw_module, "fetch_bitwarden_secrets",
        lambda **_kw: ({"ANTHROPIC_API_KEY": "profile-provider-key"}, []),
    )
    reg_module._reset_registry_for_tests()


@pytest.fixture
def cold_profile(tmp_path, monkeypatch):
    """A profile that never ran the process-global dotenv path (no bootstrap in ``os.environ``)."""
    monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return tmp_path


def test_hydrate_with_sources_publishes_authoritative_snapshot(cold_profile, monkeypatch):
    """``attempt`` carries the fetch fence and ``cfg`` certifies the declarations: the home ends up
    marked applied and the passive reader answers from the snapshot instead of refusing."""
    _profile_with_bitwarden(cold_profile, enabled=True)
    _stub_bitwarden_fetch(monkeypatch)

    assert env_loader.hydrate_profile_secret_sources(cold_profile) == {
        "ANTHROPIC_API_KEY": "profile-provider-key"
    }
    assert hermes_home_key(cold_profile) in env_loader._APPLIED_HOMES
    assert env_loader.get_authoritative_secret_source_values(cold_profile) == {
        "ANTHROPIC_API_KEY": "profile-provider-key"
    }
    # Resolved against the private mapping only: the process environment is untouched.
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_hydrate_with_no_enabled_source_records_nothing(cold_profile, monkeypatch):
    """Every declared source disabled: the empty-report path revokes and stays retryable, without
    raising — it needs the reservation to revoke under."""
    import agent.secret_sources.registry as reg_module
    from agent.redact_secret_sources import publish_secret_source_values

    _profile_with_bitwarden(cold_profile, enabled=False)
    _stub_bitwarden_fetch(monkeypatch)
    seen, published = [], []
    real_apply_all = reg_module.apply_all

    def apply_all(cfg, home_path, environ=None):
        report = real_apply_all(cfg, home_path, environ=environ)
        seen.append(report)
        return report

    monkeypatch.setattr(reg_module, "apply_all", apply_all)
    monkeypatch.setattr(
        "agent.redact_secret_sources.publish_secret_source_values",
        lambda home, values: published.append((home, dict(values))))

    home_key = hermes_home_key(cold_profile)

    assert env_loader.hydrate_profile_secret_sources(cold_profile) == {}

    assert len(seen) == 1 and seen[0].sources == []  # the empty-report path is what ran
    assert home_key not in env_loader._APPLIED_HOMES  # unmarked: flipping a source on is seen
    assert env_loader.get_secret_source_values(cold_profile) == {}
    assert published == [(cold_profile, {})]


def _fetched_report():
    """A successful one-source report as ``registry.apply_all`` yields it for the stubbed fetch."""
    from agent.secret_sources.base import FetchResult
    from agent.secret_sources.registry import AppliedVar, ApplyReport, SourceReport

    return ApplyReport(
        sources=[SourceReport(
            name="bitwarden", label="Bitwarden", result=FetchResult(secrets={"ANTHROPIC_API_KEY": "k"}),
            applied=["ANTHROPIC_API_KEY"])],
        provenance={"ANTHROPIC_API_KEY": AppliedVar(
            name="ANTHROPIC_API_KEY", source="bitwarden", shape="mapped", overrode_env=False,
            authoritative=True)},
        activation_decisions={"bitwarden": True},
    )


def _record(home: Path, report, *, attempt, generation, published: list):
    """Call the commit step the way its one caller does: backend resolved, cache lock held."""
    from hermes_cli.config_backend import get_config_backend

    local_env = {"HERMES_HOME": str(home), "ANTHROPIC_API_KEY": "k"}
    backend = get_config_backend()
    with env_loader._SECRET_SOURCE_CACHE_LOCK:
        return env_loader._record_hydrated_sources(
            home, hermes_home_key(home), attempt, {"bitwarden": {"enabled": True}}, report,
            local_env, {"HERMES_HOME": str(home)}, backend, generation)


@pytest.fixture
def publish_spy(monkeypatch):
    published = []
    monkeypatch.setattr(
        "agent.redact_secret_sources.publish_secret_source_values",
        lambda home, values: published.append((home, dict(values))))
    return published


def test_record_hydrated_sources_matching_generation_records(tmp_path, publish_spy):
    """Control for the two stale cases: the same inputs with the generation they read do commit."""
    home_key = hermes_home_key(tmp_path)
    attempt = env_loader._begin_secret_source_fetch(home_key)
    with env_loader._SECRET_SOURCE_RECORD_LOCK:
        generation = env_loader._generation(home_key)

    result = _record(tmp_path, _fetched_report(), attempt=attempt, generation=generation,
                     published=publish_spy)

    assert result == {"ANTHROPIC_API_KEY": "k"}
    assert env_loader.get_secret_source_values(tmp_path) == {"ANTHROPIC_API_KEY": "k"}
    assert env_loader.secret_source_names() == ("ANTHROPIC_API_KEY",)
    assert publish_spy == [(tmp_path, {"ANTHROPIC_API_KEY": "k"})]


@pytest.mark.parametrize("moved", ["home-generation", "attempt"])
def test_record_hydrated_sources_stale_attempt_records_nothing(tmp_path, publish_spy, moved):
    """A reset that landed during the fetch fences the commit off: ``_STALE``, and nothing of the
    attempt reaches any process-wide map (the caller re-pulls instead)."""
    home_key = hermes_home_key(tmp_path)
    attempt = env_loader._begin_secret_source_fetch(home_key)
    with env_loader._SECRET_SOURCE_RECORD_LOCK:
        generation = env_loader._generation(home_key)
    if moved == "home-generation":
        # Another hydrate committed for this home after ours read its generation.
        with env_loader._SECRET_SOURCE_RECORD_LOCK:
            env_loader._HOME_GENERATIONS[home_key] = generation[1] + 1
        stale_attempt = attempt
    else:
        # A per-home reset advanced the reset generation past our fetch attempt.
        with env_loader._SECRET_SOURCE_CACHE_LOCK:
            env_loader._SECRET_SOURCE_RESET_GENERATION_BY_HOME[home_key] = attempt[0]
        stale_attempt = attempt

    result = _record(tmp_path, _fetched_report(), attempt=stale_attempt, generation=generation,
                     published=publish_spy)

    assert result is env_loader._STALE
    assert home_key not in env_loader._APPLIED_HOMES
    assert env_loader.get_secret_source_values(tmp_path) == {}
    assert env_loader.secret_source_names() == ()
    assert env_loader.source_supplied_names() == ()
    assert home_key not in env_loader._SECRET_SOURCE_AUTHORITY_BY_HOME
    assert home_key not in env_loader._SECRET_SOURCE_RESTORE_BY_HOME
    assert publish_spy == []


@pytest.mark.parametrize("moved", ["home-generation", "attempt"])
def test_record_hydrated_sources_stale_empty_report_records_nothing(tmp_path, publish_spy, moved):
    """A stale empty-source report must return _STALE without clearing newer state."""
    from agent.secret_sources.registry import ApplyReport

    home_key = hermes_home_key(tmp_path)
    attempt = env_loader._begin_secret_source_fetch(home_key)
    with env_loader._SECRET_SOURCE_RECORD_LOCK:
        generation = env_loader._generation(home_key)
    if moved == "home-generation":
        with env_loader._SECRET_SOURCE_RECORD_LOCK:
            env_loader._HOME_GENERATIONS[home_key] = generation[1] + 1
    else:
        with env_loader._SECRET_SOURCE_CACHE_LOCK:
            env_loader._SECRET_SOURCE_RESET_GENERATION_BY_HOME[home_key] = attempt[0]
    with env_loader._SECRET_SOURCE_CACHE_LOCK:
        env_loader._SECRET_SOURCE_VALUES_BY_HOME[home_key] = {"NEW_KEY": "kept"}

    empty_report = ApplyReport(sources=[], provenance={})
    result = _record(tmp_path, empty_report, attempt=attempt, generation=generation,
                     published=publish_spy)

    assert result is env_loader._STALE
    assert publish_spy == []
    assert env_loader.get_secret_source_values(tmp_path) == {"NEW_KEY": "kept"}
