"""Exercise protected custom-plugin admission against the real strict catalog."""
import json
from pathlib import Path

import pytest

from pm.platform_admission import plugin_tree_sha256, use_platform_admission
from pm.platform_requirements import _platform_inventory

SOURCE = Path(__file__).resolve().parents[2]


@pytest.fixture
def admission_home(tmp_path, monkeypatch):
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.delenv('HERMES_BUNDLED_PLUGINS', raising=False)
    monkeypatch.delenv('HERMES_ENABLE_PROJECT_PLUGINS', raising=False)
    return home


def _add_plugin(home, key='fixture-tool'):
    directory = home / 'plugins' / key
    directory.mkdir(parents=True)
    (directory / 'plugin.yaml').write_text(f'name: {key}\nkind: standalone\n', encoding='utf-8')
    (directory / '__init__.py').write_text('raise AssertionError("passive inspection must not load me")\n', encoding='utf-8')
    return directory


def _record(home, claims):
    return json.dumps({'version': 1, 'homes': {str(home): claims}}).encode()


def _claim(directory, replacements=()):
    return {'path': str(directory), 'tree_sha256': plugin_tree_sha256(directory), 'replaces': list(replacements)}


def _inventory(*selected):
    return _platform_inventory({'plugins': {'enabled': list(selected)}}, source_root=SOURCE, selected_paths=())


def test_exact_reviewed_plugin_preserves_native_bundled_dependencies(admission_home):
    artifact = _add_plugin(admission_home)
    expected, *_ = _inventory('platforms/feishu')
    with pytest.raises(ValueError, match='selected custom plugin may register'):
        _inventory('fixture-tool', 'platforms/feishu')
    with use_platform_admission(_record(admission_home, {'fixture-tool': _claim(artifact, ('feishu',))})):
        actual, *_ = _inventory('fixture-tool', 'platforms/feishu')
    assert actual == expected
    assert actual['feishu'].extras == ('feishu',)
    with pytest.raises(ValueError, match='selected custom plugin may register'):
        _inventory('fixture-tool', 'platforms/feishu')


@pytest.mark.parametrize('drift', [
    'changed-file', 'extra-file', 'link', 'hardlink', 'writable', 'root-mode',
    'unreviewed-winner', 'missing-winner',
])
def test_reviewed_set_refuses_artifact_or_selection_drift(admission_home, drift):
    artifact = _add_plugin(admission_home)
    record = _record(admission_home, {'fixture-tool': _claim(artifact)})
    selected = ['fixture-tool']
    if drift == 'changed-file':
        (artifact / '__init__.py').write_text('def register(ctx): pass\n', encoding='utf-8')
    elif drift == 'extra-file':
        (artifact / 'extra.py').write_text('extra = 1\n', encoding='utf-8')
    elif drift == 'link':
        (artifact / 'linked.py').symlink_to(artifact / '__init__.py')
    elif drift == 'hardlink':
        (artifact / 'linked.py').hardlink_to(artifact / '__init__.py')
    elif drift == 'writable':
        (artifact / '__init__.py').chmod(0o666)
    elif drift == 'root-mode':
        artifact.chmod(0o700 if artifact.stat().st_mode & 0o777 == 0o755 else 0o755)
    elif drift == 'unreviewed-winner':
        _add_plugin(admission_home, 'other-tool')
        selected.append('other-tool')
    else:
        selected = []
    with use_platform_admission(record), pytest.raises(ValueError):
        _inventory(*selected)


def test_reviewed_replacement_cannot_invent_an_unadmitted_platform(admission_home):
    artifact = _add_plugin(admission_home)
    record = _record(admission_home, {'fixture-tool': _claim(artifact, ('unlisted_platform',))})
    with use_platform_admission(record), pytest.raises(ValueError, match='replacement'):
        _inventory('fixture-tool')


def test_two_reviewed_plugins_cannot_replace_the_same_platform(admission_home):
    a = _add_plugin(admission_home)
    b = _add_plugin(admission_home, 'other-tool')
    record = _record(admission_home, {'fixture-tool': _claim(a, ('feishu',)), 'other-tool': _claim(b, ('feishu',))})
    with use_platform_admission(record), pytest.raises(ValueError, match='replacement'):
        _inventory('fixture-tool', 'other-tool', 'platforms/feishu')


def test_reviewed_home_scope_binds_a_shared_plugin_alias(admission_home):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    artifact = _add_plugin(admission_home)
    sibling = admission_home / 'profiles' / 'work'
    (sibling / 'plugins').mkdir(parents=True)
    (sibling / 'config.yaml').write_text('{}\n', encoding='utf-8')
    alias = sibling / 'plugins' / 'fixture-tool'
    alias.symlink_to(artifact, target_is_directory=True)
    home_claim = {'fixture-tool': _claim(artifact)}
    with pytest.raises(ValueError):
        with use_platform_admission(_record(admission_home, home_claim)):
            _inventory('fixture-tool')
    record = json.dumps({'version': 1, 'homes': {
        str(admission_home): home_claim, str(sibling): home_claim,
    }}).encode()
    with use_platform_admission(record):
        _inventory('fixture-tool')
        token = set_hermes_home_override(sibling)
        try:
            _inventory('fixture-tool')
            changed = _add_plugin(sibling, 'other-tool')
            alias.unlink()
            alias.symlink_to(changed, target_is_directory=True)
            with pytest.raises(ValueError):
                _inventory('fixture-tool')
        finally:
            reset_hermes_home_override(token)


def test_reviewed_claims_follow_the_active_dependency_home(admission_home):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root_artifact = _add_plugin(admission_home)
    sibling = admission_home / 'profiles' / 'work'
    sibling_artifact = _add_plugin(sibling, 'work-tool')
    (sibling / 'config.yaml').write_text('{}\n', encoding='utf-8')
    record = json.dumps({'version': 1, 'homes': {
        str(admission_home): {'fixture-tool': _claim(root_artifact)},
        str(sibling): {'work-tool': _claim(sibling_artifact)},
    }}).encode()
    with use_platform_admission(record):
        _inventory('fixture-tool')
        token = set_hermes_home_override(sibling)
        try:
            _inventory('work-tool')
        finally:
            reset_hermes_home_override(token)
        _inventory('fixture-tool')


def test_reviewed_tree_refuses_a_member_added_during_inspection(admission_home, monkeypatch):
    from pm import platform_admission

    artifact = _add_plugin(admission_home)
    record = _record(admission_home, {'fixture-tool': _claim(artifact)})
    digest_file = platform_admission._digest_file

    def add_after_listing(*args, **kwargs):
        result = digest_file(*args, **kwargs)
        (artifact / 'late.py').touch()
        return result

    monkeypatch.setattr(platform_admission, '_digest_file', add_after_listing)
    with use_platform_admission(record), pytest.raises(ValueError, match='directory changed'):
        _inventory('fixture-tool')


def test_reviewed_tree_refuses_a_foreign_owner(admission_home, monkeypatch):
    import os

    if os.geteuid() == 0:
        pytest.skip('root-owned artifact is also trusted')
    artifact = _add_plugin(admission_home)
    record = _record(admission_home, {'fixture-tool': _claim(artifact)})
    foreign_service_uid = os.geteuid() + 1
    monkeypatch.setattr(os, 'geteuid', lambda: foreign_service_uid)
    with use_platform_admission(record), pytest.raises(ValueError, match='untrusted owner'):
        _inventory('fixture-tool')
