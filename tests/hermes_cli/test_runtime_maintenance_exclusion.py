"""Maintenance must not replace the database behind a live authority."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, daemon, rpc, websocket
from tests.waiting import async_wait_until
from tests.fixtures.child_env import hermes_child_env


def test_restore_refuses_live_authority_without_changing_data(tmp_path):
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'fixture', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'cli': []},
    }))
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)

    def rows():
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return list(db.execute('SELECT request_id,status FROM session_admissions ORDER BY rowid'))

    async def exercise(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='create', source='tui', cwd=str(home), toolsets=[])
            session = created['result']['session_id']
            await rpc(ws, 'prompt.submit', session_id=session, input_id='warm', text='WARM')
            await async_wait_until(lambda: dict(rows()).get('warm') == 'terminal', timeout=30, interval=.05,
                                   what='the warm turn to settle')
            snapshot = create_quick_snapshot(hermes_home=home)
            assert snapshot, snapshot
            await rpc(ws, 'prompt.submit', session_id=session, input_id='started', text='BLOCK_STARTED')
            assert await asyncio.to_thread(peer.blocked.wait, 25)
            await rpc(ws, 'prompt.submit', session_id=session, input_id='queued', text='FOLLOWER')
            before = rows()
            assert dict(before) == {'warm': 'terminal', 'started': 'started', 'queued': 'queued'}
            import hashlib
            bundle = [Path(str(home / 'state.db') + suffix) for suffix in ('', '-wal', '-shm')]
            hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle if p.exists()}
            restored = restore_quick_snapshot(snapshot, hermes_home=home)
            assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle if p.exists()}
            after = rows()
            print(json.dumps({'live_restore': restored, 'before': before, 'after': after}), flush=True)
            assert not restored and after == before
            # The real daemon still holds the source DB. Separate-output salvage
            # must not require stopping it or installing recovered runtime work.
            from hermes_cli.session_recovery import recover_session_database
            hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle if p.exists()}
            report = recover_session_database(home / 'state.db', tmp_path / 'salvaged.db')
            assert report['verified'] and report['source_unchanged'], report
            assert report['runtime_state']['excluded_tables']['session_admissions']['rows'] == len(before)
            assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle if p.exists()}
            assert rows() == before
            print(json.dumps({'live_recovery_verified': report['verified'], 'source_bundle_unchanged': True,
                              'excluded_admissions': len(before)}), flush=True)
            return snapshot

    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            snapshot = asyncio.run(exercise(desc))
            old_epoch = desc['authority_epoch']
        peer.release.set()
        assert restore_quick_snapshot(snapshot, hermes_home=home)
        assert rows() == [('warm', 'terminal')]
        with daemon(root, home, env, barrier=False) as (_, restarted):
            assert restarted['instance_id'] != desc['instance_id']
            assert restarted['authority_epoch'] > old_epoch
            assert rows() == [('warm', 'terminal')]
            later_epoch = restarted['authority_epoch']
        # Restoring the same older snapshot must not reuse a previous owner's epoch.
        assert restore_quick_snapshot(snapshot, hermes_home=home)
        with daemon(root, home, env, barrier=False) as (_, restored_again):
            assert restored_again['authority_epoch'] > later_epoch
            print(json.dumps({'offline_restore_restart_epochs': [old_epoch, later_epoch, restored_again['authority_epoch']],
                              'restart_instance_changed': restored_again['instance_id'] != restarted['instance_id']}), flush=True)
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


def test_import_and_startup_exclude_each_other_before_publication(tmp_path, monkeypatch):
    import subprocess
    import sys
    import zipfile
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli import backup
    from hermes_cli.backup_restore import external_restore_roots

    home = tmp_path / 'state'
    home.mkdir(mode=0o700)
    archive = tmp_path / 'restore.zip'
    with sqlite3.connect(tmp_path / 'donor.db') as db:
        db.execute('CREATE TABLE marker(value TEXT)')
        db.execute("INSERT INTO marker VALUES('restored')")
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('config.yaml', 'gateway: {multiplex_profiles: false}\n')
        zf.write(tmp_path / 'donor.db', 'state.db')
    arrived, release = threading.Event(), threading.Event()
    publish = backup._extract_member_atomically

    def barrier(*args, **kwargs):
        arrived.set()
        assert release.wait(30)
        return publish(*args, **kwargs)

    monkeypatch.setattr(backup, '_extract_member_atomically', barrier)
    results = []

    def restore():
        with zipfile.ZipFile(archive) as zf:
            results.append(backup._import_members(zf, zf.namelist(), '', home, 2, external=external_restore_roots(False).plan(zf.namelist(), '_external/')))

    thread = threading.Thread(target=restore)
    thread.start()
    try:
        assert arrived.wait(20)
        root = Path(__file__).resolve().parents[2]
        env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
        env.update(HOME=str(tmp_path / 'user'), HERMES_HOME=str(home), PYTHONPATH=str(root))
        contender = subprocess.run([sys.executable, '-c',
            "import logging, runpy; logging.basicConfig(level=logging.INFO); runpy.run_module('gateway.run', run_name='__main__')"], cwd=root, env=env,
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=25, check=False)
        assert 'already owns profile' in contender.stdout + contender.stderr, contender
        assert not (home / 'state.db').exists()
    finally:
        release.set()
        thread.join(timeout=30)
    assert not thread.is_alive() and results[0][0] == 2 and not results[0][2], results
    # Startup has reserved but not published a PID or opened the database.
    owner = ProfileOwnership()
    owner.reserve([home])
    try:
        before = (home / 'config.yaml').read_bytes(), (home / 'state.db').read_bytes()
        import pytest
        from gateway.runtime_ownership import OwnershipConflict
        with pytest.raises(OwnershipConflict, match='maintenance refused'):
            restore()
        assert before == ((home / 'config.yaml').read_bytes(), (home / 'state.db').read_bytes())
        from argparse import Namespace
        monkeypatch.setenv('HERMES_HOME', str(home))
        def forbidden_revival(*args):
            raise AssertionError('refused import must not revive a service')
        monkeypatch.setattr(backup, '_revive_gateway_after_import', forbidden_revival)
        with pytest.raises(SystemExit) as refused:
            backup.run_import(Namespace(zipfile=str(archive), force=True))
        assert refused.value.code == 1
    finally:
        owner.close()
    # Unrelated SQLite stores have no authority epoch; retain corruption restore.
    damaged = home / 'projects.db'
    damaged.write_bytes(b'not a SQLite database')
    assert backup._safe_restore_db(tmp_path / 'donor.db', damaged, maintenance_homes=[home])
    with sqlite3.connect(damaged) as db:
        assert db.execute('SELECT value FROM marker').fetchall() == [('restored',)]


def test_import_of_nested_sqlite_publishes_without_stray_runtime_home_locks(tmp_path):
    import zipfile
    from hermes_cli import backup

    home = tmp_path / 'state'
    home.mkdir(mode=0o700)
    archive = tmp_path / 'restore.zip'
    donor = tmp_path / 'donor.db'
    with sqlite3.connect(donor) as db:
        db.execute('CREATE TABLE marker(value TEXT)')
        db.execute("INSERT INTO marker VALUES('from-archive')")
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('config.yaml', 'gateway: {multiplex_profiles: false}\n')
        zf.write(donor, 'cron/executions.db')
    executions = home / 'cron' / 'executions.db'
    executions.parent.mkdir(parents=True)
    with sqlite3.connect(executions) as db:
        db.execute('CREATE TABLE marker(value TEXT)')
        db.execute("INSERT INTO marker VALUES('live')")
    inode = executions.stat().st_ino

    with zipfile.ZipFile(archive) as zf:
        restored, restored_external, errors, skipped_runtime, db_shrunk = backup._import_members(
            zf, zf.namelist(), '', home, 2)

    assert (restored, restored_external, errors, skipped_runtime, db_shrunk) == (2, 0, [], [], [])
    # The nested live database keeps its inode and converges on the archive rows.
    assert executions.stat().st_ino == inode
    with sqlite3.connect(executions) as db:
        assert db.execute('SELECT value FROM marker').fetchall() == [('from-archive',)]
    # A nested database's directory is data inside the home, not a runtime
    # home: importing it must not mint a gateway.lock beside it.
    assert not (home / 'cron' / 'gateway.lock').exists()


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_running_sibling_profile_refuses_whole_import_before_publication(tmp_path, separator):
    import zipfile
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from hermes_cli import backup

    home = tmp_path / 'state'
    home.mkdir(mode=0o700)
    sibling = home / 'profiles' / 'work'
    sibling.mkdir(parents=True)
    live_db = sibling / "state.db"
    image_db = tmp_path / "profile-image.db"
    for path, value in ((live_db, "live"), (image_db, "archived")):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE marker(value TEXT)")
            connection.execute("INSERT INTO marker VALUES (?)", (value,))
    archive = tmp_path / 'restore.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('config.yaml', 'gateway: {multiplex_profiles: false}\n')
        zf.writestr(separator.join(("profiles", "work", "config.yaml")),
                    'gateway: {multiplex_profiles: false}\n')
        zf.write(image_db, separator.join(("profiles", "work", "state.db")))

    # The affected profile's real gateway.lock, held through a real flock —
    # the same hold a running sibling gateway has on its home.
    owner = ProfileOwnership()
    owner.reserve([sibling])
    refused = False
    try:
        with zipfile.ZipFile(archive) as zf:
            try:
                backup._import_members(zf, zf.namelist(), '', home, 3)
            except OwnershipConflict:
                refused = True
        with closing(sqlite3.connect(live_db)) as connection:
            assert connection.execute("SELECT value FROM marker").fetchall() == [("live",)]
        assert refused, "affected profile ownership must refuse before any publication"
        # All-or-nothing: not even the untouched root files were published.
        assert not (home / 'config.yaml').exists()
        assert not (home / 'state.db').exists()
        assert not (sibling / 'config.yaml').exists()
    finally:
        owner.close()


@pytest.mark.parametrize("layout", [
    "nested-alias", "root-alias", "profile-home-alias", "profiles-directory-alias",
])
def test_import_reserves_profile_reached_through_nested_symlink(tmp_path, layout):
    import zipfile
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from hermes_cli import backup

    home = tmp_path / "state"
    home.mkdir(mode=0o700)
    profiles = home / "profiles"
    if layout == "profiles-directory-alias":
        actual_profiles = home / "tenants"
        actual_profiles.mkdir()
        profiles.symlink_to(actual_profiles, target_is_directory=True)
    else:
        profiles.mkdir()
    sibling = profiles / "live"
    if layout == "profile-home-alias":
        actual_home = home / "other-live"
        actual_home.mkdir()
        sibling.symlink_to(actual_home, target_is_directory=True)
    else:
        sibling.mkdir()
    source_profile = profiles / "work"
    source_profile.mkdir()
    alias = home / "memory" if layout == "root-alias" else source_profile / "linked"
    alias.symlink_to(sibling, target_is_directory=True)
    live_db = sibling / "state.db"
    image_db = tmp_path / "image.db"
    for path, value in ((live_db, "live"), (image_db, "archived")):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE marker(value TEXT)")
            connection.execute("INSERT INTO marker VALUES (?)", (value,))
    archive = tmp_path / "restore.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "gateway: {multiplex_profiles: false}\n")
        zf.write(image_db, (alias / "state.db").relative_to(home).as_posix())

    owner = ProfileOwnership()
    owner.reserve([sibling])
    refused = False
    try:
        with zipfile.ZipFile(archive) as zf:
            try:
                backup._import_members(zf, zf.namelist(), "", home, 2)
            except OwnershipConflict:
                refused = True
        with closing(sqlite3.connect(live_db)) as connection:
            assert connection.execute("SELECT value FROM marker").fetchall() == [("live",)]
        assert refused, "the resolved destination's runtime owner must refuse the import"
        assert not (home / "config.yaml").exists()
    finally:
        owner.close()


def test_import_refuses_destination_retargeted_after_reservation(tmp_path, monkeypatch):
    import zipfile
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli import backup

    home = tmp_path / "state"
    source_profile = home / "profiles" / "work"
    sibling = home / "profiles" / "live"
    source_profile.mkdir(parents=True)
    sibling.mkdir()
    alias = source_profile / "linked"
    alias.symlink_to(source_profile, target_is_directory=True)
    live_db = sibling / "state.db"
    image_db = tmp_path / "image.db"
    for path, value in ((live_db, "live"), (image_db, "archived")):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE marker(value TEXT)")
            connection.execute("INSERT INTO marker VALUES (?)", (value,))
    archive = tmp_path / "restore.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(image_db, "profiles/work/linked/state.db")

    publish = backup._import_members_exclusive

    def retarget_then_publish(*args, **kwargs):
        alias.unlink()
        alias.symlink_to(sibling, target_is_directory=True)
        return publish(*args, **kwargs)

    monkeypatch.setattr(backup, "_import_members_exclusive", retarget_then_publish)
    owner = ProfileOwnership()
    owner.reserve([sibling])
    try:
        with zipfile.ZipFile(archive) as zf:
            restored, restored_external, errors, *_ = backup._import_members(
                zf, zf.namelist(), "", home, 1)
        with closing(sqlite3.connect(live_db)) as connection:
            assert connection.execute("SELECT value FROM marker").fetchall() == [("live",)]
        assert (restored, restored_external, len(errors)) == (0, 0, 1)
    finally:
        owner.close()


def test_safe_restore_db_requires_explicit_maintenance_homes(tmp_path):
    import pytest
    from hermes_cli import backup

    dst = tmp_path / 'projects.db'
    src = tmp_path / 'snap.db'
    for path, value in ((src, 'snapshot'), (dst, 'live')):
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE marker(value TEXT)')
            db.execute('INSERT INTO marker VALUES(?)', (value,))
    before = dst.read_bytes()

    # An empty authority set is a caller bug: refused before any reservation
    # or destination mutation, without minting a lock anywhere.
    with pytest.raises(ValueError):
        backup._safe_restore_db(src, dst, maintenance_homes=[])
    assert dst.read_bytes() == before
    assert not (tmp_path / 'gateway.lock').exists()


def test_recovery_output_exemption_excludes_canonical_activation(tmp_path):
    import hashlib
    import pytest
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli.session_recovery import recover_session_database, SessionRecoverySafetyError
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    source_home, target_home = tmp_path / 'source', tmp_path / 'target'
    source_home.mkdir()
    target_home.mkdir()
    source = source_home / 'state.db'
    owner = ProfileOwnership()
    owner.reserve([source_home, target_home])
    try:
        with open_persistence(profile_scope(home=source_home)) as store:
            seed_session(store, 'retained', 'cli')
            seed_messages(store, 'retained', {'role': 'user', 'content': 'retained content'})
            epoch = store.runtime.begin_epoch(instance_id='source-owner')
            store.admissions.admit(epoch=epoch, principal_id='fixture', session_id='retained',
                                   request_id='pending', payload={'text': 'must not execute in salvage'})
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        with pytest.raises(SessionRecoverySafetyError, match='maintenance refused'):
            recover_session_database(source, target_home / 'state.db')
        assert not (target_home / 'state.db').exists()
        report = recover_session_database(source, target_home / 'recovered.db')
        assert report['verified'] and report['source_unchanged'], report
        assert report['runtime_state']['excluded_tables']['session_admissions']['rows'] == 1
        with sqlite3.connect(target_home / 'recovered.db') as db:
            assert db.execute('SELECT content FROM messages').fetchall() == [('retained content',)]
            assert db.execute('SELECT COUNT(*) FROM session_admissions').fetchone()[0] == 0
            assert db.execute('SELECT COUNT(*) FROM runtime_epoch').fetchone()[0] == 0
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    finally:
        owner.close()
    report = recover_session_database(source, target_home / 'state.db')
    assert report['verified'] and not report['installed']
