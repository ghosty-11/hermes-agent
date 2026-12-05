"""Exercise the Linux issuer with real sockets and kernel write locks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hermes_cli import local_update_issuer as protocol, update_extension

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux issuer transport')
PIN = 'd' * 64


@pytest.fixture
def scope(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, 'ROOT_UID', os.getuid())

    def ancestry(path, label, *, owner):
        path = Path(path)
        assert path.is_relative_to(tmp_path) and path == path.resolve(strict=True)
        for entry in (path, *[p for p in path.parents if p.is_relative_to(tmp_path)]):
            info = entry.stat()
            assert info.st_uid == owner and not info.st_mode & 0o022

    monkeypatch.setattr(update_extension, 'require_protected_ancestry', ancestry)
    cgroup, = [l.removeprefix('0::') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::')]
    release = 'a' * 32
    intent = protocol.Intent(release, 'b'*40, 'c'*40, tmp_path/'installed', tmp_path/'home',
                             os.getuid(), os.getgid(), cgroup, tmp_path/f'issuer-{release}', 60)
    intent.install_root.mkdir(mode=0o700)
    intent.home.mkdir(mode=0o700)
    storage = intent.home/'local-update-capsules'
    storage.mkdir(mode=0o700)
    capsule = storage/('e'*32)/'manifest.json'
    capsule.parent.mkdir(mode=0o700)
    capsule.write_text(json.dumps({'version':6, 'state':'captured', 'capsule':str(capsule.parent),
        'install':str(intent.install_root), 'invoking':str(intent.home), 'before':intent.before,
        'target':intent.target, 'homes':[str(intent.home)], 'roots':[]}))
    capsule.chmod(0o600)
    paths = [tmp_path/f'lease-{i}' for i in range(4)]
    for path in paths:
        path.touch(mode=0o600)
    now = [1_796_351_536]
    monkeypatch.setattr(protocol, 'time', SimpleNamespace(time=lambda: now[0]))
    seen = []

    def observe(approved, checkpoint):
        assert approved == intent
        seen.append(checkpoint)
        return {'names':[], 'homes':{str(intent.home):{'config_sha256':None,'legacy_sha256':None}}}

    return SimpleNamespace(intent=intent, capsule=capsule, leases=paths, now=now, seen=seen, observe=observe)


@contextmanager
def held_descriptions(scope):
    import fcntl

    with ExitStack() as stack:
        handles = [stack.enter_context(p.open('r+b')) for p in scope.leases]
        for handle in handles:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield tuple(handle.fileno() for handle in handles)


def start(pool, listener, scope, *, intent=None, observe=None):
    return pool.submit(protocol.serve_observation, listener, intent or scope.intent,
                       descriptor_sha256=PIN, lease_paths=scope.leases,
                       observe=observe or scope.observe, timeout=3)


def request(scope, fds, *, pin=PIN):
    return protocol.request_observation(scope.intent, descriptor_sha256=pin, capsule=scope.capsule,
                                         lease_fds=fds, timeout=3)


def verify(scope, digest, *, capsule=None, remaining=0):
    return protocol.read_observation(scope.intent, descriptor_sha256=PIN,
                                     capsule=capsule or scope.capsule, receipt_sha256=digest,
                                     minimum_remaining=remaining)


def issue(scope):
    with held_descriptions(scope) as fds, protocol.open_issuer(scope.intent) as listener, ThreadPoolExecutor(1) as pool:
        issuer = start(pool, listener, scope)
        reply = request(scope, fds)
        assert reply == issuer.result(timeout=3)
        return reply


def test_issuer_binds_capture_and_stamps_its_own_time(scope):
    digest = issue(scope)
    witness = json.loads(verify(scope, digest, remaining=60))
    assert witness['observed_at'] == scope.now[0]
    assert witness['baseline_head'] == scope.intent.before and witness['names'] == []
    assert scope.seen == [{'capture_id':scope.capsule.parent.name,
                           'capture_sha256':hashlib.sha256(scope.capsule.read_bytes()).hexdigest()}]
    with pytest.raises(ValueError, match='slot already reserved'):
        with protocol.open_issuer(scope.intent):
            pytest.fail('previous observation slot opened again')
    scope.now[0] += 3541
    with pytest.raises(ValueError, match='reserve'):
        verify(scope, digest, remaining=60)
    scope.now[0] += 60
    with pytest.raises(ValueError, match='expired'):
        verify(scope, digest)


def test_issuer_refuses_a_second_file_description_of_a_held_inode(scope):
    with held_descriptions(scope) as fds, scope.leases[0].open('rb') as unrelated:
        with protocol.open_issuer(scope.intent) as listener, ThreadPoolExecutor(1) as pool:
            issuer = start(pool, listener, scope)
            with pytest.raises(ValueError, match='late issuer'):
                request(scope, (unrelated.fileno(), *fds[1:]))
            with pytest.raises(ValueError, match='does not hold its exclusive lock'):
                issuer.result(timeout=3)
    assert not scope.seen and not (scope.intent.slot/protocol.RECEIPT_NAME).exists()


def test_issuer_refuses_foreign_descriptor_before_observation(scope):
    with held_descriptions(scope) as fds, protocol.open_issuer(scope.intent) as listener, ThreadPoolExecutor(1) as pool:
        issuer = start(pool, listener, scope)
        with pytest.raises(ValueError, match='late issuer'):
            request(scope, fds, pin='f'*64)
        with pytest.raises(ValueError, match='admitted descriptor and capture'):
            issuer.result(timeout=3)
    assert not scope.seen and not (scope.intent.slot/protocol.RECEIPT_NAME).exists()


def test_receipt_refuses_changed_capture_and_changed_receipt(scope):
    digest = issue(scope)
    original = scope.capsule.read_bytes()
    scope.capsule.write_bytes(original+b'\n')
    with pytest.raises(ValueError, match='another capture or descriptor'):
        verify(scope, digest)
    scope.capsule.write_bytes(original)
    receipt = scope.intent.slot/protocol.RECEIPT_NAME
    receipt.write_bytes(receipt.read_bytes()+b'\n')
    with pytest.raises(ValueError, match='receipt digest or custody'):
        verify(scope, digest)


def test_owner_projection_cannot_supply_a_timestamp(scope):
    def supplied_timestamp(intent, checkpoint):
        return {**scope.observe(intent, checkpoint), 'observed_at': scope.now[0]+300}

    with held_descriptions(scope) as fds, protocol.open_issuer(scope.intent) as listener, ThreadPoolExecutor(1) as pool:
        issuer = start(pool, listener, scope, observe=supplied_timestamp)
        with pytest.raises(ValueError, match='late issuer'):
            request(scope, fds)
        with pytest.raises(ValueError, match='projection fields'):
            issuer.result(timeout=3)
    assert len(scope.seen)==1 and not (scope.intent.slot/protocol.RECEIPT_NAME).exists()
    assert (scope.intent.slot/'reserved').is_file()


def test_issuer_checks_the_sender_of_the_request_not_only_the_connected_peer(scope):
    with held_descriptions(scope) as fds, protocol.open_issuer(scope.intent) as listener, ThreadPoolExecutor(1) as pool:
        issue = start(pool, listener, scope)
        row = protocol._request(scope.intent, PIN, protocol._checkpoint(scope.intent, scope.capsule))
        with protocol._slot_fd(scope.intent) as slot, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
            conn.connect(f'/proc/self/fd/{slot}/{protocol.SOCKET_NAME}')
            # A different fixture process can inherit a connected descriptor.
            # Its own packet credentials still must match the admitted peer.
            script = '''from array import array
import json, socket, sys
fd, payload, claims = sys.argv[1:]
with socket.socket(fileno=int(fd)) as peer:
    peer.settimeout(3)
    peer.sendmsg([payload.encode()], [(socket.SOL_SOCKET,socket.SCM_RIGHTS,array('i',json.loads(claims)))])
    try:
        peer.recv(1)
    except ConnectionResetError:
        pass
'''
            subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(conn.fileno()),json.dumps(row),json.dumps(fds)],
                           pass_fds=(conn.fileno(), *fds), stdin=subprocess.DEVNULL, check=True, timeout=4)
        with pytest.raises(ValueError, match='packet sender'):
            issue.result(timeout=3)
    assert not scope.seen and not (scope.intent.slot/protocol.RECEIPT_NAME).exists()
