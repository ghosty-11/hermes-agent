"""One-shot, Root-published configured names for a captured local update.

The socket conveys consent bound to kernel peer and existing open file
 descriptions, not an authority to open locks on the worker's behalf. Only
 Root's protected receipt can authorize the later native readers.
"""
from __future__ import annotations

from array import array
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import socket
import stat
import struct
import time
from time import monotonic

ROOT_UID = 0
INTENT_NAME = 'late-issuer-intent.json'
DESCRIPTOR_RECEIPT_KEY = 'late_receipt_sha256'
RECEIPT_NAME = 'observation.json'
SOCKET_NAME = 'observe.sock'
NAMES_AGE = 3600
PACKET_BYTES = 4096
CAPTURE_BYTES = 128 << 20
RECEIPT_BYTES = 1 << 20
LEASE_COUNT = 4
_HEX = {n: re.compile(rf'[0-9a-f]{{{n}}}\Z') for n in (32, 40, 64)}


def require(ok, message):
    if not ok:
        raise ValueError(f'late issuer: {message}')


def hex_id(value, size):
    return isinstance(value, str) and _HEX[size].fullmatch(value) is not None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate evidence key')
        result[key] = value
    return result


def _read_json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('late issuer: malformed evidence JSON') from error


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _absolute(path):
    return path.is_absolute() and '..' not in path.parts


@dataclass(frozen=True)
class Intent:
    release_id: str
    before: str
    target: str
    install_root: Path
    home: Path
    owner_uid: int
    owner_gid: int
    cgroup: str
    slot: Path
    reserve_seconds: int

    def __post_init__(self):
        require(hex_id(self.release_id, 32) and hex_id(self.before, 40) and hex_id(self.target, 40)
                and self.before != self.target, 'invalid release or commit identities')
        require(all(_absolute(p) for p in (self.install_root, self.home, self.slot)), 'noncanonical authority path')
        require(type(self.owner_uid) is int and self.owner_uid >= 0 and type(self.owner_gid) is int
                and self.owner_gid >= 0, 'invalid owner identity')
        require(isinstance(self.cgroup, str) and re.fullmatch(r'/[A-Za-z0-9/_.@:-]*', self.cgroup)
                and '..' not in Path(self.cgroup).parts, 'invalid activation group')
        require(type(self.reserve_seconds) is int and 0 < self.reserve_seconds < NAMES_AGE, 'invalid names reserve')
        require(self.slot.name == f'issuer-{self.release_id}', 'issuer slot does not identify this release')


def parse_intent(raw, *, descriptor, install_root, home, target):
    row = _read_json(raw)
    required = {'version', 'release_id', 'baseline_head', 'owner_uid', 'owner_gid', 'activation_cgroup', 'reserve_seconds'}
    require(isinstance(row, dict) and set(row) == required and type(row['version']) is int
            and row['version'] == 1 and hex_id(row['release_id'], 32), 'invalid pinned issuer intent')
    return Intent(row['release_id'], row['baseline_head'], target, Path(install_root), Path(home),
                  row['owner_uid'], row['owner_gid'], row['activation_cgroup'],
                  Path(descriptor).parent.parent / f"issuer-{row['release_id']}", row['reserve_seconds'])


def _linux():
    require(all(hasattr(socket, name) for name in ('SO_PEERCRED', 'SO_PASSCRED', 'SCM_CREDENTIALS',
                    'SOCK_SEQPACKET', 'MSG_CMSG_CLOEXEC')), 'authenticated Unix transport is unavailable')


def _protected(path):
    # The slot is a sibling of the early descriptor bundle. Its entire parent
    # chain must be Root-controlled; not merely the socket's leaf inode.
    from hermes_cli.update_extension import require_protected_ancestry
    require_protected_ancestry(path, 'late issuer', owner=ROOT_UID)


@contextmanager
def _slot_fd(intent):
    _protected(intent.slot)
    fd = os.open(intent.slot, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        require((info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (ROOT_UID, intent.owner_gid, 0o750),
                'issuer slot custody differs')
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_issuer(intent):
    """Reserve one private release slot; never reclaim an old reservation."""
    _linux()
    require(os.getresuid() == (ROOT_UID,) * 3, 'issuer must run as Root')
    _protected(intent.slot.parent)
    try:
        intent.slot.mkdir(mode=0o700)
    except FileExistsError as error:
        raise ValueError('late issuer: release slot already reserved') from error
    os.chown(intent.slot, ROOT_UID, intent.owner_gid, follow_symlinks=False)
    intent.slot.chmod(0o750)
    with _slot_fd(intent) as slot, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        # Anchor pathname resolution and stay below Linux's sockaddr_un limit.
        path = Path('/proc/self/fd') / str(slot) / SOCKET_NAME
        listener.bind(str(path))
        try:
            os.chown(path, ROOT_UID, intent.owner_gid, follow_symlinks=False)
            path.chmod(0o660)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
            listener.listen(1)
            yield listener
        finally:
            os.unlink(SOCKET_NAME, dir_fd=slot)


def _peer(sock):
    return struct.unpack('=iii', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('=iii')))


def _in_group(pid, cgroup):
    try:
        paths = (Path('/proc') / str(pid) / 'cgroup').read_text().splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError('late issuer: peer process scope unreadable') from error
    require('0::' + cgroup in paths, 'peer is outside the approved activation cgroup')


def _recv(sock, count, peer):
    # Own every received fd, including those from a malformed request. The
    # caller receives them only after the whole packet has been checked.
    rights = array('i')
    fds = []
    credential_size = struct.calcsize('=iii')
    ancillary = socket.CMSG_SPACE(LEASE_COUNT * rights.itemsize) + socket.CMSG_SPACE(credential_size)
    raw, controls, flags, _ = sock.recvmsg(PACKET_BYTES, ancillary, socket.MSG_CMSG_CLOEXEC)
    try:
        senders = []
        right_sizes = []
        for level, kind, value in controls:
            if level != socket.SOL_SOCKET:
                continue
            if kind == socket.SCM_RIGHTS:
                decoded = array('i')
                decoded.frombytes(value[:len(value) - len(value) % rights.itemsize])
                fds.extend(decoded)
                right_sizes.append(len(value))
            elif kind == socket.SCM_CREDENTIALS and len(value) == credential_size:
                senders.append(struct.unpack('=iii', value))
        require(not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) and bool(raw), 'empty or truncated packet')
        require(senders == [peer], 'packet sender is not the authenticated peer')
        require(len(fds) == count and len(controls) == 1 + bool(count)
                and right_sizes == ([count * rights.itemsize] if count else []), 'unexpected descriptor packet')
        return _read_json(raw), fds
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def _send(sock, data, fds=()):
    raw = _json(data)
    require(len(raw) <= PACKET_BYTES, 'packet too large')
    controls = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array('i', fds).tobytes())] if fds else []
    require(sock.sendmsg([raw], controls) == len(raw), 'incomplete packet send')


def _snapshot(path, owner):
    """Read exact owner-only capsule bytes with non-following directory custody."""
    require(_absolute(path) and path.name == 'manifest.json' and hex_id(path.parent.name, 32),
            'invalid capture path')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    with ExitStack() as stack:
        parent = os.open('/', flags)
        stack.callback(os.close, parent)
        for part in path.parts[1:-1]:
            fd = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, fd)
            parent = fd
        info = os.fstat(parent)
        require(info.st_uid == owner and not info.st_mode & 0o077, 'unsafe capture directory')
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
        with os.fdopen(fd, 'rb') as stream:
            opened = os.fstat(fd)
            require(stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1 and opened.st_uid == owner
                    and not opened.st_mode & 0o077 and opened.st_size <= CAPTURE_BYTES, 'unsafe capture manifest')
            raw = stream.read(CAPTURE_BYTES + 1)
            final = os.fstat(fd)
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            require(len(raw) == opened.st_size and _identity(opened) == _identity(final) == _identity(named),
                    'capture manifest changed when observed')
    return _hash(raw), _read_json(raw)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns


def _checkpoint(intent, capsule):
    capsule = Path(capsule)
    storage = intent.home / 'local-update-capsules'
    require(capsule.parent.parent == storage and capsule.name == 'manifest.json'
            and hex_id(capsule.parent.name, 32), 'capture is outside the approved owner home')
    approval = storage.lstat()
    require(stat.S_ISDIR(approval.st_mode) and approval.st_uid == intent.owner_uid
            and not approval.st_mode & 0o077, 'unsafe owner capture storage')
    digest, data = _snapshot(capsule, intent.owner_uid)
    expected = {'state': 'captured', 'capsule': str(capsule.parent), 'before': intent.before,
                'target': intent.target, 'install': str(intent.install_root), 'invoking': str(intent.home)}
    require(isinstance(data, dict) and data.get('version') == 6 and all(data.get(k) == v for k,v in expected.items())
            and isinstance(data.get('homes'), list) and isinstance(data.get('roots'), list),
            'capture does not describe this exact pre-update transaction')
    return {'capture_id': capsule.parent.name, 'capture_sha256': digest}


def _leases(lease_paths, fds, owner):
    require(len(lease_paths) == LEASE_COUNT and len(fds) == LEASE_COUNT and len(set(lease_paths)) == LEASE_COUNT,
            'lease domain set differs')
    for path, fd in zip(lease_paths, fds, strict=True):
        actual = os.fstat(fd)
        named = Path(path).lstat()
        require((actual.st_dev, actual.st_ino) == (named.st_dev, named.st_ino)
                and stat.S_ISREG(actual.st_mode) and stat.S_ISREG(named.st_mode) and actual.st_nlink == 1
                and actual.st_uid == owner and stat.S_IMODE(actual.st_mode) == 0o600, 'wrong lease file description')
        inode = os.major(actual.st_dev), os.minor(actual.st_dev), actual.st_ino
        with (Path('/proc/self/fdinfo') / str(fd)).open() as stream:
            for row in stream:
                fields = row.split()
                if len(fields) == 9 and fields[0] == 'lock:' and fields[2:5] == ['FLOCK','ADVISORY','WRITE']:
                    major,minor,number = fields[6].split(':')
                    if (int(major,16),int(minor,16),int(number)) == inode:
                        break
            else:
                raise ValueError('late issuer: transferred description does not hold its exclusive lock')


def _request(intent, descriptor_sha256, checkpoint):
    require(hex_id(descriptor_sha256, 64), 'invalid admitted descriptor digest')
    return {'version': 1, 'release_id': intent.release_id, 'descriptor_sha256': descriptor_sha256, **checkpoint}


def _reserve(fd):
    try:
        reservation = os.open('reserved', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    except FileExistsError as error:
        raise ValueError('late issuer: observation already reserved') from error
    os.close(reservation)
    os.fsync(fd)


def _publish(fd, raw, owner_gid):
    require(len(raw) <= RECEIPT_BYTES, 'observation receipt exceeds its bound')
    tmp = '.observation-unpublished'
    file_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    with os.fdopen(file_fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fchown(stream.fileno(), ROOT_UID, owner_gid)
        os.fchmod(stream.fileno(), 0o640)
        os.fsync(stream.fileno())
    os.link(tmp, RECEIPT_NAME, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    os.unlink(tmp, dir_fd=fd)
    os.fsync(fd)
    return _hash(raw)


def serve_observation(listener, intent, *, descriptor_sha256, lease_paths, observe, timeout=3600):
    """Authorize one owner checkpoint; `observe` is the Root-selected owner projection."""
    require(os.getresuid() == (ROOT_UID,) * 3, 'issuer must run as Root')
    require(type(timeout) in (float, int) and math.isfinite(timeout) and timeout > 0, 'invalid issuer deadline')
    deadline = monotonic() + timeout
    listener.settimeout(timeout)
    conn, _ = listener.accept()
    with conn, _slot_fd(intent) as slot, ExitStack() as stack:
        left = deadline - monotonic()
        require(left > 0, 'issuer deadline expired before request')
        conn.settimeout(min(left, 30))
        pid, uid, gid = _peer(conn)
        require((uid,gid) == (intent.owner_uid,intent.owner_gid), 'request peer is not the approved owner')
        _in_group(pid, intent.cgroup)
        row, fds = _recv(conn, LEASE_COUNT, (pid, uid, gid))
        for fd in fds:
            stack.callback(os.close, fd)
        require(isinstance(row, dict) and hex_id(row.get('capture_id'), 32), 'invalid checkpoint identifier')
        capsule = intent.home / 'local-update-capsules' / row['capture_id'] / 'manifest.json'
        checkpoint = _checkpoint(intent, capsule)
        expected = _request(intent, descriptor_sha256, checkpoint)
        require(row == expected and type(row['version']) is int, 'request does not match the admitted descriptor and capture')
        _leases(lease_paths, fds, intent.owner_uid)
        _reserve(slot)
        require(monotonic() < deadline, 'issuer deadline expired before observation')
        began = int(time.time())
        evidence = observe(intent, checkpoint.copy())
        require(isinstance(evidence, dict) and set(evidence) == {'names','homes'}, 'invalid owner projection fields')
        now = int(time.time())
        require(0 <= now - began and began + NAMES_AGE - now >= intent.reserve_seconds, 'observation exhausted reserve')
        _in_group(pid, intent.cgroup)
        _leases(lease_paths, fds, intent.owner_uid)
        require(_checkpoint(intent, capsule) == checkpoint, 'capture changed before publication')
        require(monotonic() < deadline, 'issuer deadline expired before publication')
        witness = {'version':1, 'baseline_head':intent.before, 'observed_at':began, **evidence}
        digest = _publish(slot, _json({'checkpoint':expected, 'observation':witness}), intent.owner_gid)
        _send(conn, {'version':1, 'receipt_sha256':digest})
        return digest


def run_with_issuer(intent, *, descriptor_sha256, lease_paths, observe, spawn, timeout):
    """Run the already-authorized owned worker alongside its Root issuer.

    The controller supplies the existing guarded spawn and owner projection;
    this function neither builds their argv nor chooses a recovery action.
    """
    require(hasattr(os, 'pidfd_open') and type(timeout) in (float, int)
            and math.isfinite(timeout) and timeout > 0, 'a bounded Linux worker is required')
    deadline = monotonic() + timeout
    process = None
    try:
        with open_issuer(intent) as listener:
            process = spawn()
            pidfd = os.pidfd_open(process.pid)
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(pidfd, selectors.EVENT_READ, 'owner-exit')
                    selector.register(listener, selectors.EVENT_READ, 'request')
                    ready = {key.data for key, _ in selector.select(max(0, deadline - monotonic()))}
                require('owner-exit' not in ready and 'request' in ready,
                        'owner exited or its capture request did not arrive')
                serve_observation(listener, intent, descriptor_sha256=descriptor_sha256,
                                  lease_paths=lease_paths, observe=observe,
                                  timeout=max(0.001, deadline - monotonic()))
            finally:
                os.close(pidfd)
    except Exception:
        # The closed socket refuses a late owner request. Reap only within the
        # original controller budget; the caller owns any retained writer.
        if process is not None:
            process.wait(timeout=max(0, deadline - monotonic()))
        raise
    return process.wait(timeout=max(0, deadline - monotonic()))


def request_observation(intent, *, descriptor_sha256, capsule, lease_fds, timeout=240):
    _linux()
    require(len(lease_fds) == LEASE_COUNT, 'native writer and checkout leases are required')
    row = _request(intent, descriptor_sha256, _checkpoint(intent, capsule))
    try:
        with _slot_fd(intent) as slot, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
            conn.settimeout(timeout)
            conn.connect(str(Path('/proc/self/fd') / str(slot) / SOCKET_NAME))
            peer = _peer(conn)
            require(peer[1] == ROOT_UID, 'endpoint is not Root')
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
            _send(conn, row, lease_fds)
            reply, _ = _recv(conn, 0, peer)
    except OSError as error:
        raise ValueError('late issuer: authenticated handoff unavailable') from error
    require(isinstance(reply, dict) and set(reply) == {'version','receipt_sha256'}
            and type(reply['version']) is int and reply['version'] == 1 and hex_id(reply['receipt_sha256'], 64),
            'invalid issuer reply')
    return reply['receipt_sha256']


def read_observation(intent, *, descriptor_sha256, capsule, receipt_sha256, minimum_remaining=0):
    from hermes_cli.update_extension import read_owned_file

    require(hex_id(receipt_sha256, 64) and type(minimum_remaining) is int and 0 <= minimum_remaining < NAMES_AGE,
            'invalid receipt or reserve')
    checkpoint = _request(intent, descriptor_sha256, _checkpoint(intent, capsule))
    with _slot_fd(intent):
        raw, info = read_owned_file(intent.slot / RECEIPT_NAME, 'late issuer receipt', owner=ROOT_UID, limit=RECEIPT_BYTES)
        require(info.st_gid == intent.owner_gid and stat.S_IMODE(info.st_mode) == 0o640
                and _hash(raw) == receipt_sha256, 'receipt digest or custody differs')
    data = _read_json(raw)
    require(isinstance(data, dict) and set(data) == {'checkpoint','observation'} and data['checkpoint'] == checkpoint,
            'receipt describes another capture or descriptor')
    witness = data['observation']
    require(isinstance(witness, dict) and set(witness) == {'version','baseline_head','observed_at','names','homes'}
            and witness['baseline_head'] == intent.before and type(witness['observed_at']) is int,
            'invalid names witness')
    age = int(time.time()) - witness['observed_at']
    require(0 <= age <= NAMES_AGE - minimum_remaining, 'names expired or insufficient completion reserve')
    return _json(witness)
