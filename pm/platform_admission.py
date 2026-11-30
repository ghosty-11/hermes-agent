"""Root-reviewed admission of selected custom plugins into the strict platform inventory.

The strict inventory refuses every selected custom plugin that may register a platform,
because no manifest field can prove a plugin will not. This module carries the one
exception: a Root-reviewed ``platform-admission.json`` record that names, per canonical
home, every selected custom winner with the exact artifact it reviewed.

The record is capability input supplied by the caller (the update-extension transport
re-verifies Root custody before handing the bytes here); this module never reads a path,
environment variable or descriptor on its own. A claim grants nothing by label: each
selected winner must resolve to a ``user`` directory plugin under the current home's or
the shared root's ``plugins`` tree whose artifact tree, re-fingerprinted at verify time,
matches the reviewed digest exactly. A stale record, a moved or missing winner, an
unreviewed extra selection or any artifact drift refuses. ``replaces`` names bundled
platforms the reviewed artifact actually admitted; the inventory still decides whether
those platforms are themselves admitted, so an invented replacement cannot become one.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = [
    "PlatformAdmissionError",
    "current_platform_admission",
    "plugin_tree_sha256",
    "use_platform_admission",
]

#: Version-one record: exactly these keys, no extension fields.
RECORD_KEYS = ("version", "homes")
CLAIM_KEYS = ("path", "tree_sha256", "replaces")
RECORD_VERSION = 1

#: Homes and winners per home are bounded; a record past either bound is malformed.
MAX_HOMES = 64
MAX_WINNERS = 512

#: Fingerprint bounds: every member is counted, sized and digested, so a larger tree is
#: not evidence to grind but a refusal.
TREE_NODE_MAX = 1024
FILE_MAX_BYTES = 16 << 20
TREE_TOTAL_MAX_BYTES = 64 << 20
_CHUNK = 1 << 20

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

#: The plugin tree under a home that ``user`` directory plugins live in.
PLUGIN_SUBDIR = "plugins"

_current: contextvars.ContextVar["_Scope | None"] = contextvars.ContextVar(
    "pm_platform_admission", default=None)


class PlatformAdmissionError(ValueError):
    """A malformed record or a selection/artifact the record does not exactly cover."""


# --- artifact fingerprint -----------------------------------------------------


def _unreadable(label: str, path: Path) -> PlatformAdmissionError:
    return PlatformAdmissionError(f"{label} is unreadable: {path}")


def _entry_name(name: str, rel: str) -> str:
    """Refuse a listed name that is not a real single POSIX path component."""
    if (not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name
            or PurePosixPath(name).name != name):
        raise PlatformAdmissionError(f"artifact has an invalid member name: {rel}")
    return name


def _check_member(info: os.stat_result, rel: str, *, owner: int) -> None:
    """One directory or regular file, owned by the plugin's own user, not writable by
    group or world, not a link, not a special file, not hard-linked."""
    if stat.S_ISLNK(info.st_mode):
        raise PlatformAdmissionError(f"artifact contains a symlink: {rel}")
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise PlatformAdmissionError(f"artifact contains a special file: {rel}")
    if info.st_uid != owner:
        raise PlatformAdmissionError(f"artifact contains a foreign entry: {rel}")
    if stat.S_IMODE(info.st_mode) & 0o022:
        raise PlatformAdmissionError(f"artifact contains a group or world writable entry: {rel}")
    if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise PlatformAdmissionError(f"artifact contains a hard-linked file: {rel}")


def _same_identity(listed: os.stat_result, opened: os.stat_result, rel: str) -> None:
    if (listed.st_dev, listed.st_ino, listed.st_mode, listed.st_uid, listed.st_nlink) != (
            opened.st_dev, opened.st_ino, opened.st_mode, opened.st_uid, opened.st_nlink):
        raise PlatformAdmissionError(f"artifact member changed while reading: {rel}")


def _digest_file(name: str, dir_fd: int, rel: str, listed: os.stat_result, *, owner: int) \
        -> tuple[int, bytes]:
    """Digest one file's bytes through an fd opened under ``dir_fd``; the opened inode,
    type, mode, owner and link count must equal the listed ones, and the size and
    timestamps must be unchanged after the read."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=dir_fd)
    except OSError as exc:
        raise PlatformAdmissionError(f"artifact file is unreadable: {rel}") from exc
    try:
        opened = os.fstat(fd)
        _same_identity(listed, opened, rel)
        _check_member(opened, rel, owner=owner)
        if opened.st_size > FILE_MAX_BYTES:
            raise PlatformAdmissionError(f"artifact file exceeds its size bound: {rel}")
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(fd, _CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > FILE_MAX_BYTES:
                raise PlatformAdmissionError(f"artifact file exceeds its size bound: {rel}")
            digest.update(chunk)
        settled = os.fstat(fd)
        if size != opened.st_size or (settled.st_size, settled.st_mtime_ns, settled.st_ctime_ns) != (
                opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns):
            raise PlatformAdmissionError(f"artifact file changed while reading: {rel}")
        return size, digest.digest()
    finally:
        os.close(fd)


def _digest_tree(root: Path, *, trusted_owners: tuple[int, ...] | None = None) -> str:
    """Hash every path, mode and regular file under an open artifact directory."""
    digest = hashlib.sha256()
    nodes = 0
    total = 0
    listed_root = _lstat_root(root)
    owner = listed_root.st_uid
    if trusted_owners is not None and owner not in trusted_owners:
        raise PlatformAdmissionError(f"artifact has an untrusted owner: {root}")

    def entries(dir_fd: int) -> list[str]:
        nonlocal nodes
        names: list[str] = []
        try:
            with os.scandir(dir_fd) as listing:
                for entry in listing:
                    nodes += 1
                    if nodes > TREE_NODE_MAX:
                        raise PlatformAdmissionError("artifact exceeds its node bound")
                    names.append(entry.name)
        except OSError as exc:
            raise PlatformAdmissionError("artifact directory is unreadable") from exc
        names.sort(reverse=True)
        return names

    # Retain each directory's identity until all its descendants have been read.
    stack: list[tuple[str, list[str], int, os.stat_result]] = []
    try:
        top = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise _unreadable("artifact", root) from exc
    try:
        top_info = os.fstat(top)
        _same_identity(listed_root, top_info, str(root))
        _check_member(top_info, str(root), owner=owner)
        # The root's own directory mode is part of the fingerprint, like every nested one.
        digest.update(b"D\0" + f"{stat.S_IMODE(top_info.st_mode):o}\0".encode())
        stack.append(("", entries(top), top, top_info))
        while stack:
            prefix, names, dir_fd, before = stack[-1]
            if not names:
                after = os.fstat(dir_fd)
                _same_identity(before, after, prefix or str(root))
                if (before.st_mtime_ns, before.st_ctime_ns) != (
                        after.st_mtime_ns, after.st_ctime_ns):
                    raise PlatformAdmissionError("artifact directory changed while reading")
                stack.pop()
                if dir_fd != top:
                    os.close(dir_fd)
                continue
            name = names.pop()
            rel = f"{prefix}{_entry_name(name, prefix + name)}"
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            _check_member(info, rel, owner=owner)
            if stat.S_ISDIR(info.st_mode):
                digest.update(b"D" + os.fsencode(rel) + b"\0"
                              + f"{stat.S_IMODE(info.st_mode):o}\0".encode())
                try:
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                    | os.O_CLOEXEC, dir_fd=dir_fd)
                except OSError as exc:
                    raise PlatformAdmissionError(f"artifact directory is unreadable: {rel}") from exc
                try:
                    child_info = os.fstat(child)
                    _same_identity(info, child_info, rel)
                    stack.append((rel + "/", entries(child), child, child_info))
                except BaseException:
                    os.close(child)
                    raise
                continue
            size, file_digest = _digest_file(name, dir_fd, rel, info, owner=owner)
            total += size
            if total > TREE_TOTAL_MAX_BYTES:
                raise PlatformAdmissionError("artifact exceeds its total size bound")
            digest.update(b"F" + os.fsencode(rel) + b"\0"
                          + f"{stat.S_IMODE(info.st_mode):o}\0".encode()
                          + f"{size}\0".encode() + file_digest)
        _same_identity(top_info, _lstat_root(root), str(root))
    finally:
        for _, _, fd, _ in reversed(stack):
            if fd != top:
                os.close(fd)
        os.close(top)
    return digest.hexdigest()


def _lstat_root(root: Path) -> os.stat_result:
    try:
        info = os.lstat(root)
    except OSError as exc:
        raise _unreadable("artifact", root) from exc
    _check_member(info, str(root), owner=info.st_uid)
    return info


def plugin_tree_sha256(root: Path | str) -> str:
    """Fingerprint of the artifact tree at ``root``: the root's own mode, then every
    directory and file path, mode and file byte, including caches. The digest is
    evidence of identity only, never of approval."""
    return _digest_tree(Path(root))


# --- record -------------------------------------------------------------------


def _canonical_path(value: object, label: str) -> Path:
    """A canonical absolute path string: the record is Root-authored, so no user or
    environment expansion applies, and the spelling must already be normalized."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise PlatformAdmissionError(f"{label} must be a non-empty path string")
    candidate = Path(value)
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise PlatformAdmissionError(f"{label} must be an absolute normalized path")
    if candidate.as_posix() != value or value == "/":
        raise PlatformAdmissionError(f"{label} must be a canonical absolute path")
    return candidate


def _exact_keys(value: object, keys: tuple[str, ...], label: str) -> dict:
    if not isinstance(value, dict):
        raise PlatformAdmissionError(f"{label} must be a mapping")
    if set(value) != set(keys):
        raise PlatformAdmissionError(f"{label} must have exactly the keys {', '.join(keys)}")
    return value


def _hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.match(value):
        raise PlatformAdmissionError(f"{label} must be 64 lowercase hex characters")
    return value


def _replacements(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(n, str) or not n.strip() for n in value):
        raise PlatformAdmissionError(f"{label} must be a list of platform names")
    if len(set(value)) != len(value):
        raise PlatformAdmissionError(f"{label} must not repeat a platform")
    return tuple(value)


@dataclass(frozen=True)
class _Claim:
    path: Path
    tree_sha256: str
    replaces: tuple[str, ...]


def _claim(raw_claim: object, home: Path) -> _Claim:
    label = f"claim for {home}"
    data = _exact_keys(raw_claim, CLAIM_KEYS, label)
    return _Claim(
        path=_canonical_path(data["path"], f"{label} path"),
        tree_sha256=_hex64(data["tree_sha256"], f"{label} digest"),
        replaces=_replacements(data["replaces"], f"{label} replacements"),
    )


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    seen: dict = {}
    for key, value in pairs:
        if key in seen:
            raise PlatformAdmissionError("platform admission record repeats a key")
        seen[key] = value
    return seen


def _parse(raw: bytes) -> dict[Path, dict[str, _Claim]]:
    """The version-one record: ``{"version": 1, "homes": {"/canonical/home": {key: claim}}}``
    with exact keys at every level, canonical absolute homes and no duplicate key."""
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlatformAdmissionError("platform admission record is not valid JSON") from exc
    if not isinstance(document, dict):
        raise PlatformAdmissionError("platform admission record must be a mapping")
    if set(document) != set(RECORD_KEYS):
        raise PlatformAdmissionError(
            "platform admission record must have exactly the keys " + ", ".join(RECORD_KEYS))
    version = document["version"]
    if type(version) is not int or version != RECORD_VERSION:
        raise PlatformAdmissionError("platform admission record version is unsupported")
    homes = document["homes"]
    if not isinstance(homes, dict) or not homes:
        raise PlatformAdmissionError("platform admission homes must be a non-empty mapping")
    if len(homes) > MAX_HOMES:
        raise PlatformAdmissionError("platform admission record names too many homes")
    parsed: dict[Path, dict[str, _Claim]] = {}
    for raw_home, claims in homes.items():
        home = _canonical_path(raw_home, "platform admission home")
        if home in parsed:
            raise PlatformAdmissionError("platform admission record repeats a home")
        if not isinstance(claims, dict) or any(
                not isinstance(key, str) or not key.strip() for key in claims):
            raise PlatformAdmissionError(f"claims for {home} must be a mapping of winner keys")
        if len(claims) > MAX_WINNERS:
            raise PlatformAdmissionError(f"claims for {home} exceed the winner bound")
        parsed[home] = {key: _claim(claim, home) for key, claim in claims.items()}
    return parsed


# --- scope --------------------------------------------------------------------


def _realpath(path: Path, label: str) -> Path:
    try:
        return Path(os.path.realpath(path))
    except OSError as exc:
        raise PlatformAdmissionError(f"{label} cannot be resolved: {path}") from exc


def _canonical(path: Path, label: str) -> Path:
    """``path`` must already be the canonical path: absolute, normalized, existing, and
    free of links or ``..`` components (``resolve(strict=True) == path``)."""
    if not path.is_absolute() or ".." in path.parts:
        raise PlatformAdmissionError(f"{label} must be an absolute normalized path: {path}")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise PlatformAdmissionError(f"{label} cannot be resolved: {path}") from exc
    if resolved != path:
        raise PlatformAdmissionError(f"{label} is not a canonical path: {path}")
    return path


def _under_plugins(path: Path, home: Path) -> bool:
    """True when ``path`` is a strict descendant of ``<home>/plugins``."""
    try:
        relative = path.relative_to(home / PLUGIN_SUBDIR)
    except ValueError:
        return False
    return bool(relative.parts) and ".." not in relative.parts


class _Scope:
    """The record bound to the current context. The record and the shared dependency
    root are fixed at entry; the active home is resolved on every call, because a
    caller may switch the context-local home override for each dependency home
    inside one ``with`` body. A home the record does not name refuses."""

    def __init__(self, record: dict[Path, dict[str, _Claim]]) -> None:
        from pm.environments import dependency_home_root
        from pm.plugins_state import dependency_homes

        try:
            homes = [_realpath(Path(home), "dependency home") for home in dependency_homes()]
        except ValueError as exc:
            raise PlatformAdmissionError(
                "platform admission cannot resolve dependency homes") from exc
        if set(homes) != set(record):
            raise PlatformAdmissionError(
                "platform admission record does not cover exactly the current dependency homes")
        self._record = record
        self._shared = _realpath(dependency_home_root(), "shared dependency root")

    def _home_claims(self) -> tuple[Path, dict[str, _Claim]]:
        from hermes_constants import get_hermes_home

        home = _realpath(get_hermes_home(), "current home")
        claims = self._record.get(home)
        if claims is None:
            raise PlatformAdmissionError(f"current home has no platform admission record: {home}")
        return home, claims

    def verify(self, key: str, source: str, path: str | Path | None) -> tuple[str, ...]:
        """Reviewed replacements for the selected winner ``key`` found at ``path`` with
        ``source``; refuse every winner the record did not review exactly."""
        home, claims = self._home_claims()
        claim = claims.get(key)
        if claim is None:
            raise PlatformAdmissionError(f"selected custom plugin is not reviewed: {key}")
        if source != "user":
            raise PlatformAdmissionError(f"reviewed plugin must be a user directory plugin: {key}")
        if not path:
            raise PlatformAdmissionError(f"reviewed plugin has no artifact path: {key}")
        # The claim names the reviewed artifact by its canonical path inside an approved
        # root. The selected path may be a lexical alias (a profile home whose plugins
        # live in the shared root) only when it resolves to exactly that claim path.
        reviewed = _canonical(claim.path, f"reviewed plugin {key}")
        if not (_under_plugins(reviewed, home) or _under_plugins(reviewed, self._shared)):
            raise PlatformAdmissionError(
                f"reviewed plugin is not under an approved plugin root: {key}")
        if _realpath(Path(path), f"plugin {key}") != reviewed:
            raise PlatformAdmissionError(f"reviewed plugin moved: {key}")
        if _digest_tree(reviewed, trusted_owners=(0, os.geteuid())) != claim.tree_sha256:
            raise PlatformAdmissionError(f"reviewed plugin artifact changed: {key}")
        # The selected alias must still point to the same canonical artifact.
        _canonical(reviewed, f"reviewed plugin {key}")
        if _realpath(Path(path), f"plugin {key}") != reviewed:
            raise PlatformAdmissionError(f"reviewed plugin moved while reading: {key}")
        return claim.replaces

    def require_exact(self, seen_keys) -> None:
        """Every reviewed winner was selected, and nothing beyond them."""
        _home, claims = self._home_claims()
        if set(seen_keys) != set(claims):
            raise PlatformAdmissionError("selected plugins do not match the reviewed set exactly")


@contextmanager
def use_platform_admission(raw: bytes) -> Iterator[None]:
    """Bind the Root-reviewed record ``raw`` to the current context for the ``with`` body.

    The record must cover exactly the complete resolved ``dependency_homes()`` set; the
    active home (``get_hermes_home()``, resolved per call) must be one of them. Every
    exit, including exceptions, restores the prior scope."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise PlatformAdmissionError("platform admission record must be bytes")
    scope = _Scope(_parse(bytes(raw)))
    token = _current.set(scope)
    try:
        yield
    finally:
        _current.reset(token)


def current_platform_admission() -> _Scope | None:
    """The bound scope, or None when no record is active."""
    return _current.get()
