"""Sealed rollback-capsule authority and manifest reader.

Stdlib-only: safe to import before any application dependency path loads,
as the rollback module and the update-extension admission reader both do.
"""

from __future__ import annotations

import json
import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def directory_fd(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                 **({"dir_fd": parent} if parent is not None else {}))
    try:
        yield fd
    finally:
        os.close(fd)


class CapsuleAuthority:
    """Hold the selected capsule and every non-following ancestor through publication."""

    def __init__(self, manifest: Path, stack: ExitStack, *, create: bool = False):
        if (not manifest.is_absolute() or manifest.name != "manifest.json"
                or len(manifest.parent.name) != 32
                or any(c not in "0123456789abcdef" for c in manifest.parent.name)):
            raise ValueError("invalid rollback manifest path")
        self.path = manifest
        self.storage = manifest.parent.parent
        self.chain = []
        parent = stack.enter_context(directory_fd(Path("/")))
        for index, component in enumerate(self.storage.parts[1:], 1):
            if create and index == len(self.storage.parts) - 1:
                try:
                    os.mkdir(component, 0o700, dir_fd=parent)
                except FileExistsError:
                    pass
            fd = stack.enter_context(directory_fd(component, parent))
            self.chain.append((parent, component, fd))
            parent = fd
        self.storage_fd = parent
        if create:
            os.mkdir(manifest.parent.name, 0o700, dir_fd=parent)
        self.capsule_fd = stack.enter_context(directory_fd(manifest.parent.name, parent))
        self._check()

    def _check(self) -> None:
        for parent, name, fd in (*self.chain,
                                 (self.storage_fd, self.path.parent.name, self.capsule_fd)):
            named = os.stat(name, dir_fd=parent, follow_symlinks=False)
            held = os.fstat(fd)
            if (named.st_dev, named.st_ino) != (held.st_dev, held.st_ino):
                raise ValueError("rollback capsule namespace changed")
        for fd in (self.storage_fd, self.capsule_fd):
            st = os.fstat(fd)
            if st.st_uid != os.geteuid() or st.st_mode & 0o077:
                raise ValueError("rollback capsule storage must be owner-only")


@contextmanager
def capsule_authority(manifest: Path, *, create: bool = False):
    with ExitStack() as stack:
        yield CapsuleAuthority(manifest, stack, create=create)


def has_group_markers(data: dict) -> bool:
    for record in data["roots"]:
        for phase in ("pre", "post"):
            if phase in record and any("hardlink_group" in item for item in record[phase]):
                return True
    return any("hardlink_group" in item for selection in data.get("new_selections") or ()
               for item in selection["post"])


def read_manifest(authority: CapsuleAuthority) -> dict:
    authority._check()
    try:
        fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=authority.capsule_fd)
    except OSError as exc:
        raise ValueError("invalid rollback manifest") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("invalid rollback manifest")
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as stream:
            data = json.load(stream)
        if data["version"] not in (4, 5, 6) or data["state"] not in {"captured", "sealed", "restored"}:
            raise ValueError("unknown rollback capsule format or state")
        if Path(data["capsule"]) != authority.path.parent:
            raise ValueError("rollback manifest path mismatch")
        if not isinstance(data["roots"], list) or not isinstance(data["homes"], list):
            raise ValueError("invalid rollback roots")
        if data["version"] == 4 and has_group_markers(data):
            raise ValueError("hardlink groups require rollback capsule version 5")
        for record in data["roots"]:
            if not isinstance(record, dict):
                raise ValueError("invalid rollback root record")
            namespaces = record.get("testenv_namespaces")
            required = data["version"] == 6 and record["kind"] in {"home", "state"}
            if not required:
                if "testenv_namespaces" in record:
                    raise ValueError("test-environment scopes require a version 6 home or state image")
                continue
            if (not isinstance(namespaces, list) or not namespaces
                    or any(not isinstance(value, str) or not Path(value).is_absolute()
                           or str(Path(value)) != value or ".." in Path(value).parts
                           for value in namespaces)
                    or len(set(namespaces)) != len(namespaces)):
                raise ValueError("invalid test-environment scopes")
        authority._check()
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed rollback capsule") from exc
    finally:
        os.close(fd)
    return data
