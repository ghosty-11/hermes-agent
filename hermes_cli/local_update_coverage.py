"""Rollback byte and directory-metadata ownership, independent of capsule members."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from hermes_cli.backup import _KEPT_CACHE_SUBDIRS
from pm.testenv import NAME as _TESTENV_NAME


_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


_GOOD_COPY = re.compile(r"config\.yaml\.good\.[0-9]{8}-[0-9]{6}\Z")

# The updater's post-seal metric producers (update_receipt._park_metric_receipt parks
# <update_id>.json under pending_updates; observability.shared_metrics_update's
# _claim_update_id claims a bare <update_id> latch under recorded_updates); the id is
# uuid4().hex.
_METRIC_RECEIPT = re.compile(r"[0-9a-f]{32}\.json\Z")
_METRIC_LATCH = re.compile(r"[0-9a-f]{32}\Z")


def regenerated_member(path: Path, *, kind: str, root: Path,
                       homes: tuple[Path, ...] | set[Path], entry_kind: str) -> bool:
    """Only producer-shaped regular records may change after seal."""
    if entry_kind != "file":
        return False
    if kind == "home":
        return any(
            (path.parent == home / "backups" / "config"
             and _GOOD_COPY.fullmatch(path.name))
            or (path.parent == home / "telemetry" / "shared_metrics" / "pending_updates"
                and _METRIC_RECEIPT.fullmatch(path.name))
            or (path.parent == home / "telemetry" / "shared_metrics" / "recorded_updates"
                and _METRIC_LATCH.fullmatch(path.name))
            for home in homes)
    if kind == "state" and path.parent == root / "bootstrap" and path.suffix == ".json":
        from hermes_constants import PROFILE_ID_RE

        return path.stem == "default" or bool(PROFILE_ID_RE.fullmatch(path.stem))
    return False


def sqlite_file(path: Path) -> bool:
    if path.suffix.lower() in _SQLITE_SUFFIXES:
        return True
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"SQLite candidate is not a regular file: {path}")
        return os.read(fd, 16) == b"SQLite format 3\0"
    finally:
        os.close(fd)


def _sqlite_sidecar(path: Path) -> bool:
    if not path.name.endswith(("-wal", "-shm", "-journal")):
        return False
    if path.is_symlink() or not path.is_file():
        return False
    base = path.with_name(path.name.rsplit("-", 1)[0])
    return not base.is_symlink() and base.is_file() and sqlite_file(base)


@dataclass(frozen=True)
class CoverageOwner:
    kind: str
    root: Path
    include: tuple[Path, ...] | None
    excluded: tuple[Path, ...]
    homes: tuple[Path, ...] = ()
    testenv_namespaces: tuple[Path, ...] = ()

    def covers(self, path: Path, effect: str) -> bool:
        if self.kind == "metadata":
            return effect == "metadata" and path == self.root
        if path == self.root:
            return effect == "metadata"
        if not path.is_relative_to(self.root):
            return False
        if excluded_member(path, kind=self.kind, root=self.root, homes=self.homes,
                           excluded=self.excluded, testenv_namespaces=self.testenv_namespaces):
            return effect == "metadata" and self.kind == "home" and any(
                path == home / "logs" / "update_receipts" for home in self.homes)
        if self.include is not None and not any(
            path == chosen or path.is_relative_to(chosen) for chosen in self.include
        ):
            return False
        return True


def _is_operational_backup_entry(path: Path, rel_parts: tuple[str, ...]) -> bool:
    if not rel_parts:
        return False
    if rel_parts[0].startswith(".hermes-backup-stage-"):
        return True
    return (
        len(rel_parts) == 1
        and ((rel_parts[0].startswith("pre-update-") and rel_parts[0].lower().endswith(".zip"))
             or rel_parts[0].lower().endswith(".incomplete.zip"))
        and not path.is_symlink()
        and (not path.exists() or path.is_file())
    )


def excluded_member(path: Path, *, kind: str, root: Path, homes: tuple[Path, ...] | set[Path],
                    excluded: tuple[Path, ...], testenv_namespaces: tuple[Path, ...] = ()) -> bool:
    """Apply the same byte exclusions to traversal and dependency ownership."""
    if (any(path == block or path.is_relative_to(block) for block in excluded)
            or testenv_member(path, kind=kind, namespaces=testenv_namespaces)
            or retained_bookkeeping(path, resource_root=root if kind == "resource" else None)
            or _sqlite_sidecar(path)):
        return True
    if kind != "home":
        return False
    if path.is_relative_to(root / "local-update-capsules") or retained_path(path, homes):
        return True
    for home in homes:
        if path == home / "logs" or path.is_relative_to(home / "logs"):
            return True
        if (path.parent == home and path.name.endswith(".lock")
                and not path.is_symlink() and (not path.exists() or path.is_file())):
            return True
        # Backups are protected data, including producer-shaped preimages; only Hermes's
        # own pre-update zip archives, incomplete salvages, and staging dirs are operational.
        backups = home / "backups"
        if path != backups and path.is_relative_to(backups):
            if _is_operational_backup_entry(path, path.relative_to(backups).parts):
                return True
        cache = home / "cache"
        if path == cache:
            return True  # Traversed for kept children, but its metadata is operational.
        if path.is_relative_to(cache) and path.relative_to(cache).parts[0] not in _KEPT_CACHE_SUBDIRS:
            return True
    return False


def retained_bookkeeping(path: Path, *, resource_root: Path | None = None) -> bool:
    # Interpreters regenerate bytecode beside retained stdlib. Restore purges it;
    # excluded caches are never trusted as part of the resource image.
    return (resource_root is not None and (
                path.is_relative_to(resource_root / ".leases")
                or path.is_relative_to(resource_root)
                and "__pycache__" in path.relative_to(resource_root).parts)
            or path.name == ".prepare.lock" and path.parent.name == "pm-runtime"
            or path.name == ".install.lock" and path.parent.parent.name == "installs")

def _generation(name: str) -> bool:
    return name.startswith("gen-") and len(name) == 36 and all(
        digit in "0123456789abcdef" for digit in name[4:]
    )


def _install_key(name: str) -> bool:
    return len(name) == 16 and all(digit in "0123456789abcdef" for digit in name)


def testenv_namespace(path: Path, state: Path, homes: tuple[Path, ...] | list[Path]) -> bool:
    """Recognize only native per-install test-environment namespaces."""
    return path == state / _TESTENV_NAME or (
        path.name == _TESTENV_NAME and _install_key(path.parent.name)
        and any(path.parent.parent == home / "installs" for home in homes))


def testenv_roots(state: Path, homes: list[Path]) -> tuple[Path, ...]:
    """Enumerate real namespaces without selecting, building or retiring generations."""
    candidates = {state / _TESTENV_NAME}
    for home in homes:
        installs = home / "installs"
        if not installs.exists() and not installs.is_symlink():
            continue
        if installs.is_symlink() or not installs.is_dir() or installs.resolve() != installs:
            raise ValueError(f"invalid install-state namespace: {installs}")
        for entry in installs.iterdir():
            if not _install_key(entry.name):
                continue
            if entry.is_symlink() or not entry.is_dir():
                raise ValueError(f"invalid install-state key: {entry}")
            candidates.add(entry / _TESTENV_NAME)
    roots = []
    for path in sorted(candidates):
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_dir() or path.resolve() != path:
            raise ValueError(f"invalid test-environment namespace: {path}")
        roots.append(path)
    return tuple(roots)


def testenv_member(path: Path, *, kind: str, namespaces: tuple[Path, ...],
                   selection_only: bool = False) -> bool:
    """Version 6 partitions only generated children and their selection pointer."""
    for namespace in namespaces:
        if not path.is_relative_to(namespace):
            continue
        parts = path.relative_to(namespace).parts
        if kind == "home":
            if len(parts) < 3 or not _install_key(parts[0]) or parts[1] != _TESTENV_NAME:
                continue
            name = parts[2]
        elif kind == "state" and parts:
            name = parts[0]
        else:
            continue
        if selection_only:
            if name == "active.json" and len(parts) == (3 if kind == "home" else 1):
                return True
        elif name == "active.json" or _generation(name):
            return True
    return False


def retained_path(path: Path, homes: tuple[Path, ...] | set[Path]) -> bool:
    """Keep only the defined audit and generation bookkeeping outside home images."""
    for home in homes:
        if path == home / ".hermes-update-in-progress":
            return True
        if path.is_relative_to(home / "logs" / "update_receipts"):
            return True
        if path.is_relative_to(home / "environments"):
            parts = path.relative_to(home / "environments").parts
            if len(parts) >= 2 and (
                parts[1] in {"active.json", ".install.lock"} or _generation(parts[1])
            ):
                return True
    return False


def retained_parent(path: Path, homes: tuple[Path, ...] | set[Path], *,
                    kind: str = "home", testenv_namespaces: tuple[Path, ...] = ()) -> bool:
    """A parent with excluded bookkeeping survives even with an empty image."""
    for home in homes:
        if path == home / "environments":
            return any(child.is_dir() and not child.is_symlink()
                       and retained_parent(child, homes, kind=kind,
                                           testenv_namespaces=testenv_namespaces)
                       for child in path.iterdir())
        if path.parent == home / "environments" and path.is_dir() and not path.is_symlink():
            return any(child.name in {"active.json", ".install.lock"} or _generation(child.name)
                       for child in path.iterdir())
        if path == home / "backups" and path.is_dir() and not path.is_symlink():
            return any(_is_operational_backup_entry(child, (child.name,))
                       for child in path.iterdir())
    if not testenv_namespaces or not path.is_dir() or path.is_symlink():
        return False
    for namespace in testenv_namespaces:
        if kind == "home":
            if path == namespace:
                return any(_install_key(child.name) and child.is_dir() and not child.is_symlink()
                           and retained_parent(child, homes, kind=kind,
                                               testenv_namespaces=testenv_namespaces)
                           for child in path.iterdir())
            if path.parent == namespace and _install_key(path.name):
                return retained_parent(path / _TESTENV_NAME, homes, kind=kind,
                                       testenv_namespaces=testenv_namespaces)
            if (path.name != _TESTENV_NAME or not _install_key(path.parent.name)
                    or path.parent.parent != namespace):
                continue
        elif kind != "state" or path != namespace:
            continue
        if any(child.name == "active.json" or _generation(child.name) for child in path.iterdir()):
            return True
    return False


def selection_exclusions(runtime: dict, install: Path,
                         homes: tuple[Path, ...] | list[Path]) -> tuple[Path, ...]:
    from hermes_constants import get_default_hermes_root
    from hermes_cli.update_host_obligation import host_obligation_path

    # Match pm.packages.uv_cache_dir without its cache-seeding side effect.
    uv_cache = get_default_hermes_root() / "cache" / "uv"
    obligation = host_obligation_path()
    inside = (obligation,) if obligation is not None and any(
        obligation.is_relative_to(home) for home in homes) else ()
    return tuple(dict.fromkeys(
        (install, runtime["state"], runtime["store"], runtime["writable"], uv_cache, *inside)))


def state_exclusions(runtime: dict, install: Path) -> tuple[Path, ...]:
    """Keep native generation, selection, lock and lease bookkeeping outside sealed data."""
    from pm.environments import runtime_facts_path

    state = runtime["state"]
    return (state / "environments", state / "pm-runtime" / "generations",
            state / "locks", state / "leases",
            runtime_facts_path(install), state / "pm-runtime" / "selected.json",
            runtime["store"] / "facts.json", runtime["writable"] / "facts.json")


def dependency_coverage(homes: list[Path], install: Path, products: tuple[Path, ...],
                        runtime: dict, resources: set[Path]) -> CoverageInventory:
    """Use the same image filters as capture, including transitive exclusions."""
    roots = [home for home in homes if not any(
        home != other and home.is_relative_to(other) for other in homes)]
    namespaces = tuple(home / "installs" for home in homes)
    owners = [CoverageOwner("home", home, None, selection_exclusions(runtime, install, homes),
                            tuple(homes), namespaces) for home in roots]
    owners.append(CoverageOwner("state", runtime["state"], (runtime["state"],),
                                state_exclusions(runtime, install), tuple(homes),
                                (runtime["state"] / _TESTENV_NAME,)))
    owners.append(CoverageOwner("product", install, products, (), tuple(homes)))
    owners.extend(CoverageOwner("resource", resource, (resource,), (), tuple(homes))
                  for resource in resources)
    return CoverageInventory(owners)


class CoverageInventory:
    def __init__(self, owners: list[CoverageOwner]):
        self.owners = owners

    def owner(self, path: Path, effect: str, phase: str) -> CoverageOwner:
        if effect not in {"bytes", "metadata"} or phase not in {"pre", "post"}:
            raise ValueError("invalid rollback coverage effect or phase")
        matched = [owner for owner in self.owners if owner.covers(path, effect)]
        # Selection and convenience creation anchors do not displace an image
        # owner for directory metadata. Identical anchors use a stable winner.
        if effect == "metadata" and matched:
            image = [owner for owner in matched if owner.kind not in {"selection", "convenience"}]
            if image:
                matched = image
            deepest = max(len(owner.root.parts) for owner in matched)
            matched = [owner for owner in matched if len(owner.root.parts) == deepest]
            if len(matched) > 1 and len({owner.root for owner in matched}) == 1:
                matched = [min(matched, key=lambda owner: (owner.kind, owner.include or ()))]
        if len(matched) != 1:
            raise ValueError(f"rollback {effect} has {len(matched)} owners: {path}")
        return matched[0]

    def byte_owners(self, path: Path) -> list[CoverageOwner]:
        return [owner for owner in self.owners if owner.kind != "metadata" and (
            owner.covers(path, "bytes")
            or (owner.root == path and owner.include is not None
                and path in owner.include and path.is_dir())
        )]

    def validate_overlaps(self) -> None:
        for owner in self.owners:
            if owner.kind == "metadata":
                continue
            for selected in owner.include or (owner.root,):
                for path in (selected, selected / "__rollback_owner_probe__"):
                    if len(self.byte_owners(path)) > 1:
                        raise ValueError(f"overlapping rollback byte owners: {path}")

    def member(self, owner: CoverageOwner, path: Path, kind: str, phase: str) -> None:
        effect = "metadata" if kind == "dir" else "bytes"
        if not owner.covers(path, effect) or self.owner(path, effect, phase) != owner:
            raise ValueError(f"rollback archive member is outside admitted coverage: {path}")
