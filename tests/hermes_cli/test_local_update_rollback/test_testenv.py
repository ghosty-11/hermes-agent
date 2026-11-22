"""Versioned test-environment rollback ownership contracts."""

import json
import os
import shutil
from pathlib import Path
import pytest
from hermes_cli.local_update_rollback import (
    capture_local_update_capsule,
    restore_local_update_capsule,
    seal_local_update_capsule,
    verify_local_update_preimage,
)
from pm.environments import install_state_dir
from pm.lock import Facts
from tests.hermes_cli.test_local_update_rollback._fixtures import _link_group, advance, git


@pytest.mark.parametrize("placement", ["state", "other-key", "profile"])
def test_existing_cache_linked_testenv_generations_roundtrip_as_independent_resources(
        transaction, tmp_path, monkeypatch, placement):
    """Existing testenv generations hardlinked into the excluded uv cache are
    snapshotted as independent resources: selected and unselected generations
    both restore their bytes and metadata, the captured selection and the
    mutable notes beside them are restored, a generation created after capture
    is retained, a whole captured generation removed after seal is replanted
    on a fresh inode, and the cache keeps its own inode throughout."""
    from pm.environments import venv_python
    from pm.testenv import NAME, testenv_root
    from hermes_cli.local_update_coverage import dependency_coverage
    from hermes_cli.local_update_runtime import inventory
    from tests.pm._fixtures import owner_generation

    install, source, home, sibling, before, target = transaction
    root = (testenv_root(install) if placement == "state" else
            (home if placement == "other-key" else sibling)
            / "installs" / ("a" * 16) / NAME)
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    facts = Facts(store / "facts.json")
    interpreters = {}
    for name in ("old", "renewed", "fresh"):
        base = store / f"python-{name}" / "bin" / "python"
        base.parent.mkdir(parents=True)
        base.touch()
        facts.record(f"python-{name}", "fixture", f"python-{name}", {}, store)
        interpreters[name] = base

    def build(generation, base_python):
        venv = generation / "venv"
        python = venv_python(venv)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"placeholder interpreter\n")
        (venv / "pyvenv.cfg").write_text(f"home = {base_python.parent}\n", encoding="utf-8")
        return python

    python_a = owner_generation(monkeypatch, NAME, root,
                                base_python=interpreters["old"], build=build)
    gen_a = python_a.parent.parent.parent
    python_b = owner_generation(monkeypatch, NAME, root,
                                base_python=interpreters["renewed"], build=build)
    gen_b = python_b.parent.parent.parent
    assert gen_a.parent == gen_b.parent == root and gen_a != gen_b
    pointer = root / "active.json"
    assert json.loads(pointer.read_text(encoding="utf-8-sig"))["generation"] == gen_b.name
    pointer_pre = pointer.read_bytes()

    payload_a = gen_a / "venv" / "lib" / "pkg" / "payload.bin"
    payload_b = gen_b / "venv" / "lib" / "pkg" / "payload.bin"
    cache = home / "cache" / "uv"
    archived_a = cache / "archive-v0" / "aa" / "unselected-wheel"
    archived_b = cache / "archive-v0" / "bb" / "selected-wheel"
    _link_group([payload_a, archived_a], b"old unselected payload bytes\n")
    _link_group([payload_b, archived_b], b"old selected payload bytes\n")
    linked_a = archived_a.stat().st_ino
    assert payload_a.stat().st_ino == linked_a
    assert payload_b.stat().st_ino == archived_b.stat().st_ino
    notes = root / "notes.txt"
    notes.write_bytes(b"old working notes\n")
    notes.chmod(0o600)
    os.utime(notes, ns=(1_700_000_000_223_456_789,) * 2)
    install_lock = root / ".install.lock"
    install_lock_pre = (install_lock.read_bytes(), install_lock.stat().st_mode,
                        install_lock.stat().st_mtime_ns)

    manifest = capture_local_update_capsule(install, home, source, target)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    resources = {Path(row["path"]): row for row in data["roots"]
                 if row["kind"] == "resource"}
    assert {gen_a, gen_b} <= set(resources)
    for gen, payload, archived, content in (
            (gen_a, payload_a, archived_a, b"old unselected payload bytes\n"),
            (gen_b, payload_b, archived_b, b"old selected payload bytes\n")):
        member = next(item for item in resources[gen]["pre"]
                      if item["path"] == "venv/lib/pkg/payload.bin")
        object_path = manifest.parent / resources[gen]["id"] / member["object"]
        assert object_path.read_bytes() == content
        assert (object_path.stat().st_dev, object_path.stat().st_ino) != \
            (payload.stat().st_dev, payload.stat().st_ino)
        assert (object_path.stat().st_dev, object_path.stat().st_ino) != \
            (archived.stat().st_dev, archived.stat().st_ino)
    runtime = inventory(install, [home, sibling])
    coverage = dependency_coverage([home, sibling], install, (), runtime,
                                   set(runtime["resources"]))
    assert [owner.kind for owner in coverage.byte_owners(payload_a)] == ["resource"]
    assert [owner.kind for owner in coverage.byte_owners(payload_b)] == ["resource"]
    assert [owner.kind for owner in coverage.byte_owners(notes)] == [
        "state" if placement == "state" else "home"]
    assert coverage.byte_owners(archived_a) == []
    assert coverage.byte_owners(archived_b) == []
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)

    advance(install, source, target)
    python_c = owner_generation(monkeypatch, NAME, root,
                                base_python=interpreters["fresh"], build=build)
    gen_c = python_c.parent.parent.parent
    assert gen_c not in {gen_a, gen_b}
    assert json.loads(pointer.read_text(encoding="utf-8-sig"))["generation"] == gen_c.name
    notes.write_bytes(b"updated working notes\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    shutil.rmtree(gen_a)
    restored = restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert restored["state"] == json.loads(
        manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"
    assert git(install, "rev-parse", "HEAD") == before
    assert payload_a.read_bytes() == archived_a.read_bytes() == b"old unselected payload bytes\n"
    assert payload_a.stat().st_nlink == 1
    assert payload_a.stat().st_ino != linked_a
    assert archived_a.stat().st_ino == linked_a
    assert (payload_a.stat().st_mode & 0o777) == 0o640
    assert payload_a.stat().st_mtime_ns == 1_700_000_000_123456789
    assert (gen_a / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == \
        f"home = {interpreters['old'].resolve().parent}\n"
    assert payload_b.read_bytes() == archived_b.read_bytes() == b"old selected payload bytes\n"
    assert payload_b.stat().st_ino == archived_b.stat().st_ino  # live generation never replaced
    assert pointer.read_bytes() == pointer_pre
    assert notes.read_bytes() == b"old working notes\n"
    assert (notes.stat().st_mode & 0o777) == 0o600
    assert notes.stat().st_mtime_ns == 1_700_000_000_223_456_789
    assert (gen_c / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == \
        f"home = {interpreters['fresh'].resolve().parent}\n"
    assert (install_lock.read_bytes(), install_lock.stat().st_mode,
            install_lock.stat().st_mtime_ns) == install_lock_pre


@pytest.mark.parametrize("alias_target", ["cache", "foreign"])
def test_hardlinked_testenv_note_beside_generations_refuses_capture(
        transaction, tmp_path, monkeypatch, alias_target):
    """An ordinary mutable file beside the managed testenv generations stays
    with the mutable owner: hardlinking it into the excluded cache or a
    foreign path refuses capture before any checkout or capsule publication,
    so the namespace cannot be excluded wholesale."""
    from pm.environments import venv_python
    from pm.testenv import NAME, testenv_root
    from tests.pm._fixtures import owner_generation

    install, source, home, _sibling, before, target = transaction
    root = testenv_root(install)
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    base = store / "python-base" / "bin" / "python"
    base.parent.mkdir(parents=True)
    base.touch()
    Facts(store / "facts.json").record("python", "fixture", "python-base", {}, store)

    def build(generation, base_python):
        venv = generation / "venv"
        python = venv_python(venv)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"placeholder interpreter\n")
        (venv / "pyvenv.cfg").write_text(f"home = {base_python.parent}\n", encoding="utf-8")
        return python

    python = owner_generation(monkeypatch, NAME, root, base_python=base, build=build)
    generation = python.parent.parent.parent
    assert generation.parent == root
    pointer = root / "active.json"
    pyvenv = generation / "venv" / "pyvenv.cfg"
    pointer_pre = pointer.read_bytes()
    pyvenv_pre = pyvenv.read_bytes()
    notes = root / "notes.txt"
    if alias_target == "cache":
        alias = home / "cache" / "uv" / "archive-v0" / "aa" / "wheel"
    else:
        alias = tmp_path / "foreign-notes.bin"
    _link_group([notes, alias], b"working notes\n")
    assert notes.stat().st_ino == alias.stat().st_ino
    capsules = home / "local-update-capsules"
    published = sorted(path.parent.name for path in capsules.glob("*/manifest.json"))
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert sorted(path.parent.name for path in capsules.glob("*/manifest.json")) == published
    assert notes.read_bytes() == alias.read_bytes() == b"working notes\n"
    assert notes.stat().st_ino == alias.stat().st_ino
    assert pointer.read_bytes() == pointer_pre
    assert pyvenv.read_bytes() == pyvenv_pre


def test_selected_testenv_generation_symlink_escape_refuses_capture(transaction, tmp_path, monkeypatch):
    """A testenv selection naming a generation that resolves outside the
    namespace is a path escape: capture refuses before checkout or capsule
    publication instead of following the link, matching the side-environment
    containment rule."""
    from pm.testenv import testenv_root

    install, source, home, _sibling, before, target = transaction
    root = testenv_root(install)
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    external = tmp_path / "external-testenv"
    (external / "venv").mkdir(parents=True)
    (external / "venv" / "pyvenv.cfg").write_text("home = external\n", encoding="utf-8")
    escaped = "gen-" + "c" * 32
    root.mkdir(parents=True)
    (root / escaped).symlink_to(external, target_is_directory=True)
    (root / "active.json").write_text(json.dumps({"generation": escaped}), encoding="utf-8")
    capsules = home / "local-update-capsules"
    published = sorted(path.parent.name for path in capsules.glob("*/manifest.json"))
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert sorted(path.parent.name for path in capsules.glob("*/manifest.json")) == published
    assert (root / escaped).is_symlink()
    assert (external / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = external\n"
    assert json.loads((root / "active.json").read_text(encoding="utf-8-sig"))["generation"] == escaped


@pytest.mark.parametrize("placement", ["state", "other-key", "profile"])
def test_testenv_namespace_created_after_capture_retains_generation_not_selection(
        transaction, tmp_path, monkeypatch, placement):
    from pm.testenv import testenv_root

    install, source, home, sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    namespace = (testenv_root(install) if placement == "state" else
                 (home if placement == "other-key" else sibling)
                 / "installs" / ("a" * 16) / "test-environment")
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    generation = namespace / ("gen-" + "b" * 32)
    (generation / "venv").mkdir(parents=True)
    (generation / "venv" / "pyvenv.cfg").write_text("home = retained\n", encoding="utf-8")
    payload = generation / "venv" / "payload.bin"
    alias = home / "cache" / "uv" / "archive-v0" / "new-key" / "payload.bin"
    _link_group([payload, alias], b"post-capture generated bytes\n")
    pointer = namespace / "active.json"
    pointer.write_text(json.dumps({"generation": generation.name}), encoding="utf-8")
    notes = namespace / "notes.txt"
    notes.write_bytes(b"post-capture mutable notes\n")
    lock = namespace / ".install.lock"
    lock.write_bytes(b"post-capture lock\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert not pointer.exists()
    assert not notes.exists()
    assert not lock.exists()
    assert payload.read_bytes() == alias.read_bytes() == b"post-capture generated bytes\n"
    assert payload.stat().st_ino == alias.stat().st_ino


def test_unselected_partial_testenv_under_other_install_key_roundtrips(
        transaction, tmp_path, monkeypatch):
    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    namespace = home / "installs" / ("a" * 16) / "test-environment"
    generation = namespace / ("gen-" + "b" * 32)
    payload = generation / "partial-package.bin"
    alias = home / "cache" / "uv" / "archive-v0" / "partial" / "payload.bin"
    _link_group([payload, alias], b"interrupted generation bytes\n")
    notes = namespace / "notes.txt"
    notes.write_bytes(b"original sibling notes\n")
    namespace.chmod(0o751)
    os.utime(namespace, ns=(1_700_000_000_323_456_789,) * 2)
    metadata = (namespace.stat().st_mode, namespace.stat().st_uid,
                namespace.stat().st_gid, namespace.stat().st_mtime_ns)
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    notes.write_bytes(b"changed sibling notes\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    shutil.rmtree(generation)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert payload.read_bytes() == alias.read_bytes() == b"interrupted generation bytes\n"
    assert payload.stat().st_ino != alias.stat().st_ino
    assert payload.stat().st_nlink == 1
    assert notes.read_bytes() == b"original sibling notes\n"
    assert (namespace.stat().st_mode, namespace.stat().st_uid,
            namespace.stat().st_gid, namespace.stat().st_mtime_ns) == metadata


def _capture_legacy_testenv(transaction, monkeypatch, version):
    """Emit legacy ownership using real images, normal admission and attestation."""
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, _before, target = transaction
    original_inventory = rollback.inventory
    original_record = rollback._record_path
    original_admit = rollback._admit_records

    def legacy_inventory(install, homes, **kwargs):
        return original_inventory(install, homes, include_testenv=False)

    def legacy_record(*args, **kwargs):
        kwargs["testenv_namespaces"] = ()
        original_record(*args, **kwargs)
        args[2][-1].pop("testenv_namespaces", None)

    def legacy_admit(data, *args, **kwargs):
        data["version"] = version
        return original_admit(data, *args, **kwargs)

    with monkeypatch.context() as legacy:
        legacy.setattr(rollback, "inventory", legacy_inventory)
        legacy.setattr(rollback, "_record_path", legacy_record)
        legacy.setattr(rollback, "_admit_records", legacy_admit)
        return capture_local_update_capsule(install, home, source, target)


@pytest.mark.parametrize("version", [4, 5])
def test_legacy_testenv_state_bytes_keep_their_original_rollback_semantics(
        transaction, tmp_path, monkeypatch, version):
    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    namespace = install_state_dir(install) / "test-environment"
    generation = namespace / ("gen-" + "a" * 32)
    generation.mkdir(parents=True)
    payload = generation / "payload.bin"
    payload.write_bytes(b"legacy mutable generation\n")
    if version == 5:
        os.link(payload, generation / "alias.bin")
    pointer = namespace / "active.json"
    pointer.write_bytes(b"opaque legacy selection bytes\n")
    manifest = _capture_legacy_testenv(transaction, monkeypatch, version)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    payload.write_bytes(b"post-update legacy bytes\n")
    pointer.write_bytes(b"post-update selection bytes\n")
    created = namespace / ("gen-" + "b" * 32) / "new.bin"
    created.parent.mkdir()
    created.write_bytes(b"new ordinary state data\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert payload.read_bytes() == b"legacy mutable generation\n"
    assert pointer.read_bytes() == b"opaque legacy selection bytes\n"
    assert not created.parent.exists()
    if version == 5:
        alias = generation / "alias.bin"
        assert alias.read_bytes() == b"legacy mutable generation\n"
        assert alias.stat().st_ino == payload.stat().st_ino
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["version"] == version


@pytest.mark.parametrize("malformation", ["missing", "foreign", "wrong-kind"])
def test_testenv_namespace_authority_refuses_forged_capture_scope(
        transaction, tmp_path, monkeypatch, malformation):
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    ordinary = install_state_dir(install) / "ordinary-user-data"
    payload = ordinary / ("gen-" + "c" * 32) / "payload.bin"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"ordinary data must remain covered\n")
    original = rollback._record_path

    def forged_record(*args, **kwargs):
        kind = args[1]
        if kind == "state" and malformation == "foreign":
            kwargs["testenv_namespaces"] = (ordinary,)
        original(*args, **kwargs)
        record = args[2][-1]
        if kind == "state" and malformation == "missing":
            record.pop("testenv_namespaces")
        if kind == "product" and malformation == "wrong-kind":
            record["testenv_namespaces"] = [str(ordinary)]

    monkeypatch.setattr(rollback, "_record_path", forged_record)
    capsules = home / "local-update-capsules"
    published = sorted(path.parent.name for path in capsules.glob("*/manifest.json"))
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert payload.read_bytes() == b"ordinary data must remain covered\n"
    assert sorted(path.parent.name for path in capsules.glob("*/manifest.json")) == published


@pytest.mark.parametrize("version", [5, 6])
def test_non_mapping_capsule_root_record_refuses_cleanly(transaction, tmp_path, monkeypatch, version):
    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    manifest = capture_local_update_capsule(install, home, source, target)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    data["version"] = version
    data["roots"] = [None]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_local_update_preimage(
            manifest, expected_install_root=install, expected_hermes_home=home)
    assert git(install, "rev-parse", "HEAD") == before
    assert (home / "config.yaml").read_bytes() == b"old config\n"


@pytest.mark.parametrize("version", [4, 5])
def test_legacy_format_cannot_claim_version_six_namespace_fields(
        transaction, tmp_path, monkeypatch, version):
    from hermes_cli.local_update_attestation import publish

    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    manifest = capture_local_update_capsule(install, home, source, target)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    data["version"] = version
    manifest.write_text(json.dumps(data), encoding="utf-8")
    ref = f"refs/hermes/local-update-attestations/{manifest.parent.name}/capture"
    git(install, "update-ref", "-d", ref)
    publish(install, manifest, data, "capture")
    with pytest.raises(ValueError):
        verify_local_update_preimage(
            manifest, expected_install_root=install, expected_hermes_home=home)
    assert git(install, "rev-parse", "HEAD") == before
    assert (home / "config.yaml").read_bytes() == b"old config\n"


@pytest.mark.parametrize("component,kind", [
    ("installs", "link"), ("key", "link"), ("namespace", "link"),
    ("installs", "file"), ("key", "file"),
])
def test_testenv_namespace_containers_refuse_redirected_or_non_directory_paths(
        transaction, tmp_path, monkeypatch, component, kind):
    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    installs = home / "installs"
    key = installs / ("a" * 16)
    anchor = {"installs": installs, "key": key, "namespace": key / "test-environment"}[component]
    anchor.parent.mkdir(parents=True, exist_ok=True)
    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "sentinel"
    sentinel.write_bytes(b"outside data\n")
    if kind == "link":
        anchor.symlink_to(external, target_is_directory=True)
    else:
        anchor.write_bytes(b"reserved path is not a directory\n")
    capsules = home / "local-update-capsules"
    published = sorted(path.parent.name for path in capsules.glob("*/manifest.json"))
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert sentinel.read_bytes() == b"outside data\n"
    assert sorted(path.parent.name for path in capsules.glob("*/manifest.json")) == published
    if kind == "link":
        assert anchor.is_symlink()
        assert anchor.readlink() == external
    else:
        assert anchor.read_bytes() == b"reserved path is not a directory\n"
