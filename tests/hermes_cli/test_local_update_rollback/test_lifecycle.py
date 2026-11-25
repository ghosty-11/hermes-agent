"""Rollback restoration, ownership and publication contracts."""

from contextlib import closing
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from hermes_cli.local_update_rollback import (
    capture_local_update_capsule,
    restore_local_update_capsule,
    seal_local_update_capsule,
    verify_local_update_preimage,
)
from hermes_cli.runtime_state import collect_generations
from pm.environments import install_state_dir, runtime_facts_path, selected_venv
from pm.cli import _gc_store
from pm.lock import Facts
from pm.runtime import collect_runtime_generations
from pm.store import Store
from tests._fixtures.fifo import substituted_fifo
from tests.hermes_cli.test_local_update_rollback._fixtures import _link_group, advance, git


def test_failed_alias_hardlink_restoration_refuses_without_copy_or_truncation(
        transaction, monkeypatch):
    """When alias linking fails, restore refuses: no member is silently copied into
    place and the live postimage inodes are never rewritten."""
    install, source, home, _sibling, _before, target = transaction
    members = [home / "data" / "alpha.bin", home / "data" / "beta.bin",
               home / "data" / "gamma.bin"]
    payload = b"closed group payload\n"
    _link_group(members, payload)
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    for index, member in enumerate(members):
        member.unlink()
        member.write_bytes(f"target {index}\n".encode())
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    postimage = {member: (member.stat().st_ino, member.read_bytes()) for member in members}
    original_link = os.link

    def refusing_link(src, dst, *args, **kwargs):
        if Path(dst).is_relative_to(home / "data"):
            raise OSError("injected alias link failure")
        return original_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", refusing_link)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    replaced = [member for member in members if member.read_bytes() == payload]
    assert len(replaced) <= 1
    for member in members:
        if member not in replaced:
            assert (member.stat().st_ino, member.read_bytes()) == postimage[member]
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"


def test_cross_directory_link_failure_refuses_capture_before_publication(transaction, monkeypatch):
    """Creating local files and local links does not prove aliases can cross parents."""
    import errno

    install, source, home, _sibling, before, target = transaction
    members = [home / "data" / "alpha.bin", home / "assets" / "beta.bin"]
    payload = b"cross-directory group payload\n"
    _link_group(members, payload)
    parents = {member.parent for member in members}
    original_link = os.link
    rejected = False

    def no_cross_parent_links(src, dst, *args, **kwargs):
        nonlocal rejected
        source_owner = next((parent for parent in parents if Path(src).is_relative_to(parent)), None)
        target_owner = next((parent for parent in parents if Path(dst).is_relative_to(parent)), None)
        if source_owner is not None and target_owner is not None and source_owner != target_owner:
            rejected = True
            raise OSError(errno.EXDEV, "cross-mount links unavailable")
        return original_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", no_cross_parent_links)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        capture_local_update_capsule(install, home, source, target)
    assert rejected
    assert git(install, "rev-parse", "HEAD") == before
    assert members[0].stat().st_ino == members[1].stat().st_ino
    assert all(member.read_bytes() == payload for member in members)
    assert not list((home / "local-update-capsules").glob("*/manifest.json"))


def test_link_probe_collision_preserves_existing_user_file(transaction, monkeypatch):
    """An exclusive-create failure never authorizes removing the colliding file."""
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, before, target = transaction
    members = [home / "data" / "alpha.bin", home / "data" / "beta.bin"]
    _link_group(members, b"closed group payload\n")
    nonce = "c" * 32
    foreign = home / "data" / f".rollback-link-{nonce}"
    foreign.write_bytes(b"unrelated user data\n")
    inode = foreign.stat().st_ino
    monkeypatch.setattr(rollback.uuid, "uuid4", lambda: SimpleNamespace(hex=nonce))
    try:
        capture_local_update_capsule(install, home, source, target)
    except (ValueError, RuntimeError, OSError):
        pass
    assert foreign.exists()
    assert (foreign.stat().st_ino, foreign.read_bytes()) == (inode, b"unrelated user data\n")
    assert git(install, "rev-parse", "HEAD") == before
    assert members[0].stat().st_ino == members[1].stat().st_ino
    assert all(member.read_bytes() == b"closed group payload\n" for member in members)


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root bypasses directory mode checks")
def test_unwritable_alias_parent_refuses_capture_then_roundtrip_after_repair(transaction):
    """Capture never seals a group whose alias parent cannot receive new links;
    once the parent is writable again the same group completes a full rollback."""
    install, source, home, _sibling, before, target = transaction
    members = [home / "data" / "alpha.bin", home / "locked" / "beta.bin"]
    payload = b"locked parent payload\n"
    _link_group(members, payload)
    (home / "locked").chmod(0o500)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert not list((home / "local-update-capsules").glob("*/manifest.json"))
    (home / "locked").chmod(0o700)
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    for member in members:
        member.unlink()
        member.write_bytes(b"target bytes\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert members[0].stat().st_ino == members[1].stat().st_ino
    for member in members:
        assert member.read_bytes() == payload


def test_nested_external_skill_category_refuses_capture(transaction, tmp_path):
    install, source, home, _sibling, before, target = transaction
    external = tmp_path / "outside-skills"
    external.mkdir()
    skill = external / "SKILL.md"
    skill.write_bytes(b"user skill\n")
    skills = home / "skills"
    skills.mkdir()
    (skills / "category").symlink_to(external, target_is_directory=True)
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert skills.is_dir() and not skills.is_symlink()
    assert git(install, "rev-parse", "HEAD") == before
    assert skill.read_bytes() == b"user skill\n"


@pytest.mark.parametrize("cycle", [False, True])
def test_internal_skill_alias_chain_refuses_external_descendant_at_capture(
        transaction, tmp_path, cycle):
    install, source, home, _sibling, before, target = transaction
    external = tmp_path / "foreign-category"
    external.mkdir()
    skill = external / "SKILL.md"
    skill.write_bytes(b"outside skill\n")
    actual = home / "actual-skills"
    alias = home / "alias-skills"
    actual.mkdir()
    alias.mkdir()
    (home / "skills").symlink_to(actual, target_is_directory=True)
    (actual / "internal").symlink_to(alias, target_is_directory=True)
    (alias / "category").symlink_to(external, target_is_directory=True)
    if cycle:
        (alias / "back").symlink_to(actual, target_is_directory=True)
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert skill.read_bytes() == b"outside skill\n"


def test_nested_internal_skill_category_restores_with_home(transaction):
    install, source, home, _sibling, before, target = transaction
    actual = home / "internal-category"
    actual.mkdir()
    (actual / "existing.md").write_bytes(b"old internal skill\n")
    skills = home / "skills"
    skills.mkdir()
    (skills / "category").symlink_to(actual, target_is_directory=True)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (actual / "new.md").write_bytes(b"updated internal skill\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert (skills / "category").is_symlink()
    assert (actual / "existing.md").read_bytes() == b"old internal skill\n"
    assert not (actual / "new.md").exists()


@pytest.mark.platforms("posix")
def test_protected_git_never_runs_configured_fsmonitor(transaction, tmp_path):
    install, source, home, _sibling, before, target = transaction
    marker = tmp_path / "fsmonitor-executed"
    monitor = tmp_path / "fsmonitor"
    monitor.write_text(f"#!/bin/sh\nprintf executed > '{marker}'\n", encoding="utf-8")
    monitor.chmod(0o700)
    git(install, "config", "core.fsmonitor", str(monitor))
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)
    assert not marker.exists()
    git(install, "-c", "core.fsmonitor=false", "fetch", "--no-tags", str(source), target)
    git(install, "-c", "core.fsmonitor=false", "checkout", "--detach", target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert not marker.exists()


def test_protected_git_ignores_object_directory_redirection(transaction, tmp_path, monkeypatch):
    install, source, home, _sibling, before, target = transaction
    bogus_objects = tmp_path / "bogus-objects"
    bogus_objects.mkdir()
    with monkeypatch.context() as env:
        env.setenv("GIT_OBJECT_DIRECTORY", str(bogus_objects))
        env.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(bogus_objects))
        manifest = capture_local_update_capsule(install, home, source, target)
        verify_local_update_preimage(
            manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    with monkeypatch.context() as env:
        env.setenv("GIT_OBJECT_DIRECTORY", str(bogus_objects))
        env.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(bogus_objects))
        seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert git(install, "cat-file", "-t", target) == "commit"
    assert not list(bogus_objects.iterdir())


@pytest.mark.platforms("posix")
def test_non_utf8_tracked_path_roundtrips_through_binary_git_inventory(transaction):
    install, source, home, _sibling, _, _ = transaction
    name = os.fsdecode(b"non-utf8-\xff\npath")
    original = install / name
    original.write_bytes(b"old bytes\n")
    git(install, "add", "--all")
    git(install, "commit", "-m", "add binary pathname")
    before = git(install, "rev-parse", "HEAD")
    git(source, "fetch", "--no-tags", str(install), before)
    git(source, "checkout", "--detach", before)
    (source / "app.py").write_bytes(b"target code again\n")
    git(source, "add", "app.py")
    git(source, "commit", "-m", "target after binary pathname")
    target = git(source, "rev-parse", "HEAD")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert original.read_bytes() == b"old bytes\n"


def test_failed_artifact_fsync_never_publishes_capsule(transaction, monkeypatch):
    install, source, home, _sibling, before, target = transaction

    def fail_flush(_fd):
        raise OSError("injected fsync failure")

    monkeypatch.setattr(os, "fsync", fail_flush)
    with pytest.raises(OSError, match="injected fsync failure"):
        capture_local_update_capsule(install, home, source, target)
    assert not list((home / "local-update-capsules").glob("*/manifest.json"))
    assert (home / "config.yaml").read_bytes() == b"old config\n"
    assert git(install, "rev-parse", "HEAD") == before


def test_failed_capture_resource_flush_never_publishes_capsule(transaction, monkeypatch):
    install, source, home, _sibling, before, target = transaction
    from pm import environments

    def fail_flush():
        raise OSError("injected resource flush failure")

    monkeypatch.setattr(environments, "flush_before_selecting", fail_flush)
    with pytest.raises(OSError, match="injected resource flush failure"):
        capture_local_update_capsule(install, home, source, target)
    assert not list((home / "local-update-capsules").glob("*/manifest.json"))
    assert (home / "config.yaml").read_bytes() == b"old config\n"
    assert git(install, "rev-parse", "HEAD") == before


def test_failed_resource_flush_does_not_publish_restored_selection(transaction, monkeypatch):
    install, source, home, _sibling, _before, target = transaction
    state = install_state_dir(install)
    old = state / "environments" / "old"
    (old / "venv").mkdir(parents=True)
    (old / "venv" / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    facts_path = runtime_facts_path(install)
    Facts(facts_path).record_state("venv", "old-stamp", [], environment=old / "venv")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    new = state / "environments" / "new"
    (new / "venv").mkdir(parents=True)
    (new / "venv" / "pyvenv.cfg").write_text("home = new\n", encoding="utf-8")
    Facts(facts_path).record_state("venv", "new-stamp", [], environment=new / "venv")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    from pm import environments

    def fail_flush():
        raise OSError("injected resource flush failure")

    monkeypatch.setattr(environments, "flush_before_selecting", fail_flush)
    with pytest.raises(OSError, match="injected resource flush failure"):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert Facts(facts_path, strict=True).get("venv")["environment"] == str(new / "venv")
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"


def test_internal_symlinked_skills_have_one_restore_owner(transaction):
    install, source, home, _sibling, before, target = transaction
    real_skills = home / "real-skills"
    real_skills.mkdir()
    (real_skills / "existing.md").write_bytes(b"existing skill\n")
    (home / "skills").symlink_to(real_skills, target_is_directory=True)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (real_skills / "new.md").write_bytes(b"new skill\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert (real_skills / "existing.md").read_bytes() == b"existing skill\n"
    assert not (real_skills / "new.md").exists()
    assert (home / "skills").is_symlink()
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"


def test_recorded_product_link_parent_is_replaced_before_restoring_descendants(transaction):
    install, source, home, _sibling, before, target = transaction
    modules = install / "node_modules"
    package = modules / "package"
    (package / "src").mkdir(parents=True)
    (package / "LICENSE").write_bytes(b"original license\n")
    (package / "src" / "entry.js").write_bytes(b"original module\n")
    shared = modules / "shared"
    shared.mkdir()
    (shared / "entry.js").write_bytes(b"shared target must not receive package bytes\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    verify_local_update_preimage(
        manifest, expected_install_root=install, expected_hermes_home=home)

    advance(install, source, target)
    shutil.rmtree(package)
    linked_package = modules / ".pnpm" / "package"
    linked_package.mkdir(parents=True)
    (linked_package / "LICENSE").write_bytes(b"target license\n")
    (linked_package / "src").symlink_to(shared, target_is_directory=True)
    package.symlink_to(Path(".pnpm") / "package", target_is_directory=True)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)

    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)

    assert git(install, "rev-parse", "HEAD") == before
    assert package.is_dir() and not package.is_symlink()
    assert (package / "src").is_dir() and not (package / "src").is_symlink()
    assert (package / "LICENSE").read_bytes() == b"original license\n"
    assert (package / "src" / "entry.js").read_bytes() == b"original module\n"
    assert (shared / "entry.js").read_bytes() == b"shared target must not receive package bytes\n"
    assert not (modules / ".pnpm").exists()
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"


def test_new_side_environment_selection_removed_but_generation_retained(transaction):
    install, source, home, _sibling, before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    side = home / "environments" / "new-tool"
    generation = side / ("gen-" + "a" * 32)
    (generation / "venv").mkdir(parents=True)
    (generation / "venv" / "pyvenv.cfg").write_text("home = retained\n", encoding="utf-8")
    (side / "active.json").write_text(json.dumps({"generation": generation.name}), encoding="utf-8")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert not (side / "active.json").exists()
    assert (generation / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = retained\n"
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"


def test_owner_created_side_environment_keeps_lock_and_generation_on_rollback(
        transaction, tmp_path, monkeypatch):
    from pm.environments import venv_python
    from tests.pm._fixtures import owner_generation

    install, source, home, _sibling, before, target = transaction
    base = tmp_path / "base" / "python"
    base.parent.mkdir()
    base.touch()
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    side = home / "environments" / "new-tool"

    def build(generation, base_python):
        venv = generation / "venv"
        python = venv_python(venv)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"retained placeholder interpreter\n")
        (venv / "pyvenv.cfg").write_text(f"home = {base_python.parent}\n", encoding="utf-8")
        return python

    python = owner_generation(monkeypatch, "new-tool", side, base_python=base, build=build)
    generation = python.parent.parent.parent
    assert generation.parent == side
    assert (side / ".install.lock").is_file()
    assert (side / "active.json").is_file()
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert side.is_dir() and (side / ".install.lock").is_file()
    assert not (side / "active.json").exists()
    assert python.read_bytes() == b"retained placeholder interpreter\n"
    assert (generation / "venv" / "pyvenv.cfg").is_file()


@pytest.mark.parametrize("name", [
    "backups", "state-snapshots", "browser-profile", "browser-profiles",
])
def test_durable_profile_data_refuses_later_history(transaction, name):
    install, source, home, sibling, _before, target = transaction
    file = sibling / name / "user-data.bin"
    file.parent.mkdir()
    file.write_bytes(b"private old data\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    file.write_bytes(b"updated data\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    file.write_bytes(b"later user data\n")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert file.read_bytes() == b"later user data\n"


def test_user_logs_remain_live_without_rewinding_update_audit(transaction):
    install, source, home, _sibling, before, target = transaction
    logs = home / "logs"
    receipt = logs / "update_receipts" / "latest.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{"update": "before"}', encoding="utf-8")
    user_log = logs / "user-notes.log"
    user_log.write_bytes(b"old user notes\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    receipt.write_text('{"update": "target"}', encoding="utf-8")
    user_log.write_bytes(b"target user notes\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert user_log.read_bytes() == b"target user notes\n"
    assert receipt.read_text(encoding="utf-8-sig") == '{"update": "target"}'


def test_audit_only_logs_parent_retained_when_ordinary_log_arrives(transaction):
    install, source, home, _sibling, before, target = transaction
    logs = home / "logs"
    receipt = logs / "update_receipts" / "latest.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(b"old audit\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    receipt.write_bytes(b"target audit\n")
    user_log = logs / "user-notes.log"
    user_log.write_bytes(b"target ordinary log\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert logs.is_dir() and receipt.read_bytes() == b"target audit\n"
    assert user_log.read_bytes() == b"target ordinary log\n"


def test_durable_profile_trees_roundtrip_without_omitting_user_data(transaction):
    install, source, home, sibling, before, target = transaction
    files = [sibling / name / "user-data.bin" for name in (
        "backups", "state-snapshots", "browser-profile", "browser-profiles")]
    for file in files:
        file.parent.mkdir()
        file.write_bytes(b"private old data\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    for file in files:
        file.write_bytes(b"updated data\n")
        (file.parent / "new-data.bin").write_bytes(b"new data\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    for file in files:
        assert file.read_bytes() == b"private old data\n"
        assert not (file.parent / "new-data.bin").exists()


def test_nested_sqlite_roundtrip_keeps_database_inodes_without_creating_runtime_homes(transaction):
    install, source, home, sibling, before, target = transaction
    databases = [
        home / "state-snapshots" / "pre-update" / "state.db",
        sibling / "memory" / "provider" / "memory.db",
    ]
    for database in databases:
        database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("CREATE TABLE events (value TEXT)")
            connection.execute("INSERT INTO events VALUES ('before')")
    inodes = {path: path.stat().st_ino for path in databases}
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    for database in databases:
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("INSERT INTO events VALUES ('after')")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    for database in databases:
        assert database.stat().st_ino == inodes[database]
        with closing(sqlite3.connect(database)) as connection:
            assert connection.execute("SELECT value FROM events").fetchall() == [("before",)]
        assert not (database.parent / "gateway.lock").exists()


@pytest.mark.parametrize("consumer", ["application", "copied-python", "pm-runtime", "node-package"])
def test_selected_dependency_closure_survives_real_store_collection_or_refuses_capture(
        transaction, tmp_path, monkeypatch, consumer):
    install, source, home, _sibling, before, target = transaction
    store = tmp_path / "external-store"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    old = store / ("node-old" if consumer == "node-package" else "python-old")
    dependency = old / ("package" if consumer == "node-package" else "lib/stdlib.txt")
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"old dependency bytes\n")
    state = install_state_dir(install)
    if consumer in {"application", "copied-python"}:
        venv = state / "environments" / "old" / "venv"
        (venv / "bin").mkdir(parents=True)
        (old / "bin").mkdir()
        executable = old / "bin" / "python3"
        executable.write_bytes(b"old python bytes\n")
        (venv / "pyvenv.cfg").write_text(f"home = {old / 'bin'}\n", encoding="utf-8")
        if consumer == "application":
            (venv / "bin" / "python3").symlink_to(executable)
        else:
            (venv / "bin" / "python3").write_bytes(b"copied python bytes\n")
        Facts(runtime_facts_path(install)).record_state(
            "venv", "old", [], environment=venv)
    elif consumer == "pm-runtime":
        pm_root = state / "pm-runtime"
        runtime = pm_root / "generations" / "old"
        (runtime / "venv" / "bin").mkdir(parents=True)
        (old / "bin").mkdir()
        (old / "bin" / "python3").write_bytes(b"old python bytes\n")
        (runtime / "venv" / "pyvenv.cfg").write_text(f"home = {old / 'bin'}\n", encoding="utf-8")
        (runtime / "venv" / "bin" / "python3").symlink_to(old / "bin" / "python3")
        (runtime / "pm-runtime.json").write_text(json.dumps({"inputs": "old"}), encoding="utf-8")
        (pm_root / "selected.json").write_text(json.dumps({
            "inputs": "old", "generation": "generations/old"}))
    else:
        package = install / "node_modules" / "package"
        package.parent.mkdir()
        package.symlink_to(old)
    # The old entry is deliberately absent from current store facts: GC will remove it.
    Facts(store / "facts.json").record("python", "new", "python-new", {}, store)
    (store / "python-new").mkdir()
    try:
        manifest = capture_local_update_capsule(install, home, source, target)
    except ValueError:
        assert git(install, "rev-parse", "HEAD") == before
        assert dependency.read_bytes() == b"old dependency bytes\n"
        return
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    _gc_store(Store(store), Facts(store / "facts.json", strict=True))
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert dependency.read_bytes() == b"old dependency bytes\n"
    if consumer == "application":
        assert (venv / "bin" / "python3").resolve().read_bytes() == b"old python bytes\n"
    elif consumer == "copied-python":
        assert (venv / "bin" / "python3").read_bytes() == b"copied python bytes\n"
        assert (old / "bin" / "python3").read_bytes() == b"old python bytes\n"
    elif consumer == "pm-runtime":
        assert (runtime / "venv" / "bin" / "python3").resolve().read_bytes() == b"old python bytes\n"
    else:
        assert (install / "node_modules" / "package" / "package").read_bytes() == b"old dependency bytes\n"


def test_all_admitted_directory_mtimes_restore_after_selection_publication(
        transaction, tmp_path, monkeypatch):
    install, source, home, sibling, before, target = transaction
    store = tmp_path / "external-runtime"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    state = install_state_dir(install)
    old = state / "environments" / "old"
    (old / "venv").mkdir(parents=True)
    (old / "venv" / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "old", [], environment=old / "venv")
    Facts(store / "facts.json").record("python", "old", "python-old", {}, store)
    (store / "python-old").mkdir()
    (store / "python-old" / "tool").write_bytes(b"old tool\n")
    side = home / "environments" / "tool"
    generation = side / ("gen-" + "b" * 32)
    (generation / "venv").mkdir(parents=True)
    (generation / "venv" / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    (side / "active.json").write_text(json.dumps({"generation": generation.name}), encoding="utf-8")
    product = install / "ui-tui" / "dist"
    product.mkdir(parents=True)
    (product / "main.js").write_bytes(b"old product\n")
    # Capture creates a missing host-obligation owner (a designed, persistent
    # side effect); start from a host where the gateway already created it.
    from hermes_cli.update_host_obligation import host_obligation_path
    host_obligation_path().parent.mkdir(parents=True, exist_ok=True)
    expected = {directory: directory.stat().st_mtime_ns for directory in (
        tmp_path, install, home, sibling, state, state / "environments",
        old, old / "venv", store, store / "python-old", side,
        generation, generation / "venv", product)}
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (product / "main.js").write_bytes(b"new product\n")
    (home / "config.yaml").write_bytes(b"new config\n")
    Facts(runtime_facts_path(install)).record_state("venv", "new", [], environment=old / "venv")
    Facts(store / "facts.json").record("python", "new", "python-old", {}, store)
    (side / "active.json").write_text(json.dumps({"generation": generation.name, "updated": True}), encoding="utf-8")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    for directory, mtime_ns in expected.items():
        assert directory.stat().st_mtime_ns == mtime_ns, directory
    assert (product / "main.js").read_bytes() == b"old product\n"
    assert (side / "active.json").read_text(encoding="utf-8-sig") == json.dumps({"generation": generation.name})


def test_collected_application_and_pm_generation_container_mtimes_restore(transaction):
    install, source, home, _sibling, before, target = transaction
    state = install_state_dir(install)
    applications = state / "environments"
    old_app = applications / "old"
    (old_app / "venv").mkdir(parents=True)
    (old_app / "venv" / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    (old_app / ".lease-managed").touch()
    Facts(runtime_facts_path(install)).record_state(
        "venv", "old", [], environment=old_app / "venv")
    pm_root = state / "pm-runtime"
    generations = pm_root / "generations"
    old_pm = generations / "old"
    old_pm.mkdir(parents=True)
    (old_pm / ".lease-managed").touch()
    (old_pm / "pm-runtime.json").write_text(json.dumps({"inputs": "old"}), encoding="utf-8")
    (pm_root / "selected.json").write_text(json.dumps({
        "inputs": "old", "generation": "generations/old"}))
    original_mtimes = {directory: directory.stat().st_mtime_ns
                       for directory in (applications, generations)}
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    new_app = applications / "new"
    (new_app / "venv").mkdir(parents=True)
    (new_app / "venv" / "pyvenv.cfg").write_text("home = new\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state(
        "venv", "new", [], environment=new_app / "venv")
    new_pm = generations / "new"
    new_pm.mkdir()
    (new_pm / "pm-runtime.json").write_text(json.dumps({"inputs": "new"}), encoding="utf-8")
    (pm_root / "selected.json").write_text(json.dumps({
        "inputs": "new", "generation": "generations/new"}))
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    assert old_app in collect_generations(install, min_age_seconds=0)
    assert old_pm in collect_runtime_generations(pm_root)
    assert not old_app.exists() and not old_pm.exists()
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert selected_venv(install) == old_app / "venv"
    assert json.loads((pm_root / "selected.json").read_text(encoding="utf-8-sig"))["generation"] == "generations/old"
    assert (old_app / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = old\n"
    assert (old_pm / "pm-runtime.json").is_file()
    for directory, mtime_ns in original_mtimes.items():
        assert directory.stat().st_mtime_ns == mtime_ns, directory


def omit_capsule_owners(manifest, data, *omitted):
    """Keep capsule artifact identities consistent after removing forged-away owners."""
    for record in omitted:
        shutil.rmtree(manifest.parent / record["id"])
    remaining = [record for record in data["roots"] if record not in omitted]
    for index, record in enumerate(remaining):
        old = manifest.parent / record["id"]
        new = manifest.parent / str(index)
        if old != new:
            old.rename(new)
            record["id"] = str(index)
    data["roots"] = remaining


def test_unreferenced_self_authorizing_store_resource_refuses_before_checkout(
        transaction, tmp_path, monkeypatch):
    from hermes_cli.local_update_rollback import _record_path

    install, source, home, _sibling, _before, target = transaction
    store = tmp_path / "external-store"
    store.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)

    rogue = store / "rogue"
    rogue.mkdir()
    (rogue / "payload").write_bytes(b"forged retained payload\n")
    (rogue / "back").symlink_to(rogue, target_is_directory=True)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    _record_path(rogue, "resource", data["roots"], manifest.parent,
                 [Path(path) for path in data["homes"]], install)
    assert {row["path"] for row in data["roots"] if row["kind"] == "resource"} == {str(rogue)}
    shutil.rmtree(rogue)
    manifest.write_text(json.dumps(data), encoding="utf-8")

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert (home / "config.yaml").read_bytes() == b"target config\n"
    assert not rogue.exists()


def test_widened_absent_launcher_anchor_cannot_change_account_home(transaction, tmp_path):
    from hermes_cli.local_update_rollback import _attributes, _metadata

    install, source, home, _sibling, _before, target = transaction
    user_bin = tmp_path / ".local" / "bin"
    user_bin.mkdir(parents=True)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    launcher = user_bin / "hermes"
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    record = next(row for row in data["roots"] if row.get("command_path") == str(launcher))
    assert record["path"] == str(user_bin) and record["pre"] == record["post"] == []
    account_mode = tmp_path.stat().st_mode & 0o7777
    record["path"] = str(tmp_path)
    metadata = _metadata(tmp_path)
    (manifest.parent / record["id"] / "x-root").write_bytes(_attributes(tmp_path))
    record["pre_metadata"] = {**metadata, "kind": "dir", "xattrs_object": "x-root",
                              "mode": 0o700 if account_mode != 0o700 else 0o755}
    record["post_metadata"] = {**metadata, "mode": account_mode}
    manifest.write_text(json.dumps(data), encoding="utf-8")

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert (tmp_path.stat().st_mode & 0o7777) == account_mode
    assert not launcher.exists()
    assert (home / "config.yaml").read_bytes() == b"target config\n"


def test_omitted_created_launcher_owner_refuses_before_checkout(transaction, tmp_path):
    install, source, home, _sibling, _before, target = transaction
    user_bin = tmp_path / ".local" / "bin"
    user_bin.mkdir(parents=True)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    launcher = user_bin / "hermes"
    launcher.write_text(f'#!/bin/sh\nexec {install}/.hermes/bin/hermes "$@"\n', encoding="utf-8")
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    omitted = next(row for row in data["roots"] if row.get("command_path") == str(launcher))
    omit_capsule_owners(manifest, data, omitted)
    manifest.write_text(json.dumps(data), encoding="utf-8")

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    launcher_bytes = launcher.read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert launcher.read_bytes() == launcher_bytes
    assert (home / "config.yaml").read_bytes() == b"target config\n"


def test_omitted_excluded_mutation_referent_refuses_before_checkout(transaction, monkeypatch):
    install, source, home, _sibling, _before, target = transaction
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(home / "tools"))
    referent = home / "tools" / "custom-skills"
    referent.mkdir(parents=True)
    skill = referent / "SKILL.md"
    skill.write_bytes(b"original skill\n")
    (home / "skills").symlink_to(referent, target_is_directory=True)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    skill.write_bytes(b"target skill\n")
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    omitted = next(row for row in data["roots"]
                   if row["kind"] == "convenience" and row["include"] == [str(referent)])
    omit_capsule_owners(manifest, data, omitted)
    manifest.write_text(json.dumps(data), encoding="utf-8")

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert skill.read_bytes() == b"target skill\n"
    assert (home / "skills").is_symlink()
    assert (home / "config.yaml").read_bytes() == b"target config\n"


def test_existing_side_selection_cannot_be_relabelled_as_new(transaction):
    install, source, home, _sibling, _before, target = transaction
    side = home / "environments" / "tool"
    old = side / ("gen-" + "a" * 32)
    (old / "venv").mkdir(parents=True)
    (old / "venv" / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    pointer = side / "active.json"
    before_pointer = json.dumps({"generation": old.name})
    pointer.write_text(before_pointer, encoding="utf-8")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    new = side / ("gen-" + "b" * 32)
    (new / "venv").mkdir(parents=True)
    (new / "venv" / "pyvenv.cfg").write_text("home = new\n", encoding="utf-8")
    after_pointer = json.dumps({"generation": new.name})
    pointer.write_text(after_pointer, encoding="utf-8")
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)

    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    selection = next(row for row in data["roots"]
                     if row["kind"] == "selection" and row["include"] == [str(pointer)])
    data["new_selections"].append({"path": str(pointer), "post": selection["post"]})
    old_resource = next(row for row in data["roots"]
                        if row["kind"] == "resource" and row["path"] == str(old))
    omit_capsule_owners(manifest, data, selection, old_resource)
    manifest.write_text(json.dumps(data), encoding="utf-8")

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert pointer.read_text(encoding="utf-8-sig") == after_pointer
    assert (old / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = old\n"
    assert (new / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = new\n"
    assert (home / "config.yaml").read_bytes() == b"target config\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("owner", ["home", "state"])
def test_owned_directory_dependency_checks_external_executable_descendants(
        transaction, tmp_path, owner):
    install, source, home, _sibling, before, target = transaction
    external = tmp_path / "unmanaged-helper"
    external.write_bytes(b"#!/bin/sh\nexit 0\n")
    external.chmod(0o755)
    package = (home / "package" if owner == "home"
               else install_state_dir(install) / "shared-package")
    package.mkdir(parents=True)
    (package / "helper").symlink_to(external)
    link = install / "node_modules" / "package"
    link.parent.mkdir()
    link.symlink_to(package, target_is_directory=True)

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert (link / "helper").resolve() == external
    assert external.read_bytes() == b"#!/bin/sh\nexit 0\n"
    assert (home / "config.yaml").read_bytes() == b"old config\n"

@pytest.mark.platforms("posix")
def test_product_pycache_directory_link_to_external_tree_refuses_capture(
        transaction, tmp_path):
    install, source, home, _sibling, before, target = transaction
    external = tmp_path / "external-tree"
    external.mkdir()
    (external / "module.py").write_bytes(b"outside\n")
    package = install / "node_modules" / "pkg"
    package.mkdir(parents=True)
    (package / "__pycache__").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="external dependency|no unique rollback byte owner"):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert (external / "module.py").read_bytes() == b"outside\n"


@pytest.mark.platforms("posix")
def test_preexisting_empty_side_parent_keeps_metadata_and_new_generation(
        transaction, monkeypatch):
    from pm.environments import venv_python
    from tests.pm._fixtures import owner_generation
    import sys

    install, source, home, _sibling, before, target = transaction
    side = home / "environments" / "tool"
    side.mkdir(parents=True)
    side.chmod(0o750)
    os.utime(side, ns=(1_700_000_000_000_000_000,) * 2)
    original = side.stat()
    base = Path(sys.executable).resolve()
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)

    def build(generation, base_python):
        venv = generation / "venv"
        python = venv_python(venv)
        python.parent.mkdir(parents=True)
        python.symlink_to(base_python)
        (venv / "pyvenv.cfg").write_text(f"home = {base_python.parent}\n", encoding="utf-8")
        return python

    python = owner_generation(monkeypatch, "tool", side, base_python=base, build=build)
    generation = python.parent.parent.parent
    assert generation.parent == side and (side / ".install.lock").is_file()
    assert (side / "active.json").is_file()
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert side.is_dir() and (side / ".install.lock").is_file()
    assert not (side / "active.json").exists()
    assert python.is_symlink() and python.resolve() == base
    assert (generation / "venv" / "pyvenv.cfg").is_file()
    assert (side.stat().st_mode & 0o7777) == (original.st_mode & 0o7777)
    assert side.stat().st_mtime_ns == original.st_mtime_ns
    assert side.stat().st_uid == original.st_uid and side.stat().st_gid == original.st_gid


def test_receipt_metadata_restores_without_rewinding_live_logs(transaction):
    install, source, home, _sibling, before, target = transaction
    logs = home / "logs"
    receipts = logs / "update_receipts"
    receipts.mkdir(parents=True)
    receipt = receipts / "latest.json"
    receipt.write_bytes(b"old audit\n")
    logs.chmod(0o750)
    receipts.chmod(0o700)
    for directory in (logs, receipts):
        os.utime(directory, ns=(1_700_000_000_000_000_000,) * 2)
    original = {directory: directory.stat() for directory in (logs, receipts)}
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    receipt.write_bytes(b"target audit\n")
    log = logs / "user.log"
    log.write_bytes(b"target user log\n")
    logs.chmod(0o755)
    receipts.chmod(0o755)
    os.utime(receipts, ns=(1_710_000_000_000_000_000,) * 2)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == before
    assert log.read_bytes() == b"target user log\n"
    assert receipt.read_bytes() == b"target audit\n"
    assert (logs.stat().st_mode & 0o7777) == 0o755
    before_stat = original[receipts]
    after_stat = receipts.stat()
    assert (after_stat.st_mode & 0o7777) == (before_stat.st_mode & 0o7777)
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert (after_stat.st_uid, after_stat.st_gid) == (before_stat.st_uid, before_stat.st_gid)


def test_forged_retained_lease_descendants_refuse_before_checkout(
        transaction, tmp_path):
    from hermes_cli.local_update_rollback import _image

    install, source, home, _sibling, _before, target = transaction
    staging = tmp_path / "lease-stage"
    forged = staging / ".leases" / "forged"
    forged.parent.mkdir(parents=True)
    forged.write_bytes(b"unauthorized lease payload\n")
    staged_objects = tmp_path / "lease-objects"
    members = _image(staging, set(), install, staged_objects)
    old = install_state_dir(install) / "environments" / "old"
    venv = old / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    (old / ".lease-managed").touch()
    Facts(runtime_facts_path(install)).record_state("venv", "old", [], environment=venv)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    new = old.parent / "new"
    (new / "venv").mkdir(parents=True)
    (new / "venv" / "pyvenv.cfg").write_text("home = new\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "new", [], environment=new / "venv")
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)

    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    resource = next(row for row in data["roots"]
                    if row["kind"] == "resource" and row["path"] == str(old))
    assert any(item["path"] == ".lease-managed" for item in resource["pre"])
    artifacts = manifest.parent / resource["id"]
    for member in members:
        index = len(resource["pre"])
        item = {**member, "xattrs_object": f"x-{index}"}
        (artifacts / item["xattrs_object"]).write_bytes(
            (staged_objects / member["xattrs_object"]).read_bytes())
        if item["kind"] == "file":
            item["object"] = str(index)
            (artifacts / item["object"]).write_bytes(
                (staged_objects / member["object"]).read_bytes())
        resource["pre"].append(item)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert old in collect_generations(install, min_age_seconds=0)
    assert not old.exists()

    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
    assert not old.exists() and not (old / ".leases" / "forged").exists()
    assert (new / "venv" / "pyvenv.cfg").read_text(encoding="utf-8-sig") == "home = new\n"
    assert (home / "config.yaml").read_bytes() == b"target config\n"


@pytest.mark.parametrize("artifact_kind", ["root-xattrs", "file", "database", "bundle"])
def test_capsule_write_after_artifact_check_never_restores_unverified_input(
        transaction, monkeypatch, artifact_kind):
    from hermes_cli import local_update_rollback as rollback

    install, source, home, sibling, before, target = transaction
    branch = git(install, "symbolic-ref", "--short", "HEAD")
    if artifact_kind == "root-xattrs":
        try:
            os.setxattr(home, "user.rollback", b"captured home attribute")
        except (AttributeError, OSError) as exc:
            pytest.skip(f"user extended attributes unavailable: {exc}")
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"target config\n")
    if artifact_kind == "root-xattrs":
        os.setxattr(home, "user.rollback", b"target home attribute")
    if artifact_kind == "database":
        with closing(sqlite3.connect(sibling / "state.db")) as conn, conn:
            conn.execute("INSERT INTO events VALUES ('after')")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if artifact_kind == "bundle":
        artifact = manifest.parent / "code.bundle"
    else:
        root = next(row for row in data["roots"] if row["kind"] == "home"
                    and row["path"] == str(home))
        if artifact_kind == "root-xattrs":
            artifact = manifest.parent / root["id"] / "x-root"
        else:
            member_path = ("config.yaml" if artifact_kind == "file"
                           else "profiles/work/state.db")
            member = next(item for item in root["pre"] if item["path"] == member_path)
            artifact = manifest.parent / root["id"] / member["object"]
    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")
    checked = rollback._checked_artifacts
    injected = False

    def write_after_real_check(path, capsule_data):
        nonlocal injected
        checked(path, capsule_data)
        if injected:
            return
        injected = True
        if artifact_kind == "database":
            with closing(sqlite3.connect(artifact)) as conn, conn:
                conn.execute("UPDATE events SET value = 'untrusted'")
        else:
            artifact.write_bytes({
                "root-xattrs": b"{}",
                "file": b"untrusted config\n",
                "bundle": b"not a Git bundle\n",
            }[artifact_kind])

    monkeypatch.setattr(rollback, "_checked_artifacts", write_after_real_check)
    try:
        result = restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    except (ValueError, RuntimeError, OSError):
        assert injected
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
        assert git(install, "rev-parse", "HEAD") == target
        assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
        assert git(install, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert (install / "app.py").read_bytes() == b"target code\n"
        assert (home / "config.yaml").read_bytes() == b"target config\n"
        if artifact_kind == "root-xattrs":
            assert os.getxattr(home, "user.rollback") == b"target home attribute"
        if artifact_kind == "database":
            with closing(sqlite3.connect(sibling / "state.db")) as conn:
                assert conn.execute("SELECT value FROM events").fetchall() == [
                    ("before",), ("after",)]
    else:
        assert injected
        assert result["state"] == json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"
        assert git(install, "rev-parse", "HEAD") == before
        assert git(install, "symbolic-ref", "--short", "HEAD") == branch
        assert git(install, "rev-parse", branch) == before
        assert (install / "app.py").read_bytes() == b"old code\n"
        assert (home / "config.yaml").read_bytes() == b"old config\n"
        if artifact_kind == "root-xattrs":
            assert os.getxattr(home, "user.rollback") == b"captured home attribute"
        if artifact_kind == "database":
            with closing(sqlite3.connect(sibling / "state.db")) as conn:
                assert conn.execute("SELECT value FROM events").fetchall() == [("before",)]


@pytest.mark.parametrize("location", ["capsule-storage", "generation-leases", "covered-home"])
def test_node_directory_reference_requires_effective_image_coverage(
        transaction, location):
    install, source, home, sibling, before, target = transaction
    branch = git(install, "symbolic-ref", "HEAD")
    if location == "capsule-storage":
        capsule_dir = home / "local-update-capsules"
        capsule_dir.mkdir(mode=0o700)
        package = capsule_dir / "package"
    elif location == "generation-leases":
        old = install_state_dir(install) / "environments" / "old"
        venv = old / "venv"
        venv.mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
        (old / ".lease-managed").touch()
        Facts(runtime_facts_path(install)).record_state(
            "venv", "old", [], environment=venv)
        package = old / ".leases" / "package"
    else:
        package = home / "dependencies" / "package"
    package.mkdir(parents=True)
    entry = package / "entry.js"
    entry.write_bytes(b"captured package bytes\n")
    link = install / "node_modules" / "package"
    link.parent.mkdir()
    link.symlink_to(package, target_is_directory=True)
    refs = git(install, "for-each-ref", "--format=%(refname) %(objectname)")

    if location != "covered-home":
        with pytest.raises((ValueError, RuntimeError)):
            capture_local_update_capsule(install, home, source, target)
        assert git(install, "rev-parse", "HEAD") == before
        assert git(install, "symbolic-ref", "HEAD") == branch
        assert git(install, "for-each-ref", "--format=%(refname) %(objectname)") == refs
        assert (install / "app.py").read_bytes() == b"old code\n"
        assert (home / "config.yaml").read_bytes() == b"old config\n"
        assert (sibling / "config.yaml").read_bytes() == b"old sibling\n"
        assert entry.read_bytes() == b"captured package bytes\n"
        assert link.is_symlink() and (link / "entry.js").read_bytes() == entry.read_bytes()
        assert not list((home / "local-update-capsules").glob("*/manifest.json"))
        return

    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    entry.write_bytes(b"target package bytes\n")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    restored = restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert restored["state"] == json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"
    assert git(install, "rev-parse", "HEAD") == before
    assert git(install, "symbolic-ref", "HEAD") == branch
    assert (install / "app.py").read_bytes() == b"old code\n"
    assert link.is_symlink()
    assert entry.read_bytes() == (link / "entry.js").read_bytes() == b"captured package bytes\n"


@pytest.mark.parametrize("artifact_kind", ["xattrs", "file"])
def test_capture_artifact_destination_cannot_write_capsule_writer_victim(
        transaction, tmp_path, monkeypatch, artifact_kind):
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, before, target = transaction
    original = home / "config.yaml"
    if artifact_kind == "xattrs":
        try:
            os.setxattr(original, "user.rollback", b"captured attribute")
        except (AttributeError, OSError) as exc:
            pytest.skip(f"user extended attributes unavailable: {exc}")
    positive = capture_local_update_capsule(install, home, source, target)
    baseline = json.loads(positive.read_text(encoding="utf-8-sig"))
    root = next(row for row in baseline["roots"] if row["path"] == str(home))
    item = next(row for row in root["pre"] if row["path"] == "config.yaml")
    object_name = item["xattrs_object"] if artifact_kind == "xattrs" else item["object"]
    victim = tmp_path / "unrelated-writable-file"
    victim.write_bytes(b"unrelated ordinary user data\n")
    victim.chmod(0o640)
    saved = (victim.read_bytes(), victim.stat().st_mode & 0o777)
    injected = False

    def public_artifact():
        capsules = home / "local-update-capsules"
        other = [entry for entry in capsules.iterdir()
                 if entry.is_dir() and entry != positive.parent
                 and len(entry.name) == 32
                 and all(char in "0123456789abcdef" for char in entry.name)]
        assert len(other) == 1
        return other[0] / root["id"] / object_name

    def substitute_path(destination):
        nonlocal injected
        if not injected and Path(destination) == public_artifact():
            assert not destination.exists() and not destination.is_symlink()
            destination.symlink_to(victim)
            injected = True

    original_metadata = rollback._metadata
    original_copy = rollback.shutil.copyfile
    original_open = os.open

    def at_attribute_write(path, artifact=None):
        if artifact_kind == "xattrs" and path == original and artifact is not None:
            substitute_path(artifact)
        return original_metadata(path, artifact)

    def at_file_copy(src, dst, *args, **kwargs):
        if artifact_kind == "file" and Path(src) == original:
            substitute_path(Path(dst))
        return original_copy(src, dst, *args, **kwargs)

    def at_publication(name, flags, *args, **kwargs):
        nonlocal injected
        parent_fd = kwargs.get("dir_fd")
        if (not injected and parent_fd is not None and str(name) == object_name
                and flags & os.O_CREAT):
            destination = public_artifact()
            if destination.parent.is_dir():
                named, held = destination.parent.stat(), os.fstat(parent_fd)
                if (named.st_dev, named.st_ino) == (held.st_dev, held.st_ino):
                    os.symlink(victim, object_name, dir_fd=parent_fd)
                    injected = True
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(rollback, "_metadata", at_attribute_write)
    monkeypatch.setattr(rollback.shutil, "copyfile", at_file_copy)
    monkeypatch.setattr(os, "open", at_publication)
    try:
        attacked = capture_local_update_capsule(install, home, source, target)
    except (ValueError, RuntimeError, OSError):
        pass
    else:
        data = json.loads(attacked.read_text(encoding="utf-8-sig"))
        assert data["state"] == "captured"
        assert not (attacked.parent / root["id"] / object_name).is_symlink()
    assert injected
    assert (victim.read_bytes(), victim.stat().st_mode & 0o777) == saved
    assert json.loads(positive.read_text(encoding="utf-8-sig"))["state"] == "captured"
    assert original.read_bytes() == b"old config\n"
    assert git(install, "rev-parse", "HEAD") == before




def test_manifest_stage_name_swap_cannot_chmod_unrelated_file(
        transaction, tmp_path, monkeypatch):
    install, source, home, _sibling, _before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    victim = tmp_path / "ordinary-writable-manifest-victim"
    victim.write_bytes(b"outside capsule\n")
    victim.chmod(0o640)
    saved = (victim.read_bytes(), victim.stat().st_mode & 0o777)
    original_open = Path.open
    original_rename = os.rename
    capsule_identity = manifest.parent.stat()
    substituted = False

    def replace_opened_stage(path, mode="r", *args, **kwargs):
        nonlocal substituted
        stream = original_open(path, mode, *args, **kwargs)
        if path.parent == manifest.parent and path.name.startswith(".manifest-") and mode == "x":
            path.unlink()
            path.symlink_to(victim)
            substituted = True
        return stream

    def replace_destination_before_publish(src, dst, *args, **kwargs):
        nonlocal substituted
        parent_fd = kwargs.get("dst_dir_fd")
        if parent_fd is not None and str(dst) == "manifest.json":
            held = os.fstat(parent_fd)
            if (held.st_dev, held.st_ino) == (
                    capsule_identity.st_dev, capsule_identity.st_ino):
                os.unlink("manifest.json", dir_fd=parent_fd)
                os.symlink(victim, "manifest.json", dir_fd=parent_fd)
                substituted = True
        return original_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(Path, "open", replace_opened_stage)
    monkeypatch.setattr(os, "rename", replace_destination_before_publish)
    try:
        seal_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home)
    except (ValueError, RuntimeError, OSError):
        if not manifest.is_symlink():
            assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "captured"
    else:
        assert not manifest.is_symlink()
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
    assert substituted
    assert (victim.read_bytes(), victim.stat().st_mode & 0o777) == saved
    assert git(install, "rev-parse", "HEAD") == target


def test_restored_manifest_publication_cannot_follow_replaced_capsule_directory(
        transaction, tmp_path, monkeypatch):
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, _before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"updated config\n")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    outside = tmp_path / "unrelated-directory"
    outside.mkdir()
    victim = outside / "manifest.json"
    victim.write_bytes(b"unrelated manifest data\n")
    victim.chmod(0o640)
    saved = (victim.read_bytes(), victim.stat().st_mode & 0o777)
    parked = tmp_path / "original-capsule"
    snapshot = rollback._private_artifacts
    substituted = False

    def replace_after_snapshot(authority, data, private):
        nonlocal substituted
        snapshot(authority, data, private)
        authority.path.parent.rename(parked)
        authority.path.parent.symlink_to(outside, target_is_directory=True)
        substituted = True

    monkeypatch.setattr(rollback, "_private_artifacts", replace_after_snapshot)
    try:
        result = restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    except (ValueError, RuntimeError, OSError):
        assert json.loads((parked / "manifest.json").read_text(encoding="utf-8-sig"))["state"] == "sealed"
    else:
        assert result["state"] == "restored"
        assert json.loads((parked / "manifest.json").read_text(encoding="utf-8-sig"))["state"] == "restored"
    assert substituted
    assert (victim.read_bytes(), victim.stat().st_mode & 0o777) == saved
    assert manifest.parent.is_symlink()


def test_retained_resource_capsule_named_subtree_survives_collection_and_executes(
        transaction):
    install, source, home, _sibling, before, target = transaction
    state = install_state_dir(install)
    old = state / "environments" / "old"
    package = old / "local-update-capsules" / "package"
    package.mkdir(parents=True)
    entry = package / "entry.js"
    entry.write_bytes(b"#!/bin/sh\nprintf 'original package runs\\n'\n")
    entry.chmod(0o700)
    (old / ".lease-managed").touch()
    selected = state / "environments" / "selected"
    venv = selected / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = selected\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state(
        "venv", "selected", [], environment=venv)
    link = install / "node_modules" / "package"
    link.parent.mkdir()
    link.symlink_to(package, target_is_directory=True)
    assert subprocess.check_output([str(link / "entry.js")]) == b"original package runs\n"
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    collect_generations(install, min_age_seconds=0)
    assert not old.exists()
    restored = restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert restored["state"] == json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"
    assert git(install, "rev-parse", "HEAD") == before
    assert selected_venv(install) == venv
    assert entry.read_bytes() == b"#!/bin/sh\nprintf 'original package runs\\n'\n"
    assert subprocess.check_output([str(link / "entry.js")]) == b"original package runs\n"


@pytest.mark.parametrize("change", ["bytecode", "file"])
def test_bytecode_written_into_a_selected_resource_does_not_block_seal(transaction, change):
    """Resource bytecode may be regenerated during the update; other changes refuse."""
    install, source, home, _sibling, _before, target = transaction
    state = install_state_dir(install)
    venv = state / "environments" / "selected" / "venv"
    module = venv / "lib" / "pkg" / "mod.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("home = selected\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "selected", [], environment=venv)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    if change == "bytecode":
        (module.parent / "__pycache__").mkdir()
        (module.parent / "__pycache__" / "mod.cpython-314.pyc").write_bytes(b"\x00" * 16)
        seal_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home)
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
    else:
        (module.parent / "added.py").write_text("VALUE = 2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="selected resource changed during update"):
            seal_local_update_capsule(
                manifest, expected_install_root=install, expected_hermes_home=home)


def test_planted_valid_resource_bytecode_is_purged_on_restore(transaction):
    import importlib.util
    import py_compile
    import sys

    install, source, home, _sibling, before, target = transaction
    venv = install_state_dir(install) / "environments" / "selected" / "venv"
    stdlib = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    stdlib.mkdir(parents=True)
    module = stdlib / "rollback_probe.py"
    module.write_bytes(b"VALUE = 1\n")
    (venv / "pyvenv.cfg").write_text("home = selected\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "selected", [], environment=venv)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    cache = Path(importlib.util.cache_from_source(str(module)))
    cache.parent.mkdir()
    py_compile.compile(str(module), cfile=str(cache), doraise=True)
    assert cache.read_bytes().startswith(importlib.util.MAGIC_NUMBER)
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert not cache.exists()
    assert module.read_bytes() == b"VALUE = 1\n"
    assert git(install, "rev-parse", "HEAD") == before

@pytest.mark.platforms("posix")
def test_resource_bytecode_purge_failure_refuses_restore_before_code_or_data(transaction):
    if os.geteuid() == 0:
        pytest.skip("root can unlink entries in a read-only directory")

    install, source, home, _sibling, before, target = transaction
    venv = install_state_dir(install) / "environments" / "selected" / "venv"
    module = venv / "lib" / "module.py"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"VALUE = 1\n")
    (venv / "pyvenv.cfg").write_text("home = selected\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "selected", [], environment=venv)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"post config\n")
    cache = module.parent / "__pycache__"
    cache.mkdir()
    (cache / "module.pyc").write_bytes(b"regenerable bytecode\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    code = install / "app.py"
    code_stat = code.stat()
    os.utime(code, ns=(code_stat.st_atime_ns, code_stat.st_mtime_ns + 5_000_000_000))
    index = install / ".git" / "index"
    objects = install / ".git" / "objects"
    index_before = index.read_bytes()
    objects_before = {p.relative_to(objects) for p in objects.rglob("*") if p.is_file()}
    cache.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            restore_local_update_capsule(
                manifest, expected_install_root=install, expected_hermes_home=home,
                acknowledge_data_rollback=True)
        assert git(install, "rev-parse", "HEAD") == target
        assert (home / "config.yaml").read_bytes() == b"post config\n"
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
        assert index.read_bytes() == index_before
        assert {p.relative_to(objects) for p in objects.rglob("*") if p.is_file()} == objects_before
    finally:
        cache.chmod(0o755)

    restored = restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert restored["state"] == "restored"
    assert git(install, "rev-parse", "HEAD") == before
    assert (home / "config.yaml").read_bytes() == b"old config\n"
    assert not (cache / "module.pyc").exists()


@pytest.mark.parametrize("cache_type", ["symlink", "file"])
def test_non_directory_resource_pycache_is_unlinked_without_following(
        transaction, tmp_path, cache_type):
    install, source, home, _sibling, before, target = transaction
    venv = install_state_dir(install) / "environments" / "selected" / "venv"
    module = venv / "lib" / "module.py"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"VALUE = 1\n")
    (venv / "pyvenv.cfg").write_text("home = selected\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state("venv", "selected", [], environment=venv)
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    cache = module.parent / "__pycache__"
    victim = tmp_path / "external-cache"
    victim.mkdir()
    (victim / "keep").write_bytes(b"external\n")
    if cache_type == "symlink":
        cache.symlink_to(victim, target_is_directory=True)
    else:
        cache.write_bytes(b"not a directory\n")
    restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert not cache.exists() and not cache.is_symlink()
    assert (victim / "keep").read_bytes() == b"external\n"
    assert git(install, "rev-parse", "HEAD") == before




def test_oversized_artifact_is_refused_before_initial_validation_hash(
        transaction, monkeypatch):
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, _before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = next(row for row in data["roots"] if row["path"] == str(home))
    item = next(row for row in root["pre"] if row["path"] == "config.yaml")
    artifact = manifest.parent / root["id"] / item["object"]
    with artifact.open("wb") as stream:
        stream.truncate(64 << 20)
    original_digest = rollback._digest

    def bounded_digest(path):
        if Path(path) == artifact and path.stat().st_size > item["size"]:
            pytest.fail("oversized artifact reached the hash reader")
        return original_digest(path)

    monkeypatch.setattr(rollback, "_digest", bounded_digest)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
    assert git(install, "rev-parse", "HEAD") == target
    assert (home / "config.yaml").read_bytes() == b"target config\n"


@pytest.mark.parametrize("change", ["after-check", "after-fstat"])
def test_snapshot_never_reads_beyond_attested_file_length(
        transaction, monkeypatch, change):
    from contextlib import contextmanager
    from hermes_cli import local_update_rollback as rollback

    install, source, home, _sibling, _before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    (home / "config.yaml").write_bytes(b"target config\n")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = next(row for row in data["roots"] if row["path"] == str(home))
    item = next(row for row in root["pre"] if row["path"] == "config.yaml")
    artifact = manifest.parent / root["id"] / item["object"]
    original_check = rollback._checked_artifacts
    original_fstat = os.fstat
    original_fdopen = os.fdopen
    armed = False
    grew = False
    reads = 0
    inode = None

    def after_validation(path, capsule_data):
        nonlocal armed, inode
        original_check(path, capsule_data)
        if not armed:
            if change == "after-check":
                replacement = artifact.with_name("oversized-replacement")
                with replacement.open("wb") as stream:
                    stream.truncate(64 << 20)
                replacement.replace(artifact)
            inode = artifact.stat().st_ino
            armed = True

    def grow_after_stat(fd):
        nonlocal grew
        result = original_fstat(fd)
        if armed and not grew and result.st_ino == inode and change == "after-fstat":
            with artifact.open("r+b") as writer:
                writer.truncate(64 << 20)
            grew = True
        return result

    def bounded_fdopen(fd, *args, **kwargs):
        nonlocal reads
        if not armed or original_fstat(fd).st_ino != inode:
            return original_fdopen(fd, *args, **kwargs)

        @contextmanager
        def counted():
            nonlocal reads
            with original_fdopen(fd, *args, **kwargs) as stream:
                def read(amount):
                    nonlocal reads
                    block = stream.read(amount)
                    reads += len(block)
                    if reads > item["size"] + 1:
                        pytest.fail("snapshot consumed beyond the attested length")
                    return block

                yield SimpleNamespace(read=read)

        return counted()

    monkeypatch.setattr(rollback, "_checked_artifacts", after_validation)
    monkeypatch.setattr(os, "fstat", grow_after_stat)
    monkeypatch.setattr(os, "fdopen", bounded_fdopen)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert armed
    if change == "after-fstat":
        assert grew
    assert reads <= item["size"] + 1
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
    assert git(install, "rev-parse", "HEAD") == target
    assert (home / "config.yaml").read_bytes() == b"target config\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("phase", ["verify", "seal", "restore"])
@pytest.mark.parametrize("artifact_kind", ["bundle", "file", "database", "xattrs", "manifest"])
def test_fifo_capsule_input_refused_without_blocking_or_publishing(
        transaction, phase, artifact_kind):
    install, source, home, sibling, before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    if phase != "verify":
        advance(install, source, target)
        (home / "config.yaml").write_bytes(b"target config\n")
    if phase == "restore":
        seal_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home)

    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = next(row for row in data["roots"] if row["kind"] == "home"
                and row["path"] == str(home))
    if artifact_kind == "bundle":
        artifact = manifest.parent / "code.bundle"
    elif artifact_kind == "manifest":
        artifact = manifest
    elif artifact_kind == "xattrs":
        artifact = manifest.parent / root["id"] / root["pre_metadata"]["xattrs_object"]
    else:
        name = ("config.yaml" if artifact_kind == "file"
                else "profiles/work/state.db")
        member = next(row for row in root["pre"] if row["path"] == name)
        artifact = manifest.parent / root["id"] / member["object"]

    original_manifest = manifest.read_bytes()
    with substituted_fifo(artifact):
        with pytest.raises((ValueError, RuntimeError, OSError)):
            if phase == "verify":
                verify_local_update_preimage(
                    manifest, expected_install_root=install, expected_hermes_home=home)
            elif phase == "seal":
                seal_local_update_capsule(
                    manifest, expected_install_root=install, expected_hermes_home=home)
            else:
                restore_local_update_capsule(
                    manifest, expected_install_root=install, expected_hermes_home=home,
                    acknowledge_data_rollback=True)
        assert artifact.is_fifo()

    assert manifest.read_bytes() == original_manifest
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == (
        "sealed" if phase == "restore" else "captured")
    assert git(install, "rev-parse", "HEAD") == (before if phase == "verify" else target)
    assert (install / "app.py").read_bytes() == (
        b"old code\n" if phase == "verify" else b"target code\n")
    assert (home / "config.yaml").read_bytes() == (
        b"old config\n" if phase == "verify" else b"target config\n")
    with closing(sqlite3.connect(sibling / "state.db")) as conn:
        assert conn.execute("SELECT value FROM events").fetchall() == [("before",)]


def test_sqlite_sidecar_product_dependency_survives_collection_or_refuses_capture(
        transaction):
    install, source, home, _sibling, before, target = transaction
    state = install_state_dir(install)
    old = state / "environments" / "old"
    package = old / "package"
    package.mkdir(parents=True)
    db = package / "cache.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE entries (value TEXT)")
        conn.execute("INSERT INTO entries VALUES ('captured')")
    sidecar = package / "cache.db-journal"
    sidecar_bytes = b"\0" * 512 + b"non-hot dependency bytes\n"
    sidecar.write_bytes(sidecar_bytes)
    venv = old / "venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = old\n", encoding="utf-8")
    (old / ".lease-managed").touch()
    Facts(runtime_facts_path(install)).record_state(
        "venv", "old", [], environment=venv)
    link = install / "node_modules" / "cache-journal"
    link.parent.mkdir()
    link.symlink_to(sidecar)
    assert link.read_bytes() == sidecar_bytes

    try:
        manifest = capture_local_update_capsule(install, home, source, target)
    except ValueError as exc:
        assert "dependency" in str(exc) or "sidecar" in str(exc)
        assert git(install, "rev-parse", "HEAD") == before
        assert link.is_symlink() and link.read_bytes() == sidecar_bytes
        assert not list((home / "local-update-capsules").glob("*/manifest.json"))
        return

    assert sidecar.read_bytes() == sidecar_bytes
    advance(install, source, target)
    new = state / "environments" / "new"
    (new / "venv").mkdir(parents=True)
    (new / "venv" / "pyvenv.cfg").write_text("home = new\n", encoding="utf-8")
    Facts(runtime_facts_path(install)).record_state(
        "venv", "new", [], environment=new / "venv")
    seal_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home)
    assert old in collect_generations(install, min_age_seconds=0)
    assert not old.exists()
    assert link.is_symlink() and not link.exists()
    restored = restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)
    assert restored["state"] == json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "restored"
    assert git(install, "rev-parse", "HEAD") == before
    assert link.is_symlink() and link.read_bytes() == sidecar_bytes
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT value FROM entries").fetchall() == [("captured",)]


@pytest.mark.parametrize("producer", ["config-backup", "metric-receipt", "metric-latch", "bootstrap"])
def test_regenerated_member_hardlink_group_refuses_capture(transaction, producer):
    """Independently regenerated aliases cannot belong to a restorable closed group."""
    install, source, home, _sibling, before, target = transaction
    if producer == "bootstrap":
        owner = install_state_dir(install)
        alias = owner / "bootstrap" / "default.json"
    else:
        owner = home
        alias = {
            "config-backup": home / "backups/config/config.yaml.good.20261021-170707",
            "metric-receipt": home / "telemetry/shared_metrics/pending_updates" / ("a" * 32 + ".json"),
            "metric-latch": home / "telemetry/shared_metrics/recorded_updates" / ("a" * 32),
        }[producer]
    stable = owner / "durable.json"
    payload = b"{}\n"
    _link_group([stable, alias], payload)
    with pytest.raises((ValueError, RuntimeError)):
        capture_local_update_capsule(install, home, source, target)
    assert git(install, "rev-parse", "HEAD") == before
    assert stable.stat().st_ino == alias.stat().st_ino
    assert stable.read_bytes() == alias.read_bytes() == payload
    assert not list((home / "local-update-capsules").glob("*/manifest.json"))


@pytest.mark.parametrize("owner_kind", ["home", "state"])
def test_forged_regenerated_group_refuses_restore_before_mutation(transaction, owner_kind):
    """Attestation-consistent group metadata cannot grant coupled regeneration rights."""
    from hermes_cli.local_update_attestation import publish

    install, source, home, _sibling, _before, target = transaction
    owner = home if owner_kind == "home" else install_state_dir(install)
    stable = owner / "durable.json"
    alias = (home / "backups/config/config.yaml.good.20261021-170707"
             if owner_kind == "home" else owner / "bootstrap/default.json")
    for path in (stable, alias):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}\n")
        path.chmod(0o640)
        os.utime(path, ns=(1_700_000_000_123456789, 1_700_000_000_123456789))
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    stable.write_bytes(b'{"new": true}\n')
    alias.write_bytes(b'{"new": true}\n')
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    record = next(row for row in data["roots"] if row["kind"] == owner_kind)
    base = Path(record["path"])
    members = {path.relative_to(base).as_posix() for path in (stable, alias)}
    for item in record["pre"]:
        if item["path"] in members:
            item["hardlink_group"] = min(members)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    for phase in ("capture", "seal"):
        git(install, "update-ref", "-d",
            f"refs/hermes/local-update-attestations/{manifest.parent.name}/{phase}")
        publish(install, manifest, data, phase)
    with pytest.raises((ValueError, RuntimeError)):
        restore_local_update_capsule(
            manifest, expected_install_root=install, expected_hermes_home=home,
            acknowledge_data_rollback=True)
    assert git(install, "rev-parse", "HEAD") == target
    assert stable.read_bytes() == alias.read_bytes() == b'{"new": true}\n'
    assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"


def test_interrupted_completion_defers_receipt_until_local_capsule_seal(transaction, monkeypatch, tmp_path):
    """A quiet local cancellation keeps its receipt open until the parent seals the capsule."""
    from hermes_cli import update_completion, update_receipt

    install, source, home, _sibling, _before, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    advance(install, source, target)
    receipt = update_receipt.UpdateReceipt().data
    request = {
        "source": str(install), "home": str(home), "expected_sha": target,
        "receipt": receipt, "gateway_mode": False, "windows_resume": None,
        "local_rollback_manifest": str(manifest), "apply_mode": "local",
    }
    result_path = tmp_path / "completion-result.json"

    def interrupted(_request):
        raise KeyboardInterrupt("local completion interrupted")

    monkeypatch.setattr(update_completion, "_complete_selected", interrupted)
    original = update_receipt._current.get()
    try:
        assert update_completion._finish(request, result_path) == 130
        assert update_receipt.finalized_receipt(receipt["update_id"]) is None
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "captured"
        assert json.loads(result_path.read_text(encoding="utf-8-sig"))["seal_pending"] is True
        assert update_completion._seal(request, result_path) == 130
        terminal = update_receipt.finalized_receipt(receipt["update_id"])
        assert terminal["outcome"] == "interrupted"
        assert terminal["exit_code"] == 130
        assert json.loads(manifest.read_text(encoding="utf-8-sig"))["state"] == "sealed"
        assert git(install, "rev-parse", "HEAD") == target
    finally:
        update_receipt._current.set(original)
