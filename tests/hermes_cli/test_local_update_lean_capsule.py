"""Lean rollback capsule (node_modules skipped) and preflight probe deduplication."""

import json
import os
from pathlib import Path

import pytest

from hermes_cli import local_update_rollback as rollback
from hermes_cli.local_update_rollback import (
    capture_local_update_capsule,
    restore_local_update_capsule,
    seal_local_update_capsule,
    verify_local_update_preimage,
)
from hermes_cli.local_update_runtime import NODE_MODULES_PRODUCTS, PRODUCTS, active_products
from tests.hermes_cli.test_local_update_rollback._fixtures import advance, git
from tests.hermes_cli.test_local_update_rollback.conftest import transaction  # noqa: F401


def _item(path, kind="file", mode=0o644, **extra):
    return {"path": path, "kind": kind, "uid": os.geteuid(), "gid": os.getegid(),
            "mode": mode, "xattrs_sha256": "x", "xattrs_object": "x-" + path,
            "target": "t", **extra}


def _record(tmp_path, items):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return {"id": "0", "path": str(root), "pre_metadata": _item(".", "dir", 0o755),
            "pre": items}


def test_active_products_partitions_node_modules(monkeypatch):
    monkeypatch.delenv("HERMES_LOCAL_UPDATE_LEAN_CAPSULE", raising=False)
    assert active_products() == PRODUCTS
    assert not set(active_products(lean=True)) & set(NODE_MODULES_PRODUCTS)
    assert set(active_products(lean=True)) | set(NODE_MODULES_PRODUCTS) == set(PRODUCTS)
    monkeypatch.setenv("HERMES_LOCAL_UPDATE_LEAN_CAPSULE", "1")
    assert active_products() == active_products(lean=True)


def test_preflight_probes_once_per_parent_and_metadata_shape(tmp_path, monkeypatch):
    probes = []
    monkeypatch.setattr(rollback, "_preflight_metadata", lambda path, item, artifact: probes.append(path))
    identities = []
    monkeypatch.setattr(rollback, "_restorable_identity", lambda path, item: identities.append(path))
    items = [_item(f"d/f{i}") for i in range(5)] + [_item("d/odd", mode=0o600),
                                                      _item("e/f0"),
                                                      _item("d/other", xattrs_sha256="y")]
    rollback._preflight_record(_record(tmp_path, items), tmp_path)
    # root + d/f* + d/odd (mode) + d/other (xattrs) + e/f0 (parent)
    assert len(probes) == 5
    assert len(identities) == len(items) + 1


def test_preflight_dedup_still_rejects_mismatched_probe_shape(tmp_path, monkeypatch):
    def probe(path, item, artifact):
        if item["xattrs_sha256"] == "bad":
            raise ValueError("cannot restore exact attributes")

    monkeypatch.setattr(rollback, "_preflight_metadata", probe)
    items = [_item("a"), _item("b"), _item("c", xattrs_sha256="bad")]
    with pytest.raises(ValueError, match="exact attributes"):
        rollback._preflight_record(_record(tmp_path, items), tmp_path)


def test_preflight_dedup_still_rejects_unrestorable_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(rollback, "_preflight_metadata", lambda *a: None)
    item = _item("f")
    item["uid"] = os.geteuid() + 1
    if os.geteuid() == 0:
        pytest.skip("root can restore any owner")
    with pytest.raises(ValueError, match="cannot restore owner"):
        rollback._preflight_record(_record(tmp_path, [_item("a"), item]), tmp_path)


def _lean_capture(transaction, monkeypatch):
    monkeypatch.setenv("HERMES_LOCAL_UPDATE_LEAN_CAPSULE", "1")
    install, source, home, _sibling, before, target = transaction
    (install / "package.json").write_text("{}\n")
    modules = install / "node_modules" / "pkg"
    modules.mkdir(parents=True)
    (modules / "index.js").write_bytes(b"module bytes\n")
    (install / ".hermes").mkdir()
    (install / ".hermes" / "bin").write_bytes(b"old bin\n")
    manifest = capture_local_update_capsule(install, home, source, target)
    return install, source, home, before, target, manifest


def test_lean_capture_skips_node_modules_and_seals(transaction, monkeypatch):
    install, source, home, _before, target, manifest = _lean_capture(transaction, monkeypatch)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    assert data["lean_skipped_products"] == list(NODE_MODULES_PRODUCTS)
    product = next(r for r in data["roots"] if r["kind"] == "product")
    assert not any(str(install / name) in product["include"] for name in NODE_MODULES_PRODUCTS)
    assert not any(i["path"].startswith("node_modules") for i in product["pre"])
    assert not any(b"module bytes" in p.read_bytes()
                   for p in manifest.parent.rglob("*") if p.is_file() and p != manifest)
    verify_local_update_preimage(manifest, expected_install_root=install, expected_hermes_home=home)
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)


def test_default_capture_has_no_lean_key(transaction, monkeypatch):
    monkeypatch.delenv("HERMES_LOCAL_UPDATE_LEAN_CAPSULE", raising=False)
    install, source, home, _s, _b, target = transaction
    manifest = capture_local_update_capsule(install, home, source, target)
    assert "lean_skipped_products" not in json.loads(manifest.read_text(encoding="utf-8-sig"))


def _restore(install, home, manifest):
    return restore_local_update_capsule(
        manifest, expected_install_root=install, expected_hermes_home=home,
        acknowledge_data_rollback=True)


def test_lean_restore_regenerates_node_modules_offline(transaction, monkeypatch):
    install, source, home, before, target, manifest = _lean_capture(transaction, monkeypatch)
    advance(install, source, target)
    (install / ".hermes" / "bin").write_bytes(b"new bin\n")
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    calls = []
    monkeypatch.setattr("hermes_cli.source_build.source_build_env",
                        lambda **kw: calls.append(("env", kw)) or {})
    monkeypatch.setattr("hermes_cli.source_build.prepare_source_dependencies",
                        lambda root, ws, **kw: calls.append(("prepare", root, kw)))
    _restore(install, home, manifest)
    assert git(install, "rev-parse", "HEAD") == before
    assert (install / ".hermes" / "bin").read_bytes() == b"old bin\n"
    assert calls[0][1] == {"explicit": True, "verify": False, "offline": True}
    assert calls[1][1] == install and calls[1][2]["offline"] is True


def test_lean_restore_fails_loudly_when_offline_regeneration_fails(transaction, monkeypatch):
    install, source, home, _before, target, manifest = _lean_capture(transaction, monkeypatch)
    advance(install, source, target)
    seal_local_update_capsule(manifest, expected_install_root=install, expected_hermes_home=home)
    monkeypatch.setattr("hermes_cli.source_build.source_build_env", lambda **kw: {})

    def fail(*args, **kwargs):
        raise RuntimeError("pnpm exited 1")

    monkeypatch.setattr("hermes_cli.source_build.prepare_source_dependencies", fail)
    with pytest.raises(RuntimeError, match="offline node_modules regeneration failed"):
        _restore(install, home, manifest)


@pytest.mark.parametrize("tampered", [
    [".hermes/bin"], ["arbitrary/path"], list(NODE_MODULES_PRODUCTS[:-1]), [],
    [*NODE_MODULES_PRODUCTS, ".hermes/bin"], "node_modules"])
def test_tampered_lean_skipped_products_rejected(transaction, monkeypatch, tampered):
    install, _source, home, _before, _target, manifest = _lean_capture(transaction, monkeypatch)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    data["lean_skipped_products"] = tampered
    with pytest.raises(ValueError, match="lean product list"):
        rollback._admit_records(data, install, home, expected_resources=set(
            Path(r["path"]) for r in data["roots"] if r["kind"] == "resource"))
