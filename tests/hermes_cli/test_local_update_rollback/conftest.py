"""Shared real-repository rollback transaction fixture."""

from contextlib import closing
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import pytest
from tests.hermes_cli.test_local_update_rollback._fixtures import git


@pytest.fixture
def transaction(tmp_path, monkeypatch):
    install = tmp_path / "install"
    install.mkdir()
    git(install, "init")
    git(install, "config", "user.name", "Capsule Test")
    git(install, "config", "user.email", "capsule@example.invalid")
    (install / "app.py").write_bytes(b"old code\n")
    git(install, "add", ".")
    git(install, "commit", "-m", "old")
    before = git(install, "rev-parse", "HEAD")
    source = tmp_path / "source"
    git(tmp_path, "clone", "--no-local", str(install), str(source))
    git(source, "config", "user.name", "Capsule Test")
    git(source, "config", "user.email", "capsule@example.invalid")
    (source / "app.py").write_bytes(b"target code\n")
    git(source, "add", ".")
    git(source, "commit", "-m", "target")
    target = git(source, "rev-parse", "HEAD")
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_bytes(b"old config\n")
    sibling = home / "profiles" / "work"
    sibling.mkdir(parents=True)
    (sibling / "config.yaml").write_bytes(b"old sibling\n")
    (sibling / "config.yaml").chmod(0o640)
    (sibling / "skills").mkdir()
    (sibling / "skills" / "sample.md").write_bytes(b"old skill\n")
    db = sibling / "state.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE events (value TEXT)")
        conn.execute("INSERT INTO events VALUES ('before')")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.update_inventory.collect_runtime_inventory", lambda: SimpleNamespace(runtimes=[]))
    return install, source, home, sibling, before, target
