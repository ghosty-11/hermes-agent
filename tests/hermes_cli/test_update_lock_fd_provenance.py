"""Checkout-custody descriptor provenance.

A same-process status reader cannot donate a descriptor to checkout custody, an exec
child re-enters only the custody it explicitly inherited, and the real frozen-parent
update spawn must transfer the parent's checkout custody to its update child.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from hermes_cli import update_lock
from pm.writer_claim import child_kwargs


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("descriptor_owner", ["incidental-open", "status-reader"])
def test_checkout_custody_never_borrows_a_local_readers_descriptor(tmp_path, descriptor_owner):
    root = tmp_path / "checkout"
    root.mkdir()
    lock_path = update_lock.checkout_lock_path(root)
    lock_path.touch()
    opened, resume = threading.Event(), threading.Event()
    thread = None
    reader_fd = None

    def observe():
        def pause(frame, event, arg):
            if event == "call" and frame.f_code is update_lock._try_shared_lock.__code__:
                sys.settrace(None)
                opened.set()
                assert resume.wait(20), "acquisition never released the status reader"
            return pause
        sys.settrace(pause)
        try:
            update_lock.checkout_lock_held(root)
        finally:
            sys.settrace(None)

    if descriptor_owner == "status-reader":
        thread = threading.Thread(target=observe)
        thread.start()
        assert opened.wait(20), "status reader never opened its descriptor"
    else:
        reader_fd = os.open(lock_path, os.O_RDONLY)

    contender = tmp_path / "contender.py"
    contender.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\nfrom hermes_cli.update_lock import UpdateLock\n"
        "lock = UpdateLock(path=Path(sys.argv[2]), install_root=Path(sys.argv[3]))\n"
        "print(json.dumps({'acquired': lock.acquire()}), flush=True)\nlock.release()\n",
        encoding="utf-8",
    )
    lock = update_lock.UpdateLock(path=tmp_path / "owner-marker", install_root=root)
    try:
        assert lock.acquire(), lock.holder
        resume.set()
        if thread is not None:
            thread.join(20)
            assert not thread.is_alive()
        else:
            os.close(reader_fd)
            reader_fd = None
        result = subprocess.run(
            [sys.executable, "-I", str(contender), str(Path(update_lock.__file__).parents[1]),
             str(tmp_path / "other-home-marker"), str(root)],
            capture_output=True, text=True, encoding="utf-8", timeout=20, check=True,
            **child_kwargs(),
        )
        assert json.loads(result.stdout)["acquired"] is False, (
            "a contender entered while the first owner was alive: its custody descriptor "
            "was borrowed from a local reader that has now closed it"
        )
    finally:
        resume.set()
        if thread is not None:
            thread.join(20)
        if reader_fd is not None:
            os.close(reader_fd)
        lock.release()
    assert not update_lock.checkout_lock_held(root), "release must leave no orphaned custody"


@pytest.mark.platforms("posix")
def test_exec_child_reenters_the_lock_it_explicitly_inherited(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    child_script = tmp_path / "child.py"
    child_script.write_text(
        "import sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\n"
        "from hermes_cli.update_lock import UpdateLock\n"
        "lock=UpdateLock(path=Path(sys.argv[2])/'child-marker',install_root=Path(sys.argv[2]))\n"
        "assert lock.acquire(), lock.holder\nlock.release()\n"
        "print('JOINED',flush=True)\nsys.stdin.readline()\n", encoding="utf-8")
    owner = update_lock.UpdateLock(path=tmp_path / "parent-marker", install_root=root)
    contender = update_lock.UpdateLock(path=tmp_path / "contender-marker", install_root=root)
    assert owner.acquire()
    child = subprocess.Popen(
        [sys.executable, "-I", str(child_script), str(Path(update_lock.__file__).parents[1]), str(root)],
        pass_fds=tuple(dict.fromkeys((*update_lock.checkout_lock_fds(root),
                                     *child_kwargs().get("pass_fds", ())))),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    try:
        assert child.stdout.readline().strip() == "JOINED"
        owner.release()
        assert child.poll() is None
        assert update_lock.checkout_lock_held(root), "the child must retain checkout custody itself"
        assert not contender.acquire(), "the inherited OFD must outlive the original owner"
        child.communicate("exit\n", timeout=20)
        assert child.returncode == 0
        assert contender.acquire(), "the last descendant's exit must release the lock"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()
        contender.release()
        owner.release()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens a mode-000 file")
def test_an_unopenable_checkout_lock_reads_held_and_only_a_missing_one_reads_free(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    lock_path = update_lock.checkout_lock_path(root)
    assert update_lock.checkout_lock_held(root) is False, "no lock file: nothing can hold it"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.touch()
    assert update_lock.checkout_lock_held(root) is False, "an openable, unlocked file is free"
    lock_path.chmod(0)
    try:
        assert update_lock.checkout_lock_held(root) is True, (
            "a lock file that exists but cannot be opened answers held, as marker.sh/marker.ps1 "
            "and the Desktop probes do"
        )
    finally:
        lock_path.chmod(0o600)


_FROZEN_ENTRY_SOURCE = '''\
"""Fixture frozen entry: prove real checkout custody transport, not a complete update.

Native entry argument contract (installed root, Hermes home, frozen snapshot, target SHA)
plus two fixture extras (report path, repair root). A consumer of the actual repair-tree
lock modules, never a copied lock implementation: it joins the inherited writer claim,
really takes the checkout custody its parent holds, and proves a contender that inherited
no custody descriptor is refused.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # the frozen snapshot and the repair tree keep no bytecode


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit("expected installed root, Hermes home, frozen source and target")
    installed, home, snapshot = (Path(value).resolve() for value in sys.argv[1:4])
    target = sys.argv[4]
    if len(sys.argv) < 7:
        raise SystemExit("fixture entry requires report and repair-root extras")
    report_path, repair_root = Path(sys.argv[5]), sys.argv[6]
    outcome = {
        "target": target,
        "snapshot_is_frozen": snapshot == Path(__file__).resolve().parents[1],
        "joined": False, "holder": None,
        "contender_acquired": None, "contender_returncode": None, "released": False,
    }

    def record() -> None:
        report_path.write_text(json.dumps(outcome), encoding="utf-8")

    record()
    if not outcome["snapshot_is_frozen"]:
        raise SystemExit("entry is not running from the selected snapshot")
    sys.path.insert(0, repair_root)
    from hermes_cli.update_lock import UpdateLock
    from pm.writer_claim import writer_claim

    with writer_claim(install=installed, inherited_only=True):
        lock = UpdateLock(path=home / "frozen-child-marker", install_root=installed)
        outcome["joined"] = lock.acquire()
        outcome["holder"] = str(lock.holder)
        record()
        if not outcome["joined"]:
            raise SystemExit(
                "frozen child could not join the checkout custody its parent held "
                f"(holder: {outcome['holder']})")
        contender = None
        try:
            contender = subprocess.run(
                [sys.executable, "-I", str(snapshot / "hermes_cli" / "_custody_contender.py"),
                 repair_root, str(home / "custody-contender-marker"), str(installed)],
                capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
            outcome["contender_returncode"] = contender.returncode
            try:
                outcome["contender_acquired"] = json.loads(contender.stdout)["acquired"]
            except ValueError:
                outcome["contender_acquired"] = (
                    f"unparseable contender output: {contender.stdout!r} {contender.stderr!r}")
        finally:
            record()
        if outcome["contender_acquired"] is not False:
            raise SystemExit(
                "a contender with no inherited custody descriptor entered checkout custody: "
                f"{outcome['contender_acquired']}"
                + (f" ({contender.stderr.strip()})" if contender is not None else ""))
        lock.release()
        outcome["released"] = True
        record()
    print("FROZEN-ENTRY-OK", flush=True)


if __name__ == "__main__":
    main()
'''

_CUSTODY_CONTENDER_SOURCE = '''\
"""Fixture contender: inherits no descriptors and attempts one fresh custody take."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # the repair tree keeps no bytecode
sys.path.insert(0, sys.argv[1])
from hermes_cli.update_lock import UpdateLock

lock = UpdateLock(path=Path(sys.argv[2]), install_root=Path(sys.argv[3]))
print(json.dumps({"acquired": lock.acquire_checkout(Path(sys.argv[3]))}), flush=True)
'''


def _fixture_git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        env={**{key: value for key, value in os.environ.items()
                if not key.startswith("GIT_CONFIG_") and key not in
                ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")},
             "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
             "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"},
        capture_output=True, text=True, check=True, timeout=15,
    )
    return result.stdout.strip()


@pytest.mark.platforms("posix")
def test_frozen_update_parent_transfers_checkout_custody_to_its_real_child(tmp_path, monkeypatch):
    """The REAL frozen-parent spawn must carry checkout custody into its update child.

    ``_cmd_local_update``'s frozen branch runs under a REAL held UpdateLock against
    disposable Git before/target roots with a temporary HERMES_HOME. The target entry
    is a fixture consumer of the actual writer_claim/UpdateLock modules: it joins the
    inherited writer claim, really acquires the checkout custody its parent holds, and
    a contender that inherited no checkout descriptor stays refused. Green is the
    child's own admission plus that foreign refusal — never merely a clean exit.
    """
    from hermes_cli import main, update_cmd

    repair_root = Path(update_lock.__file__).resolve().parents[1]
    home = tmp_path / "home"
    home.mkdir()
    source_repo = tmp_path / "before-repo"
    (source_repo / "hermes_cli").mkdir(parents=True)
    (source_repo / "installed-marker.txt").write_text("installed state\n", encoding="utf-8")
    _fixture_git(source_repo, "init", "-b", "main")
    _fixture_git(source_repo, "add", ".")
    _fixture_git(source_repo, "commit", "-m", "installed state")
    before = _fixture_git(source_repo, "rev-parse", "HEAD")

    target_root = tmp_path / "checkout"
    target_root.mkdir()
    _fixture_git(target_root, "init", "-b", "main")
    _fixture_git(target_root, "remote", "add", "origin", str(source_repo))
    _fixture_git(target_root, "fetch", "--quiet", "origin", "main")
    _fixture_git(target_root, "checkout", "--quiet", "--detach", before)

    (source_repo / "hermes_cli" / "local_update_entry.py").write_text(
        _FROZEN_ENTRY_SOURCE, encoding="utf-8")
    (source_repo / "hermes_cli" / "_custody_contender.py").write_text(
        _CUSTODY_CONTENDER_SOURCE, encoding="utf-8")
    (source_repo / "version.txt").write_text("frozen custody target\n", encoding="utf-8")
    _fixture_git(source_repo, "add", ".")
    _fixture_git(source_repo, "commit", "-m", "frozen custody target")
    target = _fixture_git(source_repo, "rev-parse", "HEAD")

    report = tmp_path / "frozen-child-report.json"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(target_root))
    monkeypatch.delenv("HERMES_LOCAL_UPDATE_CONTEXT", raising=False)
    monkeypatch.setattr(main, "PROJECT_ROOT", target_root)
    args = SimpleNamespace(source_repo=str(source_repo), target=target,
                           required_extra=[str(report), str(repair_root)])

    lock = update_lock.UpdateLock(path=tmp_path / "frozen-parent-marker", install_root=target_root)
    assert lock.acquire(), lock.holder
    assert update_lock.checkout_lock_held(target_root), "fixture precondition: parent holds custody"
    try:
        try:
            update_cmd._cmd_local_update(args, gateway_mode=False)
        except RuntimeError as exc:
            observed = report.read_text(encoding="utf-8-sig") if report.exists() \
                else "the frozen child wrote no custody report"
            pytest.fail(f"the frozen update child could not join the checkout custody its "
                        f"parent held ({exc}); child report: {observed}")
        outcome = json.loads(report.read_text(encoding="utf-8-sig"))
        assert outcome["joined"] is True, outcome
        assert outcome["contender_acquired"] is False, (
            "a contender that inherited no checkout custody descriptor entered custody; "
            f"child report: {outcome}")
        assert outcome["contender_returncode"] == 0, outcome
        assert outcome["released"] is True, outcome
    finally:
        lock.release()
    assert not update_lock.checkout_lock_held(target_root), "release must leave no orphaned custody"
