"""Filesystem and Git helpers for rollback contract tests."""

import os
import subprocess


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE).decode().strip()


def advance(install, source, target):
    git(install, "fetch", "--no-tags", str(source), target)
    git(install, "checkout", "--detach", target)


def _link_group(members, content, *, mode=0o640, mtime_ns=1_700_000_000_123456789):
    """Build one closed hardlink group sharing content, mode and timestamps."""
    members[0].parent.mkdir(parents=True, exist_ok=True)
    members[0].write_bytes(content)
    for alias in members[1:]:
        alias.parent.mkdir(parents=True, exist_ok=True)
        os.link(members[0], alias)
    members[0].chmod(mode)
    os.utime(members[0], ns=(mtime_ns, mtime_ns))
