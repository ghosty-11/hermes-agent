"""Freeze the exact reviewed commit, and own the frozen local update transaction:
the target's entry runs from that snapshot before any of its application code is
imported elsewhere."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def freeze_target(source: Path, target: str, destination: Path) -> Path:
    from hermes_cli.update_local import local_git, verify_closure

    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    local_git(destination, "init", "-q")
    # file:// forces pack transport, not a local clone's hardlinks to mutable objects.
    local_git(destination, "fetch", "--no-tags", "--no-filter", "--no-recurse-submodules",
              source.as_uri(), target)
    verify_closure(destination, target)
    local_git(destination, "checkout", "--detach", target)
    if (local_git(destination, "rev-parse", "HEAD").stdout.strip() != target
            or local_git(destination, "status", "--porcelain=v1", "--untracked-files=all").stdout):
        raise RuntimeError("frozen target does not match the requested commit")
    return destination


def run_frozen_update(install_root: Path, home: Path, source: Path, target: str,
                      required_extras: list[str]) -> None:
    """Run the frozen local update transaction from the executing parent.

    Owner of the snapshot's lifecycle: validate the exact descendant, freeze the
    target commit into a retained temporary, run the snapshot's own entry under the
    owned scope, prove quiescence, and only then release the temporary. The
    executing parent also transports the update tree's custody to the frozen child:
    writer-claim and liveness descriptors plus the checkout lock descriptor, so the
    checkout stays locked by descriptor while the child runs; a child that receives
    no checkout descriptor is refused, never admitted unlocked."""
    from hermes_cli.update_local import prepare_local_source
    from hermes_cli.update_lock import checkout_lock_fds
    from pm.writer_claim import child_spawn
    from pm.process_scope import retained_directory, owned_spawn, require_child_quiescence

    source = Path(source).resolve()
    prepare_local_source(install_root, source, target)
    with retained_directory(prefix="hermes-target-snapshot-") as temporary:
        snapshot = freeze_target(source, target, Path(temporary) / "snapshot")
        command = [sys.executable, "-I", "-S", str(snapshot / "hermes_cli/local_update_entry.py"),
                   str(install_root), str(home), str(snapshot), target, *required_extras]
        environment = dict(os.environ, HERMES_INSTALL_ROOT=str(install_root))
        status = snapshot.parent / "not-quiescent.json"
        environment["HERMES_LOCAL_RETAINED_STATUS"] = str(status)
        with child_spawn(environment) as spawn:
            # The frozen child joins the update tree's writer claim (child_spawn) AND
            # its checkout lock fd (R2), so the checkout stays locked while it runs
            # even if this parent is killed.
            spawn = {**spawn,
                     "pass_fds": (*spawn.get("pass_fds", ()), *checkout_lock_fds(install_root))}
            with owned_spawn(spawn, environment, retained=[snapshot]) as scope:
                proc = scope.spawn(command, cwd=install_root, env=environment)
                result = proc.wait()
                scope.finish()
        require_child_quiescence(status, [snapshot])
        if result:
            raise RuntimeError(f"frozen local update exited {result}")
