# Source update completion ownership

## Phase seam

The command process owns admission, the update lock and output lifetime, pre-update
inventory, all-agent snapshots, gateway pause, Git selection/stash/restore and
syntax/HEAD guards, and the ZIP download/stage/dirty recheck/release graft/swap.
It imports the completion transport before swapping code. Once the final tree is
selected (including upstream merge), Git, already-current retry and ZIP all send
one versioned JSON request to `update_completion.py` **from that tree**. No cached
application module is evicted or reloaded in the command process.

The request carries canonical source/home, desktop product selection, interactive
and gateway mode, pre-update version, active and sibling snapshot identifiers,
serialized runtime plan, open receipt identity/data and paused-Windows token. It
contains data, never callables or pickles. stdin stays inherited on POSIX for
interactive configuration prompts; on Windows the child runs on its own windowless
console, where no answer can ever arrive, so it is given a closed stdin pipe and
every prompt takes its documented non-interactive path. Gateway mode retains its
non-interactive behavior. Child output stays visible and is mirrored by the
parent's update output stream.

On ordinary Linux updates, the parent attempts the `libatomic` prerequisite before
detaching completion, while its controlling terminal is available. Offline local
updates skip this acquisition path.

## New-code owner

A stdlib-only entrypoint starts using the available Python with `-I -S`, so no
old site-packages or executable `.pth` files initialize. A private bytecode-cache
prefix fences stale cache files before any new-checkout imports. Its explicit
import path points at the new checkout. It calls the new PM interface to prepare the
recorded dependency union, then starts the selected Python with the new activation
environment. That interpreter also starts with site initialization disabled,
then the runtime owner leases and activates its selected generation before any
application imports. Only that interpreter imports application completion code. The same
receipt/correlation identity crosses this preparation boundary (including PM
results). Selected-Python completion owns launcher publication, builders, cache
invalidation, all-agent configuration/state/skills maintenance, process scans,
fleet restart, Windows resume, dashboard deduplication and verification.

Before the first dependency workspace snapshot, the bootstrap settles checkout
bytecode through the standard-library-only `main_web_build` helpers. After treeless
conversion, it reads the recorded checkout fingerprint, clears stale bytecode,
prunes empty directories dropped by the selected commit, and records its
fingerprint on a best-effort basis.
Otherwise a bytecode-only package directory can enter the workspace as an empty
directory and disappear from the checkout during completion, breaking strict
editable-import certification. The post-completion sweep remains a backstop.
A propagated settling error stops dependency preparation through the existing
failure envelope.

Local-source completion carries `offline: true` in the correlated request through
both interpreters. PM installs required pinned tools from verified archive cache
entries only; missing entries refuse before a mirror request. Python resolution
uses uv's offline mode. Before changing the installed checkout, preflight uses
target-pinned tools to prepare frontend workspaces in the retained frozen target.
Explicit offline preparation may install locked dependencies from local inputs
or a warmed pnpm store; a missing input refuses before application. Automatic
offline preparation remains receipt-reuse-only. Read-only admission validates
that prepared target, while the installed tree still defines mutation roots and
enabled-Webapp compatibility checks. Completion performs explicit cache-only
preparation in the updated checkout. Configured extras
and local memory providers are required. Config migration and cron/model recovery
checks must complete across all profile homes, or offline completion refuses.
The offline tail records release-history fetch and optional new default-tool
acquisition as not attempted; remote memory-provider profile syncs left core with
their providers and are not attempted in any mode.

An update-extension bundle can pin `platform-admission.json` for
strict local dependency inspection. Version 1 maps each canonical
dependency home to its complete set of reviewed custom plugin winners.
Each winner binds the canonical directory path, artifact tree digest,
and the bundled platforms it replaces. An empty replacement list is
an explicit reviewed assertion, not a result inferred from the plugin
manifest. The review must cover the plugin's runtime import closure
as well as the files whose identity the updater checks.
A named profile may link to a shared plugin directory only if the
link resolves to the exact reviewed path. Every artifact member must
have the same owner (the service user or root). Links inside the
artifact tree refuse. The checks do not make the plugin immutable
after inspection.

The native preflight and selected-interpreter completion recheck the
protected member and the current scope. Unknown origins, missing or
changed winners, and duplicate or unavailable replacements refuse.
Replacements use the pinned bundled declarations. The record grants
no plugin capabilities and does not supply configured dependency
names or authorize secret source loading. Without the pinned member,
selected custom plugins still make strict platform inspection refuse.

For a credential-masked local update, the same bundle can pin
`configured-dependency-names.json` alongside `platform-admission.json`.
Version 1 binds the sorted configured extra names to the installed
baseline, the exact dependency homes, and each home's `config.yaml`
and `gateway.json` file digests (or their absence). The caller's
payload and manual `--required-extra` arguments do not supply this
authority. The issuer must obtain the names from current owner-side
inspection; an observation expires after one hour.

Staging, dependency preparation, and selected-interpreter completion
verify the protected record against this transaction. After capture and
before the checkout moves, an isolated Python process runs the frozen
target's admission code to check the capsule baseline and staged names
without application packages. If it refuses, the checkout stays
unchanged and no pending-transaction marker is written. The capsule
remains captured and the update receipt records its path.
Dependency preparation repeats the check before changing dependency state.
The handoff accepts literal file-based selectors without managed configuration
or plugin-path overrides. It rechecks the plugin winners, required
declarations, explicit declines, host compatibility, and passive
availability in the selected interpreter. It never opens dotenv or
calls a credential provider. If the bundle pins neither a names member nor a
late issuer intent, strict dependency inspection keeps its existing behavior.

A Linux paired update can pin `late-issuer-intent.json` instead of a names
member. The protected activation controller reserves a private issuer slot
before starting the owner worker. After capture and preimage verification,
the worker requests the observation over that slot's Unix socket and passes
duplicates of its existing writer and checkout locks. The issuer verifies
kernel peer identity, activation group, exact locks, descriptor and capture
before invoking the approved owner projection. It publishes one immutable
Root-owned receipt. The worker does not provide an observation timestamp,
receipt pathname or alternate credential source.

The worker stages dependencies against that receipt, rechecks preimages and
requires the intent's remaining freshness reserve before checkout. The
receipt digest travels with the captured extension context. The isolated
pre-apply reader, dependency preparation and completion each verify the
receipt and capture again. An unavailable or failed issuer never falls back
to legacy names discovery. Its reservation is not reusable; the captured
rollback capsule remains available.

Offline staging validates every selected plugin's manifest. Only
plugins that install packages into the shared environment join the
dependency workspace; standalone plugins without packages stay out.

Completion publishes the verified private tool closure into the writable store.
It reuses entries that already match the target pin and digest without replacing
their bytes, timestamps or other metadata. Those resources remain part of the
rollback preimage. Build and preflight staging still produce independent copies.

Source builds request pnpm's `clone-or-copy` import method to keep mutable
dependency products independent from the excluded pnpm cache's file inodes.
Capsule capture and sealing still refuse incomplete hardlink groups; source
products receive no exception to that rule.

The existing per-kind restart and abort-recovery algorithms remain; transient
supervisor/process failures are real even without mixed-generation imports. Only
the purge/reload workaround and independent retry/ZIP tail compositions disappear.
Gateway exit status is written before a restart can terminate the updater's cgroup.
Verification publishes the final receipt.

The finalizer's shared-metrics publication is a post-seal producer: it parks
`telemetry/shared_metrics/pending_updates/<update_id>.json`, or writes the
`telemetry/shared_metrics/recorded_updates/<update_id>` latch, under each profile home
after the rollback capsule seals. Explicit rollback classifies exactly those two
producer shapes: restore deletes records that appeared after capture, restores
captured ones to their preimage bytes, and removes directories the producers created.
Removing a parked receipt prevents its later publication; rollback does not retract
metrics already recorded. Foreign names, foreign parents, links, directories and
shared-metrics database (`metrics.sqlite3`, `outbox`) changes remain drift.
If publication changes the database after sealing, rollback refuses even after its
writer exits. The refusal restores nothing rather than discarding unrelated telemetry.

## Rollback capsule hardlink groups

The rollback capsule records one closed hardlink group when every alias of one
mutable regular-file inode lies inside a single admitted coverage owner and the
observed alias count equals the inode link count. Each member keeps `kind=file`
and its own numbered content and attribute artifacts; the manifest adds a
`hardlink_group` key holding the canonical root-relative member path, identical
on every member. New captures write manifest version 6. Versions 4 and 5 stay
readable through the complete arm, seal and restore lifecycle with their original
ownership rules, and version stays constant across those phases. A `hardlink_group`
marker inside version 4 data refuses before any restoration: a pre-group reader
ignores unknown keys and could restore a split sealed postimage as independent copies, then report
success without the captured alias relationship.

Groups whose aliases reach outside the covered image, span two independently
restored owners, hide an alias in an excluded path, include a SQLite database,
or contain independently regenerated data refuse before publication or restore.
Config good copies, pending metric receipts, metric latches and bootstrap state
may change after sealing; coupling them to another file would invalidate an
otherwise permitted producer action. The inode link count is the closure oracle,
and independent restore and selection-publication ordering cannot preserve one
shared mutable inode across owners. Group topology is a drift sentinel: preimage and
sealed-postimage comparisons compare group identity, and capture rechecks every
member's device, inode, link count and data and metadata sentinels after
scanning, so link replacement, addition or removal during capture refuses.

Restore recreates directories and the canonical member first through a staged
copy and atomic replace, applies the shared owner, group, mode, timestamps and
attributes to that fresh inode, and then creates every alias through a staged
hardlink and atomic replace. A failed link refuses without copying a member into
place or rewriting a live postimage inode, and the reconstructed group is
re-imaged before success. Capture probes links from the canonical parent into
every member's parent. Exclusive private probe directories protect existing files,
and cleanup restores directory metadata.

## Rollback directory-to-link transitions

Archive-parent validation walks from the coverage root toward each destination.
A link ends that walk only when the same record captures its path as a preimage
directory and a sealed postimage link. Depth-first restoration replaces that
link with the captured directory before restoring descendants; paths through
the link target are not restoration destinations. Unrecorded link ancestors
still refuse, and the complete sealed-postimage drift check remains required.

## Test environments and capsule version 6

PM test environments are generated resources under
`installs/<16-hex-install-key>/test-environment`. Version 6 inventories every real
`gen-<32-hex>` directory in those namespaces, including unselected and interrupted
builds. Selected generations still require a valid selection and environment.
Redirected namespaces and generation directories refuse capture.

Home and state records carry a typed `testenv_namespaces` field. Capture derives
its scopes from the installation and captured homes and verifies them before
publication. The frozen scopes distinguish generated children and `active.json`
from ordinary files; they do not change whole-subtree `excluded` semantics.
Namespace directories, `.install.lock` and unknown user files retain their
mutable-image ownership. Mutable files linked across that boundary still refuse.

Each existing generation is copied into independent capsule objects. A live
generation is never replaced during restore; a collected generation is recreated
with its captured bytes and metadata on independent file inodes. Incidental
hardlinks to the uv cache are not reconstructed, and the cache stays outside
rollback ownership. Storage therefore includes the full size of every captured
generation, not just the selected environment or unique cache bytes.

The scopes cover install keys and generations created after capture. Those new
generations remain retained; captured selection records restore their preimages,
and selection pointers first published during the update are removed. Ordinary
mutable data beside the generations follows the normal rollback contract.

Use a version-6-capable reader for these capsules. Older readers reject the format
before restoration. Versions 4 and 5 do not gain these namespace rules: their
test-environment bytes remain governed by the ownership recorded at capture.

## Native installation bookkeeping

The validated install-state root's `locks/` and `leases/` namespaces hold native
mutexes and generation leases. They remain outside sealed data, like their
earlier in-place locations. Collection and lease release may change them after
sealing; restoring process records would revive stale ownership. Other state
files and application backups remain protected by the normal drift checks.

## SQLite restore authority

Guarded SQLite restoration reserves the operation's real runtime homes, supplied
explicitly as `maintenance_homes`: the capsule's validated homes, the restoring
home, or an import's invoking home and affected `profiles/<name>` homes.
Import discovers those homes with the same archive-path normalization used for
publication, including backslash separators. It also reserves canonical profile
homes containing the resolved destinations, including symlinked homes and profile
directories. Each member's resolved destination is bound before reservation;
retargeting it before publication produces an error without writing that member.
A database's containing directory does not establish runtime ownership.
Nested snapshot, cron and memory databases are data inside those homes.
Reserving their directories creates `gateway.lock` files beside user data;
six such snapshot locks caused strict restored-home verification to fail in a
local-update rollback rehearsal.

Restoration preserves SQLite page-copy integrity checks, epoch floors, holder
detection and database inodes. An empty authority collection raises `ValueError`
before any reservation or destination mutation. External import members retain
their separate publication route.

Physical SQLite administration selects the SQLite provider explicitly. It does
not read the current home's configuration during byte-exact recovery, so restoring
an invalid configuration cannot create additional corruption-backup files.

## Interrupted local completion

Local completion keeps its receipt open until the parent proves quiescence and
seals the rollback capsule. A retained-input marker prevents sealing even when
its path list is empty. An interrupt preserves that evidence instead of
finalizing the receipt inside the child.
The public exit-130 exception carries the complete retained-input set across
command boundaries.

If every writer has stopped, the parent seals the capsule before finalizing the
receipt as `interrupted` with exit code 130. Retained writers keep the capsule
unsealed and its inputs available for recovery.

## Frozen local update custody transport

The frozen-target local update runs its entry from a frozen snapshot in a real
child process. The invariant: the executing update parent provides that child
with writer-claim and liveness custody AND the checkout lock descriptor, in the
same spawn arguments ahead of the owned-scope spawn. Custody is held by
descriptor, so the checkout stays kernel-locked while the child runs and after
the parent's death, and a contender that inherits no checkout descriptor stays
refused for as long as the update tree runs. A child that receives no checkout
descriptor cannot take the custody itself: it is refused, never admitted
unlocked.
The same executing parent owns the snapshot's lifecycle: it freezes the target
commit into a retained temporary and keeps that input retained until the child
proves quiescence.

The transport is provided by the executing parent, so target code cannot
retrofit a caller that is already running or not yet repaired. An unchanged
installed caller keeps refusing its frozen child with the checkout unchanged;
obtaining a repaired executing parent requires an explicit reviewed bootstrap,
and merely retrying the update under the unchanged caller repeats the refusal
instead of installing the fix.

Mocked-apply command tests own temporary install roots instead of the real
checkout, so the real checkout never becomes a mocked update target. Native
PM domain derivation stays unchanged: a spawned worker independently
rederives its writer-claim domains from its install root and refuses a
custody claim whose inherited domains differ from that derivation, which
keeps parent and worker claims identical.

## Local transaction extensions

`--update-extension-context` supplies a caller-owned mode-0600 JSON context.
Its descriptor and complete code bundle remain Root-owned, non-writable by other
identities and digest-pinned to the exact installation, home and target commit.
Pinned package initializers execute under their package names; imports cannot
substitute unpinned sibling files.

`validate_update` runs before backup, capsule capture or checkout mutation and
returns the opaque payload that completion receives. `complete_update` runs after
native completion and before sealing. Both callbacks must return a JSON object;
exiting the interpreter does not satisfy that contract. A completion failure keeps
its actual effects, seals only after writer quiescence and returns a nonzero result.
Explicit acknowledged rollback remains separate. The ordinary updater's follow-up
semantics do not convert strict local failures into success.

## Ordinary updates after the commit point

For ordinary updates, once the tree has moved, `hermes update` exits 0 unless the code itself was rolled back.
Every completion step is independent: a failed launcher publish, product build (each of
TUI/web/desktop is attempted even when another failed), config migration,
bytecode sweep, gateway restart/verification, Windows resume or retired-channel adoption
prints a `⚠` line and is appended to the receipt's `followups` as `{step, reason}` while the
receipt's `outcome` stays `"success"`. The step's own obligation stays armed:
`source-completion-pending` for the tail (launchers, build, maintenance, config migration),
the host fleet-restart obligation for gateways (the CLI startup warning keeps naming it; an
owed restart records the pre-update gateways on the obligation, so a gateway that died at boot
stays owed until it serves the checkout instead of being settled by the gateway-less discharge),
the unstamped bytecode fingerprint for the sweep. The sweep also removes each directory left empty by
files the new commit dropped (diffed against the commit the fingerprint recorded): git keeps a
dropped package's directory while `__pycache__` is in it, and once that is cleared the empty
directory imports as an empty namespace package that hides the package's new location. Only empty
directories go; one that still holds any file is kept. The launch-time sweep does the same after a
manual pull. The next launch or `hermes update` —
including the "Already up to date" path, which runs the same completion — retries it. A host
stamped "restarted" for this commit whose fleet is still off the checkout restarts again
instead of dead-ending. Exit 2 (refused / concurrent) and exit 1 (nothing committed, or
rolled back) keep their meaning.

Agent sync is best-effort: `_sync_profiles_after_update` prints a per-agent error and
carries on, so that error is not owed. Only a sync that escapes the step (for example with
`SystemExit`) becomes a `profile_sync` follow-up and keeps `source-completion-pending` armed.

A Windows gateway resume is attempted once after the commit point: by the completion child, or
by the parent when dependencies are owed. Its failure is the `windows_resume` follow-up. The
command's own exit path and its atexit net do not run it again, and a resume they still owe
(the child never answered) is reported the same way instead of raising. The historical takeover
completion (`update_finish`) also records the failure as a follow-up and keeps its exit status.

The receipt is durable while the run is open: `begin_update_receipt` writes it as
`outcome: "running"` to the run's own archive file, `latest-update.json` and `latest.json`, and each stage
boundary refreshes it, so a killed update leaves its own record. The next update marks a
`running` record whose processes are gone `interrupted` (naming its last stage) and reports
it. Receipts and the `update.log` tee resolve to the root home
(`hermes_constants.get_default_hermes_root()`), never a sticky agent's; so do their readers
(`hermes logs update`, the debug bundle, the dashboard's update status, pm's sync receipts).

Ordinary completion bootstrap preparation (checkout settling,
`ensure_tools_for_sync`, `pm.sync_venv`) also runs after the tree moved: its failure
is a `dependencies` follow-up ("dependencies not installed
yet — the next launch retries"), exit 0, with the tail obligation armed; a prepared child that
dies without a result is a `completion` follow-up. The failure is also recorded against the
tree's dependency inputs, as a launch's failed sync is (`venv_sync.record_failed_sync`): a failed
sync commits nothing, so the previous dependency generation stays selected, and the gateways the
update paused restart on it instead of waiting for a later launch whose retry may fail the same
way (`update_pause_record._deps_hold_resume`); the resume says they run on the previous
dependencies, and to run `hermes update` again and then `hermes gateway restart`. A gateway the
update resumes this way boots on that generation without syncing again under the update's claim
(`venv_sync.prepare_launch`). The record also counts toward the launch retry budget
(`completion_retry_state`): the next launch still retries at once, and one more failed sync or tail
starts the backoff. Nothing restarts
them when a later sync succeeds: the fleet restart's skip compares code commits only
(`update_cmd_fleet._fleet_restart_skip_reason`), and a launch that finishes the sync restarts no
gateway. A Ctrl-C after the commit point closes the run as `interrupted` (exit 130, never
`failed`) and says the new code is in place with its remaining steps owed.

Two more post-commit channels follow the same rule. The gateway `/update` marker
(`.update_exit_code`) keeps the committed result when a gateway restart fails (systemd unit,
abort recovery or Windows service resume): the restart debt is the `gateway_restart` follow-up,
the host obligation and the `⚠` lines in the forwarded output, never a "failed" notice. A receipt
store that refuses the terminal write prints `⚠ Update receipt not written` and the completion
child answers its parent with the correlated terminal record it finalized in memory, so the exit
status stays 0; only a user action (local changes left in the stash) still exits 1.

## Parent lifecycle and failures

The parent waits and propagates the child's exact nonzero result (a signal is
mapped to shell-style 128+signal). Ordinary post-commit step failures remain follow-ups;
strict local completion failures propagate nonzero. A child cannot succeed by merely exiting zero:
a terminal response with the matching receipt identity is required. The response
returns the mutated Windows token so the parent's registered emergency resume does
not repeat completed work. Normal parent completion performs no maintenance.

The parent retains its original receipt until acknowledged child finalization;
missing/failed child output leaves it available to the existing command-boundary
failure finalizer. The stdlib bootstrap returns correlated PM failure data even
when application imports are unavailable, and normalizes negative signal exits
at each process boundary. POSIX completion owns a new session/process group;
cancellation kills that group before releasing the lock (Windows uses the retained
child's `taskkill /T` tree). The parent records the pending fleet obligation before
starting the completion process, including when preparation cannot begin. The parent's emergency Windows resume remains a last-resort
lifecycle obligation when the child cannot execute or is killed. A failed child
never clears the pending fleet obligation. No automatic code rollback after
maintenance has begun (SQLite snapshots remain file-loss recovery, not rollback).

### Damaged recovery code

Launch-time checkout repair requires both the checkout lock and the child-custody
runner to be importable. If either module is torn, launch stops with
`Cannot safely repair` and retains the interrupted-update marker instead of
writing without exclusion. An updater that already imported healthy code can
still hold and write the checkout even when its on-disk modules are damaged.
Wait for any running update to finish.

The repair code lives in the tree a killed move tears (`hermes_bootstrap.py`,
`hermes_cli/__init__.py`, `_early_recovery.py`, `update_lock.py`,
`update_custody.py`). Before git writes, every tree move publishes those
recovery/lock/custody modules, as committed at the move's starting commit, to
`<git dir>/hermes-update-recovery/<pre>/`, outside the working tree and keyed
to the marker's `pre` (a full commit id, nothing else), with a `MANIFEST` of
each file's blob id; files and directory are fsynced before the rename. When
the checkout's own import fails while the marker exists, the minted launcher
(`.hermes/bin/hermes`) runs that published copy only if every file hashes to
its manifest id. A missing, torn or foreign copy (or none, from an older
updater) is rebuilt first from git's objects at `pre` (`--no-replace-objects`,
the recorded git or an absolute `PATH` entry, never the current directory) and
verified the same way. Then: stdlib plus the copy only, the same restore claim
and checkout lock (a live writer gets `Not repairing the checkout now` and exit
1, no traceback), then a relaunch from the restored tree. Limits: other entry
points (`python -m hermes_cli.main`, the `hermes-agent` hook) have no such
fallback; a launcher minted before this fallback existed has none, so a kill
during the first update onto this code (run under the old launcher) is not
covered; a `pre` whose tree lacks the checkout lock or custody runner is not
used.

### Behaviour changes on the git path

Intended differences from the pre-transactional updater, for release notes:

- The Windows ZIP fallback runs only from an untouched checkout. Once git has
  stashed, switched or half-moved the tree, the ZIP overlay (which replaces
  every top-level entry) would bury that state, so the run fails with the git
  error instead.
- The commit point arms the completion tail, the fleet restart and the marker
  before git writes. If any of them cannot be made durable, the update stops with
  the checkout unchanged: moving without them is the "tail never runs" state.
- Startup files (the launcher and `hermes_bootstrap` import closure) are
  compiled at the target commit before the move, by an interpreter the target's
  `requires-python` admits (`uv python find`, then `python3.N`). With none
  installed the refusal names the Python to install. The preflight is one
  `git cat-file --batch`. The target names its startup files in
  `pyproject.toml` (`[tool.hermes] update-startup-files`), so a commit that
  moves one is judged by its new path, and a listed file the target lacks
  refuses the update. A target without that list is judged by the running
  updater's `_UPDATE_CRITICAL_FILES`, absent files skipped (older releases).
- Every move names the resolved commit id, not a ref, and its marker is dropped
  only once HEAD is that commit. A branch that moves during the switch is
  reported as a failed switch. The restart is owed for the HEAD the switch
  actually landed on.
- The fork's upstream fast-forward is judged the same way before it moves. A
  broken upstream commit rolls the whole update back.
- A recovery marker whose target commit is gone (gc, re-clone) is retired only
  over a clean tracked tree at `pre`. Until then each launch warns.

## Historical surface

All names frozen from the complete reachable shipped updater history stay
resolvable. Historical dependency hooks retain the stdlib-only takeover bridge:
the old parent waits, carries receipt/recovery state and never resumes a retired
installer. Newly retired preparation and module-reload hooks explicitly marked
incomplete stop nonzero and request `hermes update` again; they cannot manufacture
a missing completion request. Current Git/current/ZIP callers use only the
canonical completion transport, not the historical takeover entrypoint.
Unfrozen branch-only retry compositions are deleted, not shimmed. ACP convenience
publication uses the launcher owner's `expose_cli`; the historical ACP entry is
only an adapter, never a second writer. The frozen set is never trimmed or replaced
with tag-only coverage. New current-path imports are unioned with that history.

## Verification

Use isolated homes, disposable Git repositories and fake dependency/build/service
adapters only. Exercise an old process with cached incompatible modules across a
real Git transition to new code, selected-Python execution, receipt identity and
snapshot transfer, nonzero/abrupt child exit, lock release and Windows-token
return. Focused existing tests cover dirty ZIP checks/grafts, snapshots, fleet
reconciliation, supervisor timing and historical imports. Native service restart
and Windows/macOS acceptance remain separate required lanes; no live user service
or user state is touched by this implementation's test runs.

The configured-features upgrade regression uses a real installed checkout, imports
a bundled plugin to leave bytecode, and updates to a release that drops that plugin
and forces a dependency generation. It verifies the selected generation's strict
import certification and the configured messaging and Model Context Protocol (MCP)
features after the update.

## Crash-cell matrix

Each cell kills a real `hermes update` (or the Desktop hand-off script) at one point
of the update, then asserts what the user is owed: the next `hermes` launch is
runnable, right after that launch the checkout is exactly the pre-update commit or
the target (HEAD plus every tracked byte: `git status` clean and `git diff --quiet
HEAD`; each target edits modules every launch imports), and nothing the dead update
left (a git lock, `.hermes-update-in-progress`) blocks the next update.
A cell whose fix is an open PR wraps only its final assertions in
`known_failure` (`tests/e2e/core/_pending_fixes.py`), after every other assertion of
the cell: it XFAILs on exactly that gap's message, fails on anything else, and passes
once the fix lands, whichever merges first. An acceptance run of an integrated batch
refuses that allowance: `HERMES_E2E_STRICT_ACCEPTANCE=<owner>` (the `strict_acceptance`
dispatch input of `ci.yaml` and `windows-install-update-e2e.yml`, e.g.
`gh workflow run windows-install-update-e2e.yml --ref <branch> -f strict_acceptance=upd-txn`)
turns every gap whose reason starts with `<owner>:` into a failure (`1`: every gap). Kill points are observed states (a git child in the process tree by its argv, git held
inside its checkout by a filter with `index.lock` present, HEAD read from the ref files, the hand-off's update child plus its marker), never sleeps.

| Cell | Kill point | Test | Fixing lane |
|---|---|---|---|
| Windows `mid_fetch` | `taskkill /T /F` while the update's `git fetch` child runs | `tests/e2e/core/windows_update/test_crash_cells.py::test_update_killed_mid_fetch_leaves_a_runnable_install` | green |
| Windows `mid_git` | `taskkill /T /F` inside the fast-forward's checkout: a smudge filter the harness sets in the install's `.git/config` + `.git/info/attributes` holds `git merge` while it writes `hermes_constants.py` (index.lock held, two files already at the target, that one unlinked) | `tests/e2e/core/windows_update/test_crash_cells.py::test_update_killed_mid_git_leaves_a_runnable_install` | #132361 (stale `.git/index.lock`; launch-time interrupted-pull repair ran a bare `git` a machine with only the installer's Git does not have).; the launcher imported `hermes_constants` before `hermes_bootstrap` ran the repair, so the unlinked module killed every launch first: launchers now reach the repair before any other checkout module. Runs last in the journey |
| Windows `tree_moved` | right after the checkout reached the target, before the update finished | `tests/e2e/core/windows_update/test_crash_cells.py::test_update_killed_after_the_tree_moved_leaves_a_runnable_install` | green on main |
| Windows `desktop_handoff` | `scripts/desktop-update/windows.ps1` and its whole tree while its `hermes update` child runs | `tests/e2e/core/windows_update/test_crash_cells.py::test_desktop_handoff_killed_mid_run_leaves_a_runnable_install` | green on main |
| Windows `orphaned_update` | only `windows.ps1` (no `/T`); its `hermes update` keeps running and must finish with the marker LIVE until it exits, then gone | `tests/e2e/core/windows_update/test_crash_cells.py::test_desktop_handoff_script_killed_alone_keeps_the_marker_live_until_its_update_ends` | #132354 + #132365 (line-4 delegate) |
| POSIX commit points | per lane | `tests/e2e/core/upgrade/<area>/test_hostile_<lane>.py` | the lane that owns the file |

The Windows cells run in the Windows install + update E2E
(`.github/workflows/windows-install-update-e2e.yml`) as three journeys, one install and
one runner each (`cli_kills`, `handoff_kills`, `git_hold_kills`); push a
`wine2e-install/**` branch to run them on demand. Both real-update suites are required on a pull
request whenever the change classifier's `e2e_upgrade` lane fires (any file on
the update path: `scripts/ci/classify_changes.py`), and the Desktop update suite
whenever `e2e_desktop_update` fires; they are skipped, and count as passing,
otherwise. The update path is derived, not remembered:
`tests/ci/test_update_ci_routing.py` reads every module the update entry points
import (and every build script they run) and fails until each is routed or is a
declared shared hub, and it replays the real classifier's output through the real
workflow files so a set lane always reaches its job. Related: [macOS bundle updates](macos-bundle-updates.md).
