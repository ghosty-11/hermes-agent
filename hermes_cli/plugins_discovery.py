"""Plugin discovery: directory scanning, entry-point manifests, and the enable/disable gate.

Split out of :mod:`hermes_cli.plugins`. Names that tests patch on the origin
(``get_bundled_plugins_dir``, ``_env_enabled``) are looked up lazily through it.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.metadata
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from hermes_cli.config_primitives import cfg_get
from hermes_cli.plugin_capabilities import VALID_CAPABILITY_IDS
from hermes_cli.plugin_capabilities import parse_declared_capabilities as _parse_declared_capabilities
from hermes_cli.plugins_manifest import (
    PluginManifest, _detect_kind_from_source, manifest_key, _resolve_module_source,
    parse_manifest_file, portable_plugin_manifest,
)
from hermes_cli.plugin_identity import BUNDLED_OWN_DISCOVERY, is_skipped_plugin_dir, keyed_identity, plugin_listed
from hermes_cli.relay_plugin_cutover import LEGACY_RELAY_PLUGIN_KEYS, RELAY_PLUGINS_CONFIG_ENV

logger = logging.getLogger("hermes_cli.plugins")

ENTRY_POINTS_GROUP = "hermes_agent.plugins"
ENTRY_POINT_CAPABILITIES_GROUP = "hermes_agent.plugin_capabilities"

# Set while a caller reads a profile's config WITHOUT wanting that profile's plugins in this process:
# the multiplex preflight loads a PARKED profile's gateway config for the duplicate-credential guard,
# and ``load_gateway_config`` discovers plugins in the scope it runs under. Importing them runs their
# ``register()`` (threads, DB handles) for a profile the operator took out of the host (#123386).
# A contextvar, not an env flag: it must not leak to other threads or outlive the read.
_discovery_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hermes_plugin_discovery_suppressed", default=False)


@contextlib.contextmanager
def suppress_plugin_discovery():
    """``discover_plugins()`` is a no-op inside; the scope's manager stays undiscovered, so the
    first real consumer after the block still loads its plugins."""
    token = _discovery_suppressed.set(True)
    try:
        yield
    finally:
        _discovery_suppressed.reset(token)


def plugin_discovery_suppressed() -> bool:
    return _discovery_suppressed.get()


def _select_entry_point_group(entry_points: Any, group: str) -> list:
    """Return one metadata entry-point group across supported Python APIs."""
    if hasattr(entry_points, "select"):
        return list(entry_points.select(group=group))
    if isinstance(entry_points, dict):
        return list(entry_points.get(group, []))
    return [ep for ep in entry_points if ep.group == group]


class _StrictDistribution(importlib.metadata.PathDistribution):
    """Do not let PathDistribution suppress unreadable selected metadata."""

    def read_text(self, filename):
        from hermes_cli.config_paths import strict_file_present

        path = self._path / filename
        if not strict_file_present(path):
            return None
        with path.open(encoding="utf-8") as stream:
            return stream.read()


def discover_entrypoint_manifests(*, strict: bool = False,
                                  selected_paths: tuple[Path, ...] | None = None) -> list[PluginManifest]:
    """Enumerate entry points from distribution metadata; strict never executes a finder."""
    manifests: list[PluginManifest] = []
    try:
        if strict:
            if selected_paths is None:
                import sys
                selected_paths = tuple(Path(p) if p else Path.cwd() for p in sys.path)
            from hermes_cli.config_paths import strict_directory_present, strict_file_present
            distributions = []
            for root in selected_paths:
                if not strict_directory_present(root):
                    raise RuntimeError(f"uninspectable selected distribution path: {root}")
                with os.scandir(root) as entries:
                    metadata_dirs = sorted(
                        (root / entry.name for entry in entries
                         if entry.name.endswith((".dist-info", ".egg-info"))),
                    )
                for entry in metadata_dirs:
                    if not strict_directory_present(entry):
                        raise RuntimeError(f"uninspectable selected distribution metadata: {entry}")
                    metadata = entry / ("METADATA" if entry.name.endswith(".dist-info") else "PKG-INFO")
                    if not strict_file_present(metadata):
                        raise RuntimeError(f"selected distribution metadata missing: {metadata}")
                    distributions.append(_StrictDistribution(entry))
            group_eps = [ep for dist in distributions for ep in dist.entry_points
                         if ep.group == ENTRY_POINTS_GROUP]
            capability_eps = [ep for dist in distributions for ep in dist.entry_points
                              if ep.group == ENTRY_POINT_CAPABILITIES_GROUP]
        else:
            eps = importlib.metadata.entry_points()
            group_eps = _select_entry_point_group(eps, ENTRY_POINTS_GROUP)
            capability_eps = _select_entry_point_group(eps, ENTRY_POINT_CAPABILITIES_GROUP)
    except Exception as exc:
        if strict:
            raise
        logger.debug("Entry-point scan failed: %s", exc)
        return manifests
    for ep in group_eps:
        try:
            declared = {d.name for d in capability_eps if d.value == ep.value}
            capabilities = [c for c in VALID_CAPABILITY_IDS if f"{ep.name}.{c}" in declared]
            dist = getattr(ep, "dist", None)
            metadata = getattr(dist, "metadata", None)
            manifests.append(PluginManifest(
                name=ep.name, version=str(getattr(dist, "version", "") or ""),
                description=str(metadata.get("Summary", "") or "") if metadata is not None else "",
                source="entrypoint", path=ep.value, key=ep.name,
                kind="standalone" if strict else _classify_entrypoint_value_kind(ep.value),
                capabilities=_parse_declared_capabilities(capabilities, ep.name),
            ))
        except Exception as exc:
            if strict:
                raise
            logger.debug("Entry-point manifest for %r skipped: %s", getattr(ep, "name", "?"), exc)
    return manifests


def _classify_entrypoint_value_kind(value: str) -> str:
    """Classify an entry-point target by import-free source scan (unresolvable -> standalone)."""
    try:
        module_name = str(value).split(":", 1)[0].strip()
        return (_detect_kind_from_source(_resolve_module_source(module_name)) if module_name else None) or "standalone"
    except Exception:
        return "standalone"


def _get_disabled_plugins() -> set:
    """Read ``plugins.disabled`` — a deny-list that wins over ``plugins.enabled``."""
    try:
        from hermes_cli.config import load_config
        disabled = cfg_get(load_config(), "plugins", "disabled", default=[])
        return set(disabled) if isinstance(disabled, list) else set()
    except Exception:
        return set()


def _get_enabled_plugins() -> Optional[set]:
    """Read the ``plugins.enabled`` allow-list (plugins are opt-in). ``None`` = key missing/malformed ("nothing
    enabled yet"; the first ``migrate_config`` run grandfathers installed user plugins); ``set()`` = explicitly
    empty; else the allow-list."""
    try:
        from hermes_cli.config import load_config
        enabled = cfg_get(load_config(), "plugins", "enabled")
        return set(enabled) if isinstance(enabled, list) else None
    except Exception:
        return None


def plugin_tree_signature() -> tuple:
    """What decides which platform plugins the bound home loads: every user platform manifest
    (added, removed, replaced, edited) and the ``plugins.enabled`` / ``plugins.disabled`` lists.
    Stat-cheap, so a long-lived process compares it instead of loading its plugins again."""
    from hermes_cli.config import platform_manifest_stamp
    enabled = _get_enabled_plugins()
    return (platform_manifest_stamp(), None if enabled is None else frozenset(enabled),
            frozenset(_get_disabled_plugins()))


def scan_directory(
    path: Path, source: str, *, skip_names: Optional[set[str]] = None, prefix: str = "", depth: int = 0,
    strict: bool = False,
) -> list[PluginManifest]:
    """Read manifests under *path*: flat ``<root>/<name>/plugin.yaml`` (key ``name``) or category
    ``<root>/<cat>/<name>/plugin.yaml`` (key ``cat/name``; a manifest-less directory recurses one level, depth
    capped at two). *skip_names* ignores top-level names; portable ``plugin.json`` packages are accepted
    alongside YAML manifests."""
    manifests: list[PluginManifest] = []
    if strict:
        from hermes_cli.config_paths import strict_directory_present
        if not strict_directory_present(path):
            return manifests
        children = sorted(path.iterdir())
    else:
        if not path.is_dir():
            return manifests
        try:
            children = sorted(path.iterdir())
        except OSError as exc:
            logger.warning("Skipping unreadable plugin directory %s: %s", path, exc)
            return manifests
    for child in children:
        if is_skipped_plugin_dir(child.name):
            logger.debug("Skipping %s (dunder or foreign-harness manifest dir)", child)
            continue
        # pathlib.Path.is_dir() swallows OSError, but injected Path-likes
        # and test doubles can still raise. Fail closed per child.
        try:
            if strict:
                import stat
                from hermes_cli.config_paths import strict_file_present
                try:
                    directory = stat.S_ISDIR(child.stat().st_mode)
                except FileNotFoundError as exc:
                    raise ValueError(f"listed plugin entry disappeared or has no target: {child}") from exc
                if directory:
                    manifest_file = next((f for f in (child / "plugin.yaml", child / "plugin.yml")
                                          if strict_file_present(f)), None)
                    portable_file = child / "plugin.json"
                    has_portable = strict_file_present(portable_file)
            else:
                directory = child.is_dir()
                if directory:
                    manifest_file = next((f for f in (child / "plugin.yaml", child / "plugin.yml") if f.exists()), None)
                    portable_file = child / "plugin.json"
                    has_portable = portable_file.exists() or portable_file.is_symlink()
            if not directory or (depth == 0 and skip_names and child.name in skip_names):
                continue
        except OSError as exc:
            if strict:
                raise
            # stat() raises (not "False") on an unsearchable directory — Windows ACLs (WinError 5) or a
            # mode-000 dir; one such plugin must not abort discovery for every other plugin (#111804).
            logger.warning("Skipping unreadable plugin directory %s: %s", child, exc)
            continue
        if manifest_file is not None:
            manifest = parse_manifest_file(manifest_file, child, source, prefix, strict=strict)
            if manifest is not None:
                manifests.append(manifest)
            if strict and manifest is None:
                raise ValueError(f"cannot parse plugin manifest: {manifest_file}")
        elif has_portable:
            try:
                manifests.append(portable_plugin_manifest(child, source, prefix))
            except Exception as exc:
                if strict:
                    raise
                logger.warning("Failed to parse %s: %s", portable_file, exc)
        elif depth >= 1:
            logger.debug("Skipping %s (no plugin.yaml, depth cap reached)", child)
        else:
            sub_prefix = f"{prefix}/{child.name}" if prefix else child.name
            manifests.extend(scan_directory(
                child, source, prefix=sub_prefix, depth=depth + 1, **({"strict": True} if strict else {})))
    return manifests


def bundled_plugins_dir(source_root: Path | None = None) -> Path:
    """Resolve bundled content as runtime does, or for an explicit frozen source."""
    if source_root is not None:
        import os
        override = os.getenv("HERMES_BUNDLED_PLUGINS")
        return Path(override) if override else Path(source_root) / "plugins"
    from hermes_cli import plugins as _origin
    return _origin.get_bundled_plugins_dir()


def collect_directory_manifests(
    user_home: Optional[Path] = None, *, strict: bool = False, source_root: Path | None = None,
) -> list[PluginManifest]:
    """Read manifests in runtime precedence order, bound to the requested source tree."""
    from hermes_cli import plugins as _origin  # patched names resolve through the origin
    from utils import env_var_enabled
    manifests: list[PluginManifest] = []

    def _scan(label: str, directory: Path, source: str, skip_names: Optional[set[str]] = None) -> None:
        found = scan_directory(directory, source, skip_names=skip_names, **({"strict": True} if strict else {}))
        logger.debug("  %s: %d manifest(s)", label, len(found))
        manifests.extend(found)

    # The override wins; frozen updates otherwise use their target source.
    repo_plugins = bundled_plugins_dir(source_root)
    logger.debug("Scanning bundled plugins: %s", repo_plugins)
    _scan("bundled (top-level)", repo_plugins, "bundled", set(BUNDLED_OWN_DISCOVERY))
    user_dir = (user_home or get_hermes_home()) / "plugins"
    logger.debug("Scanning user plugins: %s", user_dir)
    _scan("user", user_dir, "user")
    if (env_var_enabled("HERMES_ENABLE_PROJECT_PLUGINS") if strict
            else _origin._env_enabled("HERMES_ENABLE_PROJECT_PLUGINS")):
        project_dir = Path.cwd() / ".hermes" / "plugins"
        logger.debug("Scanning project plugins: %s", project_dir)
        _scan("project", project_dir, "project")
    else:
        logger.debug("Project plugins disabled (set HERMES_ENABLE_PROJECT_PLUGINS=1 to enable)")
    return manifests


def resolve_manifest_winners(manifests: list[PluginManifest]) -> dict[str, PluginManifest]:
    """Later sources win on key collision (project > user > bundled): a same-named copy under
    ``~/.hermes/plugins/<name>`` is the documented way to override a bundled plugin, and is logged. A flat
    user/project manifest that claims a bundled key from a *differently named* directory is an impostor, not
    an override (``impostor_dir/plugin.yaml`` with ``name: kanban``): it is skipped with a warning so
    ``hermes plugins enable kanban`` never activates unrelated code under the bundled name."""
    winners: dict[str, PluginManifest] = {}
    for manifest in manifests:
        key = manifest_key(manifest)
        shadowed = winners.get(key)
        if shadowed is not None and shadowed.source == "bundled" and manifest.source in {"user", "project"}:
            own_dir = Path(manifest.path).name if manifest.path else ""
            bundled_dir = Path(shadowed.path).name if shadowed.path else ""
            if own_dir and bundled_dir and own_dir != bundled_dir:
                logger.warning(
                    "Ignoring %s plugin at %s: its manifest name '%s' is a bundled plugin's key but the "
                    "directory is named '%s'; rename the directory to '%s' to override the bundled plugin",
                    manifest.source, manifest.path, key, own_dir, bundled_dir,
                )
                continue
            logger.info("Plugin '%s' at %s (%s) shadows the bundled copy at %s", key, manifest.path,
                        manifest.source, shadowed.path)
        winners[key] = manifest
    return winners


def shadowed_bundled_manifests(
    manifests: list[PluginManifest], winners: Optional[dict[str, PluginManifest]] = None,
) -> dict[str, tuple[PluginManifest, PluginManifest]]:
    """``{key: (winning user/project copy, bundled copy it overrides)}``; *winners* defaults to
    :func:`resolve_manifest_winners` of *manifests*."""
    bundled: dict[str, PluginManifest] = {}
    for manifest in manifests:
        if manifest.source == "bundled":
            bundled.setdefault(manifest_key(manifest), manifest)
    resolved = resolve_manifest_winners(manifests) if winners is None else winners
    return {key: (winner, bundled[key]) for key, winner in resolved.items()
            if winner.source in {"user", "project"} and key in bundled}


@dataclass(frozen=True)
class ManifestGate:
    """Routing verdict for one winning manifest (see :func:`gate_manifest`)."""

    action: str  # "load" (dependency-ordered pass) | "placeholder" | "load_now" | "defer"
    enabled: bool = False
    error: Optional[str] = None
    log: Optional[tuple] = None  # (level, message, *args)


IN_BOTH_LISTS = "listed in both plugins.enabled and plugins.disabled — disabled wins"


def plugins_in_both_lists() -> list[str]:
    """Keys of the plugins the loader skips because both lists name them, by the loader's own
    config read and name matching (path key, bare leaf, manifest name)."""
    winners = resolve_manifest_winners(collect_directory_manifests())
    disabled, enabled = _get_disabled_plugins(), _get_enabled_plugins()
    return [key for key, manifest in winners.items()
            if gate_manifest(manifest, disabled, enabled, frozenset(winners)).error == IN_BOTH_LISTS]


def gate_manifest(
    manifest: PluginManifest, disabled: set[str], enabled: Optional[set[str]], keys=frozenset(), *,
    strict: bool = False,
) -> ManifestGate:
    """Decide how one winning manifest is handled. Gate order matters: legacy relay refusal, explicit disable,
    category-owned kinds (exclusive / model-provider), bundled auto-loads (backend now, platform deferred),
    then ``plugins.enabled`` opt-in (path-derived key or legacy bare name). *keys* are every winner's registry
    key: a list entry that is another winner's exact key never names this one by its manifest name."""
    lookup_key = manifest_key(manifest)
    # Key, manifest name and a left-core plugin's bundled keys: the one rule every list reader shares.
    names = keyed_identity(lookup_key, manifest.name, keys)

    def _placeholder(error: Optional[str], level: int, message: str, *args, enabled: bool = False) -> ManifestGate:
        return ManifestGate("placeholder", enabled=enabled, error=error, log=(level, message, lookup_key, *args))

    # Relay lifecycle is core-owned; an old plugin copy would compete for its registries.
    if names & LEGACY_RELAY_PLUGIN_KEYS:
        error = (
            "removed — Relay lifecycle is owned by Hermes core; configure a standard user or system Relay "
            f"plugins.toml, or use {RELAY_PLUGINS_CONFIG_ENV} for an explicit user-file override"
        )
        return _placeholder(error, logging.WARNING, "Refusing to load removed Hermes Relay plugin '%s'; %s", error)
    if plugin_listed(names, disabled):
        if plugin_listed(names, enabled):
            # Contradictory config (#131980): the disable wins, but a silent DEBUG skip hides the
            # conflict — the plugin "loads nowhere" while plugins.enabled still lists it. Fail loud.
            return _placeholder(
                IN_BOTH_LISTS,
                logging.WARNING,
                "Plugin '%s' is listed in both plugins.enabled and plugins.disabled; the disable "
                "wins and it will not load — remove it from one of the two lists",
            )
        return _placeholder("disabled via config", logging.DEBUG, "Skipping disabled plugin '%s'")
    # Exclusive plugins (memory providers) have their own activation path; record only.
    if manifest.kind == "exclusive":
        return _placeholder(
            "exclusive plugin — activate via <category>.provider config", logging.DEBUG,
            "Skipping '%s' (exclusive, handled by category discovery)",
        )
    # Model providers load via providers/__init__.py; a second import here would create two ProviderProfile
    # instances and break the bundled-vs-user "last writer wins" override.
    if manifest.kind == "model-provider":
        return _placeholder(
            None, logging.DEBUG, "Skipping '%s' (model-provider, handled by providers/ discovery)", enabled=True)
    if manifest.source == "bundled":
        # Bundled backends auto-load; selection among them is ``<category>.provider`` config.
        if manifest.kind == "backend":
            return ManifestGate("load_now")
        # Bundled platforms register LAZILY: eagerly importing ~20 heavy SDKs added seconds to every `hermes`
        # invocation. A deferred loader keeps every platform available on first use.
        if manifest.kind == "platform":
            return ManifestGate("defer")
    if not plugin_listed(names, enabled):
        return _placeholder(
            f"not enabled in config (run `hermes plugins enable {lookup_key}` to activate)", logging.DEBUG,
            "Skipping '%s' (not in plugins.enabled)",
        )
    if manifest.source != "bundled" and not strict:
        # The catalog kill list is enforced at install; a plugin recalled AFTER it was installed must not keep
        # loading. Offline check (in-tree list + cached live copy), honours an explicit install-time bypass.
        from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
        removed = installed_plugin_removal(manifest.name, manifest.path)
        if removed is not None:
            error = f"removed from the Hermes plugin catalog: {removed.reason or 'no reason recorded'}"
            return _placeholder(error, logging.WARNING, "Refusing to load plugin '%s' — %s; run `hermes plugins remove`",
                                error)
    return ManifestGate("load")
