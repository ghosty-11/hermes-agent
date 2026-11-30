"""Transaction-scoped configured names from the root-pinned local update bundle."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import time

_MAX_AGE_SECONDS = 3600
_MAX_RECORD_BYTES = 256 << 10
_MAX_INPUT_BYTES = 1 << 20
_FILE_DIGESTS = {"config_sha256": "config.yaml", "legacy_sha256": "gateway.json"}
_OVERRIDES = ("HERMES_MANAGED_DIR", "HERMES_BUNDLED_PLUGINS", "HERMES_ENABLE_PROJECT_PLUGINS")
_HEAD = re.compile(r"[0-9a-f]{40}")
_SHA = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,95}")
_CURRENT: ContextVar[_Names | None] = ContextVar("reviewed_dependency_names", default=None)


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate configured dependency names record key")
        out[key] = value
    return out


def _read_pinned_input(path: Path, expected: str | None) -> bytes | None:
    from hermes_cli.update_extension import read_owned_file

    try:
        listed = path.lstat()
    except FileNotFoundError:
        if expected is None:
            return None
        raise ValueError("a pinned configured dependency input is missing") from None
    if expected is None:
        raise ValueError("a configured dependency input that was absent now exists")
    if listed.st_uid not in (0, os.geteuid()):
        raise ValueError("configured dependency input has an untrusted owner")
    raw, _ = read_owned_file(path, "configured dependency input",
                             owner=listed.st_uid, limit=_MAX_INPUT_BYTES)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("a configured dependency input differs from its reviewed digest")
    return raw


def _literal_plugin_selectors(config: dict) -> None:
    plugins = config.get("plugins")
    if plugins is None:
        return
    if not isinstance(plugins, dict):
        raise ValueError("configured dependency plugin selection is not a mapping")
    for key in ("enabled", "disabled"):
        values = plugins.get(key)
        if values is not None and (not isinstance(values, list) or any(
            not isinstance(value, str) or "$" in value for value in values
        )):
            raise ValueError("configured dependency names require literal plugin selectors")


class _Names:
    def __init__(self, raw: bytes, install_root: Path, baseline: str) -> None:
        if not raw or len(raw) > _MAX_RECORD_BYTES:
            raise ValueError("configured dependency names record exceeds its input bound")
        data = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or set(data) != {"version", "baseline_head", "observed_at", "names", "homes"}:
            raise ValueError("invalid configured dependency names record")
        if type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("unsupported configured dependency names record version")
        if not isinstance(baseline, str) or not _HEAD.fullmatch(baseline) or data["baseline_head"] != baseline:
            raise ValueError("configured dependency names do not match the installed baseline")
        seen = data["observed_at"]
        if type(seen) is not int:
            raise ValueError("invalid configured dependency observation time")
        names, homes = data["names"], data["homes"]
        if (not isinstance(names, list) or any(not isinstance(n, str) or not _NAME.fullmatch(n) for n in names)
                or names != sorted(set(names))):
            raise ValueError("configured dependency names must be sorted and unique")
        if not isinstance(homes, dict) or not homes or any(
            not isinstance(row, dict) or set(row) != set(_FILE_DIGESTS)
            or any(pin is not None and (not isinstance(pin, str) or not _SHA.fullmatch(pin)) for pin in row.values())
            for row in homes.values()
        ):
            raise ValueError("invalid configured dependency home pins")
        self.names = tuple(names)
        self._homes = homes
        self._observed_at = seen
        self._install_root = install_root

    def _verified_inputs(self):
        from pm.extras import declined_extras
        from pm.plugins_state import dependency_homes

        if not 0 <= int(time.time()) - self._observed_at <= _MAX_AGE_SECONDS:
            raise ValueError("configured dependency names observation is stale or in the future")
        if (os.environ.get("HERMES_CONFIG_BACKEND", "file").strip().lower() != "file"
                or any(os.environ.get(key) for key in _OVERRIDES) or os.path.lexists("/etc/hermes")):
            raise ValueError("configured dependency names require unmanaged file configuration and default plugin paths")
        homes = [home.resolve(strict=True) for home in dependency_homes()]
        if len(homes) != len(self._homes) or {str(p) for p in homes} != set(self._homes):
            raise ValueError("configured dependency names do not cover the exact dependency homes")
        declined = declined_extras(self._install_root)
        if any(re.sub(r"[-_.]+", "-", name) in declined for name in self.names):
            raise ValueError("configured dependency names include an explicitly declined extra")
        return [(home, *(_read_pinned_input(home / filename, self._homes[str(home)][key])
                         for key, filename in _FILE_DIGESTS.items())) for home in homes]

    def resolve(self, project_root: Path, selected_paths: tuple[Path, ...]) -> list[str]:
        """Recheck the pinned selector and native declarations without querying secrets."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from hermes_yaml import safe_load
        from pm.extras import extra_supported, passive_importable
        from pm.features import declared_extras
        from pm.platform_requirements import _platform_inventory

        possible: set[str] = set()
        mcp = False
        for home, yaml_data, legacy_data in self._verified_inputs():
            config = safe_load(yaml_data.decode("utf-8-sig")) if yaml_data is not None else None
            config = {} if config is None else config
            legacy = json.loads(legacy_data.decode("utf-8-sig")) if legacy_data is not None else {}
            if not isinstance(config, dict) or not isinstance(legacy, dict):
                raise ValueError("configured dependency input is not a mapping")
            _literal_plugin_selectors(config)
            token = set_hermes_home_override(home)
            try:
                catalog, *_ = _platform_inventory(config, source_root=project_root, selected_paths=selected_paths)
                possible.update(name for requirement in catalog.values() for name in requirement.extras)
            finally:
                reset_hermes_home_override(token)
            mcp |= bool(config.get("mcp_servers") or legacy.get("mcp_servers"))
        if mcp:
            if "mcp" not in self.names:
                raise ValueError("configured dependency names omit required MCP support")
            possible.add("mcp")
        declared = set(declared_extras(project_root))
        probe = functools.partial(passive_importable, search_paths=selected_paths)
        if any(name not in possible or name not in declared or not extra_supported(
            name, strict=True, source_root=project_root, importable=probe
        ) for name in self.names):
            raise ValueError("configured dependency names include an unsupported or unconfigured extra")
        return list(self.names)


@contextmanager
def use_dependency_names(raw: bytes, *, install_root: Path, baseline: str):
    """Bind root-authenticated names for the real local update phases only."""
    from pm.platform_admission import current_platform_admission

    if current_platform_admission() is None:
        raise ValueError("configured dependency names require reviewed platform admission")
    scope = _Names(raw, install_root, baseline)
    scope._verified_inputs()
    token = _CURRENT.set(scope)
    try:
        yield scope.names
    finally:
        _CURRENT.reset(token)


def current_dependency_names() -> _Names | None:
    return _CURRENT.get()
