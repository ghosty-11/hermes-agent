"""Read-only configuration primitives shared by startup and passive inspection."""
from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger("hermes_cli.config")
_ENV_REF_RE = re.compile(r"\${([^}]+)}")


def cfg_get(cfg: dict | None, *keys: str, default: Any = None) -> Any:
    """Traverse dict keys; only missing keys select the default."""
    if not isinstance(cfg, dict):
        return default
    node: Any = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override over base without replacing dict sections with YAML null."""
    result = base.copy()
    for key, value in override.items():
        over_dict = isinstance(result.get(key), dict)
        if over_dict and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        elif not (over_dict and value is None):
            result[key] = value
    return result


def _env_ref_lookup(name: str) -> str | None:
    """Honor the active profile's secret scope, not another profile's process env.

    The policy lives in ``config_env_refs``: it consults ``agent.secret_scope`` only once something
    loaded it, so this module never imports it (the installer's tail ships no ``agent`` package)."""
    from hermes_cli.config_env_refs import _env_ref_lookup as _scoped_lookup
    return _scoped_lookup(name)


def _is_non_env_secret_ref(ref: str) -> bool:
    return ":" in ref and re.match(r"^[a-z][a-z0-9_-]*:", ref) is not None


def _env_ref_var_name(ref: str) -> str | None:
    ref = ref.strip()
    if ref.startswith("env:"):
        return ref[len("env:"):].strip() or None
    if _is_non_env_secret_ref(ref):
        return None
    return ref


def _env_expand_match(match: re.Match) -> str:
    raw = match.group(0)
    inner = match.group(1).strip()
    name = _env_ref_var_name(inner)
    if name is None:
        if not inner.startswith("env:") and _is_non_env_secret_ref(inner):
            logger.warning(
                "Config ref %r uses source %r which is not resolvable in "
                "config.yaml — external secret sources inject env vars at "
                "startup, so reference the variable as ${env:NAME} instead",
                raw, inner.split(":", 1)[0])
        return raw
    value = _env_ref_lookup(name)
    if value is not None:
        return value
    if inner.startswith("env:"):
        logger.warning(
            "Config ref %r: %s is not set (check ~/.hermes/.env); "
            "keeping the literal placeholder", raw, name)
    return raw


def _expand_env_vars(obj):
    """Expand env references in values, leaving unresolved references verbatim."""
    if isinstance(obj, str):
        return _ENV_REF_RE.sub(_env_expand_match, obj)
    if isinstance(obj, dict):
        return {key: _expand_env_vars(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    return obj
