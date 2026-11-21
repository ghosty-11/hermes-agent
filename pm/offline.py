"""Per-operation child environment for cache-only package and product builds."""

from collections.abc import Mapping

# Force one canonical spelling of each manager's offline/audit policy.
# Conflicting case twins must not make child policy ambiguous.
_FORCED = frozenset({"npm_config_offline", "pnpm_config_offline",
                     "npm_config_audit", "pnpm_config_audit"})


def offline_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Retain the caller's selected tool paths while disabling child downloads.

    npm and pnpm use separate offline keys. Force both channels and disable
    their audit requests after dropping inherited case variants.
    """
    retained = {key: value for key, value in env.items() if key.lower() not in _FORCED}
    return {**retained, "HERMES_UPDATE_OFFLINE": "1",
            "UV_OFFLINE": "1", "PIP_NO_INDEX": "1",
            "npm_config_offline": "true", "pnpm_config_offline": "true",
            "npm_config_audit": "false", "pnpm_config_audit": "false",
            "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
