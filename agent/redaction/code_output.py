"""Mid-line env-assignment redaction for ``execute_code`` stdout/stderr.

``_ENV_DUMP_LINE_RE`` in ``agent/redact.py`` catches whole-line ``NAME=value`` env dumps,
leaving mid-line unspaced uppercase assignments (``WARNING: CLIENT_SECRET=...``) visible
under ``code_file=True``. This module masks those mid-line assignments while preserving
comparisons (``==``), Python identifier/template braces (``{key}``), calls (``fn()``),
and printf/SQL placeholders (``%s``).
"""

from __future__ import annotations

import re
from collections.abc import Callable

_ENV_DUMP_LINE_RE = re.compile(r"^((?:export[ \t]+)?)([A-Z][A-Z0-9_]*)=(\S.*)$", re.MULTILINE)
_REDACTED_LEN_MARKER_RE = re.compile(r"\[REDACTED:[a-z_]+:len=\d+\]")
_PYTHON_BRACE_TEMPLATE_RE = re.compile(
    r"^\{\s*(?:[A-Za-z_][A-Za-z0-9_.]*(?:\[[^\]\r\n]*\])?|\d+)(?:![rsa])?(?::[^}\r\n]*)?\s*\}$"
)
_PYTHON_CALL_RHS_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\([^)\r\n]*\)?$")
_PYTHON_LOWER_CALLEE_RE = re.compile(r"^[a-z_][a-z0-9_.]*$")
_FORMAT_PLACEHOLDER_RE = re.compile(r"^(?:%\([A-Za-z_][A-Za-z0-9_]*\)[#0\- +]*\d*(?:\.\d+)?[a-zA-Z]|%[#0\- +]*\d*(?:\.\d+)?[sdifxXoegcr])$")


def build_midline_env_assign_re(secret_env_names: str) -> re.Pattern[str]:
    """Compile the mid-line unspaced uppercase assignment regex around *secret_env_names*."""
    return re.compile(
        rf"(?<![A-Za-z0-9_])(?P<key>[A-Z0-9_]{{0,50}}{secret_env_names}[A-Z0-9_]{{0,50}})=(?!=)"
        r"(?:"
        r'(?P<open_edq>\\")(?P<val_edq>(?:\\\\\\"|\\\\|\\[^"\\\r\n]|[^"\\\r\n])+)(?P<close_edq>\\")'
        r"|(?P<open_esq>\\')(?P<val_esq>(?:\\\\\\'|\\\\|\\[^'\\\r\n]|[^'\\\r\n])+)(?P<close_esq>\\')"
        r'|(?P<open_dq>")(?P<val_dq>(?:\\[^\r\n]|[^"\\\r\n])+)(?P<close_dq>")'
        r"|(?P<open_sq>')(?P<val_sq>(?:\\[^\r\n]|[^'\\\r\n])+)(?P<close_sq>')"
        r"|(?P<val_braced>\{[^{}\r\n]*\})"
        r"|(?P<val_uq>(?:\\[\"'](?=[A-Za-z0-9_])|[^\s\"'\\,;})])+)"
        r")"
    )


def _extract_value(match: re.Match[str]) -> tuple[str, str, str, str]:
    gd = match.groupdict()
    for tag in ("edq", "esq", "dq", "sq"):
        val = gd.get(f"val_{tag}")
        if val is not None:
            return gd[f"open_{tag}"], val, gd[f"close_{tag}"], tag
    braced = gd.get("val_braced")
    if braced is not None:
        return "", braced, "", "braced"
    return "", gd["val_uq"], "", "uq"


def _is_python_call_rhs(match: re.Match[str], value: str) -> bool:
    """True only for genuine Python call RHS expressions, not passwords containing '('."""
    before = match.string[: match.start()].rstrip(" \t")
    in_kwarg_list = bool(before) and before[-1] in "(,"
    after = match.string[match.end() : match.end() + 1]
    if after == "(":
        return in_kwarg_list or bool(_PYTHON_LOWER_CALLEE_RE.fullmatch(value))
    call_match = _PYTHON_CALL_RHS_RE.fullmatch(value)
    if not call_match:
        return False
    callee = call_match.group(1)
    return in_kwarg_list or bool(_PYTHON_LOWER_CALLEE_RE.fullmatch(callee))


def _mask_env_dump_line(
    match: re.Match[str],
    env_assign_re: re.Pattern[str],
    midline_re: re.Pattern[str],
    mask_env: Callable[[re.Match[str]], str],
    should_redact: Callable[[str, str], bool],
    mask_token: Callable[[str], str],
) -> str:
    prefix, key, value = match.groups()
    quote = value[0] if len(value) > 1 and value[0] in "'\"" and value[-1] == value[0] else ""
    inner = value[1:-1] if quote else value
    if should_redact(key, inner):
        return f"{prefix}{key}={quote}{mask_token(inner)}{quote}"
    # Run mid-line assignment redaction first so quoted multi-word secrets after non-secret
    # prefixes (e.g. `FOO=bar CLIENT_SECRET="first second"`) are masked as one unit.
    partially = redact_midline_env_assignments(match.group(0), midline_re, should_redact, mask_token)
    return env_assign_re.sub(mask_env, partially)


def redact_midline_env_assignments(
    line: str,
    pattern: re.Pattern[str],
    should_redact: Callable[[str, str], bool],
    mask_token: Callable[[str], str],
) -> str:
    """Mask mid-line unspaced uppercase credential assignments in *line*."""
    def _sub(match: re.Match[str]) -> str:
        key = match.group("key")
        open_q, value, close_q, tag = _extract_value(match)
        if _REDACTED_LEN_MARKER_RE.fullmatch(value):
            return match.group(0)
        if tag == "braced" and _PYTHON_BRACE_TEMPLATE_RE.fullmatch(value):
            return match.group(0)
        if tag == "uq":
            # Python call RHS (e.g. ``call(API_KEY=get_api_key())``) and printf/SQL placeholders.
            if _FORMAT_PLACEHOLDER_RE.fullmatch(value) or _is_python_call_rhs(match, value):
                return match.group(0)
        if not should_redact(key, value):
            return match.group(0)
        return f"{key}={open_q}{mask_token(value)}{close_q}"

    return pattern.sub(_sub, line)


def redact_code_output_lines(
    redacted: str,
    env_assign_re: re.Pattern[str],
    midline_re: re.Pattern[str],
    mask_env: Callable[[re.Match[str]], str],
    should_redact: Callable[[str, str], bool],
    mask_token: Callable[[str], str],
) -> str:
    """Apply whole-line env-dump and mid-line unspaced assignment passes to *redacted*."""
    return "".join(
        _ENV_DUMP_LINE_RE.sub(
            lambda m: _mask_env_dump_line(m, env_assign_re, midline_re, mask_env, should_redact, mask_token),
            line,
        )
        if _ENV_DUMP_LINE_RE.match(line)
        else (
            redact_midline_env_assignments(line, midline_re, should_redact, mask_token)
            if "=" in line
            else line
        )
        for line in redacted.splitlines(keepends=True)
    )
