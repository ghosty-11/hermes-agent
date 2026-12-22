"""Stdlib-only PII redaction rules (IBAN, Romanian identifiers/addresses/entities, phone, email).

Self-contained structured PII ruleset and false-positive guards so
Hermes's native sinks scrub all eight PII classes consistently with the composed harness sinks.
"""

from __future__ import annotations

import datetime
import re
from bisect import bisect_right
from typing import Callable

PLACEHOLDER_TEMPLATE = "[REDACTED:{kind}:len={length}]"

_KNOWN_PLACEHOLDER_KINDS = (
    "pem_private_key",
    "github_fine",
    "github_classic",
    "openai_sk",
    "google_api",
    "aws_access_key",
    "slack_token",
    "discord_bot_token",
    "bearer_token",
    "auth_header",
    "secret_flag",
    "secret_assignment",
    "url_credentials",
    "iban",
    "ro_cui",
    "ro_regcom",
    "ro_cnp",
    "phone",
    "email",
    "ro_address",
    "ro_entity",
)
_PLACEHOLDER_SPAN_RE = re.compile(
    rf"\[REDACTED:(?:{'|'.join(sorted(_KNOWN_PLACEHOLDER_KINDS, key=len, reverse=True))})"
    r":len=(?:0|[1-9]\d{0,8})\]"
)
_ALREADY_REDACTED_VAL_RE = re.compile(r"\[REDACTED:[a-z_]+:len=\d+\][)\]>]*")

_IBAN_EU_LENGTHS: dict[str, int] = {
    "RO": 24,
    "DE": 22,
    "FR": 27,
    "NL": 18,
    "BE": 16,
    "ES": 24,
    "IT": 27,
    "PL": 28,
    "AT": 20,
    "IE": 22,
    "PT": 25,
    "BG": 22,
    "HU": 28,
    "CZ": 24,
    "SK": 24,
    "SE": 24,
    "DK": 18,
    "FI": 18,
    "GB": 22,
}
_RO_CUI_WEIGHTS = (7, 5, 3, 2, 1, 7, 5, 3, 2)
_RO_CNP_WEIGHTS = (2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9)
_RO_CNP_COUNTIES = frozenset(set(range(1, 47)) | {51, 52, 70})
_URL_AUTHORITY_PREFIX_RE = re.compile(
    r"(?i)(?:https?|wss?|git|ssh|ftps?|sftp|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?)://"
    r"(?:[^\s/?#@\"'<>(),;\[\]{}|]*:)?$"
)
_EMAIL_ASSET_EXTENSIONS = frozenset(
    {
        "png",
        "jpg",
        "jpeg",
        "webp",
        "svg",
        "gif",
        "woff",
        "woff2",
        "ttf",
        "otf",
        "ico",
        "css",
        "js",
        "json",
        "yaml",
        "yml",
        "txt",
        "service",
        "timer",
        "socket",
        "mount",
        "slice",
        "scope",
    }
)
_RO_ENTITY_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "romanian",
        "in",
        "for",
        "with",
        "of",
        "and",
        "or",
        "if",
        "else",
        "check",
        "see",
    }
)

_RO_STREET_PREFIX = (
    r"(?:str\.|strada|b-dul|bulevardul|bd\.|calea|[șşs]oseaua|[șşs]os\.|aleea"
    r"|p-[țţt]a|pia[țţt]a|intr\.|intrarea)"
)
_RO_STREET_PREFIX_GUARD = rf"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?i:{_RO_STREET_PREFIX})[ \t]"
_RO_POSTAL_ANCHOR = (
    r"(?:cod[ \t]{1,16}+po[șşs]tal(?:[ \t]{0,16}+[:=][ \t]{0,16}+|[ \t]{1,16}+)"
    r"|sector(?:ul)?[ \t]{1,16}+[1-6](?:,[ \t]{0,16}+|[ \t]{1,16}+)"
    r"|(?:bucure[șşs]ti|cluj(?:-napoca)?|timi[șşs]oara|ia[șşs]i|bra[șşs]ov"
    r"|constan[țţt]a|craiova|sibiu|oradea|arad|ploie[șşs]ti|gala[țţt]i|bac[ăa]u)"
    r"(?:,[ \t]{0,16}+(?:cod[ \t]{1,16}+po[șşs]tal(?:[ \t]{0,16}+[:=][ \t]{0,16}+|[ \t]{1,16}+))?"
    r"|[ \t]{1,16}+(?:cod[ \t]{1,16}+po[șşs]tal(?:[ \t]{0,16}+[:=][ \t]{0,16}+|[ \t]{1,16}+))?"
    r"|[ \t]{0,16}+[:=][ \t]{0,16}+))"
)
_RO_UPPER = "A-ZĂÂÎȘŞȚŢ"
_RO_WORD_CH = "A-Za-z0-9ĂÂÎȘŞȚŢăâîșşțţ-"
_RO_ENTITY_TOKEN = rf"(?:[A-Z]\.[A-Z]\.|[{_RO_UPPER}][{_RO_WORD_CH}]{{0,30}})"
_RO_ENTITY_SUFFIX = (
    r"(?:(?i:S\.R\.L\.?|S\.A\.|P\.F\.A\.)|SRL"
    r"|(?i:Persoan[ăa][ \t]{1,16}+Fizic[ăa][ \t]{1,16}+Autorizat[ăa]"
    r"|[ÎîIi]ntreprindere[ \t]{1,16}+Individual[ăa]))"
)
_LEADING_TOKEN_RE = re.compile(r"[^ \t]+[ \t]{1,16}+")
_ISO_DATE_LIKE_RE = re.compile(
    r"^(?:\+|00)(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?:$|\D)"
)
_IPV4_LIKE_RE = re.compile(
    r"^\+(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?:$|\D)"
)
_FLOAT_LIKE_RE = re.compile(r"^\+\d+\.\d+$")
_RO_TRUNK_ZERO_RE = re.compile(r"^(?:\+|00)40[ .-]*\(0\)[ .-]*")
_TIMESTAMP_KEY_PREFIX_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])(?:ts|timestamp|epoch)|_[mM][sS]|_[aA][tT])"
    r"(?:\\?[\"'])?[ \t]*[:=][ \t]*(?:\\?[\"'])?$"
)
_RO_POSTAL_HINTS = (
    "cod",
    "sector",
    "bucure",
    "cluj",
    "timi",
    "ia",
    "bra",
    "constan",
    "craiova",
    "sibiu",
    "oradea",
    "arad",
    "ploie",
    "gala",
    "bac",
)

_IBAN_XLATE = str.maketrans(
    {
        " ": "",
        "-": "",
        **{chr(c): str(c - 55) for c in range(ord("A"), ord("Z") + 1)},
        **{chr(c + 32): str(c - 55) for c in range(ord("A"), ord("Z") + 1)},
    }
)

_RuleValidator = Callable[[re.Match[str]], bool]
_PiiRule = tuple[str, re.Pattern[str], str, int, _RuleValidator | None]


def _format_placeholder(kind: str, length: int) -> str:
    return PLACEHOLDER_TEMPLATE.format(kind=kind, length=length)


def _is_escaped_ctrl_boundary(text: str, pos: int) -> bool:
    """Return True if ``text[:pos]`` ends with an odd-backslash ``\\n``, ``\\r``, or ``\\t``."""
    if pos < 2 or text[pos - 1] not in "nrt":
        return False
    bs = pos - 2
    while bs >= 0 and text[bs] == "\\":
        bs -= 1
    return (pos - 2 - bs) % 2 == 1


def _has_valid_left_boundary(text: str, pos: int) -> bool:
    if pos == 0:
        return True
    ch = text[pos - 1]
    if ch.isascii() and ch.isalnum():
        return _is_escaped_ctrl_boundary(text, pos)
    return True


def _left_boundary_ok(match: re.Match[str]) -> bool:
    return _has_valid_left_boundary(match.string, match.start())


def _has_balanced_parens(raw: str) -> bool:
    if "()" in raw:
        return False
    depth = 0
    for ch in raw:
        if ch == "(":
            depth += 1
            if depth > 1:
                return False
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _placeholder_spans(text: str) -> tuple[list[tuple[int, int]], list[int]]:
    if "[REDACTED:" not in text:
        return [], []
    spans = [m.span() for m in _PLACEHOLDER_SPAN_RE.finditer(text)]
    return spans, [s for s, _ in spans]


def _inside_span(pos: int, spans: list[tuple[int, int]], starts: list[int]) -> bool:
    if not spans:
        return False
    idx = bisect_right(starts, pos)
    return idx > 0 and spans[idx - 1][1] > pos


def _overlaps_span(
    start: int,
    end: int,
    spans: list[tuple[int, int]],
    starts: list[int],
) -> bool:
    if not spans:
        return False
    idx = bisect_right(starts, start)
    if idx > 0 and spans[idx - 1][1] > start:
        return True
    return idx < len(spans) and spans[idx][0] < end


def _match_iban_span(text: str, ms: int, me: int) -> tuple[int, int] | None:
    expected = _IBAN_EU_LENGTHS.get(text[ms : ms + 2].upper())
    cand_end = me
    compact = cand_end - ms - text.count(" ", ms, cand_end) - text.count("-", ms, cand_end)
    if expected is not None:
        while compact > expected:
            sep = max(text.rfind(" ", ms, cand_end), text.rfind("-", ms, cand_end))
            if sep <= ms:
                return None
            compact -= cand_end - sep - 1
            cand_end = sep
        if compact != expected:
            return None
        seg = text[ms + 4 : cand_end] + text[ms : ms + 4]
        return (ms, cand_end) if int(seg.translate(_IBAN_XLATE)) % 97 == 1 else None
    while compact >= 15:
        if compact <= 34:
            seg = text[ms + 4 : cand_end] + text[ms : ms + 4]
            if int(seg.translate(_IBAN_XLATE)) % 97 == 1:
                return ms, cand_end
        sep = max(text.rfind(" ", ms, cand_end), text.rfind("-", ms, cand_end))
        if sep <= ms:
            return None
        compact -= cand_end - sep - 1
        cand_end = sep
    return None


def _is_valid_ro_cui(match: re.Match[str]) -> bool:
    if not _has_valid_left_boundary(match.string, match.start()):
        return False
    digits = match.group("val")
    if not digits.isascii() or digits[0] == "0":
        return False
    n = len(digits) - 1
    if n < 1 or n > 9:
        return False
    total = 0
    offset = 9 - n
    for i in range(n):
        total += (ord(digits[i]) - 48) * _RO_CUI_WEIGHTS[offset + i]
    check = (total * 10) % 11
    if check == 10:
        check = 0
    return check == (ord(digits[n]) - 48)


def _is_valid_ro_cnp(match: re.Match[str]) -> bool:
    if not _has_valid_left_boundary(match.string, match.start()):
        return False
    before = match.string[max(0, match.start() - 32) : match.start()]
    if _TIMESTAMP_KEY_PREFIX_RE.search(before):
        return False
    s = match.group(0)
    if len(s) != 13 or not s.isascii() or not s.isdigit():
        return False
    sex = int(s[0])
    yy = int(s[1:3])
    mm = int(s[3:5])
    dd = int(s[5:7])
    county = int(s[7:9])
    if sex in (1, 2):
        year = 1900 + yy
    elif sex in (3, 4):
        year = 1800 + yy
    elif sex in (5, 6, 7, 8):
        year = 2000 + yy
    else:
        return False
    try:
        datetime.date(year, mm, dd)
    except ValueError:
        return False
    if county not in _RO_CNP_COUNTIES or s[9:12] == "000":
        return False
    check = sum(int(d) * w for d, w in zip(s[:12], _RO_CNP_WEIGHTS, strict=True)) % 11
    if check == 10:
        check = 1
    return check == int(s[12])


def _is_valid_ro_phone(match: re.Match[str]) -> bool:
    if not _has_valid_left_boundary(match.string, match.start()):
        return False
    raw = match.group(0)
    seps = {ch for ch in raw if ch in " .-"}
    if len(seps) > 1:
        return False
    digits = "".join(ch for ch in raw if ch.isdigit())
    return len(digits) == 10


def _is_valid_e164_phone(match: re.Match[str]) -> bool:
    if not _has_valid_left_boundary(match.string, match.start()):
        return False
    raw = match.group(0)
    if not _has_balanced_parens(raw):
        return False
    if (
        _ISO_DATE_LIKE_RE.match(raw)
        or _IPV4_LIKE_RE.match(raw)
        or _FLOAT_LIKE_RE.fullmatch(raw)
    ):
        return False
    digits = "".join(ch for ch in raw if ch.isdigit())
    if raw.startswith("+40"):
        trunk = _RO_TRUNK_ZERO_RE.match(raw)
        norm_len = len(digits) - 1 if trunk else len(digits)
        if norm_len != 11:
            return False
    elif raw.startswith("0040"):
        trunk = _RO_TRUNK_ZERO_RE.match(raw)
        norm_len = len(digits) - 1 if trunk else len(digits)
        if norm_len != 13:
            return False
    elif not (8 <= len(digits) <= 15):
        return False
    if "." in raw:
        parts = [p for p in raw[1:].replace("(", "").replace(")", "").split(".") if p]
        if len(parts) >= 4 and all(len(p) == 1 for p in parts):
            return False
    return True


def _match_email_span(match: re.Match[str]) -> tuple[int, int] | None:
    start, end = match.span()
    raw = match.group(0)
    if raw and raw[0] in "nrt" and _is_escaped_ctrl_boundary(match.string, start + 1):
        if len(raw) <= 2 or raw[1] == "@":
            return None
        start += 1
        raw = raw[1:]
    before = match.string[max(0, start - 512) : start]
    # URL authority userinfo (``scheme://user@host``, ``scheme://user:pass@host``) is owned by
    # ``agent.redact``'s URL credential passes, never email redaction. Bare ``//label:`` is not
    # exempted so comments cannot hide email addresses.
    if _URL_AUTHORITY_PREFIX_RE.search(before):
        return None
    local, _, domain = raw.partition("@")
    if local.casefold() == "git" and match.string[end : end + 1] == ":":
        return None
    tld = domain.rsplit(".", 1)[-1].casefold()
    if tld in _EMAIL_ASSET_EXTENSIONS:
        return None
    return start, end


def _match_ro_entity_span(match: re.Match[str]) -> tuple[int, int] | None:
    if not _has_valid_left_boundary(match.string, match.start()):
        return None
    start, end = match.span()
    name = match.group("name")
    offset = 0
    while offset < len(name):
        tok_match = _LEADING_TOKEN_RE.match(name[offset:])
        if tok_match is None:
            return None
        token = tok_match.group(0).strip()
        if token.casefold() not in _RO_ENTITY_STOPWORDS:
            return start + offset, end
        offset += tok_match.end()
    return None


def _redact_iban(
    text: str,
    pattern: re.Pattern[str],
    spans: list[tuple[int, int]],
    starts: list[int],
) -> str:
    if not text:
        return text
    out: list[str] | None = None
    emit_pos = 0
    pos = 0
    length = len(text)
    search = pattern.search
    while pos < length:
        match = search(text, pos)
        if match is None:
            break
        m_start = match.start()
        if not _has_valid_left_boundary(text, m_start):
            pos = m_start + 1
            continue
        subspan = _match_iban_span(text, m_start, match.end())
        if subspan is None:
            pos = min(m_start + 4, match.end())
            continue
        sub_start, sub_end = subspan
        if _overlaps_span(sub_start, sub_end, spans, starts):
            pos = min(m_start + 4, match.end())
            continue
        if out is None:
            out = []
        out.append(text[emit_pos:sub_start])
        out.append(_format_placeholder("iban", sub_end - sub_start))
        emit_pos = sub_end
        pos = sub_end
    if out is None:
        return text
    out.append(text[emit_pos:])
    return "".join(out)


def _should_skip_rule(kind: str, mode: str, pattern: re.Pattern[str], text: str, lowered: str) -> bool:
    if kind == "email":
        return "@" not in text
    if kind == "ro_cui":
        return "RO" not in text if mode == "whole" else ("c" not in lowered)
    if kind == "ro_regcom":
        if not any(ch in lowered for ch in "jfc"):
            return True
        if "/" in pattern.pattern:
            return "/" not in text
        return False
    if kind == "phone":
        if "0040" in pattern.pattern:
            return "+" not in text and "0040" not in text
        return "0" not in text
    if kind == "ro_address":
        if mode == "whole":
            return "nr" not in lowered
        return not any(h in lowered for h in _RO_POSTAL_HINTS)
    if kind == "ro_entity":
        return (
            "s.r.l" not in lowered
            and "s.a." not in lowered
            and "p.f.a." not in lowered
            and "srl" not in lowered
            and "fizic" not in lowered
            and "individual" not in lowered
        )
    return False


_PII_RULES: tuple[_PiiRule, ...] = (
    (
        "iban",
        re.compile(
            r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))[A-Za-z]{2}\d{2}"
            r"(?:[A-Za-z0-9]{11,30}"
            r"|(?:[ -][A-Za-z0-9]{4}){2,7}(?:[ -](?=[A-Za-z0-9]{0,2}\d)[A-Za-z0-9]{1,3})?)"
            r"(?![A-Za-z0-9])"
        ),
        "iban",
        0,
        None,
    ),
    (
        "ro_cui",
        re.compile(
            r"(?P<prefix>(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?i:C\.?U\.?I\.?|C\.?I\.?F\.?)"
            r"(?:(?:\\?[\"'])?[ \t]{0,16}+[:=][ \t]{0,16}+(?:\\?[\"'])?|[ \t_]{1,16}+))"
            r"(?P<val_uq>(?:(?i:RO)[ \t_-]{0,4}+)?\d{2,10})(?![A-Za-z0-9])"
        ),
        "prefixed",
        2,
        _left_boundary_ok,
    ),
    (
        "ro_cui",
        re.compile(r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))RO(?P<val>\d{2,10})(?![A-Za-z0-9])"),
        "whole",
        0,
        _is_valid_ro_cui,
    ),
    (
        "ro_regcom",
        re.compile(
            r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?i:(?:ROONRC\.)?[JFC](?:19|20)\d{2}\d{6}"
            r"(?:0\d|[1-3]\d|4[0-6]|5[12])\d)(?![A-Za-z0-9])"
        ),
        "whole",
        0,
        _left_boundary_ok,
    ),
    (
        "ro_regcom",
        re.compile(
            r"(?:(?<![A-Za-z0-9/])|(?<=\\[nrt]))(?i:[JFC])(?:0?[1-9]|[1-3]\d|4[0-6]|5[12])"
            r"/\d{1,6}/\d{4}(?![A-Za-z0-9/])"
        ),
        "whole",
        0,
        _left_boundary_ok,
    ),
    (
        "ro_cnp",
        re.compile(r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))[1-8]\d{12}(?![A-Za-z0-9])"),
        "whole",
        0,
        _is_valid_ro_cnp,
    ),
    (
        "phone",
        re.compile(
            r"(?:(?<![A-Za-z0-9+])|(?<=\\[nrt]))(?:\+[1-9]|0040)"
            r"(?:[ .()-]{0,2}\d){7,14}(?![A-Za-z0-9])"
        ),
        "whole",
        0,
        _is_valid_e164_phone,
    ),
    (
        "phone",
        re.compile(
            r"(?:(?<![A-Za-z0-9+.])|(?<=\\[nrt]))(?<!\d-)0(?:7\d|2[1-6]|3[1-6])"
            r"(?:[ .-]?\d){7}(?![A-Za-z0-9]|\.\d)"
        ),
        "whole",
        0,
        _is_valid_ro_phone,
    ),
    (
        "email",
        re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]++@(?:[A-Za-z0-9-]++\.)++[A-Za-z]{2,}(?![A-Za-z0-9])"
        ),
        "email",
        0,
        None,
    ),
    (
        "ro_address",
        re.compile(
            rf"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?i:{_RO_STREET_PREFIX})[ \t]{{1,16}}+"
            rf"(?:(?!{_RO_STREET_PREFIX_GUARD})[^\r\n,;\"\\\[\]]){{1,60}}?"
            r"(?:,[ \t]{0,16}+|[ \t]{1,16}+)(?i:nr\.?)[ \t]{0,16}+\d{1,5}[A-Za-z]?"
            r"(?:[ \t]{0,16}+-[ \t]{0,16}+\d{1,5}[A-Za-z]?)?"
            r"(?:(?:,[ \t]{0,16}+|[ \t]{1,16}+)(?i:bl|sc|et|ap)\.?[ \t]{0,16}+[A-Za-z0-9-]{1,10}){0,4}"
            r"(?![A-Za-z0-9])"
        ),
        "whole",
        0,
        _left_boundary_ok,
    ),
    (
        "ro_address",
        re.compile(
            rf"(?P<prefix>(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?i:{_RO_POSTAL_ANCHOR}))"
            r"(?P<val_uq>\d{6})(?!\d)"
        ),
        "prefixed",
        6,
        _left_boundary_ok,
    ),
    (
        "ro_entity",
        re.compile(
            rf"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))(?P<name>(?:{_RO_ENTITY_TOKEN}[ \t]{{1,16}}+){{1,4}})"
            rf"{_RO_ENTITY_SUFFIX}(?![A-Za-z0-9])"
        ),
        "ro_entity",
        0,
        None,
    ),
)

PII_KINDS: tuple[str, ...] = tuple(dict.fromkeys(kind for kind, _, _, _, _ in _PII_RULES))


def redact_pii(text: str, *, keep_phone_numbers: bool = False) -> str:
    """Redact structured PII classes from ``text`` using the built-in ruleset.

    Preserves existing ``[REDACTED:<kind>:len=<n>]`` placeholders and skips phone rules
    when ``keep_phone_numbers=True``. URL authority userinfo on URL schemes owned by
    ``agent.redact`` is left to the URL passes; emails in URL paths/queries are scrubbed
    unconditionally to match ``redaction_rules.py``.
    """
    if not text:
        return text

    redacted = text
    lowered = redacted.casefold()
    for kind, pattern, mode, min_len, validator in _PII_RULES:
        if kind == "phone" and keep_phone_numbers:
            continue
        if _should_skip_rule(kind, mode, pattern, redacted, lowered):
            continue
        spans, starts = _placeholder_spans(redacted)
        if mode == "iban":
            new_redacted = _redact_iban(redacted, pattern, spans, starts)
        elif mode == "prefixed":

            def _sub_prefixed(
                match: re.Match[str],
                k: str = kind,
                ml: int = min_len,
                sp: list[tuple[int, int]] = spans,
                st: list[int] = starts,
                val_fn: _RuleValidator | None = validator,
            ) -> str:
                if _inside_span(match.start(), sp, st) or _overlaps_span(
                    match.start(), match.end(), sp, st
                ):
                    return match.group(0)
                if val_fn is not None and not val_fn(match):
                    return match.group(0)
                prefix = match.group("prefix")
                value = match.group("val_uq")
                if len(value) < ml or _ALREADY_REDACTED_VAL_RE.fullmatch(value):
                    return match.group(0)
                return f"{prefix}{_format_placeholder(k, len(value))}"

            new_redacted = pattern.sub(_sub_prefixed, redacted)
        elif mode in {"email", "ro_entity"}:
            span_fn = _match_email_span if mode == "email" else _match_ro_entity_span

            def _sub_trimmed(
                match: re.Match[str],
                k: str = kind,
                sp: list[tuple[int, int]] = spans,
                st: list[int] = starts,
                sf: Callable[[re.Match[str]], tuple[int, int] | None] = span_fn,
            ) -> str:
                subspan = sf(match)
                if subspan is None:
                    return match.group(0)
                sub_start, sub_end = subspan
                if _overlaps_span(sub_start, sub_end, sp, st):
                    return match.group(0)
                raw = match.group(0)
                rel_start = sub_start - match.start()
                rel_end = sub_end - match.start()
                return f"{raw[:rel_start]}{_format_placeholder(k, rel_end - rel_start)}{raw[rel_end:]}"

            new_redacted = pattern.sub(_sub_trimmed, redacted)
        else:

            def _sub_whole(
                match: re.Match[str],
                k: str = kind,
                sp: list[tuple[int, int]] = spans,
                st: list[int] = starts,
                val_fn: _RuleValidator | None = validator,
            ) -> str:
                if _overlaps_span(match.start(), match.end(), sp, st):
                    return match.group(0)
                if val_fn is not None and not val_fn(match):
                    return match.group(0)
                return _format_placeholder(k, len(match.group(0)))

            new_redacted = pattern.sub(_sub_whole, redacted)

        if new_redacted != redacted:
            redacted = new_redacted
            lowered = redacted.casefold()

    return redacted
