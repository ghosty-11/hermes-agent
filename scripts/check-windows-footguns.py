#!/usr/bin/env python3
"""
Grep-based checker for Windows cross-platform footguns.

Flags common patterns that break silently on Windows. Run before PRs —
cheap, fast, catches regressions in a codebase that runs on three OSes.

Usage:
    # Scan staged changes (default when run from a git checkout)
    python scripts/check-windows-footguns.py

    # Scan the full tree (full-repo audit)
    python scripts/check-windows-footguns.py --all

    # Scan a specific file or directory
    python scripts/check-windows-footguns.py path/to/file.py path/to/dir/

    # Scan only modified files vs. main
    python scripts/check-windows-footguns.py --diff main

Exit status:
    0 — no Windows footguns found (or all matches suppressed)
    1 — at least one unsuppressed match

Encoding policy: READS pass encoding='utf-8-sig' (Windows tooling —
PowerShell Set-Content/Out-File, some editors — BOM-prefixes files it
touches; utf-8-sig reads BOM'd and BOM-less files alike). WRITES pass
encoding='utf-8' (never emit a BOM ourselves).

Suppress an intentional use (e.g. tests or platform-gated code) with:
    os.kill(pid, 0)  # windows-footgun: ok — only called on POSIX

Platform scope: POSIX-only rules (os.setsid/killpg/fork/getuid, POSIX signals,
signal-handler setup, module-level POSIX-only imports) are also excused on
lines an AST pass proves never execute on Windows — collected test bodies a
literal platforms() gate keeps off Windows, branches of a statically-known
os.name/sys.platform conditional, and the remainder of a function behind an
entry ``if os.name != 'posix': raise``-style guard. Encoding, path and shebang
policy applies on every host and is never excused by platform scope.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))
from hermes_agent.compat.paths import current_path, original_path
from scripts.ci.list_os_marked_tests import specs_exclude_windows

SUPPRESS_MARKER = re.compile(r"#\s*windows-footgun\s*:\s*ok\b", re.IGNORECASE)

# Line-level guard hints. If a line contains any of these tokens, we assume
# the programmer wrote the line in full awareness of the Windows pitfall —
# e.g. `if hasattr(os, 'setsid'): ... os.setsid()`, or the classic
# `getattr(signal, 'SIGKILL', signal.SIGTERM)`, or `shutil.which("wmic")`.
# False negatives are fine here — the inline `# windows-footgun: ok` marker
# is still the authoritative suppression. This is just to reduce the noise
# floor on obviously-guarded lines so the signal-to-noise stays useful.
GUARD_HINTS = (
    "hasattr(os,",
    "hasattr(signal,",
    "getattr(os,",
    "getattr(signal,",
    "shutil.which(",
    "if platform.system() != \"Windows\"",
    "if platform.system() != 'Windows'",
    "if sys.platform == \"win32\"",
    "if sys.platform != \"win32\"",
    "if sys.platform == 'win32'",
    "if sys.platform != 'win32'",
    "IS_WINDOWS",
    "is_windows",
)

# Dirs we never scan.
EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "site-packages",
    "apps/docs/out",  # docs app's Next static export (local build output)
    "optional-skills",  # external skills
}

# File globs we never scan (beyond the dirs above).
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
    ".png",
    ".jpg",
    ".gif",
    ".ico",
    ".svg",
    ".mp4",
    ".mp3",
    ".wav",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
    ".lock",
    ".min.js",
    ".min.css",
}

# Files we never scan (self-referential — this script mentions the
# patterns it detects — and the CONTRIBUTING docs that list them).
EXCLUDED_FILES = {
    "scripts/check-windows-footguns.py",
    "CONTRIBUTING.md",
}


@dataclass
class Footgun:
    """A Windows cross-platform footgun pattern."""

    name: str
    pattern: re.Pattern
    message: str
    fix: str
    # If set, matches in files/paths containing any of these substrings are
    # silently ignored (e.g. tests that legitimately exercise the footgun
    # behind a platform guard). Prefer `# windows-footgun: ok` inline
    # suppression over this list; only use path_allowlist for whole files
    # that are inherently tests of the footgun itself.
    path_allowlist: tuple[str, ...] = ()
    # Optional post-match predicate. Takes the re.Match and returns True
    # if the match is a REAL footgun (not a false positive). Use this when
    # the regex can't fully distinguish (e.g. open() where mode may contain
    # "b" for binary, or the line may have `encoding=` elsewhere).
    post_filter: Callable[..., Any] | None = None
    # POSIX-only rules opt in to the platform-scope pass: matches on lines an
    # AST proves Windows-unreachable (collected test bodies a platforms()
    # gate keeps off Windows, known os.name/sys.platform conditional branches,
    # the body after an entry conditional-raise guard) are excused. Codec,
    # path and shebang rules never set this — their policy applies on every
    # host, whatever the surrounding control flow.
    platform_scoped: bool = False
    # Literal substrings of which at least one must appear for `pattern` to match.
    needles: tuple[str, ...] = ()
    needles_lower: bool = False


FOOTGUNS: list[Footgun] = [
    Footgun(
        name="open() without encoding= on text mode",
        # Match builtins.open() specifically — NOT os.open(), .open()
        # method calls (Path.open, tarfile.open, zf.open, webbrowser.open,
        # Image.open, wave.open, etc), or `async def open()` method
        # definitions.  The pattern requires a start-of-identifier boundary
        # before `open(` so `os.open`, `.open`, `def open` are all skipped.
        # Note: Path.open() is ALSO affected by the encoding default, but
        # rather than flagging all `.open(` (huge noise), we require an
        # explicit builtins-style open() call.  Path.open() is rare in the
        # codebase compared to open() and can be audited separately.
        pattern=re.compile(
            r"""(?:^|[\s\(,;=])(?<![.\w])open\s*\(\s*[^,)]+\s*(?:,\s*['"](?P<mode>[^'"]*)['"])?"""
        ),
        message=(
            "open() without an explicit encoding= uses the platform default "
            "(UTF-8 on POSIX, cp1252/mbcs on Windows) — files round-tripped "
            "between hosts get mojibake. Always pass encoding= explicitly: "
            "'utf-8-sig' for reads (tolerates a BOM), 'utf-8' for writes "
            "(never emit one), or open(path, 'rb')/'wb' for binary."
        ),
        fix=(
            "reads: open(path, 'r', encoding='utf-8-sig')  writes: "
            "open(path, 'w', encoding='utf-8')"
        ),
        # Filter: only flag when the call itself runs in text mode and passes
        # no encoding= OF ITS OWN — a nested call's encoding= (open(p.read_text(
        # encoding='utf-8-sig'), 'w')) no longer hides the outer violation.
        post_filter=lambda m, line: _open_call_needs_encoding(m, line),
    ),
    Footgun(
        name="os.fdopen() without encoding= on text mode",
        # ruff PLW1514 covers builtins.open/Path.read_text/write_text/
        # Path.open but NOT os.fdopen — a bare text-mode fdopen still
        # decodes/encodes with the locale default (cp1252 on Windows).
        # This is the exact hole the July 2026 encoding sweep kept
        # re-fixing by hand (PRs #56033/#56940/#65565), so gate it here.
        pattern=re.compile(
            r"""(?:os\s*\.\s*)?\bfdopen\s*\(\s*[^,)]+\s*(?:,\s*['"](?P<mode>[^'"]*)['"])?"""
        ),
        message=(
            "os.fdopen() without an explicit encoding= uses the platform "
            "default (cp1252/mbcs on Windows) in text mode — the same "
            "mojibake class as bare open(). ruff PLW1514 does not cover "
            "fdopen, so this checker is the only gate."
        ),
        fix=(
            "reads: os.fdopen(fd, 'r', encoding='utf-8-sig')  writes: "
            "os.fdopen(fd, 'w', encoding='utf-8')  binary: mode 'rb'/'wb'"
        ),
        # Filter: text mode and missing encoding= are decided from the call's
        # own balanced arguments — a nested first argument can neither donate
        # a phantom mode nor hide a real binary one, and a mode= keyword
        # counts wherever it sits.
        post_filter=lambda m, line: _fdopen_call_needs_encoding(m, line),
    ),
    Footgun(
        name="os.kill(pid, 0)",
        pattern=re.compile(r"\bos\.kill\s*\(\s*[^,]+,\s*0\s*\)"),
        message=(
            "os.kill(pid, 0) is NOT a no-op on Windows — it sends "
            "CTRL_C_EVENT to the target's console process group, "
            "hard-killing the target and potentially unrelated siblings. "
            "See bpo-14484."
        ),
        fix=(
            "Use psutil.pid_exists(pid) (psutil is a core dependency). "
            "Or gateway.status._pid_exists(pid) for the hermes wrapper "
            "with a stdlib fallback."
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="bare os.setsid",
        pattern=re.compile(r"(?<!hasattr\()\bos\.setsid\b"),
        message=(
            "os.setsid does not exist on Windows and raises "
            "AttributeError. Subprocesses that need detachment on "
            "Windows use creationflags instead."
        ),
        fix=(
            "if platform.system() != 'Windows':\n"
            "    kwargs['preexec_fn'] = os.setsid\n"
            "else:\n"
            "    kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP"
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="bare os.killpg",
        pattern=re.compile(r"\bos\.killpg\b"),
        message="os.killpg does not exist on Windows.",
        fix=(
            "Use psutil for cross-platform process-tree kill:\n"
            "  p = psutil.Process(pid)\n"
            "  for c in p.children(recursive=True): c.kill()\n"
            "  p.kill()"
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="bare os.getuid / os.geteuid / os.getgid",
        pattern=re.compile(r"\bos\.(?:getuid|geteuid|getgid|getegid)\b"),
        message=(
            "os.getuid / os.geteuid / os.getgid do not exist on Windows "
            "and raise AttributeError at import time if referenced."
        ),
        fix=(
            "Use getpass.getuser() for the username, or gate with "
            "hasattr(os, 'getuid')."
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="bare os.fork",
        pattern=re.compile(r"(?<!hasattr\()\bos\.fork\s*\("),
        message="os.fork does not exist on Windows.",
        fix=(
            "Use subprocess.Popen for daemonization, or guard with "
            "hasattr(os, 'fork') and a Windows fallback path."
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="bare signal.SIGKILL",
        pattern=re.compile(r"\bsignal\.SIGKILL\b"),
        message=(
            "signal.SIGKILL does not exist on Windows and raises "
            "AttributeError at import time."
        ),
        fix="Use getattr(signal, 'SIGKILL', signal.SIGTERM).",
        platform_scoped=True,
    ),
    Footgun(
        name="bare signal.SIGHUP / SIGUSR1 / SIGUSR2 / SIGALRM / SIGCHLD / SIGPIPE / SIGQUIT",
        pattern=re.compile(
            r"\bsignal\.(?:SIGHUP|SIGUSR1|SIGUSR2|SIGALRM|SIGCHLD|SIGPIPE|SIGQUIT)\b"
        ),
        message=(
            "These POSIX signals don't exist on Windows; referencing "
            "them raises AttributeError at import time."
        ),
        fix=(
            "Use getattr(signal, 'SIGXXX', None) and check for None "
            "before using, or gate the whole block behind a platform check."
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="subprocess shebang script invocation",
        pattern=re.compile(
            r"subprocess\.(?:run|Popen|call|check_output|check_call)\s*\(\s*\[\s*['\"]\./"
        ),
        message=(
            "Running a script via './scriptname' doesn't work on Windows — "
            "shebang lines aren't honored. CreateProcessW can't execute "
            "bash/python scripts without an explicit interpreter."
        ),
        fix="Use [sys.executable, 'scriptname.py', ...] explicitly.",
    ),
    Footgun(
        name="wmic invocation without shutil.which guard",
        # Match wmic appearing as a subprocess argument — NOT the
        # shutil.which("wmic") guard pattern itself. Looks for wmic in a
        # list or as first arg of subprocess.run/Popen.
        pattern=re.compile(
            r"""(?:subprocess\.\w+\s*\(\s*\[\s*['"]wmic['"]|['"]wmic\.exe['"])"""
        ),
        message=(
            "wmic was removed in Windows 10 21H1 and later. Always "
            "gate with shutil.which('wmic') and fall back to "
            "PowerShell (Get-CimInstance Win32_Process)."
        ),
        fix=(
            "if shutil.which('wmic'):\n"
            "    ... wmic path ...\n"
            "else:\n"
            "    subprocess.run(['powershell', '-NoProfile', '-Command',\n"
            "                    'Get-CimInstance Win32_Process | ...'])"
        ),
    ),
    Footgun(
        name="hardcoded ~/Desktop (OneDrive trap)",
        pattern=re.compile(
            r"""['"](?:~|~/|[A-Z]:[/\\]Users[/\\][^/\\'"]+[/\\])Desktop\b"""
        ),
        message=(
            "When OneDrive Backup is enabled on Windows, the real Desktop "
            "is at %USERPROFILE%\\OneDrive\\Desktop, not %USERPROFILE%\\"
            "Desktop (which exists as an empty husk)."
        ),
        fix=(
            "On Windows, resolve via ctypes + SHGetKnownFolderPath, or "
            "read the Shell Folders registry key, or run PowerShell "
            "[Environment]::GetFolderPath('Desktop')."
        ),
    ),
    Footgun(
        name="asyncio add_signal_handler without try/except",
        pattern=re.compile(r"\.add_signal_handler\s*\("),
        message=(
            "loop.add_signal_handler raises NotImplementedError on "
            "Windows — always wrap in try/except or gate with a "
            "platform check."
        ),
        fix=(
            "try:\n"
            "    loop.add_signal_handler(sig, handler, sig)\n"
            "except NotImplementedError:\n"
            "    pass  # Windows asyncio doesn't support signal handlers"
        ),
        platform_scoped=True,
    ),
    Footgun(
        name="subprocess text=True without explicit encoding=",
        # Match ``text=True`` (or ``text = True``) anywhere on a line. We
        # rely on the post_filter to (a) skip lines that already pass
        # ``encoding=`` on the same line, and (b) skip false positives like
        # ``def text(self, ...)`` or string literals. ``text=True`` is
        # overwhelmingly a subprocess kwarg, so a bare match + filter has a
        # high signal-to-noise ratio and avoids the complexity of parsing
        # multi-line subprocess calls (which the line-based scanner can't
        # reliably attribute to a single line anyway).
        pattern=re.compile(r"\btext\s*=\s*True\b"),
        message=(
            "subprocess text=True without explicit encoding= decodes "
            "child output with locale.getpreferredencoding() — cp936 "
            "(GBK) on Chinese Windows, cp1252 on Western Windows — "
            "which crashes _readerthread with UnicodeDecodeError on "
            "non-default-codepage bytes. Always pass encoding='utf-8' "
            "(and errors='replace' for Windows-native CLIs that emit "
            "non-UTF-8). See issues #47939, #53428, #57238."
        ),
        fix=(
            "subprocess.run(..., text=True, encoding='utf-8', "
            "errors='replace')\n"
            "Both params are required: encoding alone still crashes on "
            "non-UTF-8 bytes from Windows-native CLIs (tasklist, "
            "schtasks)."
        ),
        post_filter=lambda m, line: (
            # Skip if the same line already specifies encoding=.
            "encoding=" not in line
            and "encoding =" not in line
            # Skip method definitions named ``text`` (def text(self, ...)).
            and not line.lstrip().startswith("def ")
            and not line.lstrip().startswith("async def ")
            # Skip ``text=True`` inside string literals (heuristic: the
            # substring appears between matching quotes that aren't part
            # of an f-string expression). This is imperfect but catches
            # the common case of docstrings mentioning text=True.
            and not _looks_like_string_literal(line, m)
            # Skip lines that are obviously not subprocess calls — e.g.
            # DataFrame.rename(text=True) or similar. We can't know for
            # sure without parsing, so we accept some false negatives by
            # only flagging when ``subprocess`` or a known subprocess-
            # shaped call (run/Popen/call/check_output/check_call/
            # check_output) appears on the same line. This keeps the
            # rule focused on the actual footgun.
            and _is_likely_subprocess_call(line)
        ),
    ),
    Footgun(
        name="bare Path.read_text()/write_text() without encoding=",
        # Match ``.read_text(`` / ``.write_text(``; the post_filter then asks
        # the call's own balanced arguments for an ``encoding=``. Calls that
        # continue onto a later line fall back to a line-level heuristic that
        # accepts a small false-negative rate — the AST guard test in
        # tests/gateway/test_gateway_utf8_encoding.py catches the
        # gateway/adapters exactly, and this rule catches the common
        # single-line form everywhere else.
        pattern=re.compile(r"\.(read_text|write_text)\s*\("),
        message=(
            "Path.read_text()/write_text() without encoding= uses "
            "locale.getpreferredencoding() — cp936/cp1252 on Windows — "
            "so UTF-8 content (config JSON, session state, skills) "
            "crashes with UnicodeDecodeError or writes mojibake. "
            "See issue #37423 and the #71014 / read_text campaign."
        ),
        fix='path.read_text(encoding="utf-8-sig") / path.write_text(data, encoding="utf-8")',
        # Ownership: encoding= is read from the call's own balanced arguments
        # — a nested call's encoding= (write_text(p.read_text(encoding=...)))
        # no longer hides the outer call's missing one. The legacy line-level
        # fallback covers calls that continue onto the next line.
        post_filter=lambda m, line: _text_call_needs_encoding(m, line),
    ),
    Footgun(
        name="read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')",
        # Fires when a READ-shaped call passes plain utf-8. Windows tooling
        # (PowerShell Set-Content/Out-File, some editors) BOM-prefixes files
        # it touches; a plain-utf-8 read then hands '\ufeff{...' to
        # json.load, which dies with "Expecting value". utf-8-sig reads
        # BOM'd and BOM-less files identically, so it is strictly safer on
        # the read side. Live case: PR #3 — Set-Content BOM'd
        # install-stamp.json and read_build_info demoted the tree to
        # `unknown`. The quote pattern stops at the closing quote, so
        # 'utf-8-sig' itself never matches.
        pattern=re.compile(
            r"""encoding\s*=\s*['"]utf[-_]?8['"]""", re.IGNORECASE
        ),
        message=(
            "Reading with encoding='utf-8' breaks on BOM-prefixed files — "
            "Windows tooling (PowerShell Set-Content/Out-File, some "
            "editors) BOMs files it touches, and json.load on the result "
            "fails with 'Expecting value'. encoding='utf-8-sig' reads "
            "BOM'd and BOM-less files alike. Policy: reads utf-8-sig, "
            "writes utf-8."
        ),
        fix=(
            "path.read_text(encoding='utf-8-sig') / "
            "open(path, 'r', encoding='utf-8-sig')"
        ),
        # Literal /proc/ and /sys/ paths are kernel pseudo-files: Linux
        # generates them, no Windows tool can BOM them, and they do not
        # exist on Windows at all, so plain utf-8 is the honest encoding.
        post_filter=lambda m, line: _match_is_read_shaped(m, line)
        and not _KERNEL_PSEUDO_FILE.search(line),
    ),
    Footgun(
        name="write with encoding='utf-8-sig' (emits a BOM)",
        # The inverse direction: utf-8-sig on a WRITE emits the BOM — the
        # exact bytes the read-side rule exists to tolerate. Never produce
        # them ourselves.
        pattern=re.compile(
            r"""encoding\s*=\s*['"]utf[-_]?8[-_]sig['"]""", re.IGNORECASE
        ),
        message=(
            "Writing with encoding='utf-8-sig' EMITS a UTF-8 BOM — the "
            "exact bytes that break plain-utf-8 readers and non-Python "
            "tooling. Policy: reads utf-8-sig, writes utf-8 (never emit "
            "a BOM)."
        ),
        fix=(
            "path.write_text(data, encoding='utf-8') / "
            "open(path, 'w', encoding='utf-8')"
        ),
        post_filter=lambda m, line: _match_is_write_shaped(m, line),
    ),
    Footgun(
        name="module-level import of a POSIX-only stdlib module",
        # Only unindented imports: a top-level `import fcntl` fails at import time on Windows and takes
        # every importer down with it (bots.desktop.lease took computer_use down on native
        # Windows). Indented imports inside a function or a try/except ImportError are the fix shape.
        pattern=re.compile(
            r"^(?:import\s+(?:fcntl|pwd|grp|termios|resource|pty|tty)\b"
            r"|from\s+(?:fcntl|pwd|grp|termios|resource|pty|tty)\s+import\b)"
        ),
        message=(
            "fcntl/pwd/grp/termios/resource/pty/tty do not exist on Windows; a module-level import "
            "raises ModuleNotFoundError and breaks every module that imports this one."
        ),
        fix=(
            "Import lazily inside the function that needs it, or\n"
            "try:\n"
            "    import fcntl\n"
            "except ImportError:\n"
            "    fcntl = None  # and take the Windows path when None"
        ),
        platform_scoped=True,
    ),
]


def should_scan_file(path: Path) -> bool:
    """Return True if this file is in scope for the checker."""
    # Skip the excluded dirs
    parts = set(path.parts)
    if parts & EXCLUDED_DIRS:
        return False
    # Skip excluded suffixes
    for suffix in EXCLUDED_SUFFIXES:
        if str(path).endswith(suffix):
            return False
    # Skip self and docs that intentionally mention the patterns
    rel = path.relative_to(REPO_ROOT).as_posix()
    if original_path(rel) in EXCLUDED_FILES:
        return False
    # Only scan text files (rough heuristic — .py, .md, .sh, .ps1, .yaml, etc.)
    if path.suffix in {".py", ".pyw", ".pyi"}:
        return True
    # Other file types are read but only Python-specific patterns would match;
    # that's fine and cheap to skip.
    return False


def iter_files(paths: Iterable[Path]) -> Iterable[Path]:
    for p in paths:
        if p.is_file():
            if should_scan_file(p):
                yield p
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                # prune excluded dirs in-place for speed
                dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
                for fname in files:
                    fpath = Path(root) / fname
                    if should_scan_file(fpath):
                        yield fpath


def _strip_code(line: str) -> str:
    """Return just the code portion of a line — strip trailing comments and
    skip lines that are entirely inside a string literal or comment.

    Heuristic only (we don't parse Python); good enough to avoid flagging
    our own `# ``os.kill(pid, 0)`` is NOT a no-op` docstring-style comments.
    """
    stripped = line.lstrip()
    # Line starts with # — entirely a comment.
    if stripped.startswith("#"):
        return ""
    if "#" not in line:
        return line
    # Remove trailing "# ..." inline comment. Naive — doesn't handle `#`
    # inside strings — but on balance reduces noise far more than it adds.
    hash_idx = _find_unquoted_hash(line)
    if hash_idx is not None:
        return line[:hash_idx]
    return line


def _find_unquoted_hash(line: str) -> int | None:
    """Index of the first `#` not inside a single/double/triple-quoted string.

    Simple state machine — good enough for the 99% case of "code, then
    optional trailing comment."
    """
    i = 0
    n = len(line)
    in_s = False  # single-quote string
    in_d = False  # double-quote string
    while i < n:
        c = line[i]
        if c == "\\" and (in_s or in_d) and i + 1 < n:
            i += 2
            continue
        if not in_d and c == "'":
            in_s = not in_s
        elif not in_s and c == '"':
            in_d = not in_d
        elif c == "#" and not in_s and not in_d:
            return i
        i += 1
    return None


# Subprocess method names that accept ``text=`` and are affected by the
# encoding-default footgun. Used by ``_is_likely_subprocess_call`` below to
# keep the ``text=True`` rule focused on subprocess calls (and avoid flagging
# unrelated APIs that happen to accept a ``text`` kwarg).
_SUBPROCESS_METHODS = (
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "subprocess.check_call",
    "_sp.run",            # common alias
    "_sp.Popen",
    "_sp.check_output",
    "_sp.check_call",
    "_sp.call",
    ".run(",              # bare .run( — usually subprocess.run
    ".Popen(",
    ".check_output(",
    ".check_call(",
    ".call(",
)


def _is_likely_subprocess_call(line: str) -> bool:
    """Heuristic: does this line look like a subprocess invocation?

    The ``text=True`` footgun rule only fires when the matched line also
    contains a subprocess-shaped call site. This avoids false positives on
    unrelated APIs that accept a ``text`` kwarg (e.g. DataFrame.rename,
    custom library calls). Multi-line calls where the ``subprocess.X(``
    prefix is on a previous line won't be flagged — that's an acceptable
    false negative for a line-based scanner.
    """
    return any(token in line for token in _SUBPROCESS_METHODS)


def _call_closes_on_line(line: str, open_paren_end: int) -> bool:
    """True when the call whose ``(`` sits at ``open_paren_end - 1`` closes
    on this same line (paren-balance walk). Multi-line calls return False —
    the missing ``encoding=`` may sit on a continuation line, so the caller
    should skip them rather than false-positive."""
    depth = 1
    for ch in line[open_paren_end:]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return True
    return False


def _looks_like_string_literal(line: str, match: re.Match) -> bool:
    """Heuristic: is the ``text=True`` match inside a string literal?

    Catches the common case of docstrings/comments that mention ``text=True``
    as prose. Walks the line tracking single/double quote state and returns
    True if the match start index falls inside a quoted region.
    """
    start = match.start()
    in_s = False
    in_d = False
    i = 0
    while i < start and i < len(line):
        c = line[i]
        if c == "\\" and (in_s or in_d) and i + 1 < len(line):
            i += 2
            continue
        if not in_d and c == "'":
            in_s = not in_s
        elif not in_s and c == '"':
            in_d = not in_d
        i += 1
    return in_s or in_d

# --- Multiline context for the text=True rule ----------------------------------
#
# ``text=True`` can open a call whose explicit ``encoding=`` only appears on
# a continuation line:
#     subprocess.run([...], text=True,
#                    encoding='utf-8', errors='replace')
# The same-line post_filter cannot see that, so scan_file additionally asks
# a per-file AST map: the ast.Call that OWNS the matched ``text`` keyword and
# also passes an explicit ``encoding`` keyword anywhere proves the match was
# already encoded. Binding is by the keyword's own (line, utf-8 byte column)
# span — never by a nested or neighboring call's encoding — and an
# unparseable or otherwise unsupported AST keeps the conservative line
# diagnostics instead of granting silence.

_TEXT_TRUE_RULE_NAME = "subprocess text=True without explicit encoding="


def _text_true_encoding_map(text: str) -> dict[tuple[int, int, int, int], bool] | None:
    """(lineno, col_offset, end_lineno, end_col_offset) of every ``text=True``
    keyword -> whether its owning ast.Call also passes an explicit
    ``encoding`` keyword. None when *text* has no usable AST."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    spans: dict[tuple[int, int, int, int], bool] = {}
    try:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            encoded = any(kw.arg == "encoding" for kw in node.keywords)
            for kw in node.keywords:
                if kw.arg == "text" and getattr(kw.value, "value", None) is True:
                    spans[(kw.lineno, kw.col_offset, kw.end_lineno, kw.end_col_offset)] = encoded
    except (AttributeError, TypeError):
        return None  # position attrs missing — unsupported AST, stay conservative
    return spans


def _match_call_proves_encoding(
    spans: dict[tuple[int, int, int, int], bool] | None,
    line_no: int,
    line: str,
    match: re.Match,
    code_offset: int | None,
) -> bool:
    """True when *spans* prove the call owning THIS ``text=True`` match passes
    an explicit encoding= keyword (possibly on another line of the call).

    The regex match lives in the scanned code slice; *code_offset* is that
    slice's offset within the raw line — None when the slice was rearranged
    (a single-line docstring folded out of it), which makes the column
    unbindable and the finding stands. ast columns are UTF-8 BYTE offsets,
    so the match column is converted before comparing."""
    if spans is None or code_offset is None:
        return False
    match_col = code_offset + match.start()
    if match_col >= len(line):
        return False
    byte_col = len(line[:match_col].encode("utf-8"))
    for (lo, col0, hi, col1), encoded in spans.items():
        if lo != line_no or byte_col < col0:
            continue
        if hi == lo and byte_col >= col1:
            continue
        return encoded
    return False


# --- Platform-scope pass -------------------------------------------------------
#
# The line scanner cannot see control flow, so POSIX-only rules used to fire
# on code that provably never executes on Windows:
#
#   * collected test bodies a literal platforms() gate keeps off Windows
#     (the item's own decorator, its Test-class decorator, or the module's
#     pytestmark — resolved with the CI lister's spec table);
#   * branches of an os.name/sys.platform conditional whose Windows truth is
#     statically known, and the remainder of a function whose first
#     executable statement is a conditional ``raise`` of that shape.
#
# Both produce lexical line spans, computed once per file from one AST parse.
# Malformed or unparseable files get no spans and every line stays checked —
# the fallback is the scanner below, never an empty success — and only
# ``platform_scoped`` rules consult the spans: codec, path and shebang policy
# applies on every host.

_WINDOWS_OS_NAME = "nt"
_WINDOWS_SYS_PLATFORM = "win32"


def _platforms_specs(decorator_list: list[ast.expr]) -> set[str]:
    """Literal specs from the native ``pytest.mark.platforms`` API.

    Unverified aliases and unrelated decorators cannot prove that pytest
    will skip a collected body. Architecture filters only narrow the OS gate.
    """
    specs: set[str] = set()
    for dec in decorator_list:
        if not (isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "platforms"
                and isinstance(dec.func.value, ast.Attribute)
                and dec.func.value.attr == "mark"
                and isinstance(dec.func.value.value, ast.Name)
                and dec.func.value.value.id == "pytest"):
            continue
        if not all(isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                   for arg in dec.args):
            return set()
        if any(kw.arg not in ("arch", "arch_negate") for kw in dec.keywords):
            return set()
        specs.update(arg.value.strip().lower() for arg in dec.args)
    return specs


def _module_pytestmark_specs(tree: ast.Module) -> set[str]:
    """Resolve the last literal module assignment, as pytest does after import.

    Unsupported writes or conditional mutations invalidate the prior proof.
    Function and class bodies do not assign the module's marker at import.
    """
    specs: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(target, ast.Name) and target.id == "pytestmark"
                       for target in targets):
                continue
            if isinstance(node, ast.AugAssign) or node.value is None:
                specs = set()
                continue
            value = node.value
            marks = value.elts if isinstance(value, (ast.List, ast.Tuple, ast.Set)) else [value]
            specs = _platforms_specs(list(marks))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "pytestmark":
                specs = set()
        elif any(isinstance(child, ast.Name) and child.id == "pytestmark"
                 for child in ast.walk(node)):
            specs = set()
    return specs


def _collected_test_module(path: Path) -> bool:
    """A module pytest collects by its default file pattern (test_*.py)."""
    return path.name.startswith("test_") and path.name.endswith(".py")


def _marked_test_body_spans(tree: ast.Module, module_specs: set[str]) -> set[tuple[int, int]]:
    """(first_line, last_line) spans of collected test bodies gated off Windows.

    Bodies only: decorators and default-argument expressions evaluate on
    every host at collection time and stay checked, as do module statements
    (a module pytestmark cannot excuse a module-level import) and helpers —
    a platforms-decorated non-test function is not a collected item.
    Methods count only inside Test-named classes, mirroring pytest's
    collection; class marks apply to the methods they enclose.
    """
    spans: set[tuple[int, int]] = set()

    def visit(node: ast.AST, class_specs: set[str], collectible: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, class_specs | _platforms_specs(child.decorator_list),
                      collectible and child.name.startswith("Test"))
            elif (isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and collectible and child.name.startswith("test_") and child.body):
                specs = _platforms_specs(child.decorator_list) | class_specs | module_specs
                if specs_exclude_windows(specs):
                    spans.add((child.body[0].lineno, child.body[-1].end_lineno))
            # Nothing nested inside a function body is collected; stop there.

    visit(tree, set(), True)
    return spans


def _windows_test_truth(test: ast.expr) -> bool | None:
    """The statically-known truth of *test* on Windows, or None if unknown.

    Only os.name / sys.platform equality against a string constant, either
    operand order: those are constant on every Windows host ("nt" and
    "win32"). Everything else — ``in`` sets, calls, platform.system() —
    stays unknown so callers keep checking the code.
    """
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return None
    op = test.ops[0]
    if not isinstance(op, (ast.Eq, ast.NotEq)):
        return None
    for probe, const in ((test.left, test.comparators[0]), (test.comparators[0], test.left)):
        if not (isinstance(probe, ast.Attribute) and isinstance(probe.value, ast.Name)
                and isinstance(const, ast.Constant) and isinstance(const.value, str)):
            continue
        if probe.value.id == "os" and probe.attr == "name":
            expected = _WINDOWS_OS_NAME
        elif probe.value.id == "sys" and probe.attr == "platform":
            expected = _WINDOWS_SYS_PLATFORM
        else:
            continue
        equal = const.value == expected
        return equal if isinstance(op, ast.Eq) else not equal
    return None


def _conditional_spans(tree: ast.Module) -> set[tuple[int, int]]:
    """Line spans that provably never execute on Windows.

    Two shapes, both decided by ``_windows_test_truth``:
      * every ``if`` whose Windows truth is known contributes the branch
        that does not run there — the else-side of a Windows-true test, the
        then-side of a Windows-false one (elif chains nest as orelse, so
        they compose). Real conditional imports inside such a branch are
        covered like any other statement;
      * a function whose first executable statement (after any docstring)
        is ``if <Windows-true test>: raise ...`` contributes the rest of
        its body — the entry-guard precondition shape used by
        pm/process_scope._quiescent and the rollback FIFO helper.
    """
    spans: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            truth = _windows_test_truth(node.test)
            if truth is None:
                continue
            for stmt in (node.orelse if truth else node.body):
                spans.add((stmt.lineno, stmt.end_lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body = body[1:]
            if not body or not isinstance(body[0], ast.If):
                continue
            guard = body[0]
            if (_windows_test_truth(guard.test) is True and guard.body
                    and isinstance(guard.body[0], ast.Raise)):
                for stmt in body[1:]:
                    spans.add((stmt.lineno, stmt.end_lineno))
    return spans


def _platform_safe_lines(path: Path, text: str) -> frozenset[int]:
    """Line numbers of *text* an AST pass proves Windows-unreachable.

    Computed once per file by scan_file. Unparseable files return an empty
    set — the line scanner keeps checking every line; scope is never
    granted on a parse failure.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return frozenset()
    spans = _conditional_spans(tree)
    if _collected_test_module(path):
        spans |= _marked_test_body_spans(tree, _module_pytestmark_specs(tree))
    lines: set[int] = set()
    for start, end in spans:
        lines.update(range(start, end + 1))
    return frozenset(lines)


# Mode-extraction for file-opening calls, so the encoding-direction rules
# can tell a read from a write. Three shapes, first match wins:
#   builtin open(path, "r") / os.fdopen(fd, "w")  — mode is the SECOND arg
#   path.open("a")                                — Path.open: mode is FIRST
#   open(..., mode="w")                           — keyword anywhere
# The capture is constrained to Python file-mode characters so a
# nested-call first argument (``open(os.path.join(root, "x.json"), ...)``)
# can't donate its string literal as a phantom mode — that exact line in
# _startup_fast.py false-positived the write rule during the first live
# sweep. The Path.open row exists because its first-arg mode made
# ``path.open("a", encoding=...)`` unclassifiable and the read-side
# fallback rewrote an APPEND to utf-8-sig (BOM'd gateway-exit-diag.log,
# caught by test_lifecycle_ledger).
_OPEN_MODE_RES = (
    re.compile(r"""\bmode\s*=\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""(?<![.\w])(?:open|fdopen)\s*\([^)]*?,\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""\bfdopen\s*\([^)]*?,\s*['"]([rwaxbtU+]{1,3})['"]"""),
    re.compile(r"""\.open\s*\(\s*['"]([rwaxbtU+]{1,3})['"]"""),
)


def _extract_mode(line: str) -> str | None:
    for rx in _OPEN_MODE_RES:
        m = rx.search(line)
        if m:
            return m.group(1)
    return None


# --- Call ownership for the encoding rules -------------------------------------
#
# One line can open several calls:
#     Path('out').write_text(Path('in').read_text(encoding='utf-8-sig'),
#                            encoding='utf-8')
# and an encoding= belongs to exactly one of them — the INNERMOST call whose
# parentheses enclose it. The scanners below are single-line and
# quote-aware (the same class of heuristic as _find_unquoted_hash): a call
# is visible only when it opens and closes on the same line, so a call that
# continues onto the next line falls back to the whole-line heuristics
# above, which stay conservative (skip when unprovable).


def _callee_before(line: str, open_idx: int) -> str:
    """The dotted callee text immediately before the ``(`` at *open_idx*."""
    j = open_idx
    while j > 0 and line[j - 1] in " \t":
        j -= 1
    end = j
    while j > 0 and (line[j - 1].isalnum() or line[j - 1] in "_."):
        j -= 1
    return line[j:end]


def _line_calls(line: str) -> list[tuple[int, int, str]]:
    """(open_idx, close_idx, callee) for every call opening AND closing on
    this line, ignoring parentheses inside string literals and after a ``#``."""
    calls: list[tuple[int, int, str]] = []
    stack: list[int] = []
    in_s = in_d = False
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and (in_s or in_d):
            i += 2
            continue
        if not in_d and ch == "'":
            in_s = not in_s
        elif not in_s and ch == '"':
            in_d = not in_d
        elif not in_s and not in_d:
            if ch == "#":
                break
            if ch == "(":
                stack.append(i)
            elif ch == ")" and stack:
                open_idx = stack.pop()
                calls.append((open_idx, i, _callee_before(line, open_idx)))
        i += 1
    return calls


def _split_call_args(args: str) -> list[str]:
    """Comma-separated top-level segments of one call's argument text —
    nested calls stay whole, so ``int('0')`` is one segment."""
    parts: list[str] = []
    depth = 0
    start = 0
    in_s = in_d = False
    i, n = 0, len(args)
    while i < n:
        ch = args[i]
        if ch == "\\" and (in_s or in_d):
            i += 2
            continue
        if not in_d and ch == "'":
            in_s = not in_s
        elif not in_s and ch == '"':
            in_d = not in_d
        elif not in_s and not in_d:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(args[start:i])
                start = i + 1
        i += 1
    parts.append(args[start:])
    return parts


def _call_has_kwarg(args: str, name: str) -> bool:
    """True when *name* is passed as a keyword of THIS call (a nested
    call's keyword does not count: it lives inside one whole segment)."""
    return any(re.match(rf"\s*{name}\s*=", seg) for seg in _split_call_args(args))


def _call_mode(args: str, *, mode_is_second: bool) -> str | None:
    """The call's literal file mode: a mode= keyword wherever it sits, else
    the positional slot builtins keep (second) or Path.open drops (first).

    A segment keeps its parentheses and quotes, so a nested call cannot
    donate a phantom mode; a non-literal slot is not a mode at all.
    """
    positional: list[str] = []
    for seg in _split_call_args(args):
        kw = re.fullmatch(r"\s*mode\s*=\s*(['\"])(.*?)\1\s*", seg)
        if kw:
            return kw.group(2)
        if "**" not in seg and not re.match(r"\s*[A-Za-z_]\w*\s*=", seg):
            positional.append(seg)
    index = 1 if mode_is_second else 0
    if len(positional) > index:
        literal = re.fullmatch(r"\s*(['\"])(.*?)\1\s*", positional[index])
        if literal:
            return literal.group(2)
    return None


def _call_io_shape(callee: str, args: str) -> str | None:
    """'read', 'write', or None (binary/unclassified) for a file-opening call."""
    stripped = callee.strip()
    # A LEADING dot is a method call whose receiver was a complex expression
    # — parenthesized, indexed or a call: `(base / 'cfg').open('a', ...)`,
    # `Path('x').open('w', ...)`. `_callee_before` stops the callee walk at
    # the receiver's closing bracket, so that dot arrives HERE and must
    # survive: stripping it relabels Path.open as builtins open, reads the
    # mode from the second positional slot Path.open doesn't have, and ends
    # up classifying an append or a BOM write as a read. An INTERIOR dot
    # (`os.fdopen`) is a module attribute, not a method — fdopen keeps the
    # builtin slot.
    method = stripped.startswith(".")
    core = stripped.strip(".")
    last = core.split(".")[-1].strip() if core else ""
    if last == "read_text":
        return "read"
    if last == "write_text":
        return "write"
    builtin = last == "fdopen" or (last == "open" and not method and "." not in core)
    if not builtin and last != "open":
        return None
    mode = _call_mode(args, mode_is_second=builtin)
    if mode is None:
        # open()/fdopen() with the mode omitted default to 'r'; a mode-less
        # `.open()` method has an unknown receiver and stays unclassified
        # (the Path.open("a") lesson recorded above).
        return "read" if builtin else None
    if "b" in mode:
        return None
    return "write" if any(c in mode for c in "wax+") else "read"


def _encoding_owner(line: str, pos: int) -> tuple[str | None, bool]:
    """(shape, found) of the innermost call enclosing *pos* on this line."""
    best_open = -1
    best: tuple[str, str] | None = None
    for open_idx, close_idx, callee in _line_calls(line):
        if open_idx < pos < close_idx and open_idx > best_open:
            best_open = open_idx
            best = (callee, line[open_idx + 1:close_idx])
    if best is None:
        return None, False
    callee, args = best
    return _call_io_shape(callee, args), True


def _match_is_read_shaped(match: re.Match, line: str) -> bool:
    """Read-shape of the call that OWNS this encoding kwarg.

    Falls back to the whole-line heuristic only when no call closes around
    the kwarg on this line (one continued on the next line); an owned but
    unclassifiable call — binary mode, an unknown callee, a mode-less
    method .open — is not a read. That is the ownership fix: a plain
    utf-8 that belongs to a WRITE no longer flags the read rule.
    """
    shape, found = _encoding_owner(line, match.start())
    if not found:
        return _is_read_shaped(line)
    return shape == "read"


def _match_is_write_shaped(match: re.Match, line: str) -> bool:
    """Write-shape of the call that owns this encoding kwarg (see above)."""
    shape, found = _encoding_owner(line, match.start())
    if not found:
        return _is_write_shaped(line)
    return shape == "write"


def _owned_call(line: str, match_start: int, callee_last: str, *, builtin: bool | None = None):
    """The first call after *match_start* whose callee tail is *callee_last*
    — for rules whose regex begins on the callee itself. ``builtin=True``
    matches plain-name calls only (builtins open/fdopen), ``False`` method
    calls — dotted callees, including the leading-dot form a complex
    receiver produces (see _call_io_shape) — ``None`` either."""
    for open_idx, close_idx, callee in sorted(_line_calls(line)):
        if open_idx <= match_start:
            continue
        method = callee.strip().startswith(".")
        core = callee.strip().strip(".")
        last = core.split(".")[-1].strip() if core else ""
        if last != callee_last:
            continue
        if builtin is True and (method or "." in core):
            continue
        if builtin is False and not (method or "." in core):
            continue
        return open_idx, close_idx, callee
    return None


def _matched_call_args(line: str, match: re.Match) -> str | None:
    """Balanced argument text of the call whose callee *match* starts on —
    for calls the quote-aware ``_line_calls`` deliberately skipped because a
    HOST string literal wraps them (generated child code inside an f-string:
    ``f"with os.fdopen(os.open({g!r}, os.O_RDWR), 'rb') as stream:"``).

    The walk anchors at the match's own ``(`` — between the callee and that
    paren the pattern permits no other parenthesis — then tracks parentheses
    and the generated code's INNER quotes, so the host's outer quote (which
    opened before the match) can no longer hide the call. Returns None when
    no balanced close sits on this line; the caller keeps its conservative
    fallback then.
    """
    open_idx = line.find("(", match.start())
    if open_idx == -1:
        return None
    depth = 0
    in_s = in_d = False
    i, n = open_idx, len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and (in_s or in_d) and i + 1 < n:
            i += 2
            continue
        if not in_d and ch == "'":
            in_s = not in_s
        elif not in_s and ch == '"':
            in_d = not in_d
        elif not in_s and not in_d:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return line[open_idx + 1:i]
        i += 1
    return None


def _open_call_needs_encoding(match: re.Match, line: str) -> bool:
    """True when the matched builtin ``open()`` runs in text mode with no
    encoding= of its own (a nested call's encoding= no longer hides it)."""
    # Skip `def open(` and `async def open(` (method definitions)
    if line.lstrip().startswith(("def ", "async def ")):
        return False
    call = _owned_call(line, match.start(), "open", builtin=True)
    if call is None:
        # Call not closed on this line — keep the legacy conservative check.
        return (
            "b" not in (match.group("mode") or "")
            and "encoding=" not in line
            and "encoding =" not in line
            and "**" not in line
        )
    open_idx, close_idx, _callee = call
    args = line[open_idx + 1:close_idx]
    if "**" in args:
        return False  # encoding may ride in **kwargs; trust the author
    if _call_has_kwarg(args, "encoding"):
        return False
    mode = _call_mode(args, mode_is_second=True)
    return mode is None or not any(c in mode for c in "b")


def _fdopen_call_needs_encoding(match: re.Match, line: str) -> bool:
    """True when the matched ``os.fdopen()`` runs in text mode with no
    encoding= of its own.

    Mode and encoding come from the call's own balanced arguments, so a
    nested first argument (os.fdopen(int('0'), 'rb', buffering=0)) can
    neither donate a phantom mode nor hide the real binary one, and a
    mode= keyword counts wherever it sits. A call hidden inside a host
    string literal — generated child code — is re-anchored at the match
    itself and read the same way: generated binary 'rb' stays binary,
    generated text 'r' still requires encoding=. Text modes still
    require encoding=.
    """
    call = _owned_call(line, match.start(), "fdopen")
    if call is not None:
        open_idx, close_idx, _callee = call
        args = line[open_idx + 1:close_idx]
    else:
        args = _matched_call_args(line, match)
        if args is None:
            # Call not closed on this line — keep the legacy conservative check.
            return (
                "b" not in (match.group("mode") or "")
                and "encoding=" not in line
                and "encoding =" not in line
                and "**" not in line
            )
    if "**" in args:
        return False
    if _call_has_kwarg(args, "encoding"):
        return False
    mode = _call_mode(args, mode_is_second=True)
    return mode is None or not any(c in mode for c in "b")


def _text_call_needs_encoding(match: re.Match, line: str) -> bool:
    """True when the matched ``.read_text()``/``.write_text()`` call closes
    on this line and passes no encoding= of its own."""
    if _looks_like_string_literal(line, match):
        return False
    call = _owned_call(line, match.start(), match.group(1))
    if call is None:
        return (
            "encoding=" not in line
            and "encoding =" not in line
            and _call_closes_on_line(line, match.end())
        )
    open_idx, close_idx, _callee = call
    args = line[open_idx + 1:close_idx]
    if "**" in args:
        return False
    return not _call_has_kwarg(args, "encoding")


# A string literal (plain or f-string) that starts with /proc/ or /sys/.
_KERNEL_PSEUDO_FILE = re.compile(r"""['"]/(?:proc|sys)/""")


def _is_read_shaped(line: str) -> bool:
    """Heuristic: does this line READ a file (so utf-8-sig applies)?

    read_text() is a read by name; write_text() a write. For open()/
    fdopen()/Path.open() the mode string decides: anything containing
    w/a/x/+ can write, plain 'r' is a read. A bare builtin open()/fdopen()
    with the mode omitted defaults to 'r' — but an omitted-mode `.open(`
    METHOD call is NOT classified (we can't know the receiver; Path.open
    defaults to read, but the sweep must never rewrite on a guess).
    Lines with no file-opening call at all (subprocess encoding=,
    TextIOWrapper, ...) are NOT classified as reads — the rule stays
    quiet rather than guess.
    """
    if ".read_text(" in line:
        return True
    if ".write_text(" in line:
        return False
    mode = _extract_mode(line)
    if mode is not None:
        return not any(c in mode for c in "wax+")
    # open()/fdopen() with the mode omitted defaults to 'r'. Builtin-call
    # boundary only: `.open(`-method calls without a recognizable mode
    # stay unclassified (the Path.open("a") lesson above).
    return bool(re.search(r"(?<![.\w])(?:open|fdopen)\s*\(", line)) or bool(
        re.search(r"\bfdopen\s*\(", line)
    )


def _is_write_shaped(line: str) -> bool:
    """Heuristic: does this line WRITE a file (so a BOM would be emitted)?

    The mirror of _is_read_shaped, with the same conservative default:
    unclassifiable lines return False so the write rule never fires on
    non-file-call sites.
    """
    if ".write_text(" in line:
        return True
    if ".read_text(" in line:
        return False
    mode = _extract_mode(line)
    if mode is not None:
        return any(c in mode for c in "wax+")
    return False


# The only non-ASCII code points that match ASCII letters under Python's re.IGNORECASE:
# U+0130 'İ' / U+0131 'ı' -> 'i', U+212A 'K' -> 'k', U+017F 'ſ' -> 's'.
_RE_IGNORECASE_ASCII_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u212a": "k", "\u017f": "s"})


def _lower_for_re_ignorecase(text: str, *, is_ascii: bool) -> str:
    return text.lower() if is_ascii else text.translate(_RE_IGNORECASE_ASCII_FOLD).lower()


def _has_needle(fg: Footgun, text: str, text_lower: str) -> bool:
    if not fg.needles:
        return True
    haystack = text_lower if fg.needles_lower else text
    return any(n in haystack for n in fg.needles)


def scan_file(path: Path, footguns: list[Footgun], *, text: str | None = None) -> list[tuple[int, str, Footgun]]:
    """Return a list of (line_number, line, footgun) for unsuppressed matches."""
    if text is None:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return []
    path_str = str(path)
    code_lines = _code_lines(text)
    # One needle test per rule over everything the rules will see. A one-line triple-quoted
    # string is cut out of `code`, joining what surrounds it, so the raw text is not enough.
    all_code = "\n".join(code for _, _, code, _ in code_lines)
    file_is_ascii = all_code.isascii()
    text_lower = _lower_for_re_ignorecase(all_code, is_ascii=file_is_ascii) if any(fg.needles_lower for fg in footguns) else ""
    active_footguns = [
        fg for fg in footguns
        if not (fg.path_allowlist and any(s in path_str for s in fg.path_allowlist))
        and _has_needle(fg, all_code, text_lower)
    ]
    if not active_footguns:
        return []
    need_line_lower = any(fg.needles_lower for fg in active_footguns)
    matches: list[tuple[int, str, Footgun]] = []
    # Windows-unreachable line numbers, computed lazily ONCE per file by the
    # first platform_scoped rule that needs them.
    platform_safe: frozenset[int] | None = None
    # ``text=True`` rule context, lazily built ONCE per file: maps each
    # ``text=True`` keyword span to whether its owning call passes an
    # explicit ``encoding=`` keyword anywhere in the call. The cell separates
    # "not built yet" from None ("no usable AST — keep line diagnostics").
    text_map_cell: list[dict[tuple[int, int, int, int], bool] | None] = []

    def text_true_map() -> dict[tuple[int, int, int, int], bool] | None:
        if not text_map_cell:
            text_map_cell.append(_text_true_encoding_map(text))
        return text_map_cell[0]

    for i, line, code, scan_offset in code_lines:
        code_is_ascii = file_is_ascii or code.isascii()
        code_lower = _lower_for_re_ignorecase(code, is_ascii=code_is_ascii) if need_line_lower else ""
        for fg in active_footguns:
            if not _has_needle(fg, code, code_lower):
                continue
            if fg.platform_scoped:
                # One AST pass per file: platform-only rules are excused on
                # lines proven Windows-unreachable (see the platform-scope
                # note above). Every other rule scans the line as-is.
                if platform_safe is None:
                    platform_safe = _platform_safe_lines(path, text)
                if i in platform_safe:
                    continue
            for match in fg.pattern.finditer(code):
                # Every match on the line gets its chance: when one call on
                # the line owns a valid encoding= and another doesn't, the
                # first (rejected) match must not hide the real violation.
                # Still at most one finding per rule per line.
                if fg.post_filter is not None:
                    try:
                        if not fg.post_filter(match, line):
                            continue
                    except (IndexError, AttributeError):
                        # Post-filter assumed a named group that isn't there — skip.
                        continue
                if fg.name == _TEXT_TRUE_RULE_NAME and _match_call_proves_encoding(
                    text_true_map(), i, line, match, scan_offset
                ):
                    # The AST proves the call owning this text=True passes an
                    # explicit encoding= somewhere in the call — a continuation
                    # line the same-line post_filter cannot see.
                    continue
                matches.append((i, line.rstrip(), fg))
                break
    return matches


def _code_lines(text: str) -> list[tuple[int, str, str, int | None]]:
    """``(lineno, line, code, scan_offset)`` for each line the rules see:
    ``code`` is what they match against. ``scan_offset`` is that slice's
    column in the raw line, kept so a codec keyword can bind to its owning
    AST call even when code follows a closing docstring on the same line —
    ``None`` when a one-line triple-quoted string was cut out of the middle
    and the joined parts no longer share the raw line's columns."""
    out: list[tuple[int, str, str, int | None]] = []
    # Track whether we're inside a triple-quoted string (docstring/raw block).
    # Simple state machine — handles both ''' and """, toggled by the FIRST
    # triple-quote we see; we don't try to handle nested or f-string cases.
    in_triple: str | None = None  # None, "'''", or '"""'

    for i, line in enumerate(text.splitlines(), start=1):
        # Update triple-quote state based on this line's occurrences.
        code_for_scan = line
        scan_offset: int | None = 0
        if in_triple:
            # We're inside a docstring — skip the whole line's scan.
            # Check if it closes here.
            if in_triple in line:
                # Find the closing delimiter; anything after it is real code.
                after = line.split(in_triple, 1)[1]
                in_triple = None
                code_for_scan = after
                scan_offset = len(line) - len(after)
            else:
                continue
        # Now check for docstring-open in the (possibly after-triple) portion.
        # Scan for the first unescaped '''/""" in the current code_for_scan.
        for delim in ('"""', "'''"):
            if delim in code_for_scan:
                # Count occurrences — even count means single-line docstring,
                # odd means we've entered a multi-line one.
                count = code_for_scan.count(delim)
                if count % 2 == 1:
                    # Odd — we're now inside the triple-quoted block.
                    # Scan only the part BEFORE the opening delimiter.
                    before = code_for_scan.split(delim, 1)[0]
                    code_for_scan = before
                    in_triple = delim
                    break
                else:
                    # Even — entire docstring fits on one line. Strip it
                    # from the scan text to avoid matching on prose.
                    parts = code_for_scan.split(delim)
                    # Keep the "outside" parts (every other chunk, starting
                    # with index 0) as code, drop the "inside" parts.
                    code_for_scan = "".join(parts[::2])
                    scan_offset = None
                    break

        if SUPPRESS_MARKER.search(line):
            continue
        # Skip if the line has an obvious guard — e.g. hasattr/getattr/
        # shutil.which or a platform check. False negatives are acceptable;
        # the inline suppression marker is the authoritative override.
        if any(hint in line for hint in GUARD_HINTS):
            continue
        code = _strip_code(code_for_scan)
        if code.strip():
            out.append((i, line, code, scan_offset))
    return out


_DEFAULT_NEEDLES: dict[str, tuple[tuple[str, ...], bool]] = {
    "open() without encoding= on text mode": (("open",), False),
    "os.fdopen() without encoding= on text mode": (("fdopen",), False),
    "os.kill(pid, 0)": (("os.kill",), False),
    "bare os.setsid": (("os.setsid",), False),
    "bare os.killpg": (("os.killpg",), False),
    "bare os.getuid / os.geteuid / os.getgid": (("os.getuid", "os.geteuid", "os.getgid", "os.getegid"), False),
    "bare os.fork": (("os.fork",), False),
    "bare signal.SIGKILL": (("signal.SIGKILL",), False),
    "bare signal.SIGHUP / SIGUSR1 / SIGUSR2 / SIGALRM / SIGCHLD / SIGPIPE / SIGQUIT": (
        ("signal.SIGHUP", "signal.SIGUSR1", "signal.SIGUSR2", "signal.SIGALRM", "signal.SIGCHLD", "signal.SIGPIPE", "signal.SIGQUIT"), False,
    ),
    "subprocess shebang script invocation": (("subprocess.",), False),
    "wmic invocation without shutil.which guard": (("wmic",), False),
    "hardcoded ~/Desktop (OneDrive trap)": (("Desktop",), False),
    "asyncio add_signal_handler without try/except": ((".add_signal_handler",), False),
    "subprocess text=True without explicit encoding=": (("text",), False),
    "bare Path.read_text()/write_text() without encoding=": ((".read_text", ".write_text"), False),
    "read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')": (("encoding",), True),
    "write with encoding='utf-8-sig' (emits a BOM)": (("sig",), True),
    "module-level import of a POSIX-only stdlib module": (("fcntl", "pwd", "grp", "termios", "resource", "pty", "tty"), False),
}
for _fg in FOOTGUNS:
    if not _fg.needles and _fg.name in _DEFAULT_NEEDLES:
        _fg.needles, _fg.needles_lower = _DEFAULT_NEEDLES[_fg.name]


def get_staged_files() -> list[Path]:
    """Return paths staged in the current git index. Empty on non-git trees."""
    try:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', errors='replace',
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [REPO_ROOT / f for f in out.splitlines() if f.strip()]


def get_diff_files(ref: str) -> list[Path]:
    """Return paths modified vs. the given git ref."""
    try:
        out = subprocess.check_output(
            ["git", "diff", f"{ref}...HEAD", "--name-only", "--diff-filter=ACMR"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', errors='replace',
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [REPO_ROOT / f for f in out.splitlines() if f.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Flag Windows cross-platform footguns in Python code."
    )
    p.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Specific files/dirs to scan (default: staged changes).",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Scan the full repository (hermes_cli/, gateway/, tools/, cron/, etc.).",
    )
    p.add_argument(
        "--diff",
        metavar="REF",
        help="Scan files changed vs. the given git ref (e.g. --diff main).",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all known footgun rules and exit.",
    )
    return p.parse_args(argv)


def print_rules() -> None:
    print("Known Windows footguns checked by this script:\n")
    for i, fg in enumerate(FOOTGUNS, start=1):
        print(f"{i:2}. {fg.name}")
        print(f"    {fg.message}")
        print(f"    Fix: {fg.fix}")
        print()


def _scan_and_format(
    roots: Iterable[Path],
    *,
    root: Path = REPO_ROOT,
    read_text=None,
) -> tuple[int, str]:
    out_lines: list[str] = []
    total_matches = 0
    files_scanned = 0
    for path in iter_files(roots):
        files_scanned += 1
        text = read_text(path) if read_text is not None else None
        matches = scan_file(path, FOOTGUNS, text=text)
        for lineno, line, fg in matches:
            rel = path.relative_to(root).as_posix()
            out_lines.append(f"{rel}:{lineno}: [{fg.name}]")
            out_lines.append(f"    {line.strip()}")
            out_lines.append(f"    — {fg.message}")
            out_lines.append(f"    Fix: {fg.fix.splitlines()[0]}")
            out_lines.append("")
            total_matches += 1
    if total_matches:
        out_lines.append(
            f"\n✗ {total_matches} Windows footgun(s) found across "
            f"{files_scanned} file(s) scanned."
        )
        out_lines.append(
            "  If an individual match is a false positive or intentionally "
            "platform-gated, suppress it with `# windows-footgun: ok` on "
            "the same line.\n  Run with --list to see all rules."
        )
        return 1, "\n".join(out_lines)
    return 0, f"✓ No Windows footguns found ({files_scanned} file(s) scanned)."


ALL_ROOTS = (
    "hermes_cli", "gateway", "tools", "browser", "speech", "approval", "bots",
    "terminal_backends", "cron", "agent", "plugins", "scripts", "acp_adapter",
)


def run_all(root: Path = REPO_ROOT, *, read_text=None) -> tuple[int, str]:
    roots = [root / current_path(top) for top in ALL_ROOTS]
    return _scan_and_format([r for r in roots if r.exists()], root=root, read_text=read_text)


def main(argv: list[str]) -> int:
    # Windows terminals default to cp1252, which can't encode the ✓/✗
    # characters used in the output. Reconfigure streams to UTF-8 so the
    # script works correctly on the very platform it is designed to help.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args(argv)

    if args.list:
        print_rules()
        return 0

    if args.all:
        rc, output = run_all(REPO_ROOT)
    else:
        if args.diff:
            roots = get_diff_files(args.diff)
        elif args.paths:
            roots = [p.resolve() for p in args.paths]
        else:
            roots = get_staged_files()
            if not roots:
                print(
                    "No staged files to scan. Pass --all for a full-repo scan, "
                    "--diff <ref> for a range diff, or paths explicitly.",
                    file=sys.stderr,
                )
                return 0
        rc, output = _scan_and_format(roots, root=REPO_ROOT)

    print(output, file=sys.stderr if rc != 0 else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
