"""Tests for ``scripts/check-windows-footguns.py``.

The ``subprocess text=True without explicit encoding=`` rule (added alongside
PR #60741, issues #47939/#53428/#57348) is exercised through the checker's
REAL ``scan_file()`` on isolated fixture files: suppression markers, guard
hints, docstring handling and per-call post-filters all run exactly as in a
CLI scan, so no copied scanner loop can drift from the shipped behavior.

The same harness pins the platform-scope pass: POSIX-only rules are excused
only on lines an AST proves Windows-unreachable — collected test bodies a
literal platforms() gate keeps off Windows, branches of a statically-known
os.name/sys.platform conditional, and the remainder of a function behind an
entry conditional-raise guard. Unknown or dynamic gates, decorators,
default-argument evaluation, non-collected helpers, module statements and
every codec/shebang rule stay checked.

Scanner source inputs whose bytes ARE footgun matches themselves live as
inert data in tests/fixtures/windows_footgun_cases.json (loaded utf-8-sig
below): the checker scans only .py files, so the corpus keeps this module
scannable by the very rules it tests, while every case still runs through
the real scan_file() on a written input file with its exact expected
findings.

See issues #47939, #53428, #57348.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LINTER_PATH = REPO_ROOT / "scripts" / "check-windows-footguns.py"
CORPUS_PATH = REPO_ROOT / "tests" / "fixtures" / "windows_footgun_cases.json"


def _load_linter_module():
    """Import the linter script as a module (it's not a package).

    Register the module in sys.modules BEFORE exec_module so that
    ``@dataclass`` can resolve ``cls.__module__`` via
    ``sys.modules.get(cls.__module__).__dict__`` (CPython 3.11+ dataclass
    internals require this).
    """
    spec = importlib.util.spec_from_file_location("check_windows_footguns", LINTER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_windows_footguns"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def linter():
    return _load_linter_module()


def _load_corpus() -> dict:
    """The inert scanner-input corpus (see module docstring)."""
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8-sig"))


CASES = _load_corpus()
_RULE_NAMES = CASES["rule_names"]


def _expected(case: dict) -> list[tuple[int, str]]:
    """The corpus case's expected [(line, stripped line text)] findings."""
    return [(int(line), text) for line, text in case["expected"]]


def _find_footgun(linter, name: str):
    """Locate a Footgun by name in the FOOTGUNS list."""
    for fg in linter.FOOTGUNS:
        if fg.name == name:
            return fg
    pytest.fail(f"Footgun rule '{name}' not found in FOOTGUNS")


def _scan_source(linter, tmp_path, filename, source, rule_name):
    """One rule over an isolated fixture file: [(line, stripped line text)]."""
    fg = _find_footgun(linter, rule_name)
    path = tmp_path / filename
    path.write_text(source, encoding="utf-8")
    return [(line, text.strip()) for line, text, _ in linter.scan_file(path, [fg])]


def _scan_line(linter, line: str, footgun_name: str, tmp_path):
    """True when the given line triggers the named rule — through the real
    scan_file() on an isolated fixture input, never a copied scanner loop."""
    return bool(_scan_source(linter, tmp_path, "line_input.py", line + "\n", footgun_name))


RULE_NAME = "subprocess text=True without explicit encoding="
KILLPG = _RULE_NAMES["killpg"]
SIGKILL = _RULE_NAMES["sigkill"]
SIGALRM = _RULE_NAMES["posix_signals"]
SETSID = _RULE_NAMES["setsid"]
POSIX_IMPORT = "module-level import of a POSIX-only stdlib module"
FDOPEN_TEXT = "os.fdopen() without encoding= on text mode"
OPEN_TEXT = "open() without encoding= on text mode"
SHEBANG = "subprocess shebang script invocation"


# ---------------------------------------------------------------------------
# Detection — these SHOULD be flagged
# ---------------------------------------------------------------------------


class TestDetection:
    def test_flags_subprocess_check_output_text_true(self, linter, tmp_path):
        line = '    out = subprocess.check_output(["git", "status"], text=True)'
        assert _scan_line(linter, line, RULE_NAME, tmp_path)

    def test_flags_text_with_spaces_around_equals(self, linter, tmp_path):
        line = '    subprocess.run(cmd, text = True, timeout=10)'
        assert _scan_line(linter, line, RULE_NAME, tmp_path)

    def test_flags_bare_run_call(self, linter, tmp_path):
        # .run( without explicit subprocess. prefix — still a subprocess call
        line = '    result = obj.run(cmd, text=True)'
        assert _scan_line(linter, line, RULE_NAME, tmp_path)


# ---------------------------------------------------------------------------
# Suppression — these should NOT be flagged
# ---------------------------------------------------------------------------


class TestSuppression:
    def test_does_not_flag_comment_only_line(self, linter, tmp_path):
        line = '    # subprocess.run(cmd, text=True) — example'
        assert not _scan_line(linter, line, RULE_NAME, tmp_path)

    def test_does_not_flag_text_true_mentioned_in_a_string_literal(self, linter, tmp_path):
        # Prose mentions inside string literals must not fire; the scanner's
        # string-literal guard is load-bearing for generated child code that
        # embeds advice text.
        line = '    msg = "use text=True carefully"'
        assert not _scan_line(linter, line, RULE_NAME, tmp_path)

    def test_does_not_flag_non_subprocess_text_assignment(self, linter, tmp_path):
        # ``text=`` is a kwarg of many APIs; only subprocess-shaped calls fire.
        line = '    config.text = True'
        assert not _scan_line(linter, line, RULE_NAME, tmp_path)


# ---------------------------------------------------------------------------
# Platform scope — platforms() marks on collected test bodies
# ---------------------------------------------------------------------------


class TestPlatformScopeMarks:
    """Collected test_* bodies a literal platforms() gate keeps off Windows."""

    def test_posix_marked_test_body_is_exempt(self, linter, tmp_path):
        source = CASES["platform_marks"]["posix_marked_exempt"]["source"]
        assert _scan_source(linter, tmp_path, "test_posix_marked.py", source, KILLPG) == []
        assert _scan_source(linter, tmp_path, "test_posix_marked.py", source, SIGKILL) == []

    def test_unguarded_test_body_stays_checked(self, linter, tmp_path):
        case = CASES["platform_marks"]["unguarded_stays_checked"]
        assert _scan_source(linter, tmp_path, "test_unguarded.py", case["source"], KILLPG) == _expected(case)

    def test_windows_mark_does_not_exclude(self, linter, tmp_path):
        case = CASES["platform_marks"]["windows_mark_still_checked"]
        assert _scan_source(linter, tmp_path, "test_windows_marked.py", case["source"], KILLPG) == _expected(case)

    def test_arch_keyword_neither_widen_nor_blocks_exclusion(self, linter, tmp_path):
        # arch filters only narrow a gate: they must not be misread as OS
        # specs, must not widen 'any' to exclude Windows, and must not undo
        # a POSIX-only gate's exclusion.
        exempt = CASES["platform_marks"]["arch_posix_exempt"]["source"]
        still_checked = CASES["platform_marks"]["arch_any_still_checked"]
        assert _scan_source(linter, tmp_path, "test_arch_exempt.py", exempt, SETSID) == []
        assert _scan_source(
            linter, tmp_path, "test_arch_any.py", still_checked["source"], SETSID
        ) == _expected(still_checked)

    def test_module_pytestmark_protects_bodies_not_module_imports(self, linter, tmp_path):
        case = CASES["platform_marks"]["module_pytestmark"]
        assert _scan_source(linter, tmp_path, "test_module_pytestmark.py", case["source"], KILLPG) == []
        # A module pytestmark cannot excuse a module-level POSIX-only import:
        # the file still fails to import on Windows, marks or not.
        assert _scan_source(
            linter, tmp_path, "test_module_pytestmark.py", case["source"], POSIX_IMPORT
        ) == _expected(case)

    def test_class_mark_protects_test_methods(self, linter, tmp_path):
        source = CASES["platform_marks"]["class_mark_protects"]["source"]
        assert _scan_source(linter, tmp_path, "test_class_marked.py", source, KILLPG) == []

    def test_methods_of_non_test_classes_stay_checked(self, linter, tmp_path):
        # pytest collects no Test-less class, so its marks never apply.
        case = CASES["platform_marks"]["non_test_class_still_checked"]
        assert _scan_source(linter, tmp_path, "test_helper_class.py", case["source"], KILLPG) == _expected(case)

    def test_decorated_helper_is_not_a_collected_item(self, linter, tmp_path):
        case = CASES["platform_marks"]["decorated_helper_still_checked"]
        assert _scan_source(linter, tmp_path, "test_helper_fn.py", case["source"], SETSID) == _expected(case)

    def test_default_arguments_stay_checked(self, linter, tmp_path):
        # Default-argument expressions evaluate at collection/import time on
        # every host, outside the protected body span.
        case = CASES["platform_marks"]["default_arguments_still_checked"]
        assert _scan_source(linter, tmp_path, "test_defaults.py", case["source"], SIGKILL) == _expected(case)

    @pytest.mark.parametrize("decorator", [
        "@pytest.mark.platforms('beos')",
        "@pytest.mark.platforms(SPEC)",
        "@pytest.mark.platforms()",
    ])
    def test_unknown_or_dynamic_gates_fail_closed(self, linter, tmp_path, decorator):
        case = CASES["platform_marks"]["unknown_gate_template"]
        source = case["source"].format(decorator=decorator)
        assert _scan_source(linter, tmp_path, "test_fail_closed.py", source, SETSID) == _expected(case)

    @pytest.mark.parametrize("name", CASES["marker_boundaries"])
    def test_runtime_marker_identity_and_last_assignment(self, linter, tmp_path, name):
        case = CASES["marker_boundaries"][name]
        assert _scan_source(
            linter, tmp_path, "test_marker_boundary.py", case["source"], KILLPG
        ) == _expected(case)


# ---------------------------------------------------------------------------
# Platform scope — statically-known os.name / sys.platform conditionals
# ---------------------------------------------------------------------------


class TestPlatformScopeConditionals:
    """Windows-truth-known conditionals excuse only their Windows-dead code."""

    @pytest.mark.parametrize("guard", [
        "if os.name != 'posix':",
        "if os.name == 'nt':",
        "if sys.platform == 'win32':",
    ])
    def test_entry_raise_guard_excuses_the_remaining_body(self, linter, tmp_path, guard):
        source = CASES["conditionals"]["entry_raise_template"]["source"].format(guard=guard)
        assert _scan_source(linter, tmp_path, "guards.py", source, KILLPG) == []
        assert _scan_source(linter, tmp_path, "guards.py", source, SIGKILL) == []

    def test_docstring_then_entry_guard_is_still_entry(self, linter, tmp_path):
        source = CASES["conditionals"]["docstring_then_guard"]["source"]
        assert _scan_source(linter, tmp_path, "guards.py", source, KILLPG) == []

    def test_guard_after_other_statements_is_not_entry(self, linter, tmp_path):
        # Only the FIRST executable statement qualifies; anything later keeps
        # checking (fail closed).
        case = CASES["conditionals"]["guard_after_statements"]
        assert _scan_source(linter, tmp_path, "guards.py", case["source"], KILLPG) == _expected(case)

    def test_entry_return_is_not_a_raise_guard(self, linter, tmp_path):
        # A silent return is a fake success on Windows, not a precondition.
        case = CASES["conditionals"]["entry_return_still_checked"]
        assert _scan_source(linter, tmp_path, "guards.py", case["source"], KILLPG) == _expected(case)

    def test_windows_false_branch_is_excused(self, linter, tmp_path):
        source = CASES["conditionals"]["posix_branch_excused"]["source"]
        assert _scan_source(linter, tmp_path, "branches.py", source, SETSID) == []

    def test_windows_true_branch_stays_checked(self, linter, tmp_path):
        case = CASES["conditionals"]["windows_branch_still_checked"]
        assert _scan_source(linter, tmp_path, "branches.py", case["source"], SETSID) == _expected(case)

    def test_else_branch_of_windows_true_test_is_excused(self, linter, tmp_path):
        source = CASES["conditionals"]["else_branch_excused"]["source"]
        assert _scan_source(linter, tmp_path, "branches.py", source, SIGALRM) == []

    def test_real_fifo_helper_precondition_shape(self, linter, tmp_path):
        """The rollback FIFO helper's shape: a NON-test helper whose entry
        raise-guard makes its SIGALRM handling Windows-unreachable without
        any platforms mark."""
        source = CASES["conditionals"]["fifo_helper_precondition"]["source"]
        assert _scan_source(linter, tmp_path, "fifo.py", source, SIGALRM) == []

    def test_malformed_syntax_falls_back_to_the_full_scan(self, linter, tmp_path):
        """No parse, no spans: the line scanner keeps checking every line —
        platform scope is never granted on a parse failure."""
        case = CASES["conditionals"]["malformed_syntax_still_scanned"]
        assert _scan_source(linter, tmp_path, "test_broken.py", case["source"], KILLPG) == _expected(case)


# ---------------------------------------------------------------------------
# Codec call ownership — mode/encoding read from the call's own arguments
# ---------------------------------------------------------------------------


class TestCodecCallOwnership:
    def test_nested_first_argument_binary_fdopen_is_not_text(self, linter, tmp_path):
        case = CASES["codec_ownership"]["fdopen_binary_nested_first_arg"]
        assert _scan_source(linter, tmp_path, "fdopen_binary.py", case["source"], FDOPEN_TEXT) == []

    def test_keyword_binary_mode_fdopen_is_not_text(self, linter, tmp_path):
        case = CASES["codec_ownership"]["fdopen_keyword_binary"]
        assert _scan_source(linter, tmp_path, "fdopen_kw_binary.py", case["source"], FDOPEN_TEXT) == []

    def test_text_mode_fdopen_still_requires_encoding(self, linter, tmp_path):
        case = CASES["codec_ownership"]["fdopen_text_requires_encoding"]
        assert _scan_source(linter, tmp_path, "fdopen_text.py", case["source"], FDOPEN_TEXT) == _expected(case)

    def test_keyword_text_mode_fdopen_still_requires_encoding(self, linter, tmp_path):
        case = CASES["codec_ownership"]["fdopen_keyword_text_requires_encoding"]
        assert _scan_source(linter, tmp_path, "fdopen_kw_text.py", case["source"], FDOPEN_TEXT) == _expected(case)

    def test_fdopen_with_encoding_is_quiet(self, linter, tmp_path):
        source = "import os\nstream = os.fdopen(watch_fd, 'w', encoding='utf-8')\n"
        assert _scan_source(linter, tmp_path, "fdopen_ok.py", source, FDOPEN_TEXT) == []

    def test_nested_call_encoding_does_not_hide_outer_open(self, linter, tmp_path):
        # The outer text-mode open() lacks encoding=; the inner read's
        # encoding= must not excuse it.
        source = "data = open(p.read_text(encoding='utf-8-sig'), 'w')\n"
        assert _scan_source(linter, tmp_path, "open_outer.py", source, OPEN_TEXT) == [
            (1, "data = open(p.read_text(encoding='utf-8-sig'), 'w')")
        ]


# ---------------------------------------------------------------------------
# text=True with the encoding on a continuation line — AST-bound context
# ---------------------------------------------------------------------------


class TestMultilineCallEncoding:
    """``text=True`` may open a call whose explicit ``encoding=`` sits on a
    later line. The same-line post_filter cannot see that, so scan_file asks
    a per-file AST map bound to the matched keyword's own span; every other
    outcome — encoding missing across all lines, a NEIGHBOR call's encoding,
    same-line encoding — is unchanged."""

    def test_continuation_line_encoding_is_seen(self, linter, tmp_path):
        case = CASES["text_multiline"]["encoded_on_continuation"]
        assert _scan_source(linter, tmp_path, "multiline_encoded.py", case["source"], RULE_NAME) == []

    def test_missing_encoding_across_all_lines_still_flags(self, linter, tmp_path):
        case = CASES["text_multiline"]["unencoded_continuation"]
        assert _scan_source(linter, tmp_path, "multiline_unencoded.py", case["source"], RULE_NAME) == _expected(case)

    def test_neighbor_call_encoding_does_not_excuse(self, linter, tmp_path):
        # The encoding= below belongs to a DIFFERENT subprocess call: the
        # binding is to the call that owns the matched keyword, never to an
        # unrelated nested or neighboring encoding.
        case = CASES["text_multiline"]["neighbor_call_encoded"]
        assert _scan_source(linter, tmp_path, "multiline_neighbor.py", case["source"], RULE_NAME) == _expected(case)

    def test_same_line_encoding_stays_quiet(self, linter, tmp_path):
        case = CASES["text_multiline"]["same_line_encoded"]
        assert _scan_source(linter, tmp_path, "same_line_encoded.py", case["source"], RULE_NAME) == []


# ---------------------------------------------------------------------------
# Generated child code inside a host string — fdopen re-anchored at the match
# ---------------------------------------------------------------------------


class TestGeneratedChildFdopen:
    """A generated child program embedded in a host f-string hides the
    fdopen call from the quote-aware call walker, and the old regex fallback
    misread the mode. The match is re-anchored and its balanced arguments
    read directly: generated binary stays binary, generated text still
    demands encoding=."""

    def test_generated_binary_pipe_is_not_text(self, linter, tmp_path):
        case = CASES["generated_pipes"]["binary_rb"]
        assert _scan_source(linter, tmp_path, "gen_binary.py", case["source"], FDOPEN_TEXT) == []

    def test_generated_text_pipe_still_requires_encoding(self, linter, tmp_path):
        case = CASES["generated_pipes"]["text_r"]
        assert _scan_source(linter, tmp_path, "gen_text.py", case["source"], FDOPEN_TEXT) == _expected(case)


# ---------------------------------------------------------------------------
# Non-platform rules ignore scope entirely — generated child detection stays
# ---------------------------------------------------------------------------


class TestNonPlatformRulesIgnoreScope:
    def test_shebang_rule_fires_inside_marked_test_body(self, linter, tmp_path):
        case = CASES["shebang"]["marked_test_body"]
        assert _scan_source(linter, tmp_path, "test_child.py", case["source"], SHEBANG) == _expected(case)

    def test_shebang_rule_fires_on_generated_child_string_line(self, linter, tmp_path):
        # Generated child code embedded in a single-line string is still
        # scanned line-by-line; the shebang rule has no scope exemption.
        source = 'CHILD = "subprocess.run([\'./gen.sh\'], check=True) # child"\n'
        assert _scan_source(linter, tmp_path, "child_string.py", source, SHEBANG) == [
            (1, 'CHILD = "subprocess.run([\'./gen.sh\'], check=True) # child"')
        ]
