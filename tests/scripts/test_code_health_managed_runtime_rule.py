"""Managed-runtime discovery is enforced through the native code-health verdict."""
from __future__ import annotations

import ast

import pytest

from scripts.code_health.config import RULES_BY_ID, rule_applies
from scripts.code_health.py_rules import CHECKERS, Ctx, canonical_tree
from tests.scripts.test_code_health import _commit, _repo, _verdict

_PROBE = "import shutil\n\nNODE = shutil.which('node')\n"


def _hits(src: str) -> list[int]:
    return sorted(set(CHECKERS["HX019"](canonical_tree(ast.parse(src)), Ctx())))


@pytest.mark.parametrize("src,expected_lines", [
    ("import shutil\nNODE = shutil.which('node')\n", [2]),
    ("import shutil as sp\nNODE = sp.which('curl')\n", [2]),
    ("from shutil import which\nNODE = which('node')\n", [2]),
    ("from shutil import which as locate\nNODE = locate(cmd='node', path=extra)\n", [2]),
    ("import shutil\n\ndef f(cmd):\n    return shutil.which(cmd)\n", [4]),
    ("NODE_DIRS = ('~/.local/bin', '/opt/homebrew/bin')\n", [1]),
])
def test_discovery_site_is_flagged(src, expected_lines):
    assert _hits(src) == expected_lines


@pytest.mark.parametrize("src", [
    # a shadowing binding is not the shutil API (the loose name match's false positives)
    "def which(cmd):\n    return cmd\nNODE = which('node')\n",
    "def f(which):\n    return which('node')\n",
    "def f(pool):\n    return pool.which('node')\n",
    "import shutil\nshutil = shim()\nNODE = shutil.which('node')\n",
    # prose and ordinary data are not discovery: a plain string is not a table, and one
    # fragment (or none) is not a resolver
    '"""\n...shutil.which("npm")...\n~/.local/bin and ~/.cargo/bin\n"""\n',
    "NODE_DIRS = ('~/.local/bin',)\n",
    "COMMANDS = ('uv', 'node', 'npm', 'npx', 'pnpm')\n",
])
def test_non_discovery_is_not_flagged(src):
    assert not _hits(src), src


@pytest.mark.parametrize("path, applies", [
    ("hermes_cli/main_tui_launch.py", True), ("hermes_constants.py", True),
    ("hermes_platform/host/products.py", True),
    ("hermes_platform/resolver/core.py", False), ("plugins/platforms/slack/adapter.py", False),
    ("tests/test_x.py", False), ("scripts/maintain.py", False),
])
def test_scope_is_product_code(path, applies):
    assert rule_applies(RULES_BY_ID["HX019"], path) is applies


@pytest.mark.parametrize("path", ["tools/probe.py", "hermes_platform/host/products.py"])
def test_new_bare_managed_runtime_discovery_blocks(tmp_path, capsys, path):
    repo, base = _repo(tmp_path)
    code, output = _verdict(repo, base, {path: _PROBE}, capsys)
    assert code == 1, output
    assert "HX019" in output and path in output, output


def test_existing_site_is_grandfathered(tmp_path, capsys):
    repo, _ = _repo(tmp_path)
    base = _commit(repo, {"tools/probe.py": _PROBE})
    code, out = _verdict(repo, base, {"tools/probe.py": _PROBE + "\nMORE = 1\n"}, capsys)
    assert code == 0 and "HX019" not in out, out


def test_reasoned_allow_silences_a_new_site(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    allowed = _PROBE.replace("NODE = shutil.which('node')",
                             "NODE = shutil.which('node')  # health: allow HX019"
                             " -- the model's terminal subshell")
    code, out = _verdict(repo, base, {"tools/probe.py": allowed}, capsys)
    assert code == 0 and "the model's terminal subshell" in out, out


def test_head_cannot_relax_the_enforcement_switch(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    head = {"tools/probe.py": _PROBE, "scripts/code_health/config.py": 'ENFORCEMENT = "off"\n'}
    code, out = _verdict(repo, base, head, capsys)
    assert code == 1 and "HX019" in out, out
