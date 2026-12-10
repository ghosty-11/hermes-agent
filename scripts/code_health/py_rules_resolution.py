"""HX019: resource discovery outside the canonical platform resolver.

Selected tools can live outside an arbitrary process's PATH. A bare lookup can miss
the selected tool or choose an unmanaged copy. Every canonical ``shutil.which`` call
is therefore a discovery site, whatever command it names.

``canonical_tree`` resolves module/from-import aliases and shadowing. A list or tuple
joining at least two known install-directory fragments is discovery data; plain prose
and a single fragment are not. Star imports, getattr-based calls and injected module
globals are outside this detector.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable

from scripts.code_health.py_ast import Ctx

# Fragments of the well-known install dirs a hand-built PATH table stitches together; the
# joined string constants of one list/tuple carrying two or more of them is a resolver table.
_KNOWN_PATH_FRAGMENTS = (
    ".local/bin",
    ".cargo/bin",
    "/opt/homebrew/bin",
    "LOCALAPPDATA",
    "scoop",
    "WinGet",
)


def _is_which(call: ast.Call) -> bool:
    """A canonical ``shutil.which`` call: the imported module, under any alias."""
    func = call.func
    if not isinstance(func, ast.Attribute):
        return False
    root = func.value
    return (isinstance(root, ast.Name) and root.id == "shutil"
            and func.attr == "which" and getattr(root, "imported", False))


def _is_path_table(node: ast.List | ast.Tuple) -> bool:
    joined = "/".join(child.value for child in ast.walk(node)
                      if isinstance(child, ast.Constant) and isinstance(child.value, str))
    return sum(fragment in joined for fragment in _KNOWN_PATH_FRAGMENTS) >= 2


def managed_runtime_by_path(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    """Every ``shutil.which`` call and every literal that reads as a hand-built PATH table."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if _is_which(node):
                yield node.lineno
        elif isinstance(node, (ast.List, ast.Tuple)) and _is_path_table(node):
            yield node.lineno
