"""Encoding-direction diagnostics through the real file scanner, not a cloned loop."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

READ = "read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')"
WRITE = "write with encoding='utf-8-sig' (emits a BOM)"

# Scanner source inputs whose bytes ARE codec-rule matches live as inert data
# in this corpus (loaded utf-8-sig below): the checker scans only .py files,
# so the corpus keeps this module scannable by the rules it tests, while the
# case still runs through the real scan_file() on a written input file.
CORPUS_PATH = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "windows_footgun_cases.json"
)
CASES = json.loads(CORPUS_PATH.read_text(encoding="utf-8-sig"))


@pytest.fixture(scope="module")
def linter():
    path = Path(__file__).resolve().parents[2] / "scripts/check-windows-footguns.py"
    spec = importlib.util.spec_from_file_location("encoding_footguns", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source,expected", [
    ('data = path.read_text(encoding="utf-8")', [(1, READ)]),
    ("with open(path, 'r', encoding='utf-8') as f:", [(1, READ)]),
    ("with open(path, encoding='utf-8') as f:", [(1, READ)]),
    ("f = os.fdopen(fd, 'r', encoding='utf-8')", [(1, READ)]),
    ('data = path.read_text(encoding="utf_8")', [(1, READ)]),
    ("with open(path, mode='r', encoding='utf-8') as f:", [(1, READ)]),
    ('path.read_text(encoding="utf-8-sig")', []),
    ('Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")', []),
    ("with open('/sys/fs/cgroup/cgroup.procs', encoding='utf-8') as f:", []),
    ('Path(proc_root, "stat").read_text(encoding="utf-8")  # /proc/ in prose only', [(1, READ)]),
    ('path.write_text(data, encoding="utf-8")', []),
    ("open(path, 'w', encoding='utf-8')", []),
    ("open(path, 'a', encoding='utf-8')", []),
    ("open(path, 'r+', encoding='utf-8')", []),
    ("subprocess.run(cmd, text=True, encoding='utf-8')", []),
    ("path.read_text(encoding='utf-8')  # windows-footgun: ok — owned file", []),
    ("# use path.read_text(encoding='utf-8') here", []),
    ('path.write_text(data, encoding="utf-8-sig")', [(1, WRITE)]),
    ("open(path, 'w', encoding='utf-8-sig')", [(1, WRITE)]),
    ("open(path, 'a', encoding='utf-8-sig')", [(1, WRITE)]),
    ("os.fdopen(fd, 'w', encoding='utf-8-sig')", [(1, WRITE)]),
    ('path.open("a", encoding="utf-8-sig")', [(1, WRITE)]),
    ('path.open("a+", encoding="utf-8-sig")', [(1, WRITE)]),
    ('path.open("r+", encoding="utf-8-sig")', [(1, WRITE)]),
    ('path.write_text(data, encoding="utf_8_sig")', [(1, WRITE)]),
    ("open(path, 'r', encoding='utf-8-sig')", []),
    ("open(path, encoding='utf-8-sig')", []),
    ("codec = 'utf-8-sig'", []),
    ('open(os.path.join(root, "install-stamp.json"), encoding="utf-8-sig")', []),
    ('path.open("r", encoding="utf-8-sig")', []),
    ('path.open("a", encoding="utf-8")', []),
    ('something.open(encoding="utf-8")', []),
    ("path.write_text(data, encoding='utf-8-sig')  # windows-footgun: ok — BOM required", []),
    ("open(p, 'x', encoding='utf-8-sig')", [(1, WRITE)]),
    ("enc = 'utf-8'", []),
    ("path.read_text(encoding='utf-8') # merely mentions windows-footgun", [(1, READ)]),
    ("path.read_text(encoding='utf-8') if hasattr(path, 'read_text') else ''", [(1, READ)]),
    ("path.read_text(encoding='utf-8') if sys.platform != 'win32' else ''", []),
    ('"""Example:\npath.read_text(encoding="utf-8")\n"""\npath.read_text(encoding="utf-8")', [(4, READ)]),
    # Call ownership: an encoding= belongs to the innermost enclosing call, so
    # a valid nested read+write pair is silent, an invalid INNER read with a
    # valid outer write flags the read, and an invalid OUTER write with a valid
    # inner read still flags the write even though the first regex match on the
    # line belongs to the read.
    ("Path('out').write_text(Path('in').read_text(encoding='utf-8-sig'), encoding='utf-8')", []),
    ("Path('out').write_text(Path('in').read_text(encoding='utf-8'), encoding='utf-8')", [(1, READ)]),
    ("Path('out').write_text(Path('in').read_text(encoding='utf-8-sig'), encoding='utf-8-sig')", [(1, WRITE)]),
    # Keyword order must not matter for mode resolution.
    ("open(p, encoding='utf-8', mode='w')", []),
    ("os.fdopen(fd, encoding='utf-8', mode='r')", [(1, READ)]),
    # Method identity survives complex receivers: `(base / 'cfg').open(...)` and
    # `Path('x').open(...)` are Path.open METHOD calls (mode is the FIRST
    # positional, mode= keyword works), never builtins open — so an append or
    # write with plain utf-8 is NOT a read, a genuine method read still flags,
    # and a BOM-emitting method write is caught exactly like a builtin one.
    ("from pathlib import Path\nwith (Path('root') / 'cfg').open('a', encoding='utf-8') as stream:\n    pass\n", []),
    ("from pathlib import Path\nwith (Path('root') / 'cfg').open('r', encoding='utf-8') as stream:\n    pass\n", [(2, READ)]),
    ("(make_path()).open('r', encoding='utf-8')", [(1, READ)]),
    ("(cache[index] / 'f').open(mode='a', encoding='utf-8')", []),
    ("Path('x').open('w', encoding='utf-8-sig')", [(1, WRITE)]),
    ("Path('x').open('a', encoding='utf-8-sig')", [(1, WRITE)]),
])
def test_encoding_diagnostics(linter, tmp_path, source, expected):
    path = tmp_path / "input.py"
    path.write_text(source + "\n", encoding="utf-8")
    rules = [rule for rule in linter.FOOTGUNS if rule.name in {READ, WRITE}]
    assert {rule.name for rule in rules} == {READ, WRITE}
    assert [(line, rule.name) for line, _, rule in linter.scan_file(path, rules)] == expected


def test_codec_rules_stay_active_inside_platform_marked_test_body(linter, tmp_path):
    """Platform scope excuses only POSIX-only rules: a collected test body a
    platforms('posix') gate keeps off Windows still answers to the codec
    policy line by line — a BOM-emitting write and a BOM-intolerant read
    are flagged exactly as outside any mark."""
    case = CASES["codec_policy"]["platform_marked_body"]
    path = tmp_path / "test_codec_policy.py"
    path.write_text(case["source"], encoding="utf-8")
    rules = [rule for rule in linter.FOOTGUNS if rule.name in {READ, WRITE}]
    assert [(line, rule.name) for line, _, rule in linter.scan_file(path, rules)] == [
        (line, READ if kind == "read" else WRITE) for line, kind in case["expected"]
    ]
