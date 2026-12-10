"""The committed prompt-surface snapshot and the PR-review diff that reads it.

``tests/fixtures/prompt_surface/`` holds the system prompt and ``tools[]`` array a stock install
sends on each surface (see ``scripts/ci/prompt_surface.py``). The snapshot is the review artifact:
``.github/workflows/repo-guards.yml`` summarises its base->head diff on the PR, and the
prompt-surface-review ruleset requires a hermes-agent-core approval to merge changes to it, so a
change to the surface lands as a reviewable diff of real prompt text and real schemas.

Regenerate with ``scripts/run-in-hermes-env python scripts/ci/prompt_surface.py render``.
"""

from __future__ import annotations

import filecmp
import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("prompt_surface", REPO / "scripts" / "ci" / "prompt_surface.py")
assert _spec is not None and _spec.loader is not None
prompt_surface = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prompt_surface)


def _tree_differences(left: Path, right: Path) -> list[str]:
    cmp = filecmp.dircmp(left, right)
    out = [f"only in committed: {n}" for n in cmp.left_only] + [f"not committed: {n}" for n in cmp.right_only]
    _, mismatch, errors = filecmp.cmpfiles(left, right, cmp.common_files, shallow=False)
    out += [f"stale: {n}" for n in mismatch + errors]
    for sub in cmp.common_dirs:
        out += [f"{sub}/{d}" for d in _tree_differences(left / sub, right / sub)]
    return out


@pytest.fixture(scope="module")
def rendered_baseline(tmp_path_factory) -> Path:
    """Render the whole surface once per module.

    The environment-invariance tests below compare their fresh render against this baseline,
    not the committed artifact: they pin that two renders agree even when the committed
    snapshot is behind the checkout.
    """
    rendered = tmp_path_factory.mktemp("prompt_surface_baseline") / "prompt_surface"
    exit_code = prompt_surface.render(rendered)
    assert exit_code == 0, f"prompt_surface.render failed with exit code {exit_code}"
    return rendered


def test_render_ignores_workspaces_above_the_throwaway_home(tmp_path, monkeypatch, rendered_baseline):
    outer = tmp_path / "project"
    temp = outer / "tmp"
    temp.mkdir(parents=True)
    (outer / "pyproject.toml").write_text('[project]\nname = "outer"\n', encoding="utf-8")
    (outer / ".git").mkdir()
    (outer / "outer.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    rendered = tmp_path / "snapshot"
    assert prompt_surface.render(rendered) == 0
    assert _tree_differences(rendered_baseline, rendered) == []


# Not "posix" yet: the macOS lane would run it, and the render dies at the sys.platform pin there.
@pytest.mark.platforms("linux")
def test_render_is_unchanged_under_a_symlinked_temp_dir(tmp_path, monkeypatch, rendered_baseline):
    """macOS temp dirs sit behind a symlink (/tmp, /var/folders); the unresolved path must not reach the snapshot."""
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "link"))

    rendered = tmp_path / "snapshot"
    assert prompt_surface.render(rendered) == 0
    assert _tree_differences(rendered_baseline, rendered) == []


def test_snapshot_is_checked_out_with_the_lf_that_render_writes():
    """render() writes LF on every host and the check above compares bytes, so a Windows clone with
    core.autocrlf=true must not check the committed snapshot out as CRLF."""
    files = "\n".join(p.relative_to(REPO).as_posix() for p in prompt_surface.SNAPSHOT.rglob("*") if p.is_file())
    attrs = subprocess.run(["git", "check-attr", "--stdin", "eol"], cwd=REPO, input=files,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    assert attrs and [line for line in attrs if not line.endswith(": eol: lf")] == []


def test_summary_names_the_surface_and_tool_that_changed(tmp_path):
    base = prompt_surface.SNAPSHOT
    head = tmp_path / "head"
    shutil.copytree(base, head)
    prompt = head / "prompts" / "cli.claude.txt"
    text = prompt.read_text(encoding="utf-8-sig")
    prompt.write_text(text.replace("# Finishing the job", "# Finish every job"), encoding="utf-8")
    tool = head / "tools" / "write_file.json"
    text = tool.read_text(encoding="utf-8-sig")
    tool.write_text(text.replace('"description": "', '"description": "Prefer patch. ', 1), encoding="utf-8")

    summary = prompt_surface.summarize(base, head)

    assert "| cli.claude |" in summary and "+# Finish every job" in summary
    assert "`write_file`: description +" in summary
    assert prompt_surface.summarize(base, base) == ""
