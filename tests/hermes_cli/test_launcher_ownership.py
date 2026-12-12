"""``_owns_launcher`` must not claim a system wrapper that another user owns."""
import os

import pytest

from hermes_cli._launchers import _owns_launcher


@pytest.mark.platforms("posix")
def test_owns_launcher_ignores_foreign_owned_system_wrapper(tmp_path, monkeypatch):
    """A root-owned system wrapper (e.g. /usr/local/bin/hermes) that dispatches to
    the install must not be claimed as owned by a non-root service user."""
    root = tmp_path / "hermes-agent"
    wrapper = tmp_path / "hermes"
    wrapper.write_text(f'#!/bin/sh\nexec {root / ".hermes/bin/hermes"} "$@"\n', encoding="utf-8")
    assert _owns_launcher(wrapper, root) is True
    monkeypatch.setattr(os, "geteuid", lambda: wrapper.lstat().st_uid + 1)
    assert _owns_launcher(wrapper, root) is False
