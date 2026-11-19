"""A prepared Telegram SDK must leave a usable handler after native dependency admission."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_dependency_admission_rebinds_a_usable_update_handler(tmp_path):
    # A child cannot inherit gateway conftest's synthetic SDK modules. Missing optional SDKs
    # skip; an installed but broken SDK or failed native admission remains a test failure.
    script = """
import sys
try:
    import telegram
except ModuleNotFoundError as exc:
    if exc.name == 'telegram':
        raise SystemExit(77)
    raise
sys.path.insert(0, sys.argv[1])
from typing import Any
from plugins.platforms.telegram import adapter

class OwnedUpdate:
    pass

async def callback(update, context):
    raise AssertionError('Matching must not dispatch a callback')

adapter.TELEGRAM_AVAILABLE = False
adapter.TypeHandler = Any
assert adapter.check_telegram_requirements()
handler = adapter.TypeHandler(OwnedUpdate, callback)
assert handler.check_update(OwnedUpdate()) is True
assert handler.check_update(object()) is False
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(Path(__file__).resolve().parents[2])],
        env={**os.environ, "HERMES_HOME": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    if result.returncode == 77:
        pytest.skip("The optional Telegram SDK is not installed in this test interpreter")
    assert result.returncode == 0, result.stdout + result.stderr
