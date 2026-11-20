"""Update retries use the same dependency transaction as a newly pulled tree."""

import subprocess
from types import SimpleNamespace

import pytest

import pm
from hermes_cli import main, update_cmd






@pytest.mark.parametrize("failure,exception,code", [
    (None, None, 0), (SystemExit(3), SystemExit, 3),
    (SystemExit(None), SystemExit, 1), (RuntimeError("tail exploded"), RuntimeError, 1),
    (pm.InstallError("venv", "conflict"), SystemExit, 1),
    (subprocess.CalledProcessError(23, ["python", "-m", "hermes_cli.source_build"]), SystemExit, 1),
])
@pytest.mark.parametrize("reexec", [False, True])
def test_command_reports_outcome_and_releases_real_lock(tmp_path, monkeypatch, failure, exception, code, reexec):
    from hermes_cli import update_lock, update_receipt

    checkout = tmp_path / "checkout"
    checkout.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_UPDATE_REEXEC", "1" if reexec else "")
    monkeypatch.setattr("os._exit", lambda *_: pytest.fail("normal cleanup bypassed"))
    monkeypatch.setattr(main, "_update_preflight_handled", lambda args: False)
    monkeypatch.setattr(main, "_install_hangup_protection", lambda **kw: None)
    monkeypatch.setattr(main, "_finalize_update_output", lambda *_: None)
    monkeypatch.setattr(main, "PROJECT_ROOT", checkout)

    def fail(args, gateway_mode):
        assert update_lock.update_marker_path().is_file()
        update_receipt.begin_update_receipt()
        if failure is not None:
            raise failure

    monkeypatch.setattr(update_cmd, "_cmd_update_impl", fail)
    if exception is None:
        main.cmd_update(SimpleNamespace(gateway=True))
    else:
        with pytest.raises(exception) as error:
            main.cmd_update(SimpleNamespace(gateway=True))
        if exception is SystemExit:
            assert error.value.code == (failure.code if isinstance(failure, SystemExit) else code)
    receipt = update_receipt.read_latest_receipt()
    assert receipt is not None
    assert receipt["exit_code"] == code
    assert receipt["outcome"] == ("failed" if code else "success")
    if code:
        assert (tmp_path / ".update_exit_code").read_text(encoding="utf-8-sig").strip() == "1"
    lock = update_lock.UpdateLock(install_root=checkout)
    assert lock.acquire()
    lock.release()
