"""Unit tests for ``hermes sessions steer|interrupt`` and finite SIGTERM interrupt."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import signal
from contextlib import asynccontextmanager

import pytest

from hermes_cli import sessions_cmd, sessions_control
from hermes_cli.gateway_chat_view import GatewayChatView
from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.subcommands.sessions import build_sessions_parser


class _FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if not self.responses:
            raise AssertionError(f"Unexpected RPC call: {method} {params}")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _patch_gateway(monkeypatch, client):
    @asynccontextmanager
    async def _connect():
        yield client

    import hermes_cli.gateway_client as gc

    monkeypatch.setattr(gc, "connect_gateway", _connect)


def _parse_sessions(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    build_sessions_parser(sub, cmd_sessions=lambda a, **kw: 0)
    return parser.parse_args(["sessions", *argv])


def test_steer_queued_returns_0_and_json(monkeypatch, capsys):
    client = _FakeClient([
        {"session_id": "s-1", "stored_session_id": "s-1", "execution_generation": 7},
        {"status": "queued", "execution_generation": 7, "authority_epoch": 3},
    ])
    _patch_gateway(monkeypatch, client)

    args = _parse_sessions(["steer", "s-1", "--text", "focus on tests"])
    rc = sessions_cmd.cmd_sessions(args)

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "status": "queued",
        "session_id": "s-1",
        "execution_generation": 7,
        "authority_epoch": 3,
    }
    assert client.calls == [
        ("session.resume", {"session_id": "s-1"}),
        ("session.steer", {"session_id": "s-1", "execution_generation": 7, "text": "focus on tests"}),
    ]


def test_steer_rejected_returns_2_and_preserves_delivered(monkeypatch, capsys):
    client = _FakeClient([
        {"session_id": "s-2", "stored_session_id": "s-2", "execution_generation": 4},
        {"status": "rejected", "execution_generation": 4, "authority_epoch": 9, "delivered": False},
    ])
    _patch_gateway(monkeypatch, client)

    args = _parse_sessions(["steer", "s-2", "--text", "hello"])
    rc = sessions_control.cmd_steer(args)

    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "status": "rejected",
        "session_id": "s-2",
        "execution_generation": 4,
        "authority_epoch": 9,
        "delivered": False,
    }


def test_steer_stale_generation_returns_1(monkeypatch, capsys):
    client = _FakeClient([
        {"session_id": "s-3", "stored_session_id": "s-3", "execution_generation": 2},
        GatewayClientError("stale_generation"),
    ])
    _patch_gateway(monkeypatch, client)

    args = _parse_sessions(["steer", "s-3", "--text", "pivot"])
    rc = sessions_control.cmd_steer(args)

    assert rc == 1
    assert "stale_generation" in capsys.readouterr().err


def test_steer_reads_text_from_stdin_and_rejects_whitespace(monkeypatch, capsys):
    client = _FakeClient([
        {"session_id": "s-4", "stored_session_id": "s-4", "execution_generation": 5},
        {"status": "queued", "execution_generation": 5, "authority_epoch": 1},
    ])
    _patch_gateway(monkeypatch, client)
    monkeypatch.setattr("sys.stdin", io.StringIO("line one\nline two\n"))

    args = _parse_sessions(["steer", "s-4", "--text-file", "-"])
    rc = sessions_control.cmd_steer(args)

    assert rc == 0
    assert client.calls[1] == (
        "session.steer",
        {"session_id": "s-4", "execution_generation": 5, "text": "line one\nline two\n"},
    )

    # Whitespace-only must fail without touching the gateway
    monkeypatch.setattr("sys.stdin", io.StringIO("   \n\t  "))
    rc_blank = sessions_control.cmd_steer(_parse_sessions(["steer", "s-4", "--text-file", "-"]))
    assert rc_blank == 1
    assert "empty" in capsys.readouterr().err.lower()

    rc_blank_arg = sessions_control.cmd_steer(_parse_sessions(["steer", "s-4", "--text", "   "]))
    assert rc_blank_arg == 1


def test_interrupt_success_hold_queue_and_error(monkeypatch, capsys):
    client = _FakeClient([
        GatewayClientError("not_found"),
        {"session_id": "s-title", "stored_session_id": "s-title", "execution_generation": 11},
        {"status": "interrupted", "interrupted": True, "hold_stored": True},
    ])
    _patch_gateway(monkeypatch, client)

    args = _parse_sessions(["interrupt", "My Session", "--hold-queue", "--json"])
    rc = sessions_cmd.cmd_sessions(args)

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "session_id": "s-title",
        "execution_generation": 11,
        "status": "interrupted",
        "interrupted": True,
        "hold_stored": True,
    }
    assert client.calls == [
        ("session.resume", {"session_id": "My Session"}),
        ("session.resume", {"title": "My Session"}),
        ("session.interrupt", {"session_id": "s-title", "execution_generation": 11, "hold_queue": True}),
    ]

    err_client = _FakeClient([
        {"session_id": "s-err", "stored_session_id": "s-err", "execution_generation": 1},
        GatewayClientError("stale_generation"),
    ])
    _patch_gateway(monkeypatch, err_client)
    rc_err = sessions_control.cmd_interrupt(_parse_sessions(["interrupt", "s-err"]))
    assert rc_err == 1
    assert "stale_generation" in capsys.readouterr().err


@pytest.mark.parametrize("interrupt_error", [None, GatewayClientError("stale_generation")])
def test_finite_sigterm_sends_interrupt_and_cleans_up_handler(monkeypatch, interrupt_error):
    rpc_calls = []

    class _ViewClient:
        async def rpc(self, method, **params):
            rpc_calls.append((method, params))
            if method == "session.interrupt" and interrupt_error is not None:
                raise interrupt_error
            return {"status": "interrupted"}

    async def _run():
        loop = asyncio.get_running_loop()
        added = {}
        removed = []

        orig_add = loop.add_signal_handler
        orig_remove = loop.remove_signal_handler

        def _fake_add(sig, cb, *args):
            added[sig] = (cb, args)
            return orig_add(sig, cb, *args)

        def _fake_remove(sig):
            removed.append(sig)
            return orig_remove(sig)

        monkeypatch.setattr(loop, "add_signal_handler", _fake_add)
        monkeypatch.setattr(loop, "remove_signal_handler", _fake_remove)

        snapshot = {"stored_session_id": "sess-sig", "execution_generation": 9, "prompts": [], "pending": []}
        view = GatewayChatView(_ViewClient(), snapshot, quiet=True)

        async def _fake_submit(_query):
            return {"admission_id": "adm-1"}

        async def _fake_settled(_admission):
            return {"failed": False, "interrupted": False}

        async def _fake_render():
            while True:
                await asyncio.sleep(10)

        monkeypatch.setattr(view, "submit", _fake_submit)
        monkeypatch.setattr(view, "_settled_result", _fake_settled)
        monkeypatch.setattr(view, "render", _fake_render)

        task = asyncio.create_task(view.run("hi", oneshot=True))
        await asyncio.sleep(0.05)
        assert signal.SIGTERM in added
        cb, cb_args = added[signal.SIGTERM]
        cb(*cb_args)
        await asyncio.sleep(0.05)
        assert view._sigterm_requested is True
        assert rpc_calls == [
            ("session.interrupt", {"session_id": "sess-sig", "execution_generation": 9})
        ]

        # Settle the finite admission
        view.completions["adm-1"] = {"outcome": "cancelled", "text": ""}
        view.changed.set()
        exit_code = await task
        assert exit_code == 130
        assert signal.SIGTERM in removed

    asyncio.run(_run())


def test_finite_sigterm_handler_removed_in_finally_without_signal(monkeypatch):
    class _ViewClient:
        async def rpc(self, method, **params):
            raise AssertionError(f"unexpected {method}")

    async def _run():
        loop = asyncio.get_running_loop()
        removed = []
        orig_remove = loop.remove_signal_handler

        def _fake_remove(sig):
            removed.append(sig)
            return orig_remove(sig)

        monkeypatch.setattr(loop, "remove_signal_handler", _fake_remove)

        snapshot = {"stored_session_id": "sess-clean", "execution_generation": 2, "prompts": [], "pending": []}
        view = GatewayChatView(_ViewClient(), snapshot, quiet=True)

        async def _fake_submit(_query):
            return {"admission_id": "adm-2"}

        async def _fake_settled(_admission):
            return {"failed": False, "interrupted": False}

        async def _fake_render():
            while True:
                await asyncio.sleep(10)

        monkeypatch.setattr(view, "submit", _fake_submit)
        monkeypatch.setattr(view, "_settled_result", _fake_settled)
        monkeypatch.setattr(view, "render", _fake_render)

        task = asyncio.create_task(view.run("hi", oneshot=True))
        await asyncio.sleep(0.05)
        view.completions["adm-2"] = {"outcome": "completed", "text": "done"}
        view.changed.set()
        exit_code = await task
        assert exit_code == 0
        assert view._sigterm_requested is False
        assert removed == [signal.SIGTERM]

    asyncio.run(_run())
