"""``hermes sessions steer`` / ``hermes sessions interrupt``: headless gateway turn controls.

Both subcommands route through the gateway's ``execution_generation``-fenced RPCs
(``session.steer`` and ``session.interrupt``) without opening ``state.db`` directly.
"""
from __future__ import annotations

import json
import sys


def _read_steer_text(args) -> str:
    """Resolve steer text from ``--text`` or ``--text-file -`` (stdin), rejecting blank input."""
    text_file = getattr(args, "text_file", None)
    if text_file is not None:
        if text_file != "-":
            raise ValueError("--text-file only supports '-' (stdin).")
        raw = sys.stdin.read()
    else:
        raw = getattr(args, "text", None) or ""
    if not raw.strip():
        raise ValueError("Steer text must not be empty or whitespace-only.")
    return raw


async def _steer(args, text: str) -> int:
    from hermes_cli.gateway_client import connect_gateway
    from hermes_cli.sessions_discard import _resume

    async with connect_gateway() as client:
        snapshot = await _resume(client, args.session)
        session_id = snapshot.get("session_id") or snapshot["stored_session_id"]
        execution_generation = snapshot.get("execution_generation", 0)
        result = await client.rpc(
            "session.steer",
            session_id=session_id,
            execution_generation=execution_generation,
            text=text,
        )
    status = result.get("status") if isinstance(result, dict) else None
    payload = {
        "status": status,
        "session_id": session_id,
        "execution_generation": (
            result.get("execution_generation", execution_generation)
            if isinstance(result, dict)
            else execution_generation
        ),
        "authority_epoch": result.get("authority_epoch") if isinstance(result, dict) else None,
    }
    if isinstance(result, dict) and "delivered" in result:
        payload["delivered"] = result["delivered"]
    print(json.dumps(payload))
    if status == "queued":
        return 0
    if status == "rejected":
        return 2
    return 1


async def _interrupt(args) -> int:
    from hermes_cli.gateway_client import connect_gateway
    from hermes_cli.sessions_discard import _resume

    async with connect_gateway() as client:
        snapshot = await _resume(client, args.session)
        session_id = snapshot.get("session_id") or snapshot["stored_session_id"]
        execution_generation = snapshot.get("execution_generation", 0)
        params = {
            "session_id": session_id,
            "execution_generation": execution_generation,
        }
        if getattr(args, "hold_queue", False):
            params["hold_queue"] = True
        result = await client.rpc("session.interrupt", **params)
    payload = {
        "session_id": session_id,
        "execution_generation": execution_generation,
        **(result if isinstance(result, dict) else {"result": result}),
    }
    print(json.dumps(payload))
    return 0


def add_control_parsers(sessions_subparsers) -> None:
    from hermes_cli.subcommands._shared import add_json_flag

    steer = sessions_subparsers.add_parser(
        "steer",
        help="Inject steering text into a running session turn without interrupting it",
        description="Resolves the session via the gateway and calls generation-fenced "
            "`session.steer`. Prints JSON result; exits 0 when queued, 2 when rejected, "
            "1 on gateway or stale_generation error.",
    )
    steer.add_argument("session", help="Session ID or title")
    text_group = steer.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", help="Steering text to inject into the active turn")
    text_group.add_argument(
        "--text-file",
        metavar="PATH",
        help="Pass '-' to read steering text from stdin",
    )

    interrupt = sessions_subparsers.add_parser(
        "interrupt",
        help="Interrupt a running session turn via the gateway",
        description="Resolves the session via the gateway and calls generation-fenced "
            "`session.interrupt`. Prints JSON handle; exits 0 on success, 1 on error.",
    )
    interrupt.add_argument("session", help="Session ID or title")
    interrupt.add_argument(
        "--hold-queue",
        action="store_true",
        help="Hold queued follow-up prompts instead of draining them after interrupting",
    )
    add_json_flag(interrupt, "Emit machine-readable JSON output")


def cmd_steer(args) -> int:
    import asyncio
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError

    try:
        text = _read_steer_text(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    try:
        return asyncio.run(_steer(args, text))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print("Error: " + message, file=sys.stderr)
        return 1


def cmd_interrupt(args) -> int:
    import asyncio
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError

    try:
        return asyncio.run(_interrupt(args))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print("Error: " + message, file=sys.stderr)
        return 1
