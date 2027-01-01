"""The MCP endpoint (Model Context Protocol), for AI agents: POST /mcp.

Speaks revision 2026-07-28, in which every request stands on its own, and the two revisions before
it, whose clients first send `initialize`. Neither needs a session here. Only tools are offered, and
every answer is one JSON object, which both kinds of client must accept.

https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http

Host names, other websites and the password are checked before this, in api/security.py.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import threading
from collections import deque
from collections.abc import Callable
from typing import Any, cast

from flask import Flask, Response, g, jsonify, request

from lllmm import __version__
from lllmm.api.errors import RequestError
from lllmm.api.routes import integers, json_body
from lllmm.api.validator import Contract
from lllmm.container import Container
from lllmm.domain import LllmmError
from lllmm.logs import cause
from lllmm.mcp.tools import Toolbox, build_tools

log = logging.getLogger(__name__)

PATH = "/mcp"
VERSION = "2026-07-28"
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18")
"""With `initialize`, newest first."""

_META = "io.modelcontextprotocol/"
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_VERSION = -32022

LIST_TTL_MS = 3_600_000
"""The tools change only with the version of the app."""
CALLS = 120
PERIOD = 60.0
"""At most this many tool calls per client in this many seconds."""
MAX_CLIENTS = 1000

INSTRUCTIONS = (
    "LLLMM keeps local copies of chosen Hugging Face models and keeps them in sync. "
    "To add a model: preview_models, check the sizes, then add_models. "
    "To keep more of a model that is there: search_models, get_model, then select_files. "
    "Downloads run in the background and can take hours: see list_downloads. "
    "If nothing happens, get_status says why. Deleting and settings are only in the web page."
)

Json = dict[str, Any]


class ProtocolError(Exception):
    def __init__(self, code: int, message: str, *, status: int = 400, data: Json | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.data = data


class CallLimit:
    """Stops an agent that is stuck in a loop from keeping the app busy."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def take(self, client: str) -> None:
        with self._lock:
            now = self._clock()
            calls = self._calls.pop(client, deque[float]())
            while calls and calls[0] <= now - PERIOD:
                calls.popleft()
            if len(self._calls) >= MAX_CLIENTS:
                del self._calls[next(iter(self._calls))]
            # Put back last, so that the client seen longest ago is the first to be forgotten.
            self._calls[client] = calls
            if len(calls) >= CALLS:
                wait = int(calls[0] + PERIOD - now) + 1
                raise RequestError(
                    f"Too many calls. Wait {wait} seconds and try again.", code="too_many_calls", status=429
                )
            calls.append(now)


def _server_info() -> Json:
    return {"name": "lllmm", "title": "LLLMM", "version": __version__}


def _decoded(value: str) -> str | None:
    """A header that holds a name. Names outside plain ASCII arrive as Base64."""
    if not (value.startswith("=?base64?") and value.endswith("?=")):
        return value
    try:
        return base64.b64decode(value[9:-2], validate=True).decode()
    except (binascii.Error, ValueError):
        return None


def _check_modern(method: str, params: Json, meta: Json) -> None:
    """What revision 2026-07-28 asks of every request."""
    header = request.headers.get("MCP-Protocol-Version")
    version = meta.get(_META + "protocolVersion")
    unsupported = ProtocolError(
        UNSUPPORTED_VERSION, "Unsupported protocol version",
        data={"supported": [VERSION], "requested": version if isinstance(version, str) else header},
    )  # fmt: skip
    if version is None and header != VERSION:
        raise unsupported
    if not isinstance(version, str):
        raise ProtocolError(INVALID_PARAMS, f"_meta needs {_META}protocolVersion")
    if header != version:
        raise ProtocolError(HEADER_MISMATCH, "The MCP-Protocol-Version header does not match the body")
    if version != VERSION:
        raise unsupported
    if not isinstance(meta.get(_META + "clientCapabilities"), dict):
        raise ProtocolError(INVALID_PARAMS, f"_meta needs {_META}clientCapabilities")
    if request.headers.get("Mcp-Method") != method:
        raise ProtocolError(HEADER_MISMATCH, "The Mcp-Method header does not match the body")
    if method == "tools/call":
        name = request.headers.get("Mcp-Name")
        if name is None or _decoded(name) != params.get("name"):
            raise ProtocolError(HEADER_MISMATCH, "The Mcp-Name header does not match the body")


class Server:
    def __init__(self, toolbox: Toolbox, limit: CallLimit) -> None:
        self._toolbox = toolbox
        self._limit = limit

    def view(self) -> Response:
        # Kept out of the log, unless a tool changes something or the request is refused.
        g.quiet = True
        request_id: str | int | None = None
        try:
            try:
                message = json_body()
            except RequestError as error:
                raise ProtocolError(PARSE_ERROR, error.message) from error
            if not isinstance(message, dict):
                raise ProtocolError(INVALID_REQUEST, "Send one JSON-RPC request or notification")
            message = cast(Json, message)
            given = message.get("id")
            if isinstance(given, (str, int)) and not isinstance(given, bool):
                request_id = given
            method = message.get("method")
            if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
                raise ProtocolError(INVALID_REQUEST, "Send one JSON-RPC request or notification")
            if "id" not in message:
                # Such as notifications/initialized. None of them matters here.
                return Response(status=202)
            if request_id is None:
                raise ProtocolError(INVALID_REQUEST, "The id must be text or a whole number")
            result = self._answer(method, message.get("params", {}))
        except ProtocolError as error:
            return self._refusal(request_id, error)
        return jsonify({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _refusal(self, request_id: str | int | None, error: ProtocolError) -> Response:
        body: Json = {"code": error.code, "message": error.message}
        if error.data is not None:
            body["data"] = error.data
        g.problem = f". MCP error {error.code}."
        answer: Json = {"jsonrpc": "2.0", "error": body}
        if request_id is not None:
            answer["id"] = request_id
        response = jsonify(answer)
        response.status_code = error.status
        return response

    def _answer(self, method: str, params: Any) -> Json:
        if not isinstance(params, dict):
            raise ProtocolError(INVALID_PARAMS, "params must be an object")
        params = cast(Json, params)
        meta = params.get("_meta", {})
        if not isinstance(meta, dict):
            raise ProtocolError(INVALID_PARAMS, "_meta must be an object")
        meta = cast(Json, meta)
        header = request.headers.get("MCP-Protocol-Version")
        legacy = _META + "protocolVersion" not in meta and (
            method == "initialize" or header is None or header in LEGACY_VERSIONS
        )
        if legacy:
            return self._legacy(method, params)
        _check_modern(method, params, meta)
        return self._modern(method, params)

    def _modern(self, method: str, params: Json) -> Json:
        # The list is the same for everyone and says nothing about this installation.
        cached: Json = {"ttlMs": LIST_TTL_MS, "cacheScope": "public"}
        match method:
            case "server/discover":
                result: Json = {
                    "supportedVersions": [VERSION],
                    "capabilities": {"tools": {}},
                    "instructions": INSTRUCTIONS,
                    **cached,
                }
            case "tools/list":
                result = {**self._list(params), **cached}
            case "tools/call":
                result = self._call(params)
            case _:
                raise ProtocolError(METHOD_NOT_FOUND, "Method not found", status=404)
        return {"resultType": "complete", **result, "_meta": {_META + "serverInfo": _server_info()}}

    def _legacy(self, method: str, params: Json) -> Json:
        match method:
            case "initialize":
                asked = params.get("protocolVersion")
                return {
                    "protocolVersion": asked if asked in LEGACY_VERSIONS else LEGACY_VERSIONS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": _server_info(),
                    "instructions": INSTRUCTIONS,
                }
            case "ping":
                return {}
            case "tools/list":
                return self._list(params)
            case "tools/call":
                return self._call(params)
            case _:
                # Not 404: to these clients, that means that their session has ended.
                raise ProtocolError(METHOD_NOT_FOUND, "Method not found", status=200)

    def _list(self, params: Json) -> Json:
        if params.get("cursor") is not None:
            # All tools fit on one page, so no cursor was ever given out.
            raise ProtocolError(INVALID_PARAMS, "Invalid cursor", status=200)
        return {"tools": self._toolbox.definitions()}

    def _call(self, params: Json) -> Json:
        name = params.get("name")
        tool = self._toolbox.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise ProtocolError(INVALID_PARAMS, f"Unknown tool: {name}", status=200)
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ProtocolError(INVALID_PARAMS, "arguments must be an object")
        if not tool.read_only:
            g.quiet = False
            g.problem = f". Tool: {tool.name}."
        try:
            self._limit.take(request.remote_addr or "")
            result = self._toolbox.call(tool, integers(arguments))
        except LllmmError as error:
            # Part of the result, and not a protocol error, so that the agent reads it and can react.
            if not tool.read_only:
                g.problem += f" {error.message}{cause(error)}"
            return {"content": [{"type": "text", "text": error.message}], "isError": True}
        except Exception as error:
            log.exception("Unexpected error in the tool %s", tool.name)
            raise ProtocolError(
                INTERNAL_ERROR, "Something went wrong. See the container log.", status=200
            ) from error
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        return {"content": [{"type": "text", "text": text}], "structuredContent": result, "isError": False}


def register(app: Flask, container: Container, contract: Contract, clock: Callable[[], float]) -> None:
    server = Server(build_tools(container, contract), CallLimit(clock))
    # Only POST: there is no session to end, and nothing is sent without being asked.
    app.add_url_rule(PATH, endpoint="mcp", view_func=server.view, methods=["POST"])
