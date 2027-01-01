"""The official MCP client against the real web server, in both eras of the protocol."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from waitress.server import create_server

from lllmm.container import Container
from lllmm.web.app import create_app

REPO = "bartowski/Llama-3.3-70B-Instruct-GGUF"


@pytest.fixture
def url(app: Container) -> Iterator[str]:
    app.runner.start()
    locked = dataclasses.replace(app, config=dataclasses.replace(app.config, password="pw"))
    server: Any = create_server(create_app(locked), host="127.0.0.1", port=0, threads=4, map={})
    threading.Thread(target=server.run, daemon=True).start()
    yield f"http://127.0.0.1:{server.effective_port}/mcp"
    server.close()


@pytest.mark.parametrize(("mode", "version"), [("auto", "2026-07-28"), ("legacy", "2025-11-25")])
def test_official_client(url: str, mode: Any, version: str) -> None:
    async def use() -> None:
        async with httpx2.AsyncClient(headers={"Authorization": "Bearer pw"}) as http:
            async with Client(streamable_http_client(url, http_client=http), mode=mode) as client:
                assert client.protocol_version == version
                assert len((await client.list_tools()).tools) == 12
                # The client checks each answer against the output schema.
                preview = await client.call_tool("preview_models", {"repos": [REPO]})
                assert preview.structured_content
                added = await client.call_tool(
                    "add_models",
                    {"preview_id": preview.structured_content["id"], "models": [{"repo_id": REPO}]},
                )
                assert not added.is_error
                found = await client.call_tool("search_files", {"query": "q4_k_m"})
                assert found.structured_content and found.structured_content["total"] >= 1
                assert (await client.call_tool("get_model", {"model_id": 99})).is_error

    asyncio.run(asyncio.wait_for(use(), 30))
