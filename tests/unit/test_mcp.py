"""The MCP endpoint: the protocol, and what each tool does."""

from __future__ import annotations

import base64
import dataclasses
import json
import logging
from collections.abc import Callable
from typing import Any

import jsonschema
import pytest
from werkzeug.test import TestResponse

from lllmm.container import Container
from lllmm.domain import Conflict
from lllmm.mcp import server, tools
from lllmm.web.app import create_app
from tests.support.seed import seed
from tests.support.waiting import eventually

V = "2026-07-28"
META = {
    "io.modelcontextprotocol/protocolVersion": V,
    "io.modelcontextprotocol/clientCapabilities": {},
}
GGUF = "bartowski/Llama-3.3-70B-Instruct-GGUF"


class Agent:
    def __init__(self, app: Container) -> None:
        self.now = 0.0
        self.client = create_app(app, clock=lambda: self.now).test_client()
        listed = self.send("tools/list").get_json()["result"]["tools"]
        self.tools: dict[str, Any] = {t["name"]: t for t in listed}

    def send(
        self, method: str, params: dict[str, Any] | None = None, headers: dict[str, str | None] | None = None
    ) -> TestResponse:
        params = {"_meta": META, **(params or {})}
        sent = {"MCP-Protocol-Version": V, "Mcp-Method": method, "Mcp-Name": params.get("name"), **(headers or {})}
        return self.client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            headers={k: v for k, v in sent.items() if v is not None},
        )

    def raw(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        response = self.send("tools/call", {"name": name, "arguments": arguments})
        assert response.status_code == 200, response.data
        return response.get_json()["result"]

    def __call__(self, tool: str, /, **arguments: Any) -> Any:
        result = self.raw(tool, arguments)
        assert not result["isError"], result
        found = result["structuredContent"]
        assert json.loads(result["content"][0]["text"]) == found
        jsonschema.Draft202012Validator(self.tools[tool]["outputSchema"]).validate(found)
        return found

    def refused(self, tool: str, /, **arguments: Any) -> str:
        result = self.raw(tool, arguments)
        assert result["isError"] and "structuredContent" not in result
        return result["content"][0]["text"]


@pytest.fixture
def agent(app: Container) -> Agent:
    app.runner.start()
    return Agent(app)


@pytest.fixture
def seeded(app: Container) -> Agent:
    seed(app, 40)
    app.runner.start()
    return Agent(app)


def error(response: TestResponse) -> tuple[int, int]:
    return response.status_code, response.get_json()["error"]["code"]


# The protocol


def test_discover(agent: Agent) -> None:
    response = agent.send("server/discover")
    result = response.get_json()["result"]
    assert response.status_code == 200
    assert result["supportedVersions"] == [V]
    assert result["capabilities"] == {"tools": {}}
    assert result["resultType"] == "complete"
    assert result["cacheScope"] == "public" and result["ttlMs"] > 0
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "lllmm"
    assert "Mcp-Session-Id" not in response.headers


def test_tools_describe_themselves(agent: Agent) -> None:
    changing = {"add_models", "select_files", "start_sync"}
    for name, tool in agent.tools.items():
        for schema in (tool["inputSchema"], tool["outputSchema"]):
            jsonschema.Draft202012Validator.check_schema(schema)
            assert schema["type"] == "object"
            assert "$ref" not in json.dumps(schema) and '"x-' not in json.dumps(schema)
        hints = tool["annotations"]
        assert set(hints) == {"title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
        assert hints["readOnlyHint"] == (name not in changing)
        assert hints["destructiveHint"] == (name == "start_sync")
        assert tool["title"] and tool["description"]


def test_instructions_only_name_tools_that_exist(agent: Agent) -> None:
    words = set(server.INSTRUCTIONS.replace(",", " ").replace(".", " ").replace(":", " ").split())
    assert {w for w in words if "_" in w} <= set(agent.tools)


@pytest.mark.parametrize(
    ("method", "params", "headers", "expected"),
    [
        ("nope", {}, {}, (404, -32601)),
        ("ping", {}, {}, (404, -32601)),
        ("tools/list", {"cursor": "x"}, {}, (200, -32602)),
        ("tools/list", {"_meta": 1}, {}, (400, -32602)),
        ("tools/list", {}, {"MCP-Protocol-Version": None}, (400, -32020)),
        ("tools/list", {}, {"MCP-Protocol-Version": "2025-11-25"}, (400, -32020)),
        ("tools/list", {}, {"Mcp-Method": None}, (400, -32020)),
        ("tools/list", {}, {"Mcp-Method": "tools/call"}, (400, -32020)),
        ("tools/list", {"_meta": {}}, {}, (400, -32602)),
        ("tools/list", {"_meta": {**META, "io.modelcontextprotocol/protocolVersion": 1}}, {}, (400, -32602)),
        ("tools/list", {"_meta": {"io.modelcontextprotocol/protocolVersion": V}}, {}, (400, -32602)),
        ("tools/call", {"name": "get_status"}, {"Mcp-Name": None}, (400, -32020)),
        ("tools/call", {"name": "get_status"}, {"Mcp-Name": "get_job"}, (400, -32020)),
        ("tools/call", {"name": "get_status"}, {"Mcp-Name": "=?base64?!?="}, (400, -32020)),
        ("tools/call", {"name": "get_status", "arguments": []}, {}, (400, -32602)),
        ("tools/call", {"name": "nope"}, {}, (200, -32602)),
    ],
)
def test_refusals(
    agent: Agent, method: str, params: dict[str, Any], headers: dict[str, str | None], expected: tuple[int, int]
) -> None:
    assert error(agent.send(method, params, headers)) == expected


def test_unsupported_version_names_the_supported_one(agent: Agent) -> None:
    meta = {**META, "io.modelcontextprotocol/protocolVersion": "2099-01-01"}
    for params in ({"_meta": meta}, {"_meta": {}}):
        response = agent.send("tools/list", params, {"MCP-Protocol-Version": "2099-01-01"})
        assert error(response) == (400, -32022)
        assert response.get_json()["error"]["data"] == {"supported": [V], "requested": "2099-01-01"}


def test_encoded_name_header(agent: Agent) -> None:
    name = f"=?base64?{base64.b64encode(b'get_status').decode()}?="
    assert agent.send("tools/call", {"name": "get_status"}, {"Mcp-Name": name}).status_code == 200


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("{", -32700), ("", -32700), ("[]", -32600), ("1", -32600), ('{"id": 1, "method": "ping"}', -32600),
        ('{"jsonrpc": "2.0", "id": 1}', -32600), ('{"jsonrpc": "2.0", "id": null, "method": "ping"}', -32600),
        ('{"jsonrpc": "2.0", "id": true, "method": "ping"}', -32600),
        ('{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []}', -32602),
    ],
)  # fmt: skip
def test_malformed_messages(agent: Agent, body: str, code: int) -> None:
    assert error(agent.client.post("/mcp", data=body, content_type="application/json")) == (400, code)


def test_notifications_and_other_methods(agent: Agent) -> None:
    response = agent.client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert (response.status_code, response.data) == (202, b"")
    for method in ("GET", "DELETE"):
        response = agent.client.open("/mcp", method=method)
        assert (response.status_code, response.headers["Allow"]) == (405, "POST")


def test_earlier_clients(agent: Agent) -> None:
    def send(method: str, params: dict[str, Any], **headers: str) -> TestResponse:
        body = {"jsonrpc": "2.0", "id": "a", "method": method, "params": params}
        return agent.client.post("/mcp", json=body, headers=headers)

    for asked, given in (("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"), ("1999-01-01", "2025-11-25")):
        result = send("initialize", {"protocolVersion": asked}).get_json()["result"]
        assert result["protocolVersion"] == given
        assert result["serverInfo"]["name"] == "lllmm"
    version = {"MCP-Protocol-Version": "2025-11-25"}
    assert send("ping", {}, **version).get_json() == {"jsonrpc": "2.0", "id": "a", "result": {}}
    assert set(send("tools/list", {}, **version).get_json()["result"]) == {"tools"}
    called = send("tools/call", {"name": "get_status"}, **version).get_json()["result"]
    assert set(called) == {"content", "structuredContent", "isError"}
    assert error(send("resources/list", {}, **version)) == (200, -32601)


def test_same_protection_as_the_rest(app: Container) -> None:
    locked = create_app(dataclasses.replace(app, config=dataclasses.replace(app.config, password="pw"))).test_client()
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    response = locked.post("/mcp", json=body)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Bearer")
    assert locked.post("/mcp", json=body, headers={"Authorization": "Bearer no"}).status_code == 401
    bearer = {"Authorization": "Bearer pw"}
    assert locked.post("/mcp", json=body, headers=bearer).status_code == 200
    for bad in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"}):
        assert locked.post("/mcp", json=body, headers={**bearer, **bad}).status_code == 403


def test_limits_calls(agent: Agent) -> None:
    for _ in range(server.CALLS):
        agent("get_status")
    assert "Wait 61 seconds" in agent.refused("get_status")
    agent.now = server.PERIOD
    agent("get_status")


def test_call_limit_forgets_the_oldest_client() -> None:
    limit = server.CallLimit(lambda: 0.0)
    for number in range(server.MAX_CLIENTS + 5):
        limit.take(str(number))
    assert len(limit._calls) == server.MAX_CLIENTS  # pyright: ignore[reportPrivateUsage]


def test_unexpected_error_says_nothing_inside(
    agent: Agent, app: Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise ValueError("secret")

    monkeypatch.setattr(type(app.jobs), "get", broken)
    response = agent.send("tools/call", {"name": "get_job", "arguments": {"job_id": 1}})
    assert error(response) == (200, -32603)
    assert b"secret" not in response.data


def test_log_has_changes_and_not_reads(seeded: Agent, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="lllmm.api.requests")
    seeded("search_models")
    assert caplog.messages == []
    seeded("start_sync", model_ids=[1])
    seeded.refused("start_sync", model_ids=[999])
    assert "Tool: start_sync." in caplog.messages[0]
    assert "No such model." in caplog.messages[1]


# The tools


def test_arguments_are_checked(agent: Agent) -> None:
    assert agent.refused("get_model") == "model_id is required."
    assert "query is not a known field" in agent.refused("get_status", query="x")
    assert "page_size must be at most 100" in agent.refused("search_files", page_size=101)
    assert "model_id must be at most" in agent.refused("get_model", model_id=2**70)
    assert agent.refused("get_model", model_id=5) == "No such model."


def test_search_models(seeded: Agent) -> None:
    found = seeded("search_models", query="llama-3.3", kind="gguf", page_size=2)
    assert len(found["items"]) == 2 < found["total"]
    assert all("Llama-3.3" in m["repo_id"] for m in found["items"])
    assert seeded("get_model", model_id=found["items"][0]["id"])["model"] == found["items"][0]


def test_search_files(seeded: Agent) -> None:
    found = seeded("search_files", query="bartowski q4_k_m", on_disk=True)
    assert found["total"] >= 1
    for f in found["items"]:
        assert "bartowski" in f["repo_id"] and "Q4_K_M" in f["path"] and f["local_bytes"]
    model_id = found["items"][0]["model_id"]
    every = seeded("search_files", model_id=model_id)["total"]
    here = seeded("search_files", model_id=model_id, on_disk=True)["total"]
    absent = seeded("search_files", model_id=model_id, on_disk=False)["total"]
    assert every == here + absent and here and absent
    assert seeded("search_files", query="100%_")["total"] == 0
    weights = seeded("search_files", model_id=model_id, category="weights", status="up_to_date")
    assert all(f["category"] == "weights" and f["status"] == "up_to_date" for f in weights["items"])
    assert seeded.refused("search_files", model_id=999) == "No such model."


def test_the_other_reads(seeded: Agent) -> None:
    downloads = seeded("list_downloads")
    assert downloads["items"] and "files" not in downloads["items"][0]["units"][0]
    assert seeded("list_activity", level="error")["items"]
    status = seeded("get_status")
    assert status["setup_complete"] and "logged_in" not in status


def test_preview_and_add_with_the_default_choice(agent: Agent, app: Container) -> None:
    preview = agent("preview_models", repos=[GGUF, "no/such"])
    assert preview["job"]["status"] == "done"
    good, bad = preview["items"]
    assert "files" not in good and bad["problem"]["code"] == "repo_not_found"
    assert agent("get_preview", preview_id=preview["id"], include_files=True)["items"][0]["files"]
    assert "files" not in agent("get_preview", preview_id=preview["id"])["items"][0]

    added = agent("add_models", preview_id=preview["id"], models=[{"repo_id": GGUF, "priority": "high"}])
    model = added["items"][0]
    assert (model["priority"], model["quants"]) == ("high", ["Q4_K_M"])
    assert model["selected_bytes"] == good["selected_bytes"]
    # An agent that lost the answer can ask again.
    again = agent("add_models", preview_id=preview["id"], models=[{"repo_id": GGUF}])
    assert [m["id"] for m in again["items"]] == [model["id"]]

    later = agent("preview_models", repos=[GGUF])
    assert "select_files" in agent.refused("add_models", preview_id=later["id"], models=[{"repo_id": GGUF}])


def test_add_with_quants(agent: Agent, app: Container) -> None:
    preview = agent("preview_models", repos=[GGUF])
    models = [{"repo_id": GGUF, "quants": ["q8_0"]}]
    model = agent("add_models", preview_id=preview["id"], models=models)["items"][0]
    assert model["quants"] == ["Q8_0"]
    chosen = app.db.all("SELECT path, category FROM files WHERE selected")
    assert {"weights", "small"} <= {r["category"] for r in chosen}


def test_add_with_exact_files(agent: Agent, app: Container) -> None:
    preview = agent("preview_models", repos=[GGUF])
    agent("add_models", preview_id=preview["id"], models=[{"repo_id": GGUF, "files": ["README.md"]}])
    assert [r["path"] for r in app.db.all("SELECT path FROM files WHERE selected")] == ["README.md"]


@pytest.mark.parametrize(
    ("model", "text"),
    [
        ({"repo_id": "a/b"}, "not in this preview"),
        ({"repo_id": GGUF, "quants": ["Q9_Z"]}, "has no Q9_Z. Available: "),
        ({"repo_id": GGUF, "quants": ["Q8_0"], "files": ["README.md"]}, "not both"),
        ({"repo_id": GGUF, "files": ["nope"]}, "has no file nope"),
        ({}, "models[0].repo_id is required"),
    ],
)
def test_add_refusals(agent: Agent, app: Container, model: dict[str, Any], text: str) -> None:
    preview = agent("preview_models", repos=[GGUF])
    assert text in agent.refused("add_models", preview_id=preview["id"], models=[model])
    assert app.db.scalar("SELECT count(*) FROM models") == 0


def _file(path: str, category: str, quant: str | None = None, **more: bool) -> dict[str, Any]:
    flags = {"selected": False, "companion": False, "has_engram": False, **more}
    return {"path": path, "size": 1, "category": category, "quant": quant, **flags}


def test_quants_bring_what_goes_with_them() -> None:
    files = [
        _file("config.json", "small", selected=True),
        _file("q4", "weights", "Q4", selected=True),
        _file("copy/q4", "weights", "Q4"),
        _file("q8", "weights", "Q8", has_engram=True),
        _file("mmproj", "mmproj", companion=True, selected=True),
        _file("engram", "engram", companion=True, selected=True),
        _file("other", "other"),
    ]
    item: Any = {"repo_id": "a/b", "quants": [{"quant": "Q4"}, {"quant": "Q8"}], "files": files}
    choose: Callable[..., list[str] | None] = tools._choose  # pyright: ignore[reportPrivateUsage]
    assert choose(item, ["Q4"]) is None
    assert choose(item, ["Q8"]) == ["config.json", "mmproj", "q8"]
    assert choose(item, ["Q4", "Q8"]) == ["config.json", "mmproj", "q4", "q8"]


def test_select_files(agent: Agent, app: Container) -> None:
    preview = agent("preview_models", repos=[GGUF])
    model = agent("add_models", preview_id=preview["id"], models=[{"repo_id": GGUF}])["items"][0]
    other = agent("search_files", model_id=model["id"], query="q2_k")["items"][0]
    detail = agent("select_files", model_id=model["id"], quants=["q8_0"], file_ids=[other["id"]])
    assert {"Q4_K_M", "Q8_0", "Q2_K"} <= set(detail["model"]["quants"])
    assert "has no Q9_Z" in agent.refused("select_files", model_id=model["id"], quants=["Q9_Z"])
    assert "Say which" in agent.refused("select_files", model_id=model["id"])
    assert "No such file" in agent.refused("select_files", model_id=model["id"], file_ids=[99999])


def test_sync(seeded: Agent, app: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    job = seeded("start_sync", model_ids=[1])
    assert job["kind"] == "sync"
    eventually(lambda: seeded("get_job", job_id=job["id"])["status"] == "done")

    def refuse(ids: object) -> None:
        raise Conflict("Not now.")

    monkeypatch.setattr(app.models, "start_sync", refuse)
    assert seeded.refused("start_sync") == "Not now."


def test_a_slow_lookup_is_answered_before_it_is_done(
    app: Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The jobs are not started, so this one stays queued.
    monkeypatch.setattr(tools, "PREVIEW_WAIT", 0.2)
    agent = Agent(app)
    preview = agent("preview_models", repos=[GGUF])
    assert (preview["job"]["status"], preview["items"]) == ("queued", [])
    monkeypatch.setattr(tools, "MAX_WAITING", 0)
    monkeypatch.setattr(tools, "PREVIEW_WAIT", 1000)
    assert Agent(app)("preview_models", repos=[GGUF])["job"]["status"] == "queued"
