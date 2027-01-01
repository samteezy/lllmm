"""The API: it matches the contract both ways, checks requests and calls the right service."""

from __future__ import annotations

import dataclasses
import logging
import re
from collections import ChainMap
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import jsonschema
import pytest
from flask import Flask
from flask.testing import FlaskClient
from werkzeug.test import TestResponse

from lllmm.api import routes
from lllmm.api.validator import METHODS, Contract
from lllmm.container import Container
from lllmm.core.gate import RESCAN_NEEDED
from lllmm.db import now
from lllmm.domain import Conflict, RateLimited, StorageNotReady
from lllmm.web.app import create_app
from tests.support.seed import seed

CONTRACT = Contract.load()
DOCUMENT: dict[str, Any] = dict(CONTRACT.document)


def expect_schema(value: object, schema: dict[str, Any]) -> None:
    jsonschema.Draft202012Validator({**schema, "components": DOCUMENT["components"]}).validate(value)


def check_response(app: Flask, method: str, path: str, response: TestResponse) -> None:
    """Every response must be what the contract says for that operation and status."""
    adapter = app.url_map.bind("localhost")
    operation_id = None
    try:
        endpoint, _ = adapter.match(path.split("?")[0], method)
        operation_id = endpoint.removeprefix("api.")
    except Exception:  # noqa: BLE001 - not a route: must still be an Error
        pass
    if operation_id in CONTRACT.operations:
        operation = CONTRACT.operations[operation_id]
        if response.status_code == operation.success:
            raw = DOCUMENT["paths"][operation.path][operation.method]["responses"][str(operation.success)]
            if "content" in raw:
                expect_schema(response.get_json(), raw["content"]["application/json"]["schema"])
            else:
                assert response.data == b""
            return
    assert response.status_code >= 400, (method, path, response.status_code, response.data)
    expect_schema(response.get_json(), {"$ref": "#/components/schemas/Error"})


class Api:
    def __init__(self, app: Flask) -> None:
        self.flask = app
        self.client: FlaskClient = app.test_client()

    def __call__(self, method: str, path: str, **kwargs: Any) -> TestResponse:
        full = "/api/v1" + path
        response = self.client.open(full, method=method, **kwargs)
        check_response(self.flask, method, full, response)
        return response

    def code(self, method: str, path: str, **kwargs: Any) -> tuple[int, str]:
        response = self(method, path, **kwargs)
        return response.status_code, response.get_json()["error"]["code"]


@pytest.fixture
def seeded(app: Container) -> Container:
    seed(app, 40)
    app.runner.start()
    return app


@pytest.fixture
def api(seeded: Container) -> Api:
    return Api(create_app(seeded))


# The contract and the routes


def test_routes_and_contract_name_the_same_operations(app: Container) -> None:
    flask_app = create_app(app)
    served = {
        (method, rule.rule)
        for rule in flask_app.url_map.iter_rules()
        if rule.rule.startswith("/api/")
        for method in (rule.methods or set[str]()) - {"HEAD"}
    }
    promised = {
        (method.upper(), "/api/v1" + re.sub(r"\{(\w+)\}", r"<\1>", path))
        for path, item in DOCUMENT["paths"].items()
        for method in METHODS
        if method in item
    }
    assert served == promised


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_refuses_to_start_when_handlers_and_contract_differ(change: str) -> None:
    table: dict[str, routes.Handler] = {name: lambda c: None for name in CONTRACT.operations}
    if change == "missing":
        del table["getStatus"]
    else:
        table["surprise"] = lambda c: None
    with pytest.raises(RuntimeError, match="surprise|getStatus"):
        routes.register(Flask(__name__), CONTRACT, table)


# Every operation calls its service with checked values

JOB: dict[str, Any] = {
    "id": 5, "kind": "sync", "status": "queued", "message": None, "done": 0, "total": 0,
    "created_at": now(), "finished_at": None,
}  # fmt: skip
PAGE: dict[str, Any] = {"items": [], "page": 1, "page_size": 50, "total": 0}
DELETION = {"deleted_files": 1, "freed_bytes": 10}
BLOCK = {"id": 3, "pattern": "*.bin", "created_at": now()}
MODEL: dict[str, Any] = {
    "id": 1, "provider": "huggingface", "repo_id": "a/b", "url": "https://huggingface.co/a/b",
    "kind": "gguf", "priority": "high", "status": "up_to_date", "reason": None, "upstream_state": "ok",
    "quants": [], "base_models": [], "local_bytes": 0, "selected_bytes": 0, "added_at": now(),
    "last_checked_at": None, "last_changed_at": None, "next_check_at": None,
}  # fmt: skip
DETAIL: dict[str, Any] = {"model": MODEL, "commit": None, "wanted_quants": [], "quants": [], "blocks": []}
FILE: dict[str, Any] = {
    "id": 2, "path": "x.gguf", "category": "lora", "category_overridden": True, "quant": None, "size": 1,
    "hash_algo": "sha256", "hash": "ab", "upstream": True, "selected": True, "blocked": False,
    "status": "queued", "reason": None, "local_bytes": None, "local_hash": None,
}  # fmt: skip
STORAGE: dict[str, Any] = {
    "root": "/models", "ready": True, "problem": None, "used_bytes": 0, "reserved_bytes": 0,
    "quota_bytes": None, "disk_free_bytes": 1, "disk_total_bytes": 2, "reserve_bytes": 0,
}  # fmt: skip
PREVIEW: dict[str, Any] = {"id": 7, "job": JOB, "items": [], "selected_bytes": 0, "storage": STORAGE}
SCHEDULE = {"every": "day", "weekday": 0, "time": "03:00"}
SETTINGS: dict[str, Any] = {
    "folder": "llm", "default_quants": [], "mmproj_preference": [], "draft_preference": [], "engram_preference": [],
    "include_loras": True, "schedule_high": SCHEDULE, "schedule_normal": SCHEDULE,
    "parallel_downloads": 2, "speed_limit_mbps": None, "speed_window": None, "quota_bytes": None, "reserve_bytes": 0, "setup_complete": True,
    "token": {"set": False, "source": None}, "timezone": "UTC",
}  # fmt: skip


class Recorder:
    """Stands in for one service: remembers calls and answers with a canned value."""

    def __init__(self, calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]], answers: Mapping[str, Any]):
        self._calls = calls
        self._answers = answers

    def __getattr__(self, name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            self._calls.append((name, args, kwargs))
            answer = self._answers[name]
            if isinstance(answer, Exception):
                raise answer
            return answer

        return call


ANSWERS: dict[str, Any] = {
    "get": SETTINGS, "update": SETTINGS, "browse": {"path": "", "parent": None, "writable": True, "folders": []},
    "snapshot": STORAGE, "untracked": {"items": []}, "adopt": JOB, "delete": DELETION,
    "create_preview": PREVIEW, "get_preview": PREVIEW, "listing": PAGE, "add": {"items": [MODEL]},
    "detail": DETAIL, "remove": DELETION, "accept_upstream": JOB, "update_selection": None,
    "set_category": FILE, "resolve": None, "blocks": {"items": [BLOCK]}, "add_block": BLOCK,
    "remove_block": None, "act_on_model": None, "act_on_unit": None, "start_sync": JOB,
    "start_rescan": JOB, "remove_key": None,
    "add_key": {"id": 1, "name": "pc", "created_at": now(), "key": "k"},
}  # fmt: skip


@pytest.fixture
def calls() -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    return []


@pytest.fixture
def answers() -> dict[str, Any]:
    return dict(ANSWERS)


@pytest.fixture
def faked(
    app: Container, calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]], answers: dict[str, Any]
) -> Iterator[Api]:
    fake = Recorder(calls, answers)
    # Settings answers "get", and jobs does too: give jobs its own.
    jobs = Recorder(calls, {"get": JOB})
    models = Recorder(calls, ChainMap({"update": MODEL}, answers))
    files = Recorder(calls, answers)
    folders = fake
    shown = {
        "enabled": False, "allowed": [], "keys": [], "port": 8485, "gateway": None,
        "last_refused": None, "warnings": [],
    }  # fmt: skip
    sharing = Recorder(calls, ChainMap({"get": shown, "update": shown}, answers))
    container = dataclasses.replace(
        app, settings=fake, sharing=sharing, folders=folders, space=fake, models=models, files=files,
        downloads=Recorder(calls, answers), activity=Recorder(calls, answers), jobs=jobs,
    )  # type: ignore[arg-type]  # fmt: skip
    yield Api(create_app(container))


# method, path, JSON body, service method, positional arguments, keyword arguments
OPERATIONS: list[tuple[str, str, Any, str, tuple[Any, ...], dict[str, Any]]] = [
    ("GET", "/settings", None, "get", (), {}),
    ("PATCH", "/settings", {"parallel_downloads": 3.0}, "update", ({"parallel_downloads": 3},), {}),
    ("GET", "/sharing", None, "get", (), {}),
    ("PATCH", "/sharing", {"allowed": ["10.0.0.1"]}, "update", ({"allowed": ["10.0.0.1"]},), {}),
    ("POST", "/sharing/keys", {"name": "pc"}, "add_key", ("pc",), {}),
    ("DELETE", "/sharing/keys/3", None, "remove_key", (3,), {}),
    ("GET", "/folders", None, "browse", ("",), {}),
    ("GET", "/folders?path=a%2Fb", None, "browse", ("a/b",), {}),
    ("GET", "/storage", None, "snapshot", (), {}),
    ("GET", "/untracked", None, "untracked", (), {}),
    ("POST", "/untracked/adopt", {"path": "a/b"}, "adopt", ("a/b",), {}),
    ("POST", "/untracked/delete", {"path": "a/b"}, "delete", ("a/b",), {}),
    ("POST", "/previews", {"refs": ["a/b"]}, "create_preview", (["a/b"],), {}),
    ("GET", "/previews/7", None, "get_preview", (7,), {}),
    (
        "GET", "/models", None, "listing", (),
        {"q": None, "status": None, "kind": None, "priority": None, "sort": "repo_id", "order": "asc",
         "page": 1, "page_size": 50},
    ),
    (
        "GET", "/models?q=x&status=failed&kind=lora&priority=low&sort=added_at&order=desc&page=2&page_size=25",
        None, "listing", (),
        {"q": "x", "status": "failed", "kind": "lora", "priority": "low", "sort": "added_at",
         "order": "desc", "page": 2, "page_size": 25},
    ),
    (
        "POST", "/models", {"preview_id": 1, "items": [{"repo_id": "a/b"}]}, "add",
        ({"preview_id": 1, "items": [{"repo_id": "a/b"}]},), {},
    ),
    ("GET", "/models/1", None, "detail", (1,), {}),
    ("PATCH", "/models/1", {"priority": "high"}, "update", (1, {"priority": "high"}), {}),
    ("DELETE", "/models/1", None, "remove", (1, False), {}),
    ("DELETE", "/models/1?delete_files=true", None, "remove", (1, True), {}),
    ("POST", "/models/1/accept-upstream", None, "accept_upstream", (1,), {}),
    (
        "PATCH", "/models/1/selection", {"add_quants": ["Q8_0"]}, "update_selection",
        (1, {"add_quants": ["Q8_0"]}), {},
    ),
    (
        "GET", "/models/1/files?selected=false&category=lora", None, "listing", (1,),
        {"q": None, "category": "lora", "status": None, "selected": False, "page": 1, "page_size": 50},
    ),
    ("PATCH", "/models/1/files/2", {"category": None}, "set_category", (1, 2, None), {}),
    ("POST", "/models/1/deletions", {"file_ids": [2]}, "delete", (1, {"file_ids": [2]}), {}),
    (
        "POST", "/models/1/resolutions", {"file_ids": [2], "action": "download"}, "resolve",
        (1, {"file_ids": [2], "action": "download"}), {},
    ),
    ("GET", "/models/1/blocks", None, "blocks", (1,), {}),
    ("POST", "/models/1/blocks", {"pattern": "*.bin"}, "add_block", (1, "*.bin"), {}),
    ("DELETE", "/models/1/blocks/3", None, "remove_block", (1, 3), {}),
    ("POST", "/models/1/downloads/actions", {"action": "move_to_top"}, "act_on_model", (1, "move_to_top"), {}),
    ("GET", "/downloads?page=2", None, "listing", (2, 50), {}),
    ("POST", "/downloads/4/actions", {"action": "retry"}, "act_on_unit", (4, "retry"), {}),
    ("POST", "/syncs", {}, "start_sync", (None,), {}),
    ("POST", "/syncs", {"model_ids": [1, 2]}, "start_sync", ([1, 2],), {}),
    ("POST", "/rescans", None, "start_rescan", (), {}),
    ("GET", "/jobs/5", None, "get", (5,), {}),
    ("GET", "/activity?level=error&model_id=3", None, "listing", (1, 50, 3, "error", None), {}),
]  # fmt: skip


@pytest.mark.parametrize(
    ("method", "path", "body", "service", "args", "kwargs"),
    OPERATIONS,
    ids=[f"{o[0]} {o[1]}" for o in OPERATIONS],
)
def test_operation(
    faked: Api,
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
    method: str,
    path: str,
    body: Any,
    service: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    response = faked(method, path, **({} if body is None else {"json": body}))
    assert response.status_code < 300, response.get_json()
    assert calls[0] == (service, args, kwargs)
    # The selection and resolve operations answer with the model as it is now.
    assert len(calls) == (2 if service in ("update_selection", "resolve") else 1)


def test_the_operation_table_covers_the_contract(faked: Api) -> None:
    adapter = faked.flask.url_map.bind("localhost")
    reached = {adapter.match("/api/v1" + p.split("?")[0], m)[0] for m, p, *_ in OPERATIONS}
    public = {"api.getStatus", "api.login", "api.logout"}
    assert reached | public == {f"api.{name}" for name in CONTRACT.operations}


# Refusals


@pytest.mark.parametrize(
    ("method", "path", "body", "location"),
    [
        ("GET", "/models?page=0", None, "query.page"),
        ("GET", "/models?page_size=201", None, "query.page_size"),
        ("GET", "/models?sort=size", None, "query.sort"),
        ("GET", "/models?page=1&page=2", None, "query.page"),
        ("GET", "/models?colour=red", None, "query.colour"),
        ("PATCH", "/models/1", {"priority": "urgent"}, "body.priority"),
        ("PATCH", "/models/1", {}, "body.priority"),
        ("PATCH", "/models/1", {"priority": "low", "x": 1}, "body.x"),
        ("POST", "/previews", {"refs": []}, "body.refs"),
        ("POST", "/syncs", {"model_ids": [0]}, "body.model_ids[0]"),
        ("PATCH", "/settings", {"parallel_downloads": 9}, "body.parallel_downloads"),
        ("PATCH", "/settings", [], "body"),
    ],
)
def test_invalid_requests_never_reach_a_service(
    faked: Api, calls: list[Any], method: str, path: str, body: Any, location: str
) -> None:
    response = faked(method, path, **({} if body is None else {"json": body}))
    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error["code"] == "invalid_input"
    assert location in [d["location"] for d in error["details"]]
    assert calls == []


def test_many_problems_are_cut_short(faked: Api) -> None:
    response = faked("POST", "/previews", json={"refs": [1] * 100})
    assert len(response.get_json()["error"]["details"]) == routes.MAX_DETAILS


@pytest.mark.parametrize(
    "data",
    [b"", b"{", b"\xff", b'{"pattern": NaN}', b'{"pattern": "\\ud800"}', b"[" * 100_000],
    ids=["empty", "broken", "not utf-8", "NaN", "lone surrogate", "too deep"],
)
def test_bodies_that_are_not_json(faked: Api, calls: list[Any], data: bytes) -> None:
    status = faked.code("POST", "/models/1/blocks", data=data, content_type="application/json")
    assert status == (400, "invalid_json")
    assert calls == []


def test_a_body_needs_the_json_content_type(faked: Api, calls: list[Any]) -> None:
    for content_type in ("text/plain", "application/x-www-form-urlencoded"):
        assert faked.code("POST", "/syncs", data="{}", content_type=content_type) == (
            415,
            "unsupported_media_type",
        )
    # Also where the operation takes no body at all.
    assert faked.code("POST", "/rescans", data="x=1", content_type="text/plain")[0] == 415
    assert calls == []


def test_a_body_that_is_too_large(faked: Api) -> None:
    data = b'{"pattern": "' + b"a" * (9 * 1024 * 1024) + b'"}'
    assert faked.code("POST", "/models/1/blocks", data=data, content_type="application/json") == (
        413,
        "too_large",
    )


def test_unknown_addresses_and_methods(faked: Api) -> None:
    assert faked.code("GET", "/nothing") == (404, "not_found")
    assert faked.code("GET", "/models/abc") == (404, "not_found")
    assert faked.code("GET", "/models/0") == (404, "not_found")
    response = faked("PUT", "/models/1", json={})
    assert (response.status_code, response.get_json()["error"]["code"]) == (405, "method_not_allowed")
    assert response.headers["Allow"] == "DELETE, GET, HEAD, PATCH"
    assert faked.code("OPTIONS", "/models")[0] == 405


def test_numbers_too_large_for_the_database(api: Api) -> None:
    body = {"preview_id": 10**30, "items": [{"repo_id": "a/b"}]}
    assert api.code("POST", "/models", json=body) == (400, "invalid_input")
    assert api.code("GET", "/models/999999999999999999") == (404, "not_found")


def test_huge_number_overflow_is_not_a_server_error(faked: Api, answers: dict[str, Any]) -> None:
    answers["start_sync"] = OverflowError("too big")
    assert faked.code("POST", "/syncs", json={}) == (400, "invalid_input")


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (Conflict("Already there."), 409, "conflict"),
        (StorageNotReady("Not mounted."), 503, "storage_not_ready"),
        (RateLimited("Slow down.", retry_after=5), 502, "rate_limited"),
    ],
)
def test_service_errors_keep_their_code(
    faked: Api, answers: dict[str, Any], error: Exception, status: int, code: str
) -> None:
    answers["untracked"] = error
    response = faked("GET", "/untracked")
    assert response.status_code == status
    assert response.get_json() == {"error": {"code": code, "message": str(error), "details": []}}


def test_unexpected_errors_are_logged_and_show_nothing(
    faked: Api, answers: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    answers["untracked"] = RuntimeError("secret /config/lllmm.db")
    with caplog.at_level(logging.ERROR):
        response = faked("GET", "/untracked")
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "internal_error"
    assert b"secret" not in response.data
    assert "secret /config/lllmm.db" in caplog.text


# With the real services


def test_listing_filters_sorts_and_pages(api: Api) -> None:
    everything = api("GET", "/models?page_size=200").get_json()
    assert everything["total"] == 40
    page = api("GET", "/models?page_size=10&page=4&sort=repo_id&order=desc").get_json()
    names = [m["repo_id"] for m in everything["items"]]
    assert [m["repo_id"] for m in page["items"]] == sorted(names, key=str.casefold, reverse=True)[30:]
    failed = api("GET", "/models?status=up_to_date").get_json()
    assert failed["items"] and all(m["status"] == "up_to_date" for m in failed["items"])


def test_reading_operations_match_the_contract(api: Api) -> None:
    for path in ("/status", "/settings", "/folders", "/storage", "/untracked", "/downloads", "/activity"):
        assert api("GET", path).status_code == 200, path
    for model_id in range(1, 41):
        assert api("GET", f"/models/{model_id}").status_code == 200
        assert api("GET", f"/models/{model_id}/files?page_size=200").status_code == 200
        assert api("GET", f"/models/{model_id}/blocks").status_code == 200
    assert api.code("GET", "/models/999") == (404, "not_found")
    assert api.code("GET", "/jobs/999") == (404, "not_found")


def test_a_preview_can_be_followed_to_the_end(api: Api, seeded: Container) -> None:
    preview = api("POST", "/previews", json={"refs": ["openai/gpt-oss-20b", "nobody/nothing"]}).get_json()
    from tests.support.waiting import eventually

    eventually(lambda: api("GET", f"/previews/{preview['id']}").get_json()["job"]["status"] == "done")
    items = api("GET", f"/previews/{preview['id']}").get_json()["items"]
    assert [i["problem"] is None for i in items][1] is False
    assert api("GET", f"/jobs/{preview['job']['id']}").get_json()["kind"] == "preview"


# Status


def banner_codes(api: Api) -> list[str]:
    return [b["code"] for b in api("GET", "/status").get_json()["banners"]]


def test_status_before_setup(make_app: Callable[[], Container]) -> None:
    status = Api(create_app(make_app()))("GET", "/status").get_json()
    assert status["setup_complete"] is False
    assert [b["code"] for b in status["banners"]] == ["setup_incomplete"]


def test_status_when_all_is_well(app: Container) -> None:
    status = Api(create_app(app))("GET", "/status").get_json()
    assert status["banners"] == []
    assert status["logged_in"] and not status["login_required"]


def test_status_banners(app: Container) -> None:
    api = Api(create_app(app))
    (app.config.share / "llm/.lllmm-root").unlink()
    assert banner_codes(api) == ["folder_not_mounted"]
    (app.config.share / "llm/.lllmm-root").touch()

    app.db.set_setting(RESCAN_NEEDED, True)
    assert banner_codes(api) == [RESCAN_NEEDED]
    app.db.set_setting(RESCAN_NEEDED, False)

    app.gate.pause("huggingface", 30)
    status = api("GET", "/status").get_json()
    assert "less than a minute" in status["banners"][0]["text"]
    assert "Hugging Face" in status["banners"][0]["text"]
    app.gate.pause("huggingface", 150)
    assert "3 minutes" in api("GET", "/status").get_json()["banners"][0]["text"]


def test_status_held_and_over_quota(app: Container) -> None:
    seed(app, 40)
    api = Api(create_app(app))
    app.settings.update({"quota_bytes": 1000})
    codes = banner_codes(api)
    assert "over_quota" in codes
    app.db.execute("UPDATE units SET status = 'queued' WHERE status = 'waiting_space'")
    assert "downloads_held" not in banner_codes(api)
    first, second = [r["id"] for r in app.db.all("SELECT id FROM units LIMIT 2")]
    app.db.execute("UPDATE units SET status = 'waiting_space' WHERE id = ?", (first,))
    texts = [b["text"] for b in api("GET", "/status").get_json()["banners"]]
    assert any(t.startswith("1 download is waiting") for t in texts)
    app.db.execute("UPDATE units SET status = 'waiting_space' WHERE id = ?", (second,))
    texts = [b["text"] for b in api("GET", "/status").get_json()["banners"]]
    assert any(t.startswith("2 downloads are waiting") for t in texts)


def test_status_counts_and_other_sources(app: Container) -> None:
    seed(app, 40)
    app.db.execute("UPDATE models SET provider = 'elsewhere' WHERE id = 1")
    app.gate.pause("elsewhere", 10)
    status = Api(create_app(app))("GET", "/status").get_json()
    assert status["downloads"]["failed"] + status["downloads"]["held"] + status["downloads"]["queued"] > 0
    assert any(b["text"].startswith("elsewhere asked") for b in status["banners"])
