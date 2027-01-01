"""Host names, other websites, the password and the response headers."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from typing import Any

import pytest
from flask.testing import FlaskClient

from lllmm.api import security
from lllmm.api.errors import RequestError
from lllmm.container import Container
from lllmm.web.app import create_app
from tests.support.seed import seed


@pytest.mark.parametrize(
    "host",
    [
        "192.168.1.5", "192.168.1.5:8484", "10.0.0.1", "[::1]", "[fe80::1]:8484", "localhost",
        "localhost:8484", "nas", "DiskStation:8484", "nas.local", "nas.lan.", "a.home", "x.internal",
        "box.home.arpa", "mirror.example.org", "MIRROR.example.org:443", "proxy.example.org:8443",
    ],
)  # fmt: skip
def test_names_that_are_answered(host: str) -> None:
    assert security.host_allowed(host, ("mirror.example.org", "proxy.example.org:8443"))


@pytest.mark.parametrize(
    "host",
    [
        "", "evil.com", "192.168.1.5.evil.com", "localhost.evil.com", "nas.local.evil.com", "999.999.999.999",
        "[nonsense]", "[::1", "::1", "a b", "nas:port", "nas@evil.com", "evil.com:80", ".local",
        "[::1]evil.com", "[::1]:port", "[::1]:123456", "nas:80:80", "nas[", "[" * 5000,
        "proxy.example.org",
    ],
)  # fmt: skip
def test_names_that_are_refused(host: str) -> None:
    assert not security.host_allowed(host, ("proxy.example.org:8443",))


@pytest.mark.parametrize(
    ("origin", "site", "allowed"),
    [
        (None, None, True),
        ("http://nas:8484", None, True),
        ("http://NAS:8484", "same-origin", True),
        (None, "none", True),
        ("http://nas:9999", None, False),
        ("http://evil.com", None, False),
        ("null", None, False),
        (None, "cross-site", False),
        (None, "same-site", False),
        ("http://nas:8484", "cross-site", False),
    ],
)
def test_same_origin(origin: str | None, site: str | None, allowed: bool) -> None:
    assert security.same_origin(origin, site, "nas:8484") is allowed


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_waits_grow_with_every_wrong_password() -> None:
    clock = Clock()
    limiter = security.Limiter(clock)
    for _ in range(security.FREE_TRIES - 1):
        assert limiter.attempt("a", False) is False
    waits: list[float] = []
    for _ in range(4):
        assert limiter.attempt("a", False) is False
        with pytest.raises(RequestError) as refused:
            limiter.attempt("a", True)
        assert refused.value.retry_after is not None
        waits.append(refused.value.retry_after - 1)
        clock.now += refused.value.retry_after
    assert waits == [1, 2, 4, 8]
    # Another client is not affected, and success forgets the failures.
    assert limiter.attempt("b", True)
    assert limiter.attempt("a", True)
    assert limiter.attempt("a", False) is False
    assert limiter.attempt("a", True)


def test_the_wait_has_a_limit_and_so_has_the_memory() -> None:
    clock = Clock()
    limiter = security.Limiter(clock)
    for _ in range(40):
        clock.now += security.MAX_DELAY
        limiter.attempt("a", False)
    with pytest.raises(RequestError) as refused:
        limiter.attempt("a", False)
    assert refused.value.retry_after == security.MAX_DELAY + 1
    for number in range(security.MAX_CLIENTS + 5):
        limiter.attempt(f"client {number}", False)
    assert limiter.attempt("a", True), "the oldest entry was dropped"


def with_password(app: Container, password: str | None) -> Container:
    return dataclasses.replace(app, config=dataclasses.replace(app.config, password=password))


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def locked(app: Container, clock: Clock) -> FlaskClient:
    return create_app(with_password(app, "hunter2 é"), clock=clock).test_client()


def login(client: FlaskClient, password: str = "hunter2 é") -> int:
    return client.post("/api/v1/session", json={"password": password}).status_code


def test_everything_else_needs_a_login(locked: FlaskClient) -> None:
    for path in ("/api/v1/settings", "/api/v1/models", "/api/v1/nothing", "/previews/1/fragment"):
        response = locked.get(path)
        assert response.status_code == 401, path
        assert response.get_json()["error"]["code"] == "login_required"
    assert locked.post("/api/v1/syncs", json={}).status_code == 401
    assert locked.get("/static/app.js").status_code == 200
    assert locked.get("/login").status_code == 200
    assert locked.get("/api/v1/status").status_code == 200


def test_pages_send_you_to_the_login(locked: FlaskClient) -> None:
    response = locked.get("/models?q=a&page=2", headers={"Accept": "text/html"})
    assert response.status_code == 302
    assert response.headers["Location"] == "/login?next=%2Fmodels%3Fq%3Da%26page%3D2"


def test_status_says_little_before_the_login(locked: FlaskClient) -> None:
    status = locked.get("/api/v1/status").get_json()
    assert status["login_required"] and not status["logged_in"]
    assert status["storage"]["root"] is None and status["banners"] == []
    assert login(locked) == 204
    status = locked.get("/api/v1/status").get_json()
    assert status["logged_in"] and status["storage"]["root"]


def test_login_and_logout(locked: FlaskClient) -> None:
    assert login(locked, "wrong") == 401
    response = locked.post("/api/v1/session", json={"password": "hunter2 é"})
    cookie = response.headers["Set-Cookie"]
    assert cookie.startswith("lllmm_session=")
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Expires=" in cookie
    assert "hunter2" not in cookie
    assert locked.get("/api/v1/settings").status_code == 200
    assert locked.get("/login").headers["Location"] == "/"
    assert locked.delete("/api/v1/session").status_code == 204
    assert locked.get("/api/v1/settings").status_code == 401


def test_bearer_token(locked: FlaskClient) -> None:
    def get(value: str) -> int:
        return locked.get("/api/v1/settings", headers={"Authorization": value}).status_code

    good = "Bearer " + "hunter2 é".encode().decode("latin-1")
    assert get(good) == 200
    assert get(good.lower().replace("bearer", "BEARER")) in (200, 401)
    assert get("Bearer nope") == 401
    assert get("Bearer ") == 401
    assert get("Basic aHVudGVyMg==") == 401


def test_guessing_is_slowed_down(locked: FlaskClient, clock: Clock) -> None:
    for _ in range(security.FREE_TRIES):
        assert login(locked, "guess") == 401
    response = locked.post("/api/v1/session", json={"password": "hunter2 é"})
    assert response.status_code == 429
    assert response.get_json()["error"]["code"] == "too_many_attempts"
    assert int(response.headers["Retry-After"]) >= 1
    # The bearer token is no way around it.
    bearer = {"Authorization": "Bearer guess"}
    assert locked.get("/api/v1/settings", headers=bearer).status_code == 429
    clock.now += 10
    assert login(locked) == 204


def test_the_login_survives_a_restart_but_not_a_new_password(app: Container) -> None:
    first = create_app(with_password(app, "one")).test_client()
    assert login(first, "one") == 204
    cookie = first.get_cookie("lllmm_session")
    assert cookie is not None

    def again(password: str) -> int:
        client = create_app(with_password(app, password)).test_client()
        client.set_cookie("lllmm_session", cookie.value)
        return client.get("/api/v1/settings").status_code

    assert again("one") == 200
    assert again("two") == 401


def test_without_a_password_logging_in_does_nothing(app: Container) -> None:
    client = create_app(app).test_client()
    response = client.post("/api/v1/session", json={"password": "anything"})
    assert response.status_code == 204
    assert "Set-Cookie" not in response.headers


@pytest.mark.parametrize("password", [None, "pw"])
def test_unknown_host_names_are_refused(app: Container, password: str | None) -> None:
    client = create_app(with_password(app, password)).test_client()
    for path in ("/api/v1/status", "/login", "/static/app.js", "/nowhere"):
        response = client.get(path, headers={"Host": "attacker.example.com"})
        assert response.status_code == 403, path
    assert response.get_json()["error"]["code"] == "unknown_host"


def test_configured_host_names_work(app: Container) -> None:
    config = dataclasses.replace(app.config, hosts=("mirror.example.org",))
    client = create_app(dataclasses.replace(app, config=config)).test_client()
    assert client.get("/api/v1/status", headers={"Host": "mirror.example.org"}).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://evil.example.com"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site", "Origin": "http://localhost"},
    ],
)
@pytest.mark.parametrize("method", ["POST", "PATCH", "PUT", "DELETE", "OPTIONS"])
def test_changes_from_other_websites_are_refused(
    app: Container, headers: dict[str, str], method: str
) -> None:
    seed(app, 1)
    client = create_app(app).test_client()
    response = client.open("/api/v1/models/1", method=method, headers=headers)
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "cross_origin"
    assert client.get("/api/v1/models/1").status_code == 200, "nothing was changed"


def test_changes_from_the_app_itself_and_from_scripts(app: Container) -> None:
    client = create_app(app).test_client()
    browser = {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}
    assert client.patch("/api/v1/settings", json={}, headers=browser).status_code == 200
    assert client.patch("/api/v1/settings", json={}).status_code == 200
    assert client.get("/api/v1/settings", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


def test_headers(app: Container) -> None:
    client = create_app(app).test_client()
    for path in ("/models", "/api/v1/status", "/api/v1/nothing", "/static/app.css"):
        headers = client.get(path).headers
        policy = headers["Content-Security-Policy"]
        assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
        assert "unsafe" not in policy and "http" not in policy
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Referrer-Policy"] == "same-origin"
        assert "Access-Control-Allow-Origin" not in headers
    assert client.get("/models").headers["Cache-Control"] == "no-store"


PAGES = ["/models", "/models/1", "/models/8", "/downloads", "/activity", "/settings", "/setup", "/login"]


def test_pages_have_no_inline_code_and_load_nothing_from_elsewhere(
    app: Container, make_app: Callable[[], Any]
) -> None:
    seed(app, 20)
    client = create_app(app).test_client()
    for path in PAGES:
        html = client.get(path, follow_redirects=True).get_data(as_text=True)
        assert not re.search(r"<script(?![^>]*\ssrc=)", html), path
        assert "<style" not in html and not re.search(r"<[^>]*\s(style|on\w+)=", html), path
        # Only plain links may point elsewhere.
        assert not re.search(r"(src|action)=\"(https?:)?//", html), path
        assert not re.search(r"<link[^>]*href=\"(https?:)?//", html), path
    for name in ("app.js", "app.css"):
        with client.get(f"/static/{name}") as response:
            assert not re.search(r"https?://", response.get_data(as_text=True))


def test_names_from_outside_are_escaped(app: Container) -> None:
    seed(app, 1)
    evil = '"><img src=x onerror=alert(1)>'
    app.db.execute("UPDATE models SET repo_id = ? WHERE id = 1", (evil,))
    app.db.execute("UPDATE files SET path = ? WHERE id = (SELECT min(id) FROM files)", (evil,))
    client = create_app(app).test_client()
    for path in ("/models", "/models/1", "/activity", "/downloads"):
        assert "<img" not in client.get(path).get_data(as_text=True), path


def test_the_token_is_never_shown(app: Container) -> None:
    app.settings.update({"hf_token": "hf_not_a_real_token"})
    client = create_app(app).test_client()
    for path in ("/settings", "/api/v1/settings", "/api/v1/status", "/activity"):
        assert "hf_not_a_real_token" not in client.get(path).get_data(as_text=True), path
