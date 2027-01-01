"""Which requests are let in: host names, other websites, the optional password, headers."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
import threading
from collections.abc import Callable, Sequence
from datetime import timedelta
from urllib.parse import urlencode, urlsplit

from flask import Flask, Response, g, redirect, request, session, url_for
from werkzeug.wrappers import Response as BaseResponse

from lllmm.api.errors import RequestError, wants_page
from lllmm.db import Database

MAX_BODY = 8 * 1024 * 1024
LOCAL_SUFFIXES = (".local", ".lan", ".home", ".internal", ".home.arpa")
SESSION_KEY = "session_key"
"""Setting: the random key that signs the login cookie."""

FREE_TRIES = 3
MAX_DELAY = 300.0
MAX_CLIENTS = 1000


def _policy(images: str) -> str:
    return (
        f"default-src 'none'; script-src 'self'; style-src 'self'; img-src {images}; connect-src 'self'; "
        "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    )


HEADERS = {
    "Content-Security-Policy": _policy("'self'"),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
}


def allow_external_images() -> None:
    """For the answer to this request only, because the user asked for them."""
    g.external_images = True


def _port_valid(port: str) -> bool:
    return not port or re.fullmatch(r":[0-9]{1,5}", port) is not None


def host_allowed(header: str, extra: Sequence[str]) -> bool:
    """Only names that a public website cannot point at this machine (DNS rebinding)."""
    header = header.strip().lower()
    if header.startswith("["):
        address, bracket, port = header[1:].partition("]")
        if not bracket or not _port_valid(port):
            return False
        try:
            ipaddress.IPv6Address(address)
        except ValueError:
            return False
        return True
    host, colon, port = header.partition(":")
    if not _port_valid(colon + port):
        return False
    host = host.rstrip(".")
    if not re.fullmatch(r"[\w-]+(\.[\w-]+)*", host):
        return False
    if "." not in host or host.endswith(LOCAL_SUFFIXES):
        return True
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        return host in extra or header in extra
    return True


def same_origin(origin: str | None, fetch_site: str | None, host: str) -> bool:
    """False if a browser says the request comes from another website. Scripts send neither."""
    if fetch_site is not None and fetch_site not in ("same-origin", "none"):
        return False
    return origin is None or urlsplit(origin).netloc.lower() == host.lower()


class Limiter:
    """Makes each client wait longer after every wrong password."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self._failures: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def attempt(self, client: str, correct: bool) -> bool:
        """Count one try. Raises while the client has to wait, even if the password is right."""
        with self._lock:
            now = self.clock()
            failures, until = self._failures.get(client, (0, 0.0))
            if now < until:
                wait = int(until - now) + 1
                raise RequestError(
                    f"Too many wrong passwords. Wait {wait} seconds and try again.",
                    code="too_many_attempts",
                    status=429,
                    retry_after=wait,
                )
            self._failures.pop(client, None)
            if correct:
                return True
            failures += 1
            delay = 0.0 if failures < FREE_TRIES else min(2.0 ** (failures - FREE_TRIES), MAX_DELAY)
            if len(self._failures) >= MAX_CLIENTS:
                del self._failures[next(iter(self._failures))]
            self._failures[client] = (failures, now + delay)
            return False


def _fingerprint(password: bytes, key: str) -> str:
    """Slow on purpose: the login cookie holds this, and it must not help to guess the password."""
    return hashlib.scrypt(password, salt=key.encode(), n=2**14, r=8, p=1).hex()


class Auth:
    def __init__(self, password: str | None, key: str, clock: Callable[[], float]) -> None:
        self.limiter = Limiter(clock)
        self.required = password is not None
        self._password = (password or "").encode()
        # Stored in the session, so that a new password ends the old logins.
        self._fingerprint = _fingerprint(self._password, key) if self.required else ""

    def _check(self, given: bytes) -> bool:
        correct = hmac.compare_digest(given, self._password)
        return self.limiter.attempt(request.remote_addr or "", correct)

    def identify(self) -> bool:
        """Whether this request may use the app."""
        if not self.required:
            return True
        stored = session.get("login")
        if isinstance(stored, str) and hmac.compare_digest(stored.encode(), self._fingerprint.encode()):
            return True
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return False
        # WSGI hands header bytes over as Latin-1.
        return self._check(token.strip().encode("latin-1"))

    def login(self, password: str) -> None:
        if not self.required:
            return
        if not self._check(password.encode()):
            raise RequestError("Wrong password.", code="wrong_password", status=401)
        session.clear()
        session.permanent = True
        session["login"] = self._fingerprint

    def logout(self) -> None:
        session.clear()


def _session_key(db: Database) -> str:
    with db.tx():
        key = db.get_setting(SESSION_KEY)
        if not isinstance(key, str):
            key = secrets.token_hex(32)
            db.set_setting(SESSION_KEY, key)
    return key


def protect(
    app: Flask,
    db: Database,
    password: str | None,
    hosts: Sequence[str],
    public_endpoints: frozenset[str],
    clock: Callable[[], float],
) -> Auth:
    """Put the checks in front of every request, including ones for addresses that do not exist."""
    key = _session_key(db)
    auth = Auth(password, key, clock)
    app.secret_key = key
    app.config["SESSION_COOKIE_NAME"] = "lllmm_session"
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY

    def guard() -> BaseResponse | None:
        g.logged_in = False
        host = request.environ.get("HTTP_HOST", "")
        if not host_allowed(host, hosts):
            raise RequestError(
                "This app does not answer to this host name. Use its IP address, "
                "or add the name to LLLMM_HOSTS.",
                code="unknown_host",
                status=403,
            )
        if request.method not in ("GET", "HEAD"):
            if not same_origin(
                request.headers.get("Origin"), request.headers.get("Sec-Fetch-Site"), host
            ):
                raise RequestError(
                    "Changes are only accepted from this app's own pages.",
                    code="cross_origin",
                    status=403,
                )
            if request.get_data() and request.mimetype != "application/json":
                raise RequestError(
                    "Send the request as application/json.",
                    code="unsupported_media_type",
                    status=415,
                )
        g.logged_in = auth.identify()
        if g.logged_in or request.endpoint in public_endpoints:
            return None
        if wants_page() and request.method in ("GET", "HEAD"):
            target = request.full_path.rstrip("?")
            return redirect(url_for("pages.login") + "?" + urlencode({"next": target}))
        raise RequestError("Log in first.", code="login_required", status=401)

    def headers(response: Response) -> Response:
        response.headers.update(HEADERS)
        if g.get("external_images"):
            response.headers["Content-Security-Policy"] = _policy("'self' https: http:")
        if response.status_code == 401:
            response.headers["WWW-Authenticate"] = 'Bearer realm="lllmm"'
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    app.before_request(guard)
    app.after_request(headers)
    return auth
