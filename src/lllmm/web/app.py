"""The one place that puts the web application together."""

from __future__ import annotations

import time
from collections.abc import Callable

from flask import Flask

from lllmm.api import requests, routes, security
from lllmm.api.errors import register_errors
from lllmm.api.validator import Contract
from lllmm.container import Container
from lllmm.mcp import server as mcp
from lllmm.web import pages

PUBLIC_PAGES = frozenset({"pages.login", "static"})


def create_app(container: Container, *, clock: Callable[[], float] = time.monotonic) -> Flask:
    """The clock only drives the waits after wrong passwords and too many MCP calls."""
    app = Flask(__name__)
    app.config["PROVIDE_AUTOMATIC_OPTIONS"] = False
    contract = Contract.load()
    register_errors(app)
    requests.register(app)
    auth = security.protect(
        app,
        container.db,
        container.config.password,
        container.config.hosts,
        PUBLIC_PAGES | routes.public_endpoints(contract),
        clock,
    )
    routes.register(app, contract, routes.handlers(container, auth))
    mcp.register(app, container, contract, clock)
    pages.register(app, container, contract, auth)
    return app
