"""The one place that puts the web application together."""

from __future__ import annotations

import time
from collections.abc import Callable

from flask import Flask

from lllmm.api import requests, routes, security
from lllmm.api.errors import register_errors
from lllmm.api.validator import Contract
from lllmm.container import Container
from lllmm.web import pages

PUBLIC_PAGES = frozenset({"pages.login", "static"})


def create_app(container: Container, *, clock: Callable[[], float] = time.monotonic) -> Flask:
    """The clock only drives the wait after wrong passwords."""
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
    pages.register(app, container, contract, auth)
    return app
