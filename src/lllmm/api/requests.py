"""Logs requests: every change, and every refused or failed request that could need attention."""

from __future__ import annotations

import logging
import time

from flask import Flask, Response, g, request

log = logging.getLogger(__name__)

_READS = ("GET", "HEAD")
_EXPECTED = (401, 404)
"""Answers to a read that say nothing about the app: logged out, or nothing there."""


def register(app: Flask) -> None:
    """Call before the security checks are added, so that requests they refuse are timed too."""

    def began() -> None:
        g.began = time.monotonic()

    def ended(response: Response) -> Response:
        status = response.status_code
        if request.method in _READS and (status < 400 or status in _EXPECTED):
            return response
        # A POST to /mcp that only reads.
        if g.get("quiet") and status < 400:
            return response
        level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
        # The path only: a query can hold what someone searched for.
        log.log(
            level, "%s %.200s from %s: %d in %d ms%s", request.method, request.path,
            request.remote_addr, status, (time.monotonic() - g.began) * 1000, g.get("problem", ""),
        )  # fmt: skip
        return response

    app.before_request(began)
    app.after_request(ended)
