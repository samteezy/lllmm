"""The one error format (schema Error), used for everything that goes wrong."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from flask import Flask, Response, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, MethodNotAllowed

from lllmm import dto
from lllmm.domain import LllmmError
from lllmm.logs import cause

log = logging.getLogger(__name__)

_HTTP: dict[int, tuple[str, str]] = {
    400: ("bad_request", "The request could not be read."),
    404: ("not_found", "There is nothing at this address."),
    405: ("method_not_allowed", "This address does not support that action."),
    413: ("too_large", "The request is too large. Send less at a time."),
    415: ("unsupported_media_type", "Send the request as application/json."),
}


class RequestError(LllmmError):
    """A request that is refused before it reaches a service."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_input",
        status: int = 400,
        details: Sequence[dto.ErrorErrorDetails] = (),
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.http_status = status
        self.details = list(details)
        self.retry_after = retry_after


def wants_page() -> bool:
    """A person following a link, as opposed to a script or the page's own requests."""
    if request.path.startswith("/api/"):
        return False
    return "text/html" in request.headers.get("Accept", "")


def error_response(
    status: int, code: str, message: str, details: Sequence[dto.ErrorErrorDetails] = ()
) -> Response:
    if wants_page():
        response = Response(render_template("error.html", message=message), mimetype="text/html")
    else:
        body: dto.Error = {"error": {"code": code, "message": message, "details": list(details)}}
        response = jsonify(body)
    response.status_code = status
    return response


def register_errors(app: Flask) -> None:
    def expected(error: LllmmError) -> Response:
        # For the request log.
        g.problem = f". {error.message}{cause(error)}"
        if isinstance(error, RequestError) and error.code == "unknown_host":
            g.problem += f" The name is {request.environ.get('HTTP_HOST', '')[:200]!r}."
        details = error.details if isinstance(error, RequestError) else []
        response = error_response(error.http_status, error.code, error.message, details)
        if isinstance(error, RequestError) and error.retry_after is not None:
            response.headers["Retry-After"] = str(error.retry_after)
        return response

    def http(error: HTTPException) -> Response:
        status = error.code or 500
        code, message = _HTTP.get(status, ("http_error", "The request was refused."))
        response = error_response(status, code, message)
        if isinstance(error, MethodNotAllowed) and error.valid_methods:
            response.headers["Allow"] = ", ".join(sorted(error.valid_methods))
        return response

    def too_big(error: OverflowError) -> Response:
        # SQLite holds 64-bit numbers; the contract sets no upper limit for IDs.
        return error_response(400, "invalid_input", "A number is too large.")

    def unexpected(error: Exception) -> Response:
        log.exception("Unexpected error in %s %s", request.method, request.path)
        return error_response(500, "internal_error", "Something went wrong. See the container log.")

    app.register_error_handler(LllmmError, expected)
    app.register_error_handler(HTTPException, http)
    app.register_error_handler(OverflowError, too_big)
    app.register_error_handler(Exception, unexpected)
