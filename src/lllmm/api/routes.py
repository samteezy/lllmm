"""Every operation in contracts/openapi.json, under /api/v1.

The contract drives it: addresses, methods and success codes come from there, and path, query and
body are checked against it before a handler runs. Handlers only call a service.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from flask import Flask, Response, g, jsonify, request

from lllmm.api.errors import RequestError
from lllmm.api.security import Auth
from lllmm.api.status import build_status
from lllmm.api.validator import Contract, Issue, Operation
from lllmm.container import Container

PREFIX = "/api/v1"
MAX_DETAILS = 20


@dataclass(frozen=True, slots=True)
class Call:
    path: dict[str, Any]
    query: dict[str, Any]
    body: Any


Handler = Callable[[Call], object]


def handlers(app: Container, auth: Auth) -> dict[str, Handler]:
    """By operationId. The result is sent as it is; None with a 204 sends nothing."""

    def get_status(c: Call) -> object:
        return build_status(app, login_required=auth.required, logged_in=g.logged_in)

    def update_selection(c: Call) -> object:
        app.files.update_selection(c.path["model_id"], c.body)
        return app.models.detail(c.path["model_id"])

    def resolve_files(c: Call) -> object:
        app.files.resolve(c.path["model_id"], c.body)
        return app.models.detail(c.path["model_id"])

    def list_models(c: Call) -> object:
        q = c.query
        return app.models.listing(
            q=q.get("q"),
            status=q.get("status"),
            kind=q.get("kind"),
            priority=q.get("priority"),
            sort=q["sort"],
            order=q["order"],
            page=q["page"],
            page_size=q["page_size"],
        )

    def list_files(c: Call) -> object:
        q = c.query
        return app.files.listing(
            c.path["model_id"],
            q=q.get("q"),
            category=q.get("category"),
            status=q.get("status"),
            selected=q.get("selected"),
            page=q["page"],
            page_size=q["page_size"],
        )

    def list_activity(c: Call) -> object:
        q = c.query
        return app.activity.listing(
            q["page"], q["page_size"], q.get("model_id"), q.get("level"), q.get("kind")
        )

    return {
        "getStatus": get_status,
        "login": lambda c: auth.login(c.body["password"]),
        "logout": lambda c: auth.logout(),
        "getSettings": lambda c: app.settings.get(),
        "updateSettings": lambda c: app.settings.update(c.body),
        "getSharing": lambda c: app.sharing.get(),
        "updateSharing": lambda c: app.sharing.update(c.body),
        "addShareKey": lambda c: app.sharing.add_key(c.body["name"]),
        "removeShareKey": lambda c: app.sharing.remove_key(c.path["key_id"]),
        "listFolders": lambda c: app.folders.browse(c.query["path"]),
        "getStorage": lambda c: app.space.snapshot(),
        "listUntracked": lambda c: app.folders.untracked(),
        "adoptUntracked": lambda c: app.folders.adopt(c.body["path"]),
        "deleteUntracked": lambda c: app.folders.delete(c.body["path"]),
        "createPreview": lambda c: app.models.create_preview(c.body["refs"]),
        "getPreview": lambda c: app.models.get_preview(c.path["preview_id"]),
        "listModels": list_models,
        "addModels": lambda c: app.models.add(c.body),
        "getModel": lambda c: app.models.detail(c.path["model_id"]),
        "updateModel": lambda c: app.models.update(c.path["model_id"], c.body),
        "removeModel": lambda c: app.models.remove(c.path["model_id"], c.query["delete_files"]),
        "acceptUpstream": lambda c: app.models.accept_upstream(c.path["model_id"]),
        "updateSelection": update_selection,
        "listFiles": list_files,
        "updateFile": lambda c: app.files.set_category(
            c.path["model_id"], c.path["file_id"], c.body["category"]
        ),
        "deleteFiles": lambda c: app.files.delete(c.path["model_id"], c.body),
        "resolveFiles": resolve_files,
        "listBlocks": lambda c: app.files.blocks(c.path["model_id"]),
        "addBlock": lambda c: app.files.add_block(c.path["model_id"], c.body["pattern"]),
        "removeBlock": lambda c: app.files.remove_block(c.path["model_id"], c.path["block_id"]),
        "actOnModelDownloads": lambda c: app.downloads.act_on_model(
            c.path["model_id"], c.body["action"]
        ),
        "listDownloads": lambda c: app.downloads.listing(c.query["page"], c.query["page_size"]),
        "actOnDownload": lambda c: app.downloads.act_on_unit(c.path["unit_id"], c.body["action"]),
        "startSync": lambda c: app.models.start_sync(c.body.get("model_ids")),
        "startRescan": lambda c: app.models.start_rescan(),
        "getJob": lambda c: app.jobs.get(c.path["job_id"]),
        "listActivity": list_activity,
    }


def rule(operation: Operation) -> str:
    return PREFIX + re.sub(r"\{(\w+)\}", r"<\1>", operation.path)


def register(app: Flask, contract: Contract, table: dict[str, Handler]) -> None:
    """Refuses to start if the contract and the handlers do not name the same operations."""
    if set(table) != set(contract.operations):
        raise RuntimeError(
            f"Routes and contract differ: {sorted(set(table) ^ set(contract.operations))}"
        )
    for operation in contract.operations.values():
        app.add_url_rule(
            rule(operation),
            endpoint=f"api.{operation.operation_id}",
            view_func=_view(contract, operation, table[operation.operation_id]),
            methods=[operation.method.upper()],
        )


def public_endpoints(contract: Contract) -> frozenset[str]:
    return frozenset(f"api.{o.operation_id}" for o in contract.operations.values() if o.public)


def _view(contract: Contract, operation: Operation, handler: Handler) -> Callable[..., Response]:
    def view(**raw_path: str) -> Response:
        path, issues = contract.parse_parameters(
            operation, "path", {name: [value] for name, value in raw_path.items()}
        )
        if issues:
            raise RequestError("There is nothing at this address.", code="not_found", status=404)
        query, issues = contract.parse_parameters(operation, "query", request.args.to_dict(flat=False))
        body: Any = None
        if operation.body is not None:
            body = _json_body()
            issues += contract.validate(operation.body, body, "body")
        if issues:
            raise _invalid(issues)
        result = handler(Call(path, query, _integers(body)))
        if operation.success == 204:
            return Response(status=204)
        response = jsonify(result)
        response.status_code = operation.success
        return response

    return view


def _invalid(issues: list[Issue]) -> RequestError:
    first = issues[0]
    where = first.location.removeprefix("body.").removeprefix("query.")
    return RequestError(
        f"{where} {first.message}.",
        details=[{"location": i.location, "message": i.message} for i in issues[:MAX_DETAILS]],
    )


def _refuse_constant(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


def _json_body() -> Any:
    data = request.get_data()
    if not data:
        raise RequestError("A JSON body is needed.", code="invalid_json")
    try:
        body = json.loads(data.decode(), parse_constant=_refuse_constant)
        # Half a surrogate pair is legal in JSON text but cannot be stored.
        json.dumps(body, ensure_ascii=False).encode()
    except (ValueError, RecursionError) as error:
        raise RequestError("The body is not valid JSON.", code="invalid_json") from error
    return body


def _integers(value: Any) -> Any:
    """The contract has no fractions, but 2.0 is a valid integer in JSON Schema."""
    if isinstance(value, float):
        return int(value)
    if isinstance(value, list):
        return [_integers(v) for v in cast(list[Any], value)]
    if isinstance(value, dict):
        return {k: _integers(v) for k, v in cast(dict[str, Any], value).items()}
    return value
