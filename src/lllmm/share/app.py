"""The file server for other machines: read-only, with Hugging Face's own addresses.

It runs on its own port, apart from the web page and its API. Every request needs an allowed
address and a key. X-Forwarded-For is not trusted: behind a proxy, the proxy's address counts.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Iterator
from typing import Any, BinaryIO

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException
from werkzeug.http import parse_if_range_header, parse_range_header

from lllmm.core.storage import CHUNK
from lllmm.db import Database
from lllmm.domain import HashAlgo, LllmmError
from lllmm.interfaces import Storage
from lllmm.services.sharing import Sharing
from lllmm.share.catalog import MAIN, Catalog, Entry, NotServed, Repo

log = logging.getLogger(__name__)


def _problem(status: int, message: str, code: str | None = None) -> Response:
    """In the headers as well, which is where Hugging Face's clients look."""
    response = jsonify({"error": message})
    response.status_code = status
    response.headers["X-Error-Message"] = message
    if code is not None:
        response.headers["X-Error-Code"] = code
    return response


class _Part:
    """A piece of a file, for servers that have no faster way to send one."""

    def __init__(self, file: BinaryIO, length: int) -> None:
        self._file = file
        self._left = length

    def __iter__(self) -> Iterator[bytes]:
        while self._left and (chunk := self._file.read(min(CHUNK, self._left))):
            self._left -= len(chunk)
            yield chunk

    def close(self) -> None:
        self._file.close()


def _wanted(size: int, etag: str) -> tuple[int, int] | None:
    """The one range the client asked for, as start and stop. None: the whole file."""
    asked = parse_range_header(request.headers.get("Range"))
    if asked is None or asked.units != "bytes" or len(asked.ranges) != 1:
        return None
    condition = request.headers.get("If-Range")
    if condition and parse_if_range_header(condition).etag != etag:
        return None
    # An empty range means that it starts after the end.
    return asked.range_for_length(size) or (0, 0)


def _send(repo: Repo, entry: Entry, file: BinaryIO) -> Response:
    part = _wanted(entry.size, entry.digest)
    start, stop = part or (0, entry.size)
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Type": "application/octet-stream",
        "ETag": f'"{entry.digest}"',
        "X-Repo-Commit": repo.commit,
    }
    if part == (0, 0):
        file.close()
        response = _problem(416, "The range starts after the end of the file.")
        response.headers["Content-Range"] = f"bytes */{entry.size}"
        return response
    headers["Content-Length"] = str(stop - start)
    if part is not None:
        headers["Content-Range"] = f"bytes {start}-{stop - 1}/{entry.size}"
    status = 200 if part is None else 206
    if request.method == "HEAD":
        file.close()
        return Response(status=status, headers=headers)
    file.seek(start)
    # waitress sends a wrapped file by itself, up to Content-Length, so that a slow client does
    # not keep a thread busy.
    wrap = request.environ.get("wsgi.file_wrapper")
    body: Iterable[bytes] = _Part(file, stop - start) if wrap is None else wrap(file)
    return Response(body, status=status, headers=headers, direct_passthrough=True)


def _blob(entry: Entry) -> dict[str, Any]:
    if entry.algo is HashAlgo.GIT_SHA1:
        return {"size": entry.size, "oid": entry.digest}
    # Git holds only this small text for a large file. Its ID follows from the file's hash.
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{entry.digest}\nsize {entry.size}\n"
    ).encode()
    blob = hashlib.sha1(b"blob %d\0" % len(pointer) + pointer, usedforsecurity=False)
    return {
        "size": entry.size,
        "oid": blob.hexdigest(),
        "lfs": {"oid": entry.digest, "size": entry.size, "pointerSize": len(pointer)},
    }


def _info(repo: Repo, blobs: bool) -> dict[str, Any]:
    siblings: list[dict[str, Any]] = []
    for entry in repo.files.values():
        sibling: dict[str, Any] = {"rfilename": entry.path}
        if blobs:
            blob = _blob(entry)
            sibling |= {"size": entry.size, "blobId": blob["oid"]}
            if "lfs" in blob:
                large = blob["lfs"]
                sibling["lfs"] = {
                    "sha256": large["oid"], "size": large["size"], "pointerSize": large["pointerSize"],
                }  # fmt: skip
        siblings.append(sibling)
    return {
        "_id": repo.upstream_id,
        "id": repo.repo_id,
        "modelId": repo.repo_id,
        "sha": repo.commit,
        "lastModified": repo.changed_at,
        "private": False,
        "gated": False,
        "disabled": False,
        "tags": [f"base_model:{base}" for base in repo.base_models],
        "siblings": siblings,
    }


def _tree(repo: Repo, folder: str, recursive: bool) -> list[dict[str, Any]]:
    prefix = f"{folder.strip('/')}/" if folder.strip("/") else ""
    inside = [f for f in repo.files.values() if f.path.startswith(prefix)]
    if prefix and not inside:
        raise NotServed("There is no such folder here.", code="EntryNotFound")
    folders: dict[str, None] = {}
    entries: list[dict[str, Any]] = []
    for entry in inside:
        parents = entry.path.removeprefix(prefix).split("/")[:-1]
        depth = len(parents) if recursive else min(1, len(parents))
        for end in range(1, depth + 1):
            folders[prefix + "/".join(parents[:end])] = None
        if recursive or not parents:
            entries.append({"type": "file", "path": entry.path, **_blob(entry)})
    return [
        {
            "type": "directory",
            "path": name,
            "size": 0,
            "oid": hashlib.sha1(f"{repo.commit}/{name}".encode(), usedforsecurity=False).hexdigest(),
        }
        for name in folders
    ] + entries


def create_share_app(db: Database, storage: Storage, sharing: Sharing) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["PROVIDE_AUTOMATIC_OPTIONS"] = False
    app.url_map.merge_slashes = False
    catalog = Catalog(db, storage)

    def guard() -> Response | None:
        if not sharing.enabled:
            return _problem(403, "Serving files is turned off in LLLMM.")
        if not sharing.admits(request.remote_addr or ""):
            return _problem(403, f"The address {request.remote_addr} is not allowed in LLLMM.")
        scheme, _, key = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not sharing.unlocks(key.strip()):
            response = _problem(401, "Invalid credentials in Authorization header")
            response.headers["WWW-Authenticate"] = "Bearer"
            return response
        return None

    def finish(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def known(error: LllmmError) -> Response:
        return _problem(error.http_status, error.message, error.code)

    def other(error: Exception) -> Response:
        if isinstance(error, HTTPException):
            return _problem(error.code or 500, "There is nothing at this address.")
        log.exception("The file server could not answer a request", exc_info=error)
        return _problem(500, "Something unexpected went wrong. See the container log.")

    def resolve(owner: str, name: str, revision: str, path: str) -> Response:
        repo = catalog.repo(f"{owner}/{name}", revision)
        return _send(repo, *catalog.open(repo, path))

    def info(owner: str, name: str, revision: str = MAIN) -> Response:
        repo = catalog.repo(f"{owner}/{name}", revision)
        return jsonify(_info(repo, request.args.get("blobs", "").lower() == "true"))

    def tree(owner: str, name: str, revision: str, folder: str = "") -> Response:
        repo = catalog.repo(f"{owner}/{name}", revision)
        return jsonify(_tree(repo, folder, request.args.get("recursive", "").lower() in ("true", "1")))

    def refs(owner: str, name: str) -> Response:
        repo = catalog.repo(f"{owner}/{name}")
        main = {"name": MAIN, "ref": f"refs/heads/{MAIN}", "targetCommit": repo.commit}
        return jsonify({"branches": [main], "tags": [], "converts": []})

    app.before_request(guard)
    app.after_request(finish)
    app.register_error_handler(LllmmError, known)
    app.register_error_handler(Exception, other)
    model = "/api/models/<owner>/<name>"
    for rule, view in (
        ("/<owner>/<name>/resolve/<revision>/<path:path>", resolve),
        (model, info),
        (f"{model}/revision/<revision>", info),
        (f"{model}/tree/<revision>", tree),
        (f"{model}/tree/<revision>/<path:folder>", tree),
        (f"{model}/refs", refs),
    ):
        app.add_url_rule(rule, view_func=view, methods=["GET"])
    return app
