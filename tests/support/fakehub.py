"""A local stand-in for Hugging Face: API, file addresses that redirect, and a separate file host.

    with FakeHub() as hub:
        hub.push("owner/repo", {"model-Q4_K_M.gguf": b"..."})
        HuggingFace(lambda: None, endpoint=hub.url)

Behaviour copied from the real site, checked on 2027-01-01:
- GET /api/models/<repo>            info with _id, id, sha, gated, tags; 307 to the new name after a rename
- GET /api/models/<repo>/tree/<rev>?recursive=true   list, split into pages by a Link: rel="next" header
- GET /<repo>/resolve/<rev>/<path>  302 to a signed address on another host for large files;
                                    small files are answered directly, with ranges too
- unknown repo: 401 with "Invalid username or password." and no X-Error-Code
- gated repo:   API answers 200 with asterisks for the SHA-256 of LFS files, files answer 401 with X-Error-Code: GatedRepo
- missing file: 404 with X-Error-Code: EntryNotFound; missing commit: RevisionNotFound
- rate limit:   429 with ratelimit: "api";r=0;t=<seconds>
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

LFS_FROM = 1000
"""Files this large or larger are stored as large files, with a SHA-256."""


@dataclass
class Repo:
    upstream_id: str
    commits: dict[str, dict[str, bytes]] = field(default_factory=dict[str, dict[str, bytes]])
    head: str = ""
    gated: bool = False
    tags: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class Request:
    host: str
    """"api" or "cdn"."""
    path: str
    headers: dict[str, str]
    """Names in lower case."""


class FakeHub:
    def __init__(self) -> None:
        self.repos: dict[str, Repo] = {}
        self.renames: dict[str, str] = {}
        self.requests: list[Request] = []
        self.token = "hf_valid"
        """The only token that opens gated repos."""
        self.page_size = 1000
        self.bytes_sent = 0
        """Content sent by the file host."""
        # Trouble to cause. Counters go down by one each time they apply.
        self.rate_limit_next = 0
        self.rate_limit_seconds = 1
        self.fail_next = 0
        """Answer 503 to this many requests to either host."""
        self.cut_next = 0
        """Break the connection half way through this many downloads."""
        self.ignore_range = False
        """Send the whole file with 200, whatever range was asked for."""
        self.corrupt: set[str] = set()
        """Paths whose content is sent with the right length but wrong bytes."""
        self.bytes_per_second: int | None = None
        self._links: dict[str, bytes] = {}
        self._corrupt_links: set[str] = set()
        self._lock = threading.Lock()
        self._api = _serve(self, "api")
        self._cdn = _serve(self, "cdn")
        self.url = f"http://127.0.0.1:{self._api.server_port}"
        # Another name for the same machine, so that it counts as another host.
        self.cdn_url = f"http://localhost:{self._cdn.server_port}"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        for server in (self._api, self._cdn):
            server.shutdown()
            server.server_close()

    def push(
        self, repo_id: str, files: dict[str, bytes], *, gated: bool | None = None, tags: list[str] | None = None
    ) -> str:
        """Make a commit that holds exactly these files. Returns its ID."""
        repo = self.repos.setdefault(repo_id, Repo(secrets.token_hex(12)))
        repo.head = secrets.token_hex(20)
        repo.commits[repo.head] = dict(files)
        if gated is not None:
            repo.gated = gated
        if tags is not None:
            repo.tags = tags
        return repo.head

    def delete(self, repo_id: str) -> None:
        del self.repos[repo_id]

    def rename(self, old: str, new: str) -> None:
        self.repos[new] = self.repos.pop(old)
        self.renames[old] = new

    def paths(self, host: str) -> list[str]:
        return [r.path for r in list(self.requests) if r.host == host]

    def take(self, counter: str) -> bool:
        with self._lock:
            left = getattr(self, counter)
            if left > 0:
                setattr(self, counter, left - 1)
            return left > 0

    def link(self, path: str, data: bytes) -> str:
        key = secrets.token_hex(16)
        with self._lock:
            self._links[key] = data
            if path in self.corrupt:
                self._corrupt_links.add(key)
        return f"{self.cdn_url}/file/{key}?signature={secrets.token_hex(8)}"

    def linked(self, key: str) -> bytes | None:
        data = self._links.get(key)
        if data is not None and key in self._corrupt_links:
            return bytes(b ^ 0xFF for b in data)
        return data


def _serve(hub: FakeHub, host: str) -> ThreadingHTTPServer:
    class Handler(_Handler):
        pass

    Handler.hub = hub
    Handler.host = host
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return server


class _Handler(BaseHTTPRequestHandler):
    hub: FakeHub
    host: str
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        hub = self.hub
        hub.requests.append(Request(self.host, self.path, {k.lower(): v for k, v in self.headers.items()}))
        if hub.take("fail_next"):
            return self._reply(503, b"try later")
        url = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(url.path)
        if self.host == "cdn":
            data = hub.linked(path.removeprefix("/file/"))
            return self._reply(403, b"expired") if data is None else self._content(data)
        if hub.take("rate_limit_next"):
            return self._reply(429, b"slow down", {"ratelimit": f'"api";r=0;t={hub.rate_limit_seconds}'})
        parts = path.strip("/").split("/")
        if parts[:2] == ["api", "models"]:
            return self._api(parts[2:], urllib.parse.parse_qs(url.query), url.query)
        if len(parts) >= 5 and parts[2] == "resolve":
            return self._resolve("/".join(parts[:2]), parts[3], "/".join(parts[4:]))
        return self._reply(404, b"")

    def _moved(self, repo_id: str) -> bool:
        new = self.hub.renames.get(repo_id)
        if new is None or repo_id in self.hub.repos:
            return False
        self._reply(307, b"", {"Location": self.path.replace(repo_id, new, 1)})
        return True

    def _unknown(self) -> None:
        self._reply(401, b'{"error":"Invalid username or password."}', {"X-Error-Message": "Invalid username or password."})

    def _api(self, parts: list[str], query: dict[str, list[str]], raw_query: str) -> None:
        repo_id = "/".join(parts[:2])
        if self._moved(repo_id):
            return
        repo = self.hub.repos.get(repo_id)
        if repo is None:
            return self._unknown()
        if len(parts) == 2:
            return self._json(
                {
                    "_id": repo.upstream_id,
                    "id": repo_id,
                    "sha": repo.head,
                    "gated": "manual" if repo.gated else False,
                    "tags": repo.tags,
                }
            )
        if len(parts) == 4 and parts[2] == "tree":
            files = repo.commits.get(repo.head if parts[3] == "main" else parts[3])
            if files is None:
                return self._reply(404, b"{}", {"X-Error-Code": "RevisionNotFound"})
            start = int(query.get("cursor", ["0"])[0])
            names = sorted(files)
            entries = [self._entry(name, files[name]) for name in names[start : start + self.hub.page_size]]
            if repo.gated and self.headers.get("Authorization") != f"Bearer {self.hub.token}":
                for entry in entries:
                    if "lfs" in entry:
                        entry["lfs"]["oid"] = "*" * 64
            if start == 0 and any("/" in name for name in names):
                entries.insert(0, {"type": "directory", "path": next(n for n in names if "/" in n).split("/")[0], "size": 0, "oid": "0" * 40})
            headers: dict[str, str] = {}
            if start + self.hub.page_size < len(names):
                base = raw_query.split("&cursor=")[0]
                link = f"{self.hub.url}{self.path.split('?')[0]}?{base}&cursor={start + self.hub.page_size}"
                headers["Link"] = f'<{link}>; rel="next"'
            return self._json(entries, headers)
        return self._reply(404, b"{}")

    @staticmethod
    def _entry(path: str, data: bytes) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "type": "file",
            "path": path,
            "size": len(data),
            "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        }
        if len(data) >= LFS_FROM:
            entry["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data), "pointerSize": 134}
        return entry

    def _resolve(self, repo_id: str, revision: str, path: str) -> None:
        if self._moved(repo_id):
            return
        repo = self.hub.repos.get(repo_id)
        if repo is None:
            return self._unknown()
        if repo.gated and self.headers.get("Authorization") != f"Bearer {self.hub.token}":
            return self._reply(401, b"Access is restricted.", {"X-Error-Code": "GatedRepo"})
        files = repo.commits.get(repo.head if revision == "main" else revision)
        if files is None:
            return self._reply(404, b"", {"X-Error-Code": "RevisionNotFound"})
        if path not in files:
            return self._reply(404, b"", {"X-Error-Code": "EntryNotFound"})
        data = files[path]
        if len(data) >= LFS_FROM:
            return self._reply(302, b"", {"Location": self.hub.link(path, data), "X-Linked-Size": str(len(data))})
        return self._content(data)

    def _json(self, value: Any, headers: dict[str, str] | None = None) -> None:
        self._reply(200, json.dumps(value).encode(), {"Content-Type": "application/json", **(headers or {})})

    def _reply(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value.replace("\r", "").replace("\n", ""))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _content(self, data: bytes) -> None:
        start = 0
        wanted = self.headers.get("Range")
        if wanted and not self.hub.ignore_range:
            start = int(wanted.removeprefix("bytes=").split("-")[0])
            if start >= len(data):
                return self._reply(416, b"", {"Content-Range": f"bytes */{len(data)}"})
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "HEAD":
            return
        if self.hub.take("cut_next"):
            self._send(body[: len(body) // 2])
            self.close_connection = True
            return
        self._send(body)

    def _send(self, body: bytes) -> None:
        rate = self.hub.bytes_per_second
        step = len(body) or 1 if rate is None else max(1, rate // 50)
        try:
            for at in range(0, len(body), step):
                self.wfile.write(body[at : at + step])
                self.hub.bytes_sent += len(body[at : at + step])
                if rate is not None:
                    self.wfile.flush()
                    time.sleep(step / rate)
        except OSError:
            self.close_connection = True
