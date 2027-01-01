from __future__ import annotations

import errno
import os
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from lllmm.core.downloader import DownloadFailed, Downloader
from lllmm.domain import (
    DownloadTarget,
    FileGone,
    FileHash,
    HashAlgo,
    InvalidInput,
    RateLimited,
    RepoGated,
)
from tests.support.fakehub import FakeHub
from tests.support.urlprovider import UrlProvider, remote
from tests.support.waiting import eventually

BIG = os.urandom(3_000_000)
SMALL = b"a small readme\n"
REPO = "owner/repo"


class Fetch:
    def __init__(self, hub: FakeHub, folder: Path) -> None:
        self.hub = hub
        self.provider = UrlProvider(hub)
        self.commit = hub.push(REPO, {"big.gguf": BIG, "README.md": SMALL, "empty": b""})
        self.folder = folder
        self.seen: list[int] = []
        self.stop = threading.Event()
        self.downloader = Downloader(connect_timeout=5, stall_timeout=5)

    def part(self, path: str) -> Path:
        return self.folder / "parts" / path

    def __call__(self, path: str = "big.gguf", data: bytes | None = None, **change: Any) -> None:
        content = data if data is not None else self.hub.repos[REPO].commits[self.commit][path]
        file = remote(path, content)
        self.downloader.fetch(
            change.get("resolve", lambda: self.provider.resolve_download(REPO, self.commit, path)),
            self.part(path),
            change.get("size", file.size),
            change.get("hash", file.hash),
            self.stop.is_set,
            change.get("progress", self.seen.append),
        )


@pytest.fixture
def fetch(hub: FakeHub, tmp_path: Path) -> Fetch:
    return Fetch(hub, tmp_path)


@pytest.mark.parametrize("path", ["big.gguf", "README.md", "empty"])
def test_downloads_and_verifies(fetch: Fetch, path: str) -> None:
    fetch(path)
    assert fetch.part(path).read_bytes() == fetch.hub.repos[REPO].commits[fetch.commit][path]
    assert fetch.seen[-1] == fetch.part(path).stat().st_size


def test_resumes_after_a_cut_without_fetching_again(fetch: Fetch) -> None:
    fetch.hub.cut_next = 1
    with pytest.raises(DownloadFailed, match="closed before"):
        fetch()
    have = fetch.part("big.gguf").stat().st_size
    assert have == len(BIG) // 2
    fetch()
    assert fetch.part("big.gguf").read_bytes() == BIG
    assert fetch.hub.bytes_sent == len(BIG)
    assert fetch.hub.requests[-1].headers["range"] == f"bytes={have}-"


def test_small_file_resumes_from_the_first_host(fetch: Fetch) -> None:
    fetch.part("README.md").parent.mkdir(parents=True)
    fetch.part("README.md").write_bytes(SMALL[:5])
    fetch("README.md")
    assert fetch.part("README.md").read_bytes() == SMALL


def test_starts_over_when_the_range_is_ignored(fetch: Fetch) -> None:
    fetch.hub.cut_next = 1
    with pytest.raises(DownloadFailed):
        fetch()
    fetch.hub.ignore_range = True
    fetch()
    assert fetch.part("big.gguf").read_bytes() == BIG
    assert 0 in fetch.seen[2:]


def test_complete_part_needs_no_request(fetch: Fetch) -> None:
    fetch.part("big.gguf").parent.mkdir(parents=True)
    fetch.part("big.gguf").write_bytes(BIG)
    fetch()
    assert fetch.hub.requests == []


def test_oversized_part_is_replaced(fetch: Fetch) -> None:
    fetch.part("big.gguf").parent.mkdir(parents=True)
    fetch.part("big.gguf").write_bytes(BIG + b"more")
    fetch()
    assert fetch.part("big.gguf").read_bytes() == BIG


def test_wrong_content_is_deleted(fetch: Fetch) -> None:
    fetch.hub.corrupt.add("big.gguf")
    with pytest.raises(DownloadFailed, match="checksum") as error:
        fetch()
    assert error.value.code == "hash_mismatch" and not fetch.part("big.gguf").exists()
    fetch.hub.corrupt.clear()
    fetch()
    assert fetch.part("big.gguf").read_bytes() == BIG


def test_corrupt_complete_part_is_deleted(fetch: Fetch) -> None:
    fetch.part("big.gguf").parent.mkdir(parents=True)
    fetch.part("big.gguf").write_bytes(bytes(len(BIG)))
    with pytest.raises(DownloadFailed, match="checksum"):
        fetch()
    assert not fetch.part("big.gguf").exists()


@pytest.mark.parametrize("claimed", [len(BIG) - 1, len(BIG) + 1])
def test_wrong_size_on_the_server(fetch: Fetch, claimed: int) -> None:
    with pytest.raises(DownloadFailed, match="expected size"):
        fetch(size=claimed)
    assert not fetch.part("big.gguf").exists()


def test_cancel_stops_quickly_and_keeps_the_part(fetch: Fetch) -> None:
    fetch.hub.bytes_per_second = 500_000
    errors: list[BaseException] = []

    def run() -> None:
        try:
            fetch()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    eventually(lambda: fetch.seen and fetch.seen[-1] > 0)
    started = time.monotonic()
    fetch.stop.set()
    thread.join(timeout=5)
    assert time.monotonic() - started < 2
    assert isinstance(errors[0], InterruptedError)
    have = fetch.part("big.gguf").stat().st_size
    assert 0 < have < len(BIG) and fetch.part("big.gguf").read_bytes() == BIG[:have]
    fetch.stop.clear()
    fetch.hub.bytes_per_second = None
    fetch()
    assert fetch.part("big.gguf").read_bytes() == BIG


def test_cancelled_while_rehashing(fetch: Fetch) -> None:
    fetch.part("big.gguf").parent.mkdir(parents=True)
    fetch.part("big.gguf").write_bytes(BIG[:100])
    fetch.stop.set()
    with pytest.raises(InterruptedError):
        fetch()
    assert fetch.part("big.gguf").stat().st_size == 100 and fetch.hub.requests == []


def test_new_address_for_every_attempt(fetch: Fetch) -> None:
    fetch.hub.cut_next = 1
    with pytest.raises(DownloadFailed):
        fetch()
    fetch()
    assert fetch.provider.resolved == ["big.gguf", "big.gguf"]


def test_headers_do_not_follow_to_another_host(fetch: Fetch) -> None:
    fetch.provider.headers = {"Authorization": "Bearer hf_valid"}
    fetch()
    api, cdn = fetch.hub.requests
    assert api.headers["authorization"] == "Bearer hf_valid"
    assert cdn.host == "cdn" and "authorization" not in cdn.headers


@pytest.mark.parametrize(
    ("trouble", "error"),
    [("gated", RepoGated), ("missing", FileGone), ("busy", DownloadFailed), ("limited", RateLimited)],
)
def test_server_refusals(fetch: Fetch, trouble: str, error: type[Exception]) -> None:
    path = "big.gguf"
    if trouble == "gated":
        fetch.hub.repos[REPO].gated = True
    elif trouble == "missing":
        del fetch.hub.repos[REPO].commits[fetch.commit]["big.gguf"]
    elif trouble == "busy":
        fetch.hub.fail_next = 1
    else:
        fetch.hub.rate_limit_next = 1
        fetch.hub.rate_limit_seconds = 7
    with pytest.raises(error) as caught:
        fetch(path, BIG)
    if isinstance(caught.value, RateLimited):
        assert caught.value.retry_after == 7


# Things FakeHub does not do.


class Script:
    def __init__(self) -> None:
        self.status = 200
        self.headers: dict[str, str] = {}
        self.body = b""
        self.length: int | None = None
        self.hang = threading.Event()
        self.hangs = False


@pytest.fixture
def server() -> Iterator[tuple[str, Script]]:
    script = Script()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(script.status)
            for name, value in script.headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(script.body) if script.length is None else script.length))
            self.end_headers()
            self.wfile.write(script.body)
            self.wfile.flush()
            if script.hangs:
                script.hang.wait(10)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/file", script
    script.hang.set()
    server.shutdown()
    server.server_close()


def scripted(
    url: str,
    part: Path,
    data: bytes = b"0123456789",
    downloader: Downloader | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> None:
    (downloader or Downloader(stall_timeout=0.3)).fetch(
        lambda: DownloadTarget(url), part, len(data), remote("x", data).hash, cancelled, lambda _: None
    )


def test_stalled_server_times_out(server: tuple[str, Script], tmp_path: Path) -> None:
    url, script = server
    script.body, script.length, script.hangs = b"012", 10, True
    with pytest.raises(DownloadFailed, match="no data"):
        scripted(url, tmp_path / "p")
    assert (tmp_path / "p").read_bytes() == b"012"


def test_cancel_breaks_a_blocked_read(server: tuple[str, Script], tmp_path: Path) -> None:
    url, script = server
    script.body, script.length, script.hangs = b"012", 10, True
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        scripted(url, tmp_path / "p", downloader=Downloader(stall_timeout=30), cancelled=stop.is_set)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize(
    ("status", "headers", "body", "match"),
    [
        (206, {"Content-Range": "bytes 0-9/10"}, b"0123456789", "different part"),
        (206, {}, b"3456789", "different part"),
        (416, {}, b"", "continue the partial"),
        (302, {}, b"", "error 302"),
        (302, {"Location": "/file"}, b"", "redirected too many"),
        (302, {"Location": "ftp://example.test/x"}, b"", "not a web address"),
        (429, {"Retry-After": "3"}, b"", "slow down"),
        (429, {}, b"", "slow down"),
    ],
)
def test_odd_answers(
    server: tuple[str, Script], tmp_path: Path, status: int, headers: dict[str, str], body: bytes, match: str
) -> None:
    url, script = server
    script.status, script.headers, script.body = status, headers, body
    (tmp_path / "p").write_bytes(b"012")
    with pytest.raises((DownloadFailed, RateLimited), match=match):
        scripted(url, tmp_path / "p")
    if status in (206, 416):
        assert not (tmp_path / "p").exists(), "the next try starts clean"


def test_more_data_than_expected(server: tuple[str, Script], tmp_path: Path) -> None:
    url, script = server

    class NoLength(BaseHTTPRequestHandler):
        pass

    script.body = b"0123456789extra"
    script.headers = {"Transfer-Encoding": "identity"}
    script.length = 10**6
    script.status = 206
    script.headers = {"Content-Range": "bytes 3-9/10"}
    (tmp_path / "p").write_bytes(b"012")
    with pytest.raises(DownloadFailed, match="more data"):
        scripted(url, tmp_path / "p")
    assert not (tmp_path / "p").exists()


def test_nothing_listening(tmp_path: Path) -> None:
    with pytest.raises(DownloadFailed, match="connection"):
        scripted("http://127.0.0.1:1/x", tmp_path / "p")


def test_disk_errors_are_explained(fetch: Fetch) -> None:
    def full(done: int) -> None:
        if done:
            raise OSError(errno.ENOSPC, "no space")

    with pytest.raises(DownloadFailed, match="disk is full"):
        fetch(progress=full)

    def broken(_: int) -> None:
        raise OSError(errno.EIO, "I/O error")

    with pytest.raises(DownloadFailed, match="I/O error"):
        fetch(progress=broken)


def test_errors_from_the_source_pass_through(fetch: Fetch) -> None:
    def refuse() -> DownloadTarget:
        raise InvalidInput("no")

    with pytest.raises(InvalidInput):
        fetch(resolve=refuse)


@pytest.mark.parametrize(
    ("url", "proxy", "expected"),
    [
        ("https://files.example.test/a?b=1", "http://user:pw@proxy.test:3128", ("proxy.test", 3128, "/a?b=1")),
        ("http://files.example.test/a", "proxy.test:8080", ("proxy.test", 8080, "http://files.example.test/a")),
        ("https://files.example.test/a", "", ("files.example.test", 443, "/a")),
    ],
)
def test_uses_the_proxy_setting(
    monkeypatch: pytest.MonkeyPatch, url: str, proxy: str, expected: tuple[str, int, str]
) -> None:
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"http": proxy, "https": proxy} if proxy else {})
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda _: False)
    connection, path = Downloader()._connect(url)  # pyright: ignore[reportPrivateUsage]
    assert (connection.host, connection.port, path) == expected


def test_bad_proxy_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "http://"})
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda _: False)
    with pytest.raises(DownloadFailed, match="proxy"):
        Downloader()._connect("https://files.example.test/a")  # pyright: ignore[reportPrivateUsage]


def test_hash_may_be_upper_case(fetch: Fetch) -> None:
    fetch(hash=FileHash(HashAlgo.SHA256, remote("big.gguf", BIG).hash.value.upper()))
