"""Mirrors a repo, then downloads it again from the real file server, as another machine would."""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from lllmm.config import Config
from lllmm.container import Container, build
from lllmm.main import SHARE_THREADS, ShareServer
from lllmm.providers.huggingface import HuggingFace
from tests.e2e.test_mirror import FILES, REPO, Mirror
from tests.support.fakehub import FakeHub
from tests.support.waiting import eventually

BIG = os.urandom(20_000_000)


@dataclasses.dataclass
class Server:
    app: Container
    port: int
    key: str

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def get(self, path: str, **headers: str) -> Any:
        sent = {"Authorization": f"Bearer {self.key}", **headers}
        return urllib.request.urlopen(urllib.request.Request(self.url + path, headers=sent), timeout=10)


@pytest.fixture
def mirror(tmp_path: Path, hub: FakeHub) -> Iterator[Mirror]:
    hub.push(REPO, {**FILES, "sub/big.gguf": BIG})
    mirror = Mirror(tmp_path, hub)
    yield mirror
    mirror.app.stop()


@pytest.fixture
def server(mirror: Mirror) -> Iterator[Server]:
    mirror.add(REPO, selected=[*FILES, "sub/big.gguf"])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = dataclasses.replace(mirror.app, config=dataclasses.replace(mirror.app.config, share_port=port))
    key = app.sharing.add_key("pc")["key"]
    app.sharing.update({"allowed": ["127.0.0.1"], "enabled": True})
    share = ShareServer(app)
    share.start()
    yield Server(app, port, key)
    share.stop()


def test_another_lllmm_can_mirror_from_it(server: Server, tmp_path: Path) -> None:
    """The app's own client uses the same addresses as on Hugging Face, and checks every hash."""
    other = tmp_path / "other"
    (other / "config").mkdir(parents=True)
    (other / "share").mkdir()
    second = build(
        Config(config_dir=other / "config", share=other / "share", hf_endpoint=server.url, hf_token=server.key)
    )
    second.start()
    try:
        second.settings.update({"folder": "", "reserve_bytes": 0, "setup_complete": True})
        preview = second.models.create_preview([REPO])
        eventually(lambda: second.jobs.get(preview["job"]["id"])["status"] == "done")
        names = [*FILES, "sub/big.gguf"]
        second.models.add({"preview_id": preview["id"], "items": [{"repo_id": REPO, "selected": names}]})
        root = other / "share/huggingface" / REPO
        eventually(lambda: second.models.listing(
            q=None, status="up_to_date", kind=None, priority=None, sort="repo_id", order="asc", page=1, page_size=5
        )["total"] == 1)  # fmt: skip
        assert {n: (root / n).read_bytes() for n in names} == {**FILES, "sub/big.gguf": BIG}
    finally:
        second.stop()


def test_an_interrupted_download_resumes(server: Server) -> None:
    path = f"/{REPO}/resolve/main/sub/big.gguf"
    with server.get(path) as response:
        start = response.read(3_000_000)
        tag = response.headers["ETag"]
    with server.get(path, Range=f"bytes={len(start)}-", **{"If-Range": tag}) as response:
        assert response.status == 206
        assert int(response.headers["Content-Length"]) == len(BIG) - len(start)
        assert start + response.read() == BIG
    with server.get(path, Range="bytes=100-199") as response:
        assert response.read() == BIG[100:200]


def test_slow_clients_do_not_block_the_others(server: Server) -> None:
    path = f"/{REPO}/resolve/main/sub/big.gguf"
    # Half of them resume, which must not keep a thread busy either.
    slow = [server.get(path, **({"Range": "bytes=1000-"} if i % 2 else {})) for i in range(3 * SHARE_THREADS)]
    try:
        for response in slow:
            assert response.read(1000)
        with server.get(f"/{REPO}/resolve/main/README.md") as response:
            assert response.read() == FILES["README.md"]
        with server.get(f"/api/models/{REPO}") as response:
            assert json.load(response)["id"] == REPO
        assert slow[0].read() == BIG[1000:]
        assert slow[1].read() == BIG[2000:]
    finally:
        for response in slow:
            response.close()


def test_clients_in_parallel_get_the_right_bytes(server: Server) -> None:
    wrong: list[int] = []

    def client(number: int) -> None:
        start = number * 1_000_000
        with server.get(f"/{REPO}/resolve/main/sub/big.gguf", Range=f"bytes={start}-") as response:
            if response.read() != BIG[start:]:
                wrong.append(number)

    threads = [threading.Thread(target=client, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert wrong == []


def test_dropped_clients_leave_no_open_files(server: Server) -> None:
    def open_files() -> int:
        names = [os.readlink(f"/proc/self/fd/{n}") for n in os.listdir("/proc/self/fd") if _is_link(n)]
        return sum(name.endswith("big.gguf") for name in names)

    for _ in range(5):
        with server.get(f"/{REPO}/resolve/main/sub/big.gguf") as response:
            response.read(1000)
    eventually(lambda: open_files() == 0)


def _is_link(number: str) -> bool:
    return os.path.islink(f"/proc/self/fd/{number}")


def test_turning_it_off_works_at_once(server: Server) -> None:
    provider = HuggingFace(lambda: server.key, server.url)
    assert provider.get_repo(REPO).repo_id == REPO
    server.app.sharing.update({"enabled": False})
    with pytest.raises(urllib.error.HTTPError, match="403") as refused:
        server.get(f"/api/models/{REPO}")
    refused.value.close()
