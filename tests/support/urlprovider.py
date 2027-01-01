"""A source whose download addresses point at FakeHub, and a queue with real storage and short waits."""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.parse
from datetime import UTC, datetime, timedelta
from typing import Any

from lllmm.config import Config
from lllmm.core.downloader import Downloader
from lllmm.core.gate import ProviderGate
from lllmm.core.queue import UnitQueue
from lllmm.core.records import store_listing
from lllmm.core.space import SpaceLedger
from lllmm.core.status import refresh_model
from lllmm.core.storage import FileStorage
from lllmm.db import Database, now
from lllmm.domain import DownloadTarget, FileHash, HashAlgo, RemoteFile, RepoInfo, UnitStatus
from lllmm.interfaces import UnitRequest
from lllmm.services.settings import Settings
from tests.support.fakehub import LFS_FROM, FakeHub
from tests.support.waiting import eventually


def remote(path: str, data: bytes) -> RemoteFile:
    """As Hugging Face lists it: SHA-256 for large files, the git hash for small ones."""
    if len(data) >= LFS_FROM:
        return RemoteFile(path, len(data), FileHash(HashAlgo.SHA256, hashlib.sha256(data).hexdigest()))
    digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return RemoteFile(path, len(data), FileHash(HashAlgo.GIT_SHA1, digest))


class UrlProvider:
    def __init__(self, hub: FakeHub, name: str = "huggingface") -> None:
        self.name = name
        self.hub = hub
        self.errors: list[Exception] = []
        """Raised one per resolve_download call."""
        self.resolved: list[str] = []
        self.headers: dict[str, str] = {}
        self._lock = threading.Lock()

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        with self._lock:
            self.resolved.append(path)
            if self.errors:
                raise self.errors.pop(0)
        quoted = urllib.parse.quote(path)
        return DownloadTarget(f"{self.hub.url}/{repo_id}/resolve/{commit}/{quoted}", dict(self.headers))

    def parse_ref(self, text: str) -> str:
        return text

    def repo_url(self, repo_id: str) -> str:
        return f"{self.hub.url}/{repo_id}"

    def get_repo(self, repo_id: str) -> RepoInfo:
        repo = self.hub.repos[repo_id]
        return RepoInfo(repo_id, repo.upstream_id, repo.head, repo.gated)

    def list_files(self, repo_id: str, commit: str) -> list[RemoteFile]:
        return [remote(p, d) for p, d in self.hub.repos[repo_id].commits[commit].items()]


class Clock:
    def __init__(self) -> None:
        self.extra = 0.0

    def __call__(self) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=self.extra)

    def monotonic(self) -> float:
        return self().timestamp()


class HeldProvider(UrlProvider):
    """Can keep downloads of chosen paths waiting before they start."""

    def __init__(self, hub: FakeHub) -> None:
        super().__init__(hub)
        self.holding = False
        self.go: dict[str, threading.Event] = {}

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        event = self.go.setdefault(path, threading.Event())
        target = super().resolve_download(repo_id, commit, path)
        if self.holding:
            event.wait(20)
        return target

    def release(self, path: str) -> None:
        self.go.setdefault(path, threading.Event()).set()

    def release_all(self) -> None:
        self.holding = False
        for event in list(self.go.values()):
            event.set()


def blob(size: int = 4000) -> bytes:
    return os.urandom(size)


class Bench:
    def __init__(self, config: Config, hub: FakeHub, **queue_options: Any) -> None:
        self.config = config
        self.hub = hub
        self.root = config.share / "llm"
        self.db = Database(config.config_dir / "lllmm.db")
        self.db.migrate()
        self.storage = FileStorage(self._folder)
        self.settings = Settings(self.db, config, self.storage)
        if not self.db.get_setting("setup_complete"):
            self.settings.update({"folder": "llm", "setup_complete": True, "reserve_bytes": 0})
        self.space = SpaceLedger(self.db, self.storage, self.settings)
        self.provider = HeldProvider(hub)
        self.clock = Clock()
        self.gate = ProviderGate(self.clock.monotonic)
        self.options = queue_options
        self.queue = self.new_queue()
        self.settings.on_change.append(lambda _: self.queue.poke())

    def _folder(self) -> Any:
        folder = self.db.get_setting("folder")
        return None if folder is None else self.config.share / folder

    def new_queue(self) -> UnitQueue:
        options: dict[str, Any] = {
            "tick": 0.02,
            "recheck": 60.0,
            "clock": self.clock,
            "downloader": Downloader(connect_timeout=5, stall_timeout=5),
            **self.options,
        }
        return UnitQueue(
            self.db, self.storage, self.space, {"huggingface": self.provider}, self.gate, self.settings,
            **options,
        )  # fmt: skip

    def close(self) -> None:
        self.provider.release_all()
        self.queue.stop()
        self.db.close()

    # Building

    def add_model(
        self, repo: str, files: dict[str, bytes], *, priority: str = "normal"
    ) -> int:
        """Push the repo and record it as the syncer would. Queues nothing."""
        commit = self.hub.push(repo, files)
        model_id = self.db.insert(
            "INSERT INTO models (provider, repo_id, kind, priority, position, commit_sha, upstream_state, "
            "added_at) VALUES ('huggingface', ?, 'gguf', ?, "
            "(SELECT coalesce(max(position), 0) + 1 FROM models), ?, 'ok', ?)",
            (repo, priority, commit, now()),
        )
        self.listing(model_id, files)
        return model_id

    def listing(self, model_id: int, files: dict[str, bytes]) -> None:
        store_listing(self.db, model_id, [remote(p, d) for p, d in files.items()])
        self.db.execute("UPDATE files SET selected = 1 WHERE model_id = ?", (model_id,))
        refresh_model(self.db, model_id)

    def push(self, model_id: int, files: dict[str, bytes]) -> None:
        """A new commit upstream, recorded."""
        repo = self.repo(model_id)
        commit = self.hub.push(repo, files)
        self.db.execute("UPDATE models SET commit_sha = ? WHERE id = ?", (commit, model_id))
        self.listing(model_id, files)

    def repo(self, model_id: int) -> str:
        return self.db.scalar("SELECT repo_id FROM models WHERE id = ?", (model_id,))

    def request(
        self, model_id: int, paths: list[str] | None = None, *, key: str = "main",
        removes: tuple[str, ...] = (), rank: int = 0,
    ) -> UnitRequest:  # fmt: skip
        commit = self.db.scalar("SELECT commit_sha FROM models WHERE id = ?", (model_id,))
        held = self.hub.repos[self.repo(model_id)].commits[commit]
        files = tuple(remote(p, held[p]) for p in (paths if paths is not None else sorted(held)))
        return UnitRequest(model_id, key, key, commit, files, removes, rank)

    def enqueue(self, model_id: int, paths: list[str] | None = None, **options: Any) -> int:
        unit_id = self.queue.enqueue(self.request(model_id, paths, **options))
        assert unit_id is not None
        return unit_id

    # Looking

    def unit(self, unit_id: int) -> Any:
        return self.db.one("SELECT * FROM units WHERE id = ?", (unit_id,))

    def status(self, unit_id: int) -> UnitStatus:
        return UnitStatus(self.unit(unit_id)["status"])

    def reason(self, unit_id: int) -> str:
        return self.unit(unit_id)["reason_text"] or ""

    def wait(self, unit_id: int, status: UnitStatus) -> None:
        eventually(
            lambda: self.status(unit_id) is status,
            what=f"unit {unit_id} {status}, is {self.status(unit_id)} {self.reason(unit_id)}",
        )

    def resolved(self, count: int) -> list[str]:
        eventually(lambda: len(self.provider.resolved) >= count, what=f"{count} downloads started")
        return list(self.provider.resolved)

    def path(self, model_id: int, path: str) -> Any:
        return self.root / "huggingface" / self.repo(model_id) / path

    def record(self, model_id: int, path: str) -> Any:
        return self.db.one("SELECT * FROM files WHERE model_id = ? AND path = ?", (model_id, path))

    def messages(self) -> list[str]:
        return [r["message"] for r in self.db.all("SELECT message FROM activity ORDER BY id")]
