"""A second source, to prove that nothing outside providers/ assumes Hugging Face.

It answers from memory. By default it knows the recorded listings.
"""

from __future__ import annotations

import hashlib
import re
import threading

from lllmm.domain import (
    DownloadTarget,
    FileGone,
    FileHash,
    HashAlgo,
    InvalidRef,
    RemoteFile,
    RepoGated,
    RepoInfo,
    RepoNotFound,
)
from tests.support import listings


class DummyProvider:
    def __init__(self, name: str = "dummy", *, recorded: bool = False) -> None:
        self.name = name
        self.repos: dict[str, tuple[RepoInfo, dict[str, RemoteFile]]] = {}
        self.renames: dict[str, str] = {}
        self.errors: list[Exception] = []
        """Raised one per call, before anything else."""
        self.calls: list[str] = []
        self._lock = threading.Lock()
        if recorded:
            for repo_id in listings.REPOS:
                raw = listings.raw(repo_id)
                bases = tuple(
                    dict.fromkeys(
                        t.rsplit(":", 1)[-1] for t in raw["tags"] if t.startswith("base_model:")
                    )
                )
                info = RepoInfo(repo_id, raw["_id"], raw["sha"], bool(raw["gated"]), bases)
                self.repos[repo_id] = (info, {f.path: f for f in listings.files(repo_id)})

    def put(
        self, repo_id: str, files: dict[str, bytes], *, upstream_id: str | None = None, gated: bool = False
    ) -> RepoInfo:
        """Create a repo or push a new commit to it."""
        entries = {
            path: RemoteFile(
                path, len(data), FileHash(HashAlgo.SHA256, hashlib.sha256(data).hexdigest())
            )
            for path, data in files.items()
        }
        commit = hashlib.sha1(repr(sorted((p, f.hash.value) for p, f in entries.items())).encode()).hexdigest()
        if upstream_id is None:
            known = self.repos.get(repo_id)
            upstream_id = known[0].upstream_id if known else f"id-{repo_id}"
        info = RepoInfo(repo_id, upstream_id, commit, gated)
        self.repos[repo_id] = (info, entries)
        return info

    def _called(self, call: str) -> None:
        with self._lock:
            self.calls.append(call)
            if self.errors:
                raise self.errors.pop(0)

    def parse_ref(self, text: str) -> str:
        ref = text.strip().removeprefix(f"{self.name}://")
        if not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", ref):
            raise InvalidRef(f"Not a {self.name} repo: {text}")
        return ref

    def repo_url(self, repo_id: str) -> str:
        return f"https://{self.name}.test/{repo_id}"

    def get_repo(self, repo_id: str) -> RepoInfo:
        self._called(f"get_repo {repo_id}")
        repo_id = self.renames.get(repo_id, repo_id)
        if repo_id not in self.repos:
            raise RepoNotFound("Not found, private or misspelled.")
        return self.repos[repo_id][0]

    def list_files(self, repo_id: str, commit: str) -> list[RemoteFile]:
        self._called(f"list_files {repo_id}")
        if repo_id not in self.repos:
            raise RepoNotFound("Not found, private or misspelled.")
        return list(self.repos[repo_id][1].values())

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        self._called(f"resolve_download {repo_id} {path}")
        if repo_id not in self.repos:
            raise RepoNotFound("Not found, private or misspelled.")
        info, files = self.repos[repo_id]
        if info.gated:
            raise RepoGated("Gated: needs a token.")
        if path not in files or info.commit != commit:
            raise FileGone(f"{path} is gone.")
        # Nothing listens on port 9, so a started queue fails at once and never leaves this machine.
        return DownloadTarget(f"http://127.0.0.1:9/{repo_id}/{commit}/{path}")
