"""What the file server offers: the files that were verified and have not changed since.

A repo's version here is named after exactly those files. Hugging Face's own commit ID would be
wrong: the mirror often holds only some files of a commit, and clients remember the file list they
once saw for a commit ID.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, BinaryIO

from lllmm.core.gate import hold_reason
from lllmm.db import Database
from lllmm.domain import HashAlgo, LllmmError, NotFound
from lllmm.interfaces import Storage

PROVIDER = "huggingface"
MAIN = "main"
REMEMBERED = 200
"""Versions kept in memory, so that a client is not cut off when a repo gains a file meanwhile."""


class NotServed(NotFound):
    """`code` is what Hugging Face calls it, which its clients understand."""


class NotNow(LllmmError):
    code = "not_available"
    http_status = 503


@dataclass(frozen=True, slots=True)
class Entry:
    path: str
    size: int
    algo: HashAlgo
    digest: str
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class Repo:
    model_id: int
    repo_id: str
    upstream_id: str
    changed_at: str | None
    base_models: tuple[str, ...]
    commit: str
    files: dict[str, Entry]


def _commit(upstream_id: str, files: dict[str, Entry]) -> str:
    lines = [f"{f.path}\0{f.size}\0{f.algo}\0{f.digest}" for f in files.values()]
    return hashlib.sha1("\n".join([upstream_id, *lines]).encode(), usedforsecurity=False).hexdigest()


class Catalog:
    def __init__(self, db: Database, storage: Storage) -> None:
        self._db = db
        self._storage = storage
        self._lock = threading.Lock()
        self._seen: OrderedDict[tuple[int, str], dict[str, Entry]] = OrderedDict()

    def repo(self, repo_id: str, revision: str = MAIN) -> Repo:
        """The repo at `main`, or at a version this server named before."""
        held = hold_reason(self._db, self._storage)
        if held is not None:
            raise NotNow(held.text)
        model = self._db.one(
            "SELECT * FROM models WHERE provider = ? AND repo_id = ?", (PROVIDER, repo_id)
        )
        if model is None:
            raise NotServed("This repo is not mirrored here.", code="RepoNotFound")
        files = self._files(model["id"])
        upstream_id = str(model["upstream_id"])
        commit = _commit(upstream_id, files)
        self._remember((model["id"], commit), files)
        if revision not in (MAIN, commit):
            with self._lock:
                older = self._seen.get((model["id"], revision))
            if older is None:
                raise NotServed("Only the main revision is served here.", code="RevisionNotFound")
            files, commit = older, revision
        return Repo(
            model["id"], model["repo_id"], upstream_id, model["last_changed_at"],
            tuple(json.loads(model["base_models"])), commit, files,
        )  # fmt: skip

    def _files(self, model_id: int) -> dict[str, Entry]:
        # The algorithm is something else for a file the user kept although it differs.
        rows: list[Any] = self._db.all(
            "SELECT path, local_size, local_hash_algo, local_hash, local_mtime_ns FROM files "
            "WHERE model_id = ? AND local_state = 'present' AND local_hash != '' "
            "AND local_size IS NOT NULL AND local_mtime_ns IS NOT NULL "
            "AND local_hash_algo IN (?, ?) ORDER BY path",
            (model_id, HashAlgo.SHA256, HashAlgo.GIT_SHA1),
        )
        return {
            r["path"]: Entry(
                r["path"], r["local_size"], HashAlgo(r["local_hash_algo"]), r["local_hash"], r["local_mtime_ns"]
            )
            for r in rows
        }

    def _remember(self, key: tuple[int, str], files: dict[str, Entry]) -> None:
        with self._lock:
            self._seen[key] = files
            self._seen.move_to_end(key)
            while len(self._seen) > REMEMBERED:
                self._seen.popitem(last=False)

    def open(self, repo: Repo, path: str) -> tuple[Entry, BinaryIO]:
        """The file, if what is on disk is still what was verified. It stays readable if a new
        version replaces it, because that is a new file."""
        wanted = repo.files.get(path)
        current = self._files(repo.model_id).get(path)
        if wanted is None or current is None or current.digest != wanted.digest:
            raise NotServed("This file is not served here.", code="EntryNotFound")
        try:
            full = self._storage.file_path(PROVIDER, repo.repo_id, path)
            file = os.fdopen(os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
        except (LllmmError, OSError) as error:
            raise NotNow("The file cannot be read now. Rescan the folder in LLLMM.") from error
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or (info.st_size, info.st_mtime_ns) != (
            current.size, current.mtime_ns
        ):  # fmt: skip
            file.close()
            raise NotNow(
                "The file is being replaced, or was changed outside LLLMM. Try again, or rescan the folder."
            )
        return current, file
