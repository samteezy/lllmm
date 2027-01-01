"""The model folder: paths, hashing, deleting. The only module that touches it."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

from lllmm.domain import Conflict, FileHash, HashAlgo, InvalidInput, Reason, StorageNotReady
from lllmm.interfaces import Cancelled, LocalFile, StorageState

MARKER = ".lllmm-root"
PARTS = ".lllmm-tmp"
CHUNK = 4 * 1024 * 1024


class FileStorage:
    def __init__(self, root: Callable[[], Path | None]) -> None:
        self._root = root

    def state(self) -> StorageState:
        root = self._root()
        if root is None:
            return StorageState(False, None, Reason("no_folder", "Choose a folder in Settings."))
        if not (root / MARKER).is_file():
            return StorageState(
                False,
                root,
                Reason("folder_not_mounted", "The model folder is not mounted. Nothing is synced or downloaded."),
            )
        return StorageState(True, root)

    def require(self) -> Path:
        state = self.state()
        if state.problem is not None or state.root is None:
            raise StorageNotReady(state.problem.text if state.problem else "No folder.")
        return state.root

    def prepare(self, root: Path) -> None:
        try:
            (root / MARKER).touch()
        except OSError as error:
            raise InvalidInput(f"Cannot write to this folder as user {os.getuid()}:{os.getgid()}.") from error

    def file_path(self, provider: str, repo_id: str, path: str) -> Path:
        base = (self.require() / provider / repo_id).resolve()
        full = (base / path).resolve()
        if full == base or not full.is_relative_to(base):
            raise InvalidInput("The path is outside the model's folder.")
        return full

    def part_path(self, unit_id: int, path: str) -> Path:
        name = hashlib.sha256(path.encode()).hexdigest()
        return self.require() / PARTS / str(unit_id) / name

    def discard_parts(self, unit_id: int) -> None:
        shutil.rmtree(self.require() / PARTS / str(unit_id), ignore_errors=True)

    def stat(self, provider: str, repo_id: str, path: str) -> LocalFile | None:
        full = self.file_path(provider, repo_id, path)
        if not full.is_file():
            return None
        info = full.stat()
        return LocalFile(path, info.st_size, info.st_mtime_ns)

    def hash_file(self, path: Path, algo: HashAlgo, cancelled: Cancelled | None = None) -> FileHash:
        digest = hashlib.sha256() if algo is HashAlgo.SHA256 else hashlib.sha1(usedforsecurity=False)
        if algo is HashAlgo.GIT_SHA1:
            digest.update(b"blob %d\0" % path.stat().st_size)
        with path.open("rb") as file:
            while chunk := file.read(CHUNK):
                if cancelled is not None and cancelled():
                    raise InterruptedError
                digest.update(chunk)
        return FileHash(algo, digest.hexdigest())

    def list_local(self, provider: str, repo_id: str) -> list[LocalFile]:
        base = self.require() / provider / repo_id
        found: list[LocalFile] = []
        for full in sorted(base.rglob("*")):
            if full.is_file():
                info = full.stat()
                found.append(LocalFile(full.relative_to(base).as_posix(), info.st_size, info.st_mtime_ns))
        return found

    def list_repos(self) -> list[tuple[str, str]]:
        root = self.require()
        return sorted(
            (p.parts[0], f"{p.parts[1]}/{p.parts[2]}")
            for p in (d.relative_to(root) for d in root.glob("[!.]*/*/*") if d.is_dir())
        )

    def delete(self, provider: str, repo_id: str, paths: Iterable[str]) -> int:
        freed = 0
        for path in paths:
            full = self.file_path(provider, repo_id, path)
            if full.is_file():
                freed += full.stat().st_size
                full.unlink()
        return freed

    def rename_repo(self, provider: str, old: str, new: str) -> None:
        root = self.require() / provider
        if (root / new).exists():
            raise Conflict(f"There already is a folder {new}.")
        if (root / old).exists():
            (root / new).parent.mkdir(parents=True, exist_ok=True)
            (root / old).rename(root / new)

    def disk(self) -> tuple[int, int]:
        usage = shutil.disk_usage(self.require())
        return usage.free, usage.total
