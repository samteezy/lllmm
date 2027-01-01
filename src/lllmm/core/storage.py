"""The model folder: paths, hashing, moving and deleting. The only module that decides what is safe.

Nothing here follows a symbolic link below the root. A link could lead anywhere on the host, and
this code deletes and replaces files.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import stat
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path

from lllmm.domain import Conflict, FileHash, HashAlgo, InvalidInput, Reason, StorageNotReady
from lllmm.interfaces import Cancelled, LocalFile, StorageState

MARKER = ".lllmm-root"
PARTS = ".lllmm-tmp"
CHUNK = 1024 * 1024
MAX_NAME = 255
MAX_PATH = 4000
_OURS = ".lllmm"
# Index, recycle bin and temporary folders that some NAS systems add by themselves.
_SYSTEM = frozenset({"@eaDir", "#recycle", "@tmp"})
_PROVIDER = re.compile(r"[a-z0-9]+")
_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
# Control, formatting (includes direction overrides), surrogate and line separator characters.
_ODD = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def new_digest(algo: HashAlgo, size: int) -> hashlib._Hash:  # pyright: ignore[reportPrivateUsage]
    """A digest ready for the content of a file of this size."""
    if algo is HashAlgo.SHA256:
        return hashlib.sha256()
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(b"blob %d\0" % size)
    return digest


def sync_folder(folder: Path) -> None:
    """Make renames and new files in a folder survive a power cut."""
    try:
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError as error:
        # Some network file systems cannot sync a folder. Anything else is a real failure.
        if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise
    finally:
        os.close(handle)


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as error:
        if error.errno == errno.ENAMETOOLONG:
            raise InvalidInput("A file name is too long for this folder's file system.") from error
        raise


def _parts_of(path: str) -> list[str]:
    """The path's components, or InvalidInput if the path is not a plain relative path."""
    if not path or len(path.encode("utf-8", "replace")) > MAX_PATH:
        raise InvalidInput("The file path is empty or too long.")
    if "\\" in path or any(unicodedata.category(c) in _ODD for c in path):
        raise InvalidInput("The file path holds characters that are not allowed.")
    parts = path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise InvalidInput("The path is outside the model's folder.")
        if len(part.encode()) > MAX_NAME:
            raise InvalidInput("A file name is too long. Names can be up to 255 bytes.")
        if part in _SYSTEM or part.startswith(_OURS):
            raise InvalidInput(f"The name {part} is reserved and cannot be mirrored.")
    return parts


def name_problem(path: str) -> str | None:
    """Why a file with this path cannot be stored, if it cannot."""
    try:
        _parts_of(path)
    except InvalidInput as error:
        return error.message
    return None


def _repo_parts(provider: str, repo_id: str) -> list[str]:
    parts = repo_id.split("/")
    if not _PROVIDER.fullmatch(provider) or len(parts) != 2 or not all(map(_NAME.fullmatch, parts)):
        raise InvalidInput("Not a valid model folder name.")
    if any(len(p) > MAX_NAME for p in parts):
        raise InvalidInput("The repo name is too long.")
    return [provider, *parts]


class FileStorage:
    def __init__(self, root: Callable[[], Path | None]) -> None:
        self._root = root

    def pinned(self, root: Path) -> FileStorage:
        """A view that stays on one folder, so a settings change cannot redirect work half way."""
        return FileStorage(lambda: root)

    def state(self) -> StorageState:
        root = self._root()
        if root is None:
            return StorageState(False, None, Reason("no_folder", "Choose a folder in Settings."))
        try:
            mounted = stat.S_ISREG((root / MARKER).stat().st_mode)
        except OSError:
            mounted = False
        if not mounted:
            text = "The model folder is not mounted. Nothing is synced or downloaded."
            return StorageState(False, root, Reason("folder_not_mounted", text))
        return StorageState(True, root)

    def require(self) -> Path:
        state = self.state()
        if state.problem is not None or state.root is None:
            raise StorageNotReady(state.problem.text if state.problem else "No folder is chosen.")
        return state.root

    def prepare(self, root: Path) -> None:
        probe = root / f"{_OURS}-probe-{os.getpid()}"
        try:
            # The marker may already be there from another user, so writing is tested separately.
            probe.write_bytes(b"")
            probe.unlink()
            (root / MARKER).touch()
        except OSError as error:
            try:
                owner = root.stat()
                needed = (
                    f" The folder belongs to user {owner.st_uid}, group {owner.st_gid}."
                    f" Set PUID={owner.st_uid} and PGID={owner.st_gid}, or give user {os.getuid()}"
                    " permission to write."
                )
            except OSError:
                needed = " Check that the folder exists and is writable."
            raise InvalidInput(
                f"Cannot write to this folder. LLLMM runs as user {os.getuid()}, group {os.getgid()}.{needed}"
            ) from error
        sync_folder(root)

    # Paths

    def _walk(self, parts: list[str], *, exact_case: bool = True, leaf_link: bool = False) -> Path:
        """Join parts to the root, refusing links on the way. Missing parts are fine."""
        current = self.require().resolve()
        exists = True
        for index, part in enumerate(parts):
            parent, current = current, current / part
            if not exists:
                continue
            info = _lstat(current)
            if info is None:
                exists = False
                continue
            if stat.S_ISLNK(info.st_mode) and not (leaf_link and index == len(parts) - 1):
                raise InvalidInput(f"A symbolic link is in the way at {part}. LLLMM does not follow links.")
            # A file system that ignores capitals finds "a" when asked for "A".
            if exact_case and part not in os.listdir(parent):
                raise Conflict(
                    f"This folder's file system treats capital and small letters as the same, "
                    f"and another name already uses {part}."
                )
        return current

    def file_path(self, provider: str, repo_id: str, path: str) -> Path:
        return self._walk([*_repo_parts(provider, repo_id), *_parts_of(path)])

    def part_path(self, unit_id: int, path: str) -> Path:
        name = hashlib.sha256(path.encode("utf-8", "surrogatepass")).hexdigest()
        return self._walk([PARTS, str(unit_id)], exact_case=False) / name

    def backup_path(self, unit_id: int, path: str) -> Path:
        """Where the old version of a file waits while its unit is being swapped in."""
        part = self.part_path(unit_id, path)
        return part.with_name(part.name + ".old")

    def part_size(self, unit_id: int, path: str) -> int:
        info = _lstat(self.part_path(unit_id, path))
        return info.st_size if info is not None and stat.S_ISREG(info.st_mode) else 0

    def part_units(self) -> list[int]:
        """Unit IDs that have a folder of partial files."""
        folder = self._walk([PARTS], exact_case=False)
        try:
            return sorted(int(name) for name in os.listdir(folder) if name.isascii() and name.isdigit())
        except FileNotFoundError:
            return []

    def discard_parts(self, unit_id: int) -> None:
        shutil.rmtree(self._walk([PARTS, str(unit_id)], exact_case=False), ignore_errors=True)

    # Reading

    def stat(self, provider: str, repo_id: str, path: str) -> LocalFile | None:
        info = _lstat(self.file_path(provider, repo_id, path))
        if info is None or not stat.S_ISREG(info.st_mode):
            return None
        return LocalFile(path, info.st_size, info.st_mtime_ns)

    def read(self, provider: str, repo_id: str, path: str, limit: int) -> bytes | None:
        if self.stat(provider, repo_id, path) is None:
            return None
        try:
            handle = os.open(self.file_path(provider, repo_id, path), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(handle, "rb") as file:
            return file.read(limit)

    def exists(self, provider: str, repo_id: str, path: str) -> bool:
        """Whether anything at all, file or folder, is at this path."""
        return _lstat(self.file_path(provider, repo_id, path)) is not None

    def hash_file(self, path: Path, algo: HashAlgo, cancelled: Cancelled | None = None) -> FileHash:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
            digest = new_digest(algo, os.fstat(file.fileno()).st_size)
            while True:
                if cancelled is not None and cancelled():
                    raise InterruptedError
                chunk = file.read(CHUNK)
                if not chunk:
                    return FileHash(algo, digest.hexdigest())
                digest.update(chunk)

    def list_local(self, provider: str, repo_id: str) -> list[LocalFile]:
        base = self._walk(_repo_parts(provider, repo_id))
        found: list[LocalFile] = []
        waiting = [(base, "")]
        while waiting:
            folder, prefix = waiting.pop()
            for entry in self._entries(folder):
                if entry.name in _SYSTEM or entry.name.startswith(_OURS):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    waiting.append((Path(entry.path), f"{prefix}{entry.name}/"))
                elif entry.is_file(follow_symlinks=False):
                    info = entry.stat(follow_symlinks=False)
                    found.append(LocalFile(prefix + entry.name, info.st_size, info.st_mtime_ns))
        return sorted(found, key=lambda f: f.path)

    @staticmethod
    def _entries(folder: Path) -> list[os.DirEntry[str]]:
        try:
            with os.scandir(folder) as entries:
                # Names that are not valid UTF-8 cannot be stored or shown, so they are not ours.
                return [e for e in entries if e.name.encode("utf-8", "ignore") == os.fsencode(e.name)]
        except (FileNotFoundError, NotADirectoryError):
            return []

    def list_repos(self) -> list[tuple[str, str]]:
        root = self.require()

        def folders(parent: Path, pattern: re.Pattern[str]) -> list[str]:
            return [
                e.name
                for e in self._entries(parent)
                if pattern.fullmatch(e.name) and e.is_dir(follow_symlinks=False)
            ]

        return sorted(
            (provider, f"{owner}/{repo}")
            for provider in folders(root, _PROVIDER)
            for owner in folders(root / provider, _NAME)
            for repo in folders(root / provider / owner, _NAME)
        )

    def disk(self) -> tuple[int, int]:
        usage = shutil.disk_usage(self.require())
        return usage.free, usage.total

    def case_sensitive(self) -> bool:
        root = self.require()
        return _lstat(root / MARKER.upper()) is None

    # Changing

    def delete(self, provider: str, repo_id: str, paths: Iterable[str]) -> int:
        repo = _repo_parts(provider, repo_id)
        # Check every path before touching any, so one bad path deletes nothing.
        targets = [
            self._walk([*repo, *_parts_of(path)], leaf_link=True) for path in dict.fromkeys(paths)
        ]
        stop = self.require().resolve() / provider
        freed = 0
        for full in targets:
            info = _lstat(full)
            if info is not None and stat.S_ISREG(info.st_mode):
                full.unlink()
                freed += info.st_size
            self._prune(full.parent, stop)
        return freed

    @staticmethod
    def _prune(folder: Path, stop: Path) -> None:
        """Remove empty folders, upwards, but never the provider folder."""
        while folder != stop and folder.is_relative_to(stop):
            try:
                names = os.listdir(folder)
                # A NAS's index folder alone does not count as content.
                if names == ["@eaDir"]:
                    shutil.rmtree(folder / "@eaDir")
                elif names:
                    return
                folder.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                return
            folder = folder.parent

    def _make_folders(self, folder: Path) -> None:
        missing: list[Path] = []
        while not folder.is_dir():
            missing.append(folder)
            folder = folder.parent
        for new in reversed(missing):
            try:
                new.mkdir(exist_ok=True)
            except (FileExistsError, NotADirectoryError) as error:
                raise Conflict(f"A file is where the folder {new.name} is needed.") from error
            sync_folder(new.parent)

    def keep_old(self, provider: str, repo_id: str, path: str, backup: Path) -> None:
        """Keep the current file at backup. It stays at its own path if the file system allows."""
        full = self.file_path(provider, repo_id, path)
        self._make_folders(backup.parent)
        try:
            os.link(full, backup)
        except OSError as error:
            if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EMLINK, errno.EXDEV):
                raise
            os.rename(full, backup)
        sync_folder(backup.parent)

    def place(self, source: Path, provider: str, repo_id: str, path: str) -> None:
        """Move a verified or saved file to its place, replacing what is there in one step."""
        target = self.file_path(provider, repo_id, path)
        self._make_folders(target.parent)
        with source.open("rb") as file:
            os.fsync(file.fileno())
        try:
            os.replace(source, target)
        except IsADirectoryError as error:
            raise Conflict(f"A folder is where the file {path} should go.") from error
        sync_folder(target.parent)

    def unplace(self, provider: str, repo_id: str, path: str, part: Path) -> None:
        """Take a newly placed file out again, back to where partial files are kept."""
        full = self.file_path(provider, repo_id, path)
        self._make_folders(part.parent)
        os.replace(full, part)
        sync_folder(part.parent)
        self._prune(full.parent, self.require().resolve() / provider)

    def rename_repo(self, provider: str, old: str, new: str) -> None:
        source = self._walk(_repo_parts(provider, old))
        # Exact case is not asked for here: a rename may change only the capitals.
        target = self._walk(_repo_parts(provider, new), exact_case=False)
        if old == new or _lstat(source) is None:
            return
        if _lstat(target) is not None and not os.path.samefile(source, target):
            raise Conflict(f"There already is a folder {new}.")
        self._make_folders(target.parent)
        os.rename(source, target)
        sync_folder(target.parent)
        sync_folder(source.parent)
        self._prune(source.parent, self.require().resolve() / provider)
