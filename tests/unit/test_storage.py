from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path

import pytest

from lllmm.core import storage as module
from lllmm.core.storage import MARKER, PARTS, FileStorage, sync_folder
from lllmm.domain import Conflict, FileHash, HashAlgo, InvalidInput, StorageNotReady

REPO = "owner/repo"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    return folder


@pytest.fixture
def storage(root: Path) -> FileStorage:
    storage = FileStorage(lambda: root)
    storage.prepare(root)
    return storage


def write(storage: FileStorage, path: str, data: bytes = b"data", repo: str = REPO) -> Path:
    full = storage.file_path("huggingface", repo, path)
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(data)
    return full


def test_no_folder_chosen() -> None:
    storage = FileStorage(lambda: None)
    assert storage.state().problem is not None and storage.state().problem.code == "no_folder"
    with pytest.raises(StorageNotReady):
        storage.require()


def test_unmounted_share_is_noticed(storage: FileStorage, root: Path) -> None:
    assert storage.state().ready
    (root / MARKER).unlink()
    problem = storage.state().problem
    assert problem is not None and problem.code == "folder_not_mounted"
    with pytest.raises(StorageNotReady):
        storage.file_path("huggingface", REPO, "a")
    (root / MARKER).mkdir()
    assert not storage.state().ready


def test_unreadable_marker_counts_as_not_mounted(storage: FileStorage, monkeypatch: pytest.MonkeyPatch) -> None:
    def stale(*_: object, **__: object) -> None:
        raise OSError(errno.ESTALE, "stale")

    monkeypatch.setattr(Path, "stat", stale)
    assert not storage.state().ready


@pytest.mark.skipif(os.getuid() == 0, reason="root can write anywhere")
def test_prepare_refuses_read_only_folder_as_user(tmp_path: Path) -> None:
    folder = tmp_path / "ro"
    folder.mkdir(mode=0o500)
    with pytest.raises(InvalidInput, match="PUID"):
        FileStorage(lambda: folder).prepare(folder)


def test_prepare_reports_both_ids_when_not_writable(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: object) -> None:
        raise PermissionError(errno.EACCES, "no")

    monkeypatch.setattr(Path, "write_bytes", refused)
    with pytest.raises(InvalidInput) as error:
        FileStorage(lambda: root).prepare(root)
    owner = root.stat()
    assert f"runs as user {os.getuid()}, group {os.getgid()}" in error.value.message
    assert f"PUID={owner.st_uid} and PGID={owner.st_gid}" in error.value.message


def test_prepare_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(InvalidInput, match="exists"):
        FileStorage(lambda: None).prepare(tmp_path / "nope")


@pytest.mark.parametrize(
    "path",
    [
        "", "/etc/passwd", "..", "../x", "a/../../x", "a/..", ".", "./a", "a//b", "a/", "a\0b", "a\nb",
        "a\\..\\b", "evil\u202egnp.exe", "zero\u200bwidth", "bad\udcff", "@eaDir/x", "a/#recycle",
        ".lllmm-tmp/1", ".lllmm-root", "x" * 256, "é" * 128, "a/" * 2100 + "b",
    ],
)  # fmt: skip
def test_refuses_dangerous_paths(storage: FileStorage, path: str) -> None:
    with pytest.raises(InvalidInput):
        storage.file_path("huggingface", REPO, path)
    with pytest.raises(InvalidInput):
        storage.delete("huggingface", REPO, [path])


@pytest.mark.parametrize(
    ("provider", "repo"),
    [
        ("huggingface", "repo"), ("huggingface", "a/b/c"), ("huggingface", "../b"), ("huggingface", "a/.."),
        ("huggingface", "/a"), ("huggingface", ".a/b"), ("huggingface", "@eaDir/b"), ("..", "a/b"),
        ("", "a/b"), ("huggingface", "a/" + "b" * 300),
    ],
)  # fmt: skip
def test_refuses_repo_ids_that_are_not_owner_and_repo(storage: FileStorage, provider: str, repo: str) -> None:
    with pytest.raises(InvalidInput):
        storage.file_path(provider, repo, "a")


def test_ordinary_names_are_allowed(storage: FileStorage, root: Path) -> None:
    for path in ("model-Q4_K_M.gguf", "sub dir/Ünïcode 模型.gguf", ".gitattributes", "a..b"):
        assert storage.file_path("huggingface", REPO, path) == root / "huggingface" / REPO / path


def test_root_that_is_itself_a_link_works(tmp_path: Path, root: Path, storage: FileStorage) -> None:
    link = tmp_path / "link"
    link.symlink_to(root)
    assert FileStorage(lambda: link).file_path("huggingface", REPO, "a") == root / "huggingface" / REPO / "a"


def test_never_follows_links(tmp_path: Path, root: Path, storage: FileStorage) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"keep")
    write(storage, "real")
    folder = root / "huggingface" / REPO
    (folder / "dir").symlink_to(outside)
    (folder / "leaf").symlink_to(outside / "secret")
    (folder / "inside").symlink_to(folder / "real")
    for path in ("dir/secret", "leaf", "inside"):
        with pytest.raises(InvalidInput, match="symbolic link"):
            storage.stat("huggingface", REPO, path)
    with pytest.raises(InvalidInput):
        storage.delete("huggingface", REPO, ["real", "dir/secret"])
    assert (folder / "real").exists(), "one bad path deletes nothing"
    assert storage.delete("huggingface", REPO, ["leaf"]) == 0
    assert (folder / "leaf").is_symlink() and (outside / "secret").read_bytes() == b"keep"
    assert [f.path for f in storage.list_local("huggingface", REPO)] == ["real"]
    (root / "huggingface/other").symlink_to(outside)
    with pytest.raises(InvalidInput):
        storage.list_local("huggingface", "other/repo")
    assert ("huggingface", "other/repo") not in storage.list_repos()


def test_linked_parts_folder_is_refused(tmp_path: Path, root: Path, storage: FileStorage) -> None:
    (tmp_path / "elsewhere/1").mkdir(parents=True)
    (root / PARTS).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(InvalidInput):
        storage.part_path(1, "a")
    with pytest.raises(InvalidInput):
        storage.discard_parts(1)
    assert (tmp_path / "elsewhere/1").exists()


def test_parts(storage: FileStorage, root: Path) -> None:
    assert storage.part_units() == []
    part = storage.part_path(7, "a/b.gguf")
    assert part.parent == root / PARTS / "7" and part != storage.part_path(7, "a/c.gguf")
    assert storage.backup_path(7, "a/b.gguf").name == part.name + ".old"
    assert storage.part_size(7, "a/b.gguf") == 0
    part.parent.mkdir(parents=True)
    part.write_bytes(b"123")
    (root / PARTS / "not-a-number").mkdir()
    assert storage.part_size(7, "a/b.gguf") == 3 and storage.part_units() == [7]
    storage.discard_parts(7)
    storage.discard_parts(8)
    assert storage.part_units() == []


def test_stat_and_exists(storage: FileStorage) -> None:
    write(storage, "d/file", b"12345")
    found = storage.stat("huggingface", REPO, "d/file")
    assert found is not None and (found.path, found.size) == ("d/file", 5)
    assert storage.stat("huggingface", REPO, "d") is None and storage.exists("huggingface", REPO, "d")
    assert storage.stat("huggingface", REPO, "d/file/below") is None
    assert not storage.exists("huggingface", REPO, "nothing/here")


@pytest.mark.parametrize("size", [0, 5, module.CHUNK * 2 + 17])
def test_hashes(storage: FileStorage, tmp_path: Path, size: int) -> None:
    data = os.urandom(size)
    path = tmp_path / "f"
    path.write_bytes(data)
    assert storage.hash_file(path, HashAlgo.SHA256).value == hashlib.sha256(data).hexdigest()
    git = hashlib.sha1(b"blob %d\0" % size + data).hexdigest()
    assert storage.hash_file(path, HashAlgo.GIT_SHA1) == FileHash(HashAlgo.GIT_SHA1, git)


def test_hashing_can_be_cancelled_between_chunks(storage: FileStorage, tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(bytes(module.CHUNK * 3))
    asked: list[int] = []

    def cancel_on_second() -> bool:
        asked.append(1)
        return len(asked) > 1

    with pytest.raises(InterruptedError):
        storage.hash_file(path, HashAlgo.SHA256, cancel_on_second)
    assert len(asked) == 2


def test_listing_skips_our_files_and_system_folders(storage: FileStorage, root: Path) -> None:
    write(storage, "b/model.gguf")
    write(storage, "a.txt")
    folder = root / "huggingface" / REPO
    for extra in ("@eaDir/x", "b/@eaDir/model.gguf@stream", "#recycle/old", ".lllmm-probe-1"):
        (folder / extra).parent.mkdir(parents=True, exist_ok=True)
        (folder / extra).write_bytes(b"x")
    (folder / os.fsdecode(b"bad\xff")).write_bytes(b"x")
    assert [f.path for f in storage.list_local("huggingface", REPO)] == ["a.txt", "b/model.gguf"]
    assert storage.list_local("huggingface", "no/where") == []
    for extra in ("huggingface/@eaDir/x", "huggingface/owner/#recycle", "#recycle/a/b", "@eaDir/a/b"):
        (root / extra).mkdir(parents=True, exist_ok=True)
    (root / "huggingface/owner/stray-file").write_bytes(b"x")
    assert storage.list_repos() == [("huggingface", REPO)]


def test_delete_frees_and_prunes_up_to_the_provider(storage: FileStorage, root: Path) -> None:
    write(storage, "deep/er/file", b"123")
    write(storage, "top", b"45")
    (root / "huggingface" / REPO / "deep/er/@eaDir").mkdir()
    (root / "huggingface" / REPO / "deep/er/@eaDir/thumb").write_bytes(b"x")
    assert storage.delete("huggingface", REPO, ["deep/er/file", "deep/er/file", "never/was"]) == 3
    assert not (root / "huggingface" / REPO / "deep").exists()
    assert storage.delete("huggingface", REPO, ["top"]) == 2
    assert (root / "huggingface").is_dir() and not (root / "huggingface/owner").exists()


def test_delete_keeps_folders_it_cannot_remove(storage: FileStorage, monkeypatch: pytest.MonkeyPatch) -> None:
    full = write(storage, "d/file")

    def busy(*_: object) -> None:
        raise OSError(errno.EBUSY, "busy")

    monkeypatch.setattr(Path, "rmdir", busy)
    assert storage.delete("huggingface", REPO, ["d/file"]) == 4
    assert full.parent.is_dir()


def test_case_insensitive_file_system_gives_a_clear_error(
    storage: FileStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(storage, "Model.gguf")
    real = module._lstat  # pyright: ignore[reportPrivateUsage]

    def ignoring_case(path: Path) -> os.stat_result | None:
        if path.parent.is_dir():
            for name in os.listdir(path.parent):
                if name.casefold() == path.name.casefold():
                    return real(path.parent / name)
        return real(path)

    assert storage.case_sensitive()
    monkeypatch.setattr(module, "_lstat", ignoring_case)
    assert not storage.case_sensitive()
    with pytest.raises(Conflict, match="capital"):
        storage.file_path("huggingface", REPO, "model.gguf")


def test_name_too_long_for_the_file_system(storage: FileStorage, monkeypatch: pytest.MonkeyPatch) -> None:
    def too_long(*_: object) -> None:
        raise OSError(errno.ENAMETOOLONG, "long")

    monkeypatch.setattr(Path, "lstat", too_long)
    with pytest.raises(InvalidInput, match="too long"):
        storage.file_path("huggingface", REPO, "a")

    def broken(*_: object) -> None:
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(Path, "lstat", broken)
    with pytest.raises(OSError):
        storage.file_path("huggingface", REPO, "a")


def test_place_unplace_and_keep_old(storage: FileStorage, root: Path) -> None:
    old = write(storage, "sub/file", b"old")
    backup = storage.backup_path(1, "sub/file")
    storage.keep_old("huggingface", REPO, "sub/file", backup)
    assert old.read_bytes() == b"old" and backup.read_bytes() == b"old"
    part = storage.part_path(1, "sub/file")
    part.write_bytes(b"new")
    storage.place(part, "huggingface", REPO, "sub/file")
    assert old.read_bytes() == b"new" and backup.read_bytes() == b"old" and not part.exists()
    storage.unplace("huggingface", REPO, "sub/file", part)
    assert part.read_bytes() == b"new" and not (root / "huggingface/owner").exists()


def test_keep_old_moves_where_hard_links_are_not_possible(
    storage: FileStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = write(storage, "file", b"old")

    def no_links(*_: object) -> None:
        raise OSError(errno.EPERM, "no links")

    monkeypatch.setattr(os, "link", no_links)
    backup = storage.backup_path(1, "file")
    storage.keep_old("huggingface", REPO, "file", backup)
    assert not old.exists() and backup.read_bytes() == b"old"

    def failing(*_: object) -> None:
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(os, "link", failing)
    write(storage, "other")
    with pytest.raises(OSError):
        storage.keep_old("huggingface", REPO, "other", storage.backup_path(1, "other"))


def test_place_refuses_a_file_or_folder_in_the_way(storage: FileStorage) -> None:
    write(storage, "a")
    write(storage, "folder/inside")
    part = storage.part_path(1, "x")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x")
    with pytest.raises(Conflict, match="folder a is needed"):
        storage.place(part, "huggingface", REPO, "a/b")
    with pytest.raises(Conflict, match="folder is where"):
        storage.place(part, "huggingface", REPO, "folder")
    assert part.exists()


def test_rename_repo(storage: FileStorage, root: Path) -> None:
    write(storage, "file")
    storage.rename_repo("huggingface", REPO, "new-owner/new-repo")
    assert (root / "huggingface/new-owner/new-repo/file").exists()
    assert not (root / "huggingface/owner").exists()
    storage.rename_repo("huggingface", REPO, "third/repo")
    storage.rename_repo("huggingface", "new-owner/new-repo", "new-owner/new-repo")
    assert not (root / "huggingface/third").exists()
    write(storage, "file", repo="other/repo")
    with pytest.raises(Conflict):
        storage.rename_repo("huggingface", "other/repo", "new-owner/new-repo")
    storage.rename_repo("huggingface", "other/repo", "Other/repo")
    assert ("huggingface", "Other/repo") in storage.list_repos()
    with pytest.raises(InvalidInput):
        storage.rename_repo("huggingface", "Other/repo", "../escape")


def test_disk_and_pinned(storage: FileStorage, root: Path, tmp_path: Path) -> None:
    free, total = storage.disk()
    assert 0 < free <= total
    current = [root]
    moving = FileStorage(lambda: current[0])
    pinned = moving.pinned(root)
    current[0] = tmp_path / "gone"
    assert pinned.state().ready and not moving.state().ready


def test_sync_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_folder(tmp_path / "missing")

    def fail_with(code: int) -> None:
        def fsync(_: int) -> None:
            raise OSError(code, "x")

        monkeypatch.setattr(os, "fsync", fsync)

    fail_with(errno.EINVAL)
    sync_folder(tmp_path)
    fail_with(errno.EIO)
    with pytest.raises(OSError):
        sync_folder(tmp_path)
