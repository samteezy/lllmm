"""The whole app against the fake Hugging Face, checking the files on disk byte for byte."""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from lllmm import dto
from lllmm.config import Config
from lllmm.container import Container, build
from lllmm.core.storage import FileStorage
from lllmm.domain import JobStatus
from lllmm.web.app import create_app
from tests.support.fakehub import FakeHub
from tests.support.waiting import eventually

TOKEN = "hf_valid"


def blob(name: str, size: int = 4000) -> bytes:
    """Content that is different for every name, large enough to be stored as a large file."""
    return (name.encode() * (size // len(name) + 1))[:size]


Q4 = blob("q4-first")
Q4_NEW = blob("q4-second", 4500)
MMPROJ = blob("mmproj")
README = b"# A model\n"
FILES = {"model-Q4_K_M.gguf": Q4, "mmproj-model-F16.gguf": MMPROJ, "README.md": README}
REPO = "acme/model"


class Mirror:
    def __init__(self, tmp_path: Path, hub: FakeHub) -> None:
        self.hub = hub
        (tmp_path / "config").mkdir()
        (tmp_path / "share/llm").mkdir(parents=True)
        self.config = Config(config_dir=tmp_path / "config", share=tmp_path / "share", hf_endpoint=hub.url)
        self.folder = tmp_path / "share/llm"
        self.app = self._start()
        self.app.settings.update(
            {"folder": "llm", "default_quants": [["Q4_K_M"]], "reserve_bytes": 0, "setup_complete": True}
        )

    def _start(self) -> Container:
        app = build(self.config)
        app.start()
        return app

    def restart(self) -> None:
        self.app.stop()
        self.app = self._start()

    def repo(self, repo_id: str = REPO) -> Path:
        return self.folder / "huggingface" / repo_id

    def disk(self, repo_id: str = REPO) -> dict[str, bytes]:
        root = self.repo(repo_id)
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def job(self, job: dto.Job, expect: JobStatus = JobStatus.DONE) -> dto.Job:
        eventually(lambda: self.app.jobs.get(job["id"])["status"] in ("done", "failed"))
        result = self.app.jobs.get(job["id"])
        assert result["status"] == expect, result["message"]
        return result

    def add(self, *refs: str, selected: list[str] | None = None, wait: bool = True) -> list[int]:
        preview = self.app.models.create_preview(list(refs))
        self.job(preview["job"])
        items: list[Any] = []
        for item in self.app.models.get_preview(preview["id"])["items"]:
            assert item["repo_id"] is not None, item["problem"]
            entry: dict[str, Any] = {"repo_id": item["repo_id"]}
            if selected is not None:
                entry["selected"] = selected
            items.append(entry)
        added = self.app.models.add({"preview_id": preview["id"], "items": items})
        if wait:
            self.settle()
        return [m["id"] for m in added["items"]]

    def sync(self, ids: list[int] | None = None) -> None:
        self.job(self.app.models.start_sync(ids))
        self.settle()

    def settle(self) -> None:
        """Wait until nothing is being planned or downloaded."""

        def idle() -> bool:
            busy = self.app.db.scalar(
                "SELECT count(*) FROM units WHERE status IN ('queued', 'downloading', 'swapping')"
            )
            return not busy and self.app.syncer.idle()

        eventually(idle, what="the queue to empty")
        failed = self.app.db.all("SELECT reason_text FROM units WHERE status = 'failed'")
        assert not failed, [r["reason_text"] for r in failed]

    def model(self, model_id: int) -> dto.Model:
        return self.app.models.detail(model_id)["model"]

    def file(self, model_id: int, path: str) -> dto.File:
        listing = self.app.files.listing(
            model_id, q=None, category=None, status=None, selected=None, page=1, page_size=100
        )
        return next(f for f in listing["items"] if f["path"] == path)

    def fetched(self) -> list[str]:
        """The files whose content was asked for since the last hub.requests.clear()."""
        return sorted({p.rpartition("/")[2] for p in self.hub.paths("api") if "/resolve/" in p})

    def activity(self) -> list[str]:
        return [a["message"] for a in self.app.activity.listing(1, 100, None, None, None)["items"]]


@pytest.fixture
def mirror(tmp_path: Path, hub: FakeHub) -> Iterator[Mirror]:
    hub.push(REPO, FILES)
    mirror = Mirror(tmp_path, hub)
    yield mirror
    mirror.app.stop()


def test_mirrors_then_downloads_nothing_more(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    assert mirror.disk() == FILES
    assert mirror.model(model_id)["status"] == "up_to_date"
    mirror.hub.requests.clear()
    mirror.sync()
    assert mirror.fetched() == []
    # Same commit: the list of files is not even fetched again.
    assert not any("/tree/" in p for p in mirror.hub.paths("api"))
    assert mirror.add(REPO) == [model_id]


def test_one_changed_file_downloads_only_that_file(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.hub.requests.clear()
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    mirror.sync()
    assert mirror.disk() == {**FILES, "model-Q4_K_M.gguf": Q4_NEW}
    assert mirror.fetched() == ["model-Q4_K_M.gguf"]
    assert mirror.model(model_id)["status"] == "up_to_date"


def test_a_selected_quant_that_appears_later_is_downloaded(mirror: Mirror) -> None:
    mirror.hub.push("acme/later", {"later-Q8_0.gguf": blob("q8"), "README.md": README})
    [model_id] = mirror.add("acme/later")
    assert mirror.disk("acme/later") == {"README.md": README}
    assert mirror.model(model_id)["status"] == "needs_selection"
    mirror.hub.push("acme/later", {"later-Q8_0.gguf": blob("q8"), "later-Q4_K_M.gguf": Q4, "README.md": README})
    mirror.sync()
    assert mirror.disk("acme/later") == {"later-Q4_K_M.gguf": Q4, "README.md": README}


def test_a_resplit_replaces_the_old_parts_only_once_complete(mirror: Mirror) -> None:
    old = {f"big-Q4_K_M-{i:05}-of-00002.gguf": blob(f"old{i}") for i in (1, 2)}
    new = {f"big-Q4_K_M-{i:05}-of-00003.gguf": blob(f"new{i}") for i in (1, 2, 3)}
    mirror.hub.push("acme/split", old)
    [model_id] = mirror.add("acme/split")
    first = dict(list(new.items())[:1])
    mirror.hub.push("acme/split", first)
    mirror.sync()
    assert mirror.disk("acme/split") == old
    assert mirror.model(model_id)["status"] == "incomplete"
    mirror.hub.push("acme/split", new)
    mirror.sync()
    assert mirror.disk("acme/split") == new
    assert mirror.model(model_id)["status"] == "up_to_date"
    # Split to a single file.
    single = {"big-Q4_K_M.gguf": blob("single", 9000)}
    mirror.hub.push("acme/split", single)
    mirror.sync()
    assert mirror.disk("acme/split") == single


def test_removed_upstream_keeps_the_files(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.hub.push(REPO, {"README.md": README})
    mirror.sync()
    assert mirror.disk() == FILES
    assert mirror.file(model_id, "model-Q4_K_M.gguf")["status"] == "removed_upstream"
    mirror.hub.delete(REPO)
    mirror.sync()
    assert mirror.disk() == FILES
    assert mirror.model(model_id)["status"] == "removed_upstream"


def test_a_replaced_repo_is_frozen_until_accepted(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.hub.delete(REPO)
    theirs = {"model-Q4_K_M.gguf": Q4_NEW, "other.txt": b"new owner\n"}
    mirror.hub.push(REPO, theirs)
    mirror.hub.requests.clear()
    mirror.sync()
    assert mirror.model(model_id)["status"] == "replaced_upstream"
    assert mirror.disk() == FILES
    assert mirror.fetched() == []
    mirror.job(mirror.app.models.accept_upstream(model_id))
    mirror.settle()
    assert mirror.disk() == {**FILES, **theirs}
    assert mirror.model(model_id)["upstream_state"] == "ok"


def test_a_renamed_repo_is_followed(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.hub.requests.clear()
    mirror.hub.rename(REPO, "acme/renamed")
    mirror.sync()
    assert mirror.model(model_id)["repo_id"] == "acme/renamed"
    assert mirror.disk("acme/renamed") == FILES
    assert not mirror.repo().exists()
    assert mirror.fetched() == []


def test_a_rename_onto_an_existing_folder_changes_nothing(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.repo("acme/renamed").mkdir(parents=True)
    (mirror.repo("acme/renamed") / "theirs.txt").write_bytes(b"theirs")
    mirror.hub.rename(REPO, "acme/renamed")
    mirror.sync()
    assert mirror.model(model_id)["repo_id"] == REPO
    assert mirror.disk() == FILES
    assert mirror.disk("acme/renamed") == {"theirs.txt": b"theirs"}
    assert any("could not follow" in m for m in mirror.activity())


def test_an_edited_file_is_never_overwritten_without_a_click(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    path = mirror.repo() / "model-Q4_K_M.gguf"
    path.write_bytes(b"edited by hand")
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    mirror.sync()
    assert path.read_bytes() == b"edited by hand"
    assert mirror.model(model_id)["status"] == "conflict"
    file_id = mirror.file(model_id, "model-Q4_K_M.gguf")["id"]

    mirror.app.files.resolve(model_id, {"file_ids": [file_id], "action": "keep_local"})
    mirror.sync()
    assert path.read_bytes() == b"edited by hand"
    assert mirror.model(model_id)["status"] == "up_to_date"

    # A newer version upstream makes it a question again.
    newest = blob("q4-third", 4700)
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": newest})
    mirror.sync()
    assert path.read_bytes() == b"edited by hand"
    assert mirror.model(model_id)["status"] == "conflict"

    mirror.app.files.resolve(model_id, {"file_ids": [file_id], "action": "download"})
    mirror.settle()
    assert path.read_bytes() == newest
    assert mirror.model(model_id)["status"] == "up_to_date"


def test_a_different_file_already_there_is_a_conflict_and_an_equal_one_is_adopted(mirror: Mirror) -> None:
    mirror.repo().mkdir(parents=True)
    (mirror.repo() / "model-Q4_K_M.gguf").write_bytes(b"something else")
    (mirror.repo() / "mmproj-model-F16.gguf").write_bytes(MMPROJ)
    [model_id] = mirror.add(REPO)
    assert mirror.disk() == {**FILES, "model-Q4_K_M.gguf": b"something else"}
    assert mirror.model(model_id)["status"] == "conflict"
    assert mirror.fetched() == ["README.md"]
    result = mirror.app.models.remove(model_id, delete_files=True)
    # What the app never wrote is not deleted with the model.
    assert mirror.disk() == {"model-Q4_K_M.gguf": b"something else"}
    assert result["deleted_files"] == 2
    assert [f["repo_id"] for f in mirror.app.folders.untracked()["items"]] == [REPO]


def test_a_missing_file_waits_for_the_user(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    path = mirror.repo() / "model-Q4_K_M.gguf"
    path.unlink()
    mirror.sync()
    assert not path.exists()
    assert mirror.model(model_id)["status"] == "missing_local"
    file_id = mirror.file(model_id, "model-Q4_K_M.gguf")["id"]
    mirror.app.files.resolve(model_id, {"file_ids": [file_id], "action": "download"})
    mirror.settle()
    assert path.read_bytes() == Q4


def test_deleted_and_blocked_files_do_not_come_back(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    gguf = mirror.file(model_id, "model-Q4_K_M.gguf")["id"]
    mmproj = mirror.file(model_id, "mmproj-model-F16.gguf")["id"]
    assert mirror.app.files.delete(model_id, {"file_ids": [gguf]}) == {"deleted_files": 1, "freed_bytes": len(Q4)}
    mirror.app.files.delete(model_id, {"file_ids": [mmproj], "block": True})
    mirror.hub.push(
        REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW, "mmproj-model-F16.gguf": blob("mm2")}
    )
    mirror.sync()
    assert mirror.disk() == {"README.md": README}
    assert mirror.model(model_id)["status"] == "up_to_date"
    assert [b["pattern"] for b in mirror.app.files.blocks(model_id)["items"]] == ["mmproj-model-F16.gguf"]


def test_deleting_a_quant_does_not_pick_the_next_one(mirror: Mirror) -> None:
    mirror.app.settings.update({"default_quants": [["Q4_K_M", "Q4_K_S"]]})
    files = {"m-Q4_K_M.gguf": Q4, "m-Q4_K_S.gguf": blob("small-quant")}
    mirror.hub.push("acme/two", files)
    [model_id] = mirror.add("acme/two")
    mirror.app.files.delete(model_id, {"quant": "q4_k_m"})
    mirror.sync()
    assert mirror.disk("acme/two") == {}


def test_an_unmounted_folder_stops_everything(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    marker = mirror.folder / ".lllmm-root"
    marker.unlink()
    shutil.move(mirror.folder / "huggingface", mirror.folder.parent / "away")
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    result = mirror.job(mirror.app.models.start_sync(None), JobStatus.FAILED)
    assert "not mounted" in (result["message"] or "")
    assert mirror.file(model_id, "model-Q4_K_M.gguf")["status"] == "up_to_date"
    assert not mirror.repo().exists()


def test_a_new_folder_is_rescanned_and_nothing_is_moved(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    new = mirror.folder.parent / "new"
    (new / "huggingface" / REPO).mkdir(parents=True)
    (new / "huggingface" / REPO / "model-Q4_K_M.gguf").write_bytes(Q4)
    mirror.hub.requests.clear()
    mirror.app.settings.update({"folder": "new"})
    eventually(lambda: not mirror.app.db.get_setting("rescan_needed"))
    mirror.settle()
    assert mirror.disk() == FILES  # the old folder is left alone
    assert {p.name: p.read_bytes() for p in (new / "huggingface" / REPO).iterdir()} == FILES
    # Only what was not in the new folder was fetched again.
    assert mirror.fetched() == ["README.md", "mmproj-model-F16.gguf"]
    assert mirror.model(model_id)["status"] == "up_to_date"


def test_the_commit_changes_while_downloading(mirror: Mirror) -> None:
    mirror.hub.bytes_per_second = 4000
    [model_id] = mirror.add(REPO, wait=False)
    eventually(lambda: mirror.hub.bytes_sent > 0)
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    mirror.hub.bytes_per_second = None
    mirror.settle()
    assert mirror.disk() == FILES  # pinned to the commit that was checked
    mirror.sync()
    assert mirror.disk() == {**FILES, "model-Q4_K_M.gguf": Q4_NEW}
    assert mirror.model(model_id)["status"] == "up_to_date"


def test_stop_and_restart_during_a_download(mirror: Mirror) -> None:
    large = blob("large", 60_000)
    mirror.hub.push("acme/large", {"large-Q4_K_M.gguf": large})
    mirror.hub.bytes_per_second = 40_000
    [model_id] = mirror.add("acme/large", wait=False)
    eventually(lambda: mirror.hub.bytes_sent > 5000)
    mirror.app.stop()
    assert mirror.disk("acme/large") == {}
    mirror.hub.bytes_per_second = None
    mirror.app = build(mirror.config)
    mirror.app.start()
    mirror.settle()
    assert mirror.disk("acme/large") == {"large-Q4_K_M.gguf": large}
    assert mirror.model(model_id)["status"] == "up_to_date"


def test_a_rate_limit_is_waited_out(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    mirror.hub.rate_limit_next = 1
    mirror.sync()
    assert mirror.model(model_id)["status"] == "up_to_date"
    assert mirror.disk()["model-Q4_K_M.gguf"] == Q4_NEW


def test_gated_without_and_with_a_token(mirror: Mirror, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    files = {"g-Q4_K_M.gguf": blob("gated"), "README.md": README}
    mirror.hub.push("acme/gated", files, gated=True)
    [model_id] = mirror.add("acme/gated", wait=False)
    mirror.settle()
    assert mirror.model(model_id)["status"] == "gated"
    assert mirror.disk("acme/gated") == {}
    mirror.sync()
    assert mirror.model(model_id)["status"] == "gated"

    mirror.hub.requests.clear()
    mirror.app.settings.update({"hf_token": TOKEN})  # syncs the gated models by itself
    eventually(lambda: mirror.disk("acme/gated") == files, what="the gated download")
    mirror.settle()
    assert mirror.model(model_id)["status"] == "up_to_date"

    api = [r for r in mirror.hub.requests if r.host == "api"]
    cdn = [r for r in mirror.hub.requests if r.host == "cdn"]
    assert api and cdn
    assert any(r.headers.get("authorization") == f"Bearer {TOKEN}" for r in api)
    assert not any(TOKEN in json.dumps(r.headers) or TOKEN in r.path for r in cdn)
    client = create_app(mirror.app).test_client()
    for path in (
        "/api/v1/settings", "/api/v1/status", "/api/v1/models", f"/api/v1/models/{model_id}",
        f"/api/v1/models/{model_id}/files", "/api/v1/activity", "/api/v1/downloads", "/settings",
    ):  # fmt: skip
        answer = client.get(path)
        assert answer.status_code == 200, path
        assert TOKEN not in answer.get_data(as_text=True), path
    assert TOKEN not in caplog.text
    dump = json.dumps([tuple(r) for r in mirror.app.db.all("SELECT * FROM activity")])
    assert TOKEN not in dump


def test_adopting_an_untracked_folder_keeps_matching_files(mirror: Mirror) -> None:
    [model_id] = mirror.add(REPO)
    mirror.app.models.remove(model_id, delete_files=False)
    assert mirror.disk() == FILES
    mirror.hub.requests.clear()
    [found] = mirror.app.folders.untracked()["items"]
    assert (found["files"], found["size"]) == (3, sum(map(len, FILES.values())))
    mirror.job(mirror.app.folders.adopt(found["path"]))
    mirror.settle()
    assert mirror.fetched() == []
    assert mirror.disk() == FILES
    assert mirror.app.folders.untracked()["items"] == []




def _edit(mirror: Mirror) -> tuple[int, dto.File]:
    """The user changes their copy of the model, and a sync finds out."""
    [model_id] = mirror.add(REPO)
    (mirror.repo() / "model-Q4_K_M.gguf").write_bytes(MINE)
    mirror.sync()
    file = mirror.file(model_id, "model-Q4_K_M.gguf")
    assert file["status"] == "conflict"
    return model_id, file


MINE = blob("my own", 5000)


def test_cancelling_an_overwrite_gives_the_file_back(mirror: Mirror) -> None:
    model_id, file = _edit(mirror)
    mirror.hub.bytes_per_second = 400
    mirror.app.files.resolve(model_id, {"action": "download", "file_ids": [file["id"]]})
    eventually(lambda: mirror.app.db.scalar("SELECT count(*) FROM units WHERE status = 'downloading'"))
    unit = mirror.app.db.scalar("SELECT id FROM units WHERE status = 'downloading'")
    mirror.app.downloads.act_on_unit(unit, "cancel")
    mirror.hub.bytes_per_second = None
    assert mirror.file(model_id, "model-Q4_K_M.gguf")["status"] == "conflict"
    mirror.sync()
    assert mirror.disk()["model-Q4_K_M.gguf"] == MINE
    # Asked again and left alone, it is replaced.
    mirror.app.files.resolve(model_id, {"action": "download", "file_ids": [file["id"]]})
    mirror.settle()
    assert mirror.disk() == FILES
    assert not mirror.app.db.scalar("SELECT count(*) FROM files WHERE overwrite")


def test_an_overwrite_survives_a_restart_and_a_new_version(mirror: Mirror) -> None:
    model_id, file = _edit(mirror)
    mirror.hub.bytes_per_second = 400
    mirror.app.files.resolve(model_id, {"action": "download", "file_ids": [file["id"]]})
    eventually(lambda: mirror.app.db.scalar("SELECT count(*) FROM units WHERE status = 'downloading'"))
    mirror.restart()
    mirror.hub.bytes_per_second = None
    mirror.hub.push(REPO, {**FILES, "model-Q4_K_M.gguf": Q4_NEW})
    mirror.sync()
    assert mirror.disk()["model-Q4_K_M.gguf"] == Q4_NEW


def test_a_file_that_is_gone_or_unticked_is_not_overwritten_later(mirror: Mirror) -> None:
    model_id, file = _edit(mirror)
    mirror.hub.bytes_per_second = 400
    mirror.app.files.resolve(model_id, {"action": "download", "file_ids": [file["id"]]})
    mirror.hub.push(REPO, {k: v for k, v in FILES.items() if "Q4" not in k})
    mirror.app.db.execute("UPDATE units SET status = 'done' WHERE status NOT IN ('done', 'cancelled')")
    mirror.hub.bytes_per_second = None
    mirror.sync()
    assert mirror.file(model_id, "model-Q4_K_M.gguf")["status"] == "conflict"
    mirror.hub.push(REPO, FILES)
    mirror.sync()
    assert mirror.disk()["model-Q4_K_M.gguf"] == MINE


@pytest.mark.parametrize("how", ["kept", "conflict", "just now", "pending"])
def test_removing_a_model_keeps_the_users_own_files(mirror: Mirror, how: str) -> None:
    if how == "just now":
        [model_id] = mirror.add(REPO)
        (mirror.repo() / "model-Q4_K_M.gguf").write_bytes(MINE)
    else:
        model_id, file = _edit(mirror)
        if how == "kept":
            mirror.app.files.resolve(model_id, {"action": "keep_local", "file_ids": [file["id"]]})
        elif how == "pending":
            mirror.hub.bytes_per_second = 400
            mirror.app.files.resolve(model_id, {"action": "download", "file_ids": [file["id"]]})
    assert mirror.app.models.remove(model_id, True)["deleted_files"] == 2
    assert mirror.disk() == {"model-Q4_K_M.gguf": MINE}
    assert "Files changed or put there outside LLLMM and kept: 1." in mirror.activity()[0]
    [left] = mirror.app.folders.untracked()["items"]
    assert left["repo_id"] == REPO


def test_a_backup_gone_upstream_is_known_again_after_the_wrong_folder(mirror: Mirror) -> None:
    extra = {"NOTES.md": b"old notes", "model-Q8_0.gguf": blob("q8")}
    mirror.hub.push(REPO, {**FILES, **extra})
    [model_id] = mirror.add(REPO, selected=[*FILES, *extra])
    # An old version, gone from the source, whose quant is not even ticked any more.
    mirror.app.files.update_selection(model_id, {"remove_quants": ["Q8_0"]})
    mirror.hub.push(REPO, {"model-Q4_K_M.gguf": Q4, "README.md": README})
    mirror.sync()
    (mirror.folder.parent / "other").mkdir()
    mirror.hub.fail_next = 0
    for folder in ("other", "llm"):
        mirror.app.settings.update({"folder": folder})
        eventually(lambda: not mirror.app.db.get_setting("rescan_needed"))
        mirror.settle()
    assert mirror.disk() == {**FILES, **extra}
    for path in ("mmproj-model-F16.gguf", "NOTES.md", "model-Q8_0.gguf"):
        row = mirror.app.db.one("SELECT * FROM files WHERE path = ?", (path,))
        assert row is not None and row["local_state"] == "present", path
    assert mirror.app.models.remove(model_id, True)["deleted_files"] == 5
    assert mirror.disk() == {}


def test_a_model_removed_during_a_rescan_does_not_stop_it(
    mirror: Mirror, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror.hub.push("acme/other", {"o-Q4_K_M.gguf": blob("other")})
    _, other = mirror.add(REPO, "acme/other")
    shutil.copytree(mirror.folder, mirror.folder.parent / "new", copy_function=shutil.copyfile)
    hash_file = FileStorage.hash_file
    removed: list[int] = []

    def remove_first(self: FileStorage, *args: Any) -> Any:
        if not removed:
            removed.append(other)
            mirror.app.models.remove(other, False)
        return hash_file(self, *args)

    monkeypatch.setattr(FileStorage, "hash_file", remove_first)
    mirror.app.settings.update({"folder": "new"})
    eventually(lambda: not mirror.app.db.get_setting("rescan_needed"))
    assert removed
    assert not mirror.app.db.scalar("SELECT count(*) FROM jobs WHERE status = 'failed'")


def test_a_small_file_with_an_impossible_name_holds_nothing_up(mirror: Mirror) -> None:
    mirror.hub.push(REPO, {**FILES, "odd\\name.txt": b"x"})
    [model_id] = mirror.add(REPO)
    assert mirror.disk() == FILES
    assert mirror.model(model_id)["status"] == "up_to_date"
    odd = mirror.file(model_id, "odd\\name.txt")
    assert odd["status"] == "not_selected"
    assert odd["reason"] is not None and "Cannot be stored" in odd["reason"]["text"]


def test_the_speed_limit_holds_over_several_files_and_can_be_lifted(mirror: Mirror) -> None:
    files = {f"model-{i}.gguf": blob(f"m{i}", 1_500_000) for i in range(3)}
    mirror.hub.push("acme/slow", files)
    mirror.app.settings.update({"speed_limit_mbps": 4, "parallel_downloads": 3})
    began = time.monotonic()
    mirror.add("acme/slow", selected=list(files), wait=False)
    eventually(lambda: mirror.app.queue.speed() > 0)
    time.sleep(2)
    done = mirror.app.db.scalar("SELECT sum(bytes_done) FROM unit_files")
    # 4 Mbps is 500 kB/s. Without the limit all 4.5 MB would be here at once.
    assert 0 < done < 600_000 * (time.monotonic() - began)
    mirror.app.settings.update({"speed_limit_mbps": None})
    mirror.settle()
    assert mirror.disk("acme/slow") == files
    assert time.monotonic() - began < 8


def test_the_log_tells_what_happened(mirror: Mirror, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    mirror.add(REPO)
    mirror.sync()
    for text in (
        f"{REPO}: Added.", "queued. Files:", "went from queued to downloading",
        f"{REPO}: downloading model-Q4_K_M.gguf", "model-Q4_K_M.gguf is complete and verified",
        f"{REPO}: checked. Nothing changed at the source. State: ok", "(sync) finished",
    ):  # fmt: skip
        assert text in caplog.text, text
    # Download addresses are signed.
    assert "http://" not in caplog.text
