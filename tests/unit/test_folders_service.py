"""Model folders on disk that no model uses."""

from __future__ import annotations

import pytest

from lllmm import dto
from lllmm.domain import InvalidInput, NotFound
from tests.support.waiting import eventually
from tests.unit.test_sync import GGUF, REPO, World, blob, world

__all__ = ["world"]


def left_behind(world: World, files: dict[str, bytes] = GGUF, repo_id: str = REPO) -> None:
    for path, data in files.items():
        world.write(path, data, repo_id)


def adopt(world: World, path: str) -> dto.Job:
    world.app.runner.start()
    job = world.app.folders.adopt(path)
    eventually(lambda: world.app.jobs.get(job["id"])["status"] in ("done", "failed"))
    return world.app.jobs.get(job["id"])


def test_untracked_lists_only_folders_no_model_uses(world: World) -> None:
    world.add("acme/used", GGUF)
    left_behind(world)
    left_behind(world, repo_id="ACME/Used")
    (world.root / ".lllmm-tmp" / "7").mkdir(parents=True)
    (world.root / "huggingface" / "acme" / "empty").mkdir()
    (world.root / "stray.txt").write_text("x")
    assert world.app.folders.untracked()["items"] == [
        {"provider": "huggingface", "repo_id": REPO, "path": f"huggingface/{REPO}", "size": 6005, "files": 3}
    ]
    (world.root / ".lllmm-root").unlink()
    assert world.app.folders.untracked() == {"items": []}


@pytest.mark.parametrize(
    "path", ["huggingface", "huggingface/acme", "..", "huggingface/acme/model/..", "huggingface/acme/used", ""]
)
def test_only_an_untracked_folder_can_be_named(world: World, path: str) -> None:
    world.add("acme/used", GGUF)
    world.download()
    left_behind(world)
    with pytest.raises(NotFound):
        world.app.folders.delete(path)
    with pytest.raises(NotFound):
        world.app.folders.adopt(path)
    assert set(world.disk("acme/used")) == set(GGUF)


def test_delete_an_untracked_folder(world: World) -> None:
    left_behind(world, {"a/b.gguf": b"123", "c.txt": b"45"})
    assert world.app.folders.delete(f"huggingface/{REPO}") == {"deleted_files": 2, "freed_bytes": 5}
    assert not world.repo().exists()
    assert "2 files." in world.activity("deleted")[0]


def test_delete_says_what_stayed(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    left_behind(world)

    def refuse(*_: object) -> int:
        raise InvalidInput("No.")

    monkeypatch.setattr(world.app.storage, "delete", refuse)
    assert world.app.folders.delete(f"huggingface/{REPO}")["deleted_files"] == 0
    assert "3 could not be deleted" in world.activity("deleted")[0]


def test_adopt_keeps_matching_files_and_marks_the_others(world: World) -> None:
    world.push(REPO, {**GGUF, "m-Q8_0.gguf": blob("q8")})
    left_behind(world, {"m-Q8_0.gguf": blob("q8"), "mmproj-F16.gguf": b"different", "own.txt": b"x"})
    assert adopt(world, f"huggingface/{REPO}")["status"] == "done"
    rows = {r["path"]: (r["selected"], r["local_state"]) for r in world.db.all("SELECT * FROM files")}
    assert rows == {
        "m-Q4_K_M.gguf": (0, "absent"), "m-Q8_0.gguf": (1, "present"),
        "mmproj-F16.gguf": (1, "conflict"), "README.md": (0, "absent"),
    }  # fmt: skip
    assert world.units() == {}
    assert world.disk()["mmproj-F16.gguf"] == b"different"


def test_adopt_follows_a_rename(world: World) -> None:
    world.push("acme/new", GGUF)
    world.source.renames[REPO] = "acme/new"
    left_behind(world)
    assert adopt(world, f"huggingface/{REPO}")["status"] == "done"
    assert set(world.disk("acme/new")) == set(GGUF)
    assert world.db.scalar("SELECT repo_id FROM models") == "acme/new"


def test_adopt_of_something_mirrored_under_another_name(world: World) -> None:
    world.add("acme/new", GGUF)
    world.source.renames[REPO] = "acme/new"
    left_behind(world)
    job = adopt(world, f"huggingface/{REPO}")
    assert job["status"] == "failed" and "mirrored already" in (job["message"] or "")


def test_adopt_needs_the_repo_and_the_source(world: World) -> None:
    left_behind(world)
    job = adopt(world, f"huggingface/{REPO}")
    assert job["status"] == "failed" and "Not found" in (job["message"] or "")
    (world.root / "elsewhere" / "a" / "b").mkdir(parents=True)
    (world.root / "elsewhere" / "a" / "b" / "f").write_text("x")
    with pytest.raises(InvalidInput, match="no source"):
        world.app.folders.adopt("elsewhere/a/b")
