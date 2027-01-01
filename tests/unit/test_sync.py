"""What gets queued, replaced, removed or left alone. Downloads are played by hand here."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from lllmm.container import Container
from lllmm.core.records import KEPT, create_model
from lllmm.domain import (
    Conflict,
    LllmmError,
    ProviderError,
    RateLimited,
    RepoGated,
    StorageNotReady,
)
from tests.support.dummy import DummyProvider

REPO = "acme/model"


class Ctx:
    job_id = 1

    def __init__(self, stop_after: int | None = None) -> None:
        self.steps: list[tuple[int, int]] = []
        self.asked = 0
        self.stop_after = stop_after

    def progress(self, done: int, total: int, message: str | None = None) -> None:
        self.steps.append((done, total))

    def cancelled(self) -> bool:
        self.asked += 1
        return self.stop_after is not None and self.asked > self.stop_after


def blob(name: str, size: int = 3000) -> bytes:
    return (name.encode() * (size // len(name) + 1))[:size]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class World:
    def __init__(self, app: Container, source: DummyProvider) -> None:
        self.app = app
        self.source = source
        self.db = app.db
        self.syncer = app.syncer
        self.content: dict[str, dict[str, bytes]] = {}
        self.root = app.config.share / "llm"

    def push(self, repo_id: str, files: dict[str, bytes], **options: Any) -> None:
        self.source.put(repo_id, files, **options)
        self.content[repo_id] = dict(files)

    def add(self, repo_id: str, files: dict[str, bytes] | None = None, **options: Any) -> int:
        if files is not None:
            self.push(repo_id, files, **options)
        info, listing = self.source.repos[repo_id]
        model_id = create_model(
            self.db, self.app.settings, "huggingface", info, list(listing.values()), "normal"  # type: ignore[arg-type]
        )
        self.syncer.plan(model_id)
        return model_id

    def sync(self, ids: Sequence[int] | None = None) -> Ctx:
        ctx = Ctx()
        self.syncer.sync_models(ids, ctx)
        return ctx

    def repo(self, repo_id: str = REPO) -> Path:
        return self.root / "huggingface" / repo_id

    def write(self, path: str, data: bytes, repo_id: str = REPO) -> Path:
        target = self.repo(repo_id) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def disk(self, repo_id: str = REPO) -> dict[str, bytes]:
        root = self.repo(repo_id)
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def units(self, status: str | None = None) -> dict[str, list[str]]:
        """Open units: label to the files they would download."""
        result: dict[str, list[str]] = {}
        for unit in self.db.all("SELECT * FROM units WHERE status NOT IN ('done', 'cancelled') ORDER BY rank, id"):
            if status is None or unit["status"] == status:
                result[unit["label"]] = [
                    r["path"]
                    for r in self.db.all("SELECT path FROM unit_files WHERE unit_id = ? ORDER BY path", (unit["id"],))
                ]
        return result

    def removes(self) -> list[str]:
        found: list[str] = []
        for row in self.db.all("SELECT removes FROM units WHERE status NOT IN ('done', 'cancelled')"):
            found += json.loads(row["removes"])
        return sorted(found)

    def download(self) -> None:
        """Do what the queue and its swap would."""
        for unit in self.db.all("SELECT * FROM units WHERE status NOT IN ('done', 'cancelled')"):
            repo_id = self.db.scalar("SELECT repo_id FROM models WHERE id = ?", (unit["model_id"],))
            for row in self.db.all("SELECT * FROM unit_files WHERE unit_id = ?", (unit["id"],)):
                target = self.write(row["path"], self.content[repo_id][row["path"]], repo_id)
                self.db.execute(
                    "UPDATE files SET local_state = 'present', local_hash = ?, local_hash_algo = 'sha256', "
                    "local_size = ?, local_mtime_ns = ? WHERE model_id = ? AND path = ?",
                    (row["hash"], row["size"], target.stat().st_mtime_ns, unit["model_id"], row["path"]),
                )
            for path in json.loads(unit["removes"]):
                (self.repo(repo_id) / path).unlink()
                self.db.execute(
                    "UPDATE files SET local_state = 'absent', local_hash = NULL, local_size = NULL, "
                    "local_mtime_ns = NULL WHERE model_id = ? AND path = ?",
                    (unit["model_id"], path),
                )
            self.db.execute("UPDATE units SET status = 'done' WHERE id = ?", (unit["id"],))
            self.syncer.plan(unit["model_id"])

    def model(self, model_id: int) -> Any:
        return self.db.one("SELECT * FROM models WHERE id = ?", (model_id,))

    def file(self, model_id: int, path: str) -> Any:
        return self.db.one("SELECT * FROM files WHERE model_id = ? AND path = ?", (model_id, path))

    def file_id(self, model_id: int, path: str) -> int:
        return self.file(model_id, path)["id"]

    def activity(self, kind: str | None = None) -> list[str]:
        rows = self.db.all("SELECT kind, message FROM activity ORDER BY id")
        return [r["message"] for r in rows if kind is None or r["kind"] == kind]


@pytest.fixture
def world(app: Container, source: DummyProvider) -> World:
    return World(app, source)


GGUF = {"m-Q4_K_M.gguf": blob("q4"), "mmproj-F16.gguf": blob("mm"), "README.md": b"hello"}


def parts(count: int, tag: str, stem: str = "m-Q4_K_M") -> dict[str, bytes]:
    return {f"{stem}-{i:05}-of-{count:05}.gguf": blob(f"{tag}{i}") for i in range(1, count + 1)}


def test_units_have_labels_and_small_files_go_first(world: World) -> None:
    world.app.settings.update({"default_quants": [["Q8_0"], ["Q4_K_M"]]})
    world.add(REPO, {
        "m-Q4_K_M.gguf": blob("a"), "m-Q8_0.gguf": blob("b"), "mmproj-F16.gguf": blob("c"),
        "dflash-m-Q8_0.gguf": blob("d"), "adapter_model.safetensors": blob("e"), "README.md": b"x",
    })  # fmt: skip
    assert list(world.units()) == [
        "Config and small files", "Q8_0", "Q4_K_M", "mmproj F16", "Draft Q8_0 (dflash)", "LoRA adapter",
    ]  # fmt: skip


def test_two_models_in_one_repo_get_labels_that_differ(world: World) -> None:
    world.add(REPO, {"mmproj-a-F16.gguf": blob("a"), "mmproj-b-F16.gguf": blob("b")})
    assert list(world.units()) == ["mmproj F16, mmproj-a", "mmproj F16, mmproj-b"]


def test_an_engram_table_kept_apart_completes_a_quant(world: World) -> None:
    world.add(REPO, {
        "m-Q4_K_M-00001-of-00002.gguf": blob("a"), "ngram/m-ngram-Q8_0.gguf": blob("b", 400),
        "ngram/m-ngram-BF16.gguf": blob("c", 800), "x-lora.gguf": blob("d"), "dspark-m-Q8_0.gguf": blob("e"),
    })  # fmt: skip
    assert list(world.units().items()) == [
        ("Q4_K_M", ["m-Q4_K_M-00001-of-00002.gguf"]),
        ("Draft Q8_0 (dspark)", ["dspark-m-Q8_0.gguf"]),
        ("Engram Q8_0", ["ngram/m-ngram-Q8_0.gguf"]),
        ("LoRA adapter", ["x-lora.gguf"]),
    ]


def test_safetensors_weights_are_one_unit(world: World) -> None:
    world.add(REPO, {"model.safetensors": blob("w"), "config.json": b"{}", "tokenizer.json": b"[]"})
    assert world.units() == {
        "Config and small files": ["tokenizer.json"],
        "Model weights": ["config.json", "model.safetensors"],
    }


def test_nothing_changes_downloads_nothing_and_logs_nothing(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    before = world.activity()
    world.source.calls.clear()
    world.sync()
    assert world.units() == {}
    assert world.activity() == before
    assert world.source.calls == [f"get_repo {REPO}"]
    assert world.model(model_id)["status"] == "up_to_date"


def test_only_the_changed_file_is_queued(world: World) -> None:
    world.add(REPO, GGUF)
    world.download()
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer")})
    world.sync()
    assert world.units() == {"Q4_K_M": ["m-Q4_K_M.gguf"]}
    assert "1 new or changed file at the source." in world.activity("upstream_changed")


def test_several_models_get_one_summary(world: World) -> None:
    world.add(REPO, GGUF)
    world.add("acme/other", {"o-Q4_K_M.gguf": blob("o")})
    world.download()
    world.push(REPO, {**GGUF, "README.md": b"new"})
    ctx = world.sync()
    assert world.activity("synced") == ["Checked 2 models: 1 changed upstream."]
    assert ctx.steps[-1] == (2, 2)
    world.source.errors = [ProviderError("Down.")]
    world.sync()
    assert world.activity("synced")[-1] == "Checked 2 models: 0 changed upstream, 1 could not be checked."
    assert "Could not check for changes. Down." in world.activity("error")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (parts(2, "old"), parts(3, "new")),
        (parts(2, "old"), {"m-Q4_K_M.gguf": blob("single")}),
        ({"m-Q4_K_M.gguf": blob("single")}, parts(2, "new")),
    ],
    ids=["two to three", "split to single", "single to split"],
)
def test_a_new_split_replaces_the_old_one(world: World, old: dict[str, bytes], new: dict[str, bytes]) -> None:
    model_id = world.add(REPO, old)
    world.download()
    world.push(REPO, new)
    world.sync()
    assert world.units() == {"Q4_K_M": sorted(new)}
    assert world.removes() == sorted(old)
    world.download()
    assert world.disk() == new
    assert [r["path"] for r in world.db.all("SELECT path FROM files ORDER BY path")] == sorted(new)
    assert world.model(model_id)["status"] == "up_to_date"


def test_safetensors_index_goes_with_its_shards(world: World) -> None:
    old = {f"model-{i:05}-of-00002.safetensors": blob(f"s{i}") for i in (1, 2)}
    old["model.safetensors.index.json"] = b'{"a": 1}'
    world.add(REPO, {**old, "config.json": b"{}"})
    world.download()
    world.push(REPO, {"model.safetensors": blob("whole"), "config.json": b"{}"})
    world.sync()
    assert world.removes() == sorted(old)


def test_an_incomplete_upload_swaps_nothing(world: World) -> None:
    old = parts(2, "old")
    model_id = world.add(REPO, old)
    world.download()
    first = dict(list(parts(3, "new").items())[:1])
    world.push(REPO, first)
    world.sync()
    assert world.units() == {}
    assert world.disk() == old
    assert world.model(model_id)["status"] == "incomplete"
    # Part 2 of the same size set is there, part 3 is not.
    world.push(REPO, dict(list(parts(3, "new").items())[:2]))
    world.sync()
    assert world.units() == {}
    world.push(REPO, parts(3, "new"))
    world.sync()
    assert world.removes() == sorted(old)


def test_a_dropped_set_or_file_removes_nothing(world: World) -> None:
    files = {**parts(2, "q4"), "m-Q8_0.gguf": blob("q8"), "README.md": b"x", "LICENSE": b"y"}
    world.app.settings.update({"default_quants": [["Q4_K_M"], ["Q8_0"]]})
    model_id = world.add(REPO, files)
    world.download()
    world.push(REPO, {"m-Q8_0.gguf": blob("q8 new"), "README.md": b"changed"})
    world.sync()
    assert world.removes() == []
    world.download()
    assert set(world.disk()) == set(files)
    assert world.file(model_id, "LICENSE")["status"] == "removed_upstream"
    assert any("removed from the source" in m for m in world.activity())


def test_another_file_of_the_same_unit_is_not_superseded(world: World) -> None:
    files = {"model.safetensors": blob("a"), "model.fp16.safetensors": blob("b"), "config.json": b"{}"}
    world.add(REPO, files)
    world.download()
    world.push(REPO, {"model.safetensors": blob("new"), "config.json": b"{}"})
    world.sync()
    assert world.removes() == []


def test_an_edited_old_part_stays_and_keeps_the_rest_of_its_set(world: World) -> None:
    old = parts(2, "old")
    model_id = world.add(REPO, old)
    world.download()
    first = sorted(old)[0]
    world.write(first, b"mine")
    world.push(REPO, parts(3, "new"))
    world.sync()
    assert world.removes() == []
    world.download()
    assert world.disk()[first] == b"mine"
    assert set(world.disk()) == set(old) | set(parts(3, "new"))
    assert world.file(model_id, first)["local_state"] == "conflict"


def test_a_conflict_holds_the_update_of_the_rest_of_its_set(world: World) -> None:
    old = parts(2, "old")
    model_id = world.add(REPO, old)
    world.download()
    first, second = sorted(old)
    world.write(first, b"mine")
    world.push(REPO, parts(2, "new"))
    world.sync()
    assert world.units() == {}
    assert world.disk() == {first: b"mine", second: old[second]}
    assert world.model(model_id)["status"] == "conflict"


def test_a_missing_file_is_not_queued_but_other_files_are(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    (world.repo() / "m-Q4_K_M.gguf").unlink()
    world.push(REPO, {**GGUF, "README.md": b"newer"})
    world.sync()
    assert world.units() == {"Config and small files": ["README.md"]}
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "missing"
    assert "1 file was removed outside LLLMM." in world.activity("missing")
    # Put back as it was: present again.
    world.write("m-Q4_K_M.gguf", GGUF["m-Q4_K_M.gguf"])
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "present"


def test_a_touched_file_stays_present_and_an_edited_one_conflicts(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    path = world.repo() / "m-Q4_K_M.gguf"
    os.utime(path, ns=(5, 5))
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_mtime_ns"] == 5
    path.write_bytes(GGUF["m-Q4_K_M.gguf"][::-1])
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "conflict"
    assert any("changed or put here" in m for m in world.activity("conflict"))
    # A conflict that has not changed is not looked at again, and one that was undone is.
    world.sync()
    path.write_bytes(GGUF["m-Q4_K_M.gguf"])
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "present"


def test_a_new_version_put_there_by_hand_is_taken(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer", 3100)})
    world.write("m-Q4_K_M.gguf", blob("newer", 3100))
    world.sync()
    assert world.units() == {}
    assert world.model(model_id)["status"] == "up_to_date"


def test_a_link_in_the_way_is_a_conflict(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    path = world.repo() / "m-Q4_K_M.gguf"
    path.unlink()
    path.symlink_to("/etc/hostname")
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "conflict"
    assert world.units() == {}


def test_files_already_there_are_looked_at_before_anything_is_queued(world: World) -> None:
    world.write("m-Q4_K_M.gguf", GGUF["m-Q4_K_M.gguf"])
    world.write("mmproj-F16.gguf", b"someone else's")
    model_id = world.add(REPO, GGUF)
    assert world.units() == {"Config and small files": ["README.md"]}
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "present"
    assert world.file(model_id, "mmproj-F16.gguf")["local_state"] == "conflict"


def test_an_unmounted_folder_marks_nothing_missing(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    stat = world.app.storage.stat

    def gone(provider: str, repo_id: str, path: str) -> None:
        # The share goes away while the files are being looked at.
        (world.root / ".lllmm-root").unlink(missing_ok=True)
        return None

    monkeypatch.setattr(world.app.storage, "stat", gone)
    world.syncer._check_local(model_id)  # pyright: ignore[reportPrivateUsage]
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "present"
    monkeypatch.setattr(world.app.storage, "stat", stat)
    with pytest.raises(Conflict, match="not mounted"):
        world.sync()


def test_nothing_is_synced_before_the_setup(make_app: Callable[[], Container]) -> None:
    app = make_app()
    with pytest.raises(LllmmError, match="setup"):
        app.syncer.sync_models(None, Ctx())


def test_a_swap_in_progress_is_left_alone(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer")})
    world.sync()
    world.db.execute(
        "UPDATE units SET status = 'swapping', removes = ? WHERE status = 'queued'",
        (json.dumps(["README.md"]),),
    )
    world.write("m-Q4_K_M.gguf", blob("newer"))
    (world.repo() / "README.md").unlink()
    world.syncer.plan(model_id)
    world.syncer._check_local(model_id)  # pyright: ignore[reportPrivateUsage]
    assert world.file(model_id, "README.md")["local_state"] == "present"
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_hash"] == sha(GGUF["m-Q4_K_M.gguf"])


def test_open_units_that_are_no_longer_wanted_are_cancelled(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.db.execute("UPDATE files SET override = 0 WHERE path = 'm-Q4_K_M.gguf'")
    world.syncer.plan(model_id)
    assert list(world.units()) == ["Config and small files", "mmproj F16"]


def test_a_paused_unit_that_is_still_wanted_stays_paused(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.db.execute("UPDATE units SET status = 'paused'")
    world.syncer.plan(model_id)
    assert len(world.units("paused")) == 3


def test_a_download_that_stopped_over_a_changed_file_waits_for_the_user(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer")})
    world.sync()
    world.db.execute("UPDATE units SET status = 'failed' WHERE label = 'Q4_K_M' AND status = 'queued'")
    world.write("m-Q4_K_M.gguf", b"mine")
    world.sync()
    assert world.units("failed") == {"Q4_K_M": ["m-Q4_K_M.gguf"]}
    world.syncer.overwrite(model_id, [world.file_id(model_id, "m-Q4_K_M.gguf")])
    assert world.units("queued") == {"Q4_K_M": ["m-Q4_K_M.gguf"]}
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_hash"] == sha(b"mine")
    assert world.disk()["m-Q4_K_M.gguf"] == b"mine"


def test_a_removed_repo_keeps_everything_and_cancels_downloads(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.push(REPO, {**GGUF, "README.md": b"newer"})
    world.sync()
    del world.source.repos[REPO]
    world.sync()
    world.sync()
    assert world.model(model_id)["status"] == "removed_upstream"
    assert world.units() == {}
    assert set(world.disk()) == set(GGUF)
    assert len([m for m in world.activity("upstream_changed") if "no longer at the source" in m]) == 1


def test_a_replaced_repo_changes_nothing(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    commit = world.model(model_id)["commit_sha"]
    world.push(REPO, {"m-Q4_K_M.gguf": blob("theirs")}, upstream_id="someone-else")
    world.sync()
    assert world.model(model_id)["upstream_state"] == "replaced"
    assert world.model(model_id)["commit_sha"] == commit
    assert world.units() == {}
    assert world.file(model_id, "m-Q4_K_M.gguf")["hash"] == sha(GGUF["m-Q4_K_M.gguf"])


def test_a_rename_moves_the_folder_and_the_record(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.source.repos["acme/new"] = world.source.repos.pop(REPO)
    info, files = world.source.repos["acme/new"]
    world.source.repos["acme/new"] = (type(info)("acme/new", info.upstream_id, info.commit), files)
    world.source.renames[REPO] = "acme/new"
    world.sync()
    assert world.model(model_id)["repo_id"] == "acme/new"
    assert set(world.disk("acme/new")) == set(GGUF)
    assert not world.repo().exists()


def _rename(world: World) -> None:
    info, files = world.source.repos.pop(REPO)
    world.source.repos["acme/new"] = (type(info)("acme/new", info.upstream_id, info.commit), files)
    world.source.renames[REPO] = "acme/new"


def test_a_rename_to_a_name_another_model_has_changes_nothing(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.add("acme/new", {"x-Q4_K_M.gguf": blob("x")})
    world.download()
    world.source.renames[REPO] = "acme/new"
    info, files = world.source.repos["acme/new"]
    world.source.repos["acme/new"] = (
        type(info)("acme/new", world.model(model_id)["upstream_id"], info.commit), files,
    )  # fmt: skip
    world.sync([model_id])
    assert world.model(model_id)["repo_id"] == REPO
    assert any("mirrored as another model" in m for m in world.activity("error"))


@pytest.mark.parametrize("problem", [Conflict("There already is a folder."), OSError(13, "Denied")])
def test_a_rename_the_folder_cannot_follow(
    world: World, monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    _rename(world)

    def refuse(*_: object) -> None:
        raise problem

    monkeypatch.setattr(world.app.storage, "rename_repo", refuse)
    world.sync()
    assert world.model(model_id)["repo_id"] == REPO
    assert any("could not follow" in m for m in world.activity("error"))


def test_errors_for_one_model_do_not_stop_the_others(world: World) -> None:
    first = world.add(REPO, GGUF)
    second = world.add("acme/other", {"o-Q4_K_M.gguf": blob("o")})
    world.source.errors = [RuntimeError("boom")]
    world.sync()
    assert world.model(second)["last_checked_at"] >= world.model(first)["added_at"]
    assert any("unexpected" in m for m in world.activity("error"))
    world.source.errors = [RepoGated("Gated: needs a token.")]
    world.sync([first])
    assert world.model(first)["upstream_state"] == "gated"


def test_a_model_of_a_source_that_is_gone(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.db.execute("UPDATE models SET provider = 'elsewhere'")
    world.sync()
    assert "There is no source called elsewhere." in world.activity("error")
    assert world.model(model_id) is not None


def test_a_rate_limit_is_waited_out(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = world.add(REPO, GGUF)
    moment = [0.0]
    gate = world.app.gate
    monkeypatch.setattr(gate, "_clock", lambda: moment[0])
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        moment[0] += seconds

    monkeypatch.setattr(world.syncer, "_wait", wait)
    world.source.errors = [RateLimited("Slow down.", retry_after=2)]
    world.sync()
    assert sum(waits) == pytest.approx(2)
    assert world.model(model_id)["upstream_state"] == "ok"
    gate.pause("huggingface", 5)
    with pytest.raises(LllmmError, match="Stopped"):
        world.syncer.ask("huggingface", lambda: None, lambda: True)


def test_a_sync_can_be_cancelled(world: World) -> None:
    world.add(REPO, GGUF)
    with pytest.raises(LllmmError, match="Stopped"):
        world.syncer.sync_models(None, Ctx(stop_after=0))


def test_a_gated_repo_keeps_what_it_knows_and_queues_nothing(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    info, files = world.source.repos[REPO]
    hidden = {p: type(f)(p, f.size, type(f.hash)(f.hash.algo, "")) for p, f in files.items() if p != "README.md"}
    world.source.repos[REPO] = (type(info)(REPO, info.upstream_id, "c2", True), {**files, **hidden})
    world.sync()
    assert world.model(model_id)["status"] == "gated"
    assert world.model(model_id)["commit_sha"] == info.commit
    assert world.file(model_id, "m-Q4_K_M.gguf")["hash"] == sha(GGUF["m-Q4_K_M.gguf"])
    assert world.units() == {}
    world.sync()
    assert world.source.calls.count(f"list_files {REPO}") == 2
    assert len([m for m in world.activity("upstream_changed") if m.startswith("Gated")]) == 1


def test_kept_files_conflict_again_when_the_source_moves_on(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    world.db.execute(
        "UPDATE files SET local_hash_algo = ? WHERE path = 'm-Q4_K_M.gguf'", (KEPT,)
    )
    world.sync()
    assert world.model(model_id)["status"] == "up_to_date"
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer")})
    world.sync()
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "conflict"
    assert world.units() == {}


def test_rescan_adopts_by_hash_and_marks_the_rest(world: World) -> None:
    world.app.settings.update({"default_quants": [["Q4_K_M"], ["Q8_0"]]})
    files = {**GGUF, "m-Q8_0.gguf": blob("q8"), "m-Q2.gguf": blob("q2")}
    model_id = world.add(REPO, files)
    world.download()
    (world.repo() / "m-Q8_0.gguf").unlink()
    world.write("mmproj-F16.gguf", b"changed")
    world.write("m-Q2.gguf", files["m-Q2.gguf"])  # not selected, but it is the right file
    ctx = Ctx()
    world.syncer.rescan(ctx)
    states = {r["path"]: r["local_state"] for r in world.db.all("SELECT * FROM files")}
    assert states == {
        "m-Q4_K_M.gguf": "present", "README.md": "present", "m-Q2.gguf": "present",
        "m-Q8_0.gguf": "missing", "mmproj-F16.gguf": "conflict",
    }  # fmt: skip
    assert ctx.steps[-1][0] == ctx.steps[-1][1] > 0
    assert "Rescan matched 1 file already in the folder." in world.activity("synced")
    assert world.units() == {}
    assert world.model(model_id)["status"] == "conflict"


def test_after_a_folder_change_nothing_is_missing(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    new = world.app.config.share / "new"
    (new / "huggingface" / REPO).mkdir(parents=True)
    (new / "huggingface" / REPO / "m-Q4_K_M.gguf").write_bytes(GGUF["m-Q4_K_M.gguf"])
    (new / "huggingface" / REPO / "mmproj-F16.gguf").write_bytes(b"an older one")
    world.app.settings.update({"folder": "new"})
    world.root = new
    world.syncer.plan(model_id)  # held: the records still describe the old folder
    assert world.units() == {}
    world.syncer.rescan(Ctx())
    states = {r["path"]: (r["local_state"], r["local_hash"]) for r in world.db.all("SELECT * FROM files")}
    assert states["m-Q4_K_M.gguf"][0] == "present"
    # Not ours in this folder, so removing the model never deletes it.
    assert states["mmproj-F16.gguf"] == ("conflict", None)
    # The hash stays, so that the file is known again if the old folder comes back.
    assert states["README.md"] == ("absent", sha(GGUF["README.md"]))
    assert world.units() == {"Config and small files": ["README.md"]}
    assert not world.db.get_setting("rescan_needed")


def test_a_folder_change_during_a_rescan_starts_it_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    for name in ("b", "c"):
        (world.app.config.share / name).mkdir()
    world.app.settings.update({"folder": "b"})
    scan = world.syncer._scan  # pyright: ignore[reportPrivateUsage]
    seen: list[str] = []

    def switching(ids: list[int], ctx: Ctx, moved: bool) -> object:
        result = scan(ids, ctx, moved)
        seen.append(world.db.get_setting("folder"))
        if len(seen) == 1:
            world.app.settings.update({"folder": "c"})
        return result

    monkeypatch.setattr(world.syncer, "_scan", switching)
    world.syncer.rescan(Ctx())
    assert seen == ["b", "c"]
    assert not world.db.get_setting("rescan_needed")
    assert world.file(model_id, "README.md")["local_state"] == "absent"


def test_a_rescan_that_is_stopped_or_loses_the_folder_is_not_done(world: World) -> None:
    world.add(REPO, GGUF)
    world.download()
    (world.app.config.share / "new").mkdir()
    world.app.settings.update({"folder": "new"})
    with pytest.raises(LllmmError, match="Stopped"):
        world.syncer.rescan(Ctx(stop_after=0))
    (world.app.config.share / "new" / ".lllmm-root").unlink()
    with pytest.raises(StorageNotReady):
        world.syncer.rescan(Ctx())
    assert world.db.get_setting("rescan_needed")


def test_hashing_stops_when_asked(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    os.utime(world.repo() / "m-Q4_K_M.gguf", ns=(1, 1))
    with pytest.raises(LllmmError, match="Stopped"):
        world.syncer._check_local(model_id, cancelled=lambda: True)  # pyright: ignore[reportPrivateUsage]
    calls: list[int] = []
    with pytest.raises(LllmmError, match="Stopped"):
        world.syncer._check_local(  # pyright: ignore[reportPrivateUsage]
            model_id, cancelled=lambda: bool(calls), progress=lambda done: calls.append(done)
        )


def test_an_unreadable_file_changes_nothing(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    os.utime(world.repo() / "m-Q4_K_M.gguf", ns=(1, 1))

    def broken(*_: object) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(world.app.storage, "hash_file", broken)
    world.syncer.rescan(Ctx())
    assert world.file(model_id, "m-Q4_K_M.gguf")["local_state"] == "present"


def test_the_planner_thread_plans_and_comes_back_after_a_swap(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.waiting import eventually

    model_id = world.add(REPO, GGUF)
    world.db.execute("DELETE FROM units")
    answers = [None, 1]
    asked: list[str] = []

    def enqueue(request: Any) -> int | None:
        asked.append(request.unit_key)
        return answers.pop(0) if answers else 1

    monkeypatch.setattr(world.app.queue, "enqueue", enqueue)
    syncer = world.syncer
    syncer.start()
    try:
        # A model without any download is planned at the start, and again after a swap was running.
        eventually(lambda: len(asked) >= 6, timeout=5)
        eventually(syncer.idle)
        asked.clear()
        syncer.plan_later(model_id)
        eventually(lambda: asked and syncer.idle())
        monkeypatch.setattr(syncer, "plan", lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
        syncer.plan_later(model_id)
        eventually(syncer.idle)
    finally:
        syncer.stop()


def test_large_files_are_hashed_in_the_background(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from lllmm.core import sync
    from tests.support.waiting import eventually

    model_id = world.add(REPO, GGUF)
    world.download()
    world.write("m-Q4_K_M.gguf", b"mine")
    world.sync()
    monkeypatch.setattr(sync, "_HASH_LATER", 1)
    world.syncer.start()
    try:
        world.syncer.overwrite(model_id, [world.file_id(model_id, "m-Q4_K_M.gguf"), 9999])
        eventually(lambda: "Q4_K_M" in world.units() and world.syncer.idle())
    finally:
        world.syncer.stop()
    assert world.disk()["m-Q4_K_M.gguf"] == b"mine"


def test_planning_a_model_that_is_gone(world: World) -> None:
    world.syncer.plan(12345)
    world.syncer.overwrite(12345, [1])
