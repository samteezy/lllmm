"""Choosing, deleting, blocking and resolving files."""

from __future__ import annotations

from typing import Any

import pytest

from lllmm.domain import Conflict, InvalidInput, NotFound
from tests.unit.test_sync import GGUF, REPO, World, blob, parts, sha, world

__all__ = ["world"]

TWO = {"m-Q4_K_M.gguf": blob("q4"), "m-Q4_K_S.gguf": blob("qs"), "m-Q8_0.gguf": blob("q8"), "README.md": b"x"}


def mirrored(world: World, files: dict[str, bytes] = GGUF) -> int:
    model_id = world.add(REPO, files)
    world.download()
    return model_id


def listed(world: World, model_id: int) -> dict[str, Any]:
    items = world.app.files.listing(
        model_id, q=None, category=None, status=None, selected=None, page=1, page_size=100
    )["items"]
    return {f["path"]: f for f in items}


def selected(world: World) -> set[str]:
    return {r["path"] for r in world.db.all("SELECT path FROM files WHERE selected")}


def test_adding_and_removing_quants(world: World) -> None:
    world.app.settings.update({"default_quants": [["Q4_K_M", "Q4_K_S"]]})
    model_id = mirrored(world, TWO)
    world.app.files.update_selection(model_id, {"add_quants": ["q8_0", "Q9"]})
    assert "m-Q8_0.gguf" in world.units()["Q8_0"]
    world.app.files.update_selection(model_id, {"remove_quants": ["Q4_K_M", "Q8_0"]})
    # The fallback is not picked up in place of what was removed.
    assert selected(world) == {"README.md"}
    assert world.units() == {}
    assert world.app.models.detail(model_id)["wanted_quants"] == [["Q9"]]
    assert set(world.disk()) == {"m-Q4_K_M.gguf", "README.md"}


def test_a_quant_that_several_models_share_is_chosen_file_by_file(world: World) -> None:
    model_id = mirrored(world, {"a-Q2.gguf": blob("a"), "b-Q2.gguf": blob("b")})
    world.app.files.update_selection(model_id, {"add_quants": ["Q2"]})
    assert selected(world) == {"a-Q2.gguf", "b-Q2.gguf"}
    assert world.app.models.detail(model_id)["wanted_quants"] == [["Q4_K_M"]]
    world.app.files.update_selection(model_id, {"remove_quants": ["Q2"]})
    assert selected(world) == set()


def test_ticking_single_files_and_bad_ids(world: World) -> None:
    model_id = mirrored(world)
    other = world.add("acme/other", GGUF)
    mine = world.file_id(model_id, "README.md")
    theirs = world.file_id(other, "README.md")
    world.app.files.update_selection(model_id, {"deselect_files": [mine]})
    assert world.file(model_id, "README.md")["override"] == 0
    world.app.files.update_selection(model_id, {"select_files": [mine]})
    assert world.file(model_id, "README.md")["override"] == 1
    for patch in ({"select_files": [theirs]}, {"deselect_files": [theirs]}):
        with pytest.raises(NotFound):
            world.app.files.update_selection(model_id, patch)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        world.app.files.set_category(model_id, theirs, "other")
    assert world.file(other, "README.md")["category_override"] is None
    assert world.app.files.set_category(model_id, mine, "other")["category"] == "other"
    assert world.app.files.set_category(model_id, mine, None)["category"] == "small"


def test_deleting_a_file_keeps_it_away(world: World) -> None:
    model_id = mirrored(world)
    mmproj = world.file_id(model_id, "mmproj-F16.gguf")
    assert world.app.files.delete(model_id, {"file_ids": [mmproj, mmproj]}) == {
        "deleted_files": 1, "freed_bytes": 3000,
    }  # fmt: skip
    world.sync()
    assert "mmproj-F16.gguf" not in world.disk()
    assert world.units() == {}
    assert world.file(model_id, "mmproj-F16.gguf")["override"] == 0
    assert world.activity("deleted") == ["Deleted 1 file."]


def test_delete_and_block(world: World) -> None:
    model_id = mirrored(world)
    mmproj = world.file_id(model_id, "mmproj-F16.gguf")
    world.app.files.delete(model_id, {"file_ids": [mmproj], "block": True})
    world.app.files.delete(model_id, {"file_ids": [mmproj], "block": True})
    assert [b["pattern"] for b in world.app.files.blocks(model_id)["items"]] == ["mmproj-F16.gguf"]
    assert world.file(model_id, "mmproj-F16.gguf")["status"] == "blocked"


@pytest.mark.parametrize("block", [False, True])
def test_deleting_a_quant(world: World, block: bool) -> None:
    world.app.settings.update({"default_quants": [["Q4_K_M", "Q4_K_S"]]})
    model_id = mirrored(world, TWO)
    result = world.app.files.delete(model_id, {"quant": "q4_k_m", "block": block})
    assert result == {"deleted_files": 1, "freed_bytes": 3000}
    world.sync()
    assert world.units() == {}
    assert set(world.disk()) == {"README.md"}
    assert bool(world.app.files.blocks(model_id)["items"]) is block


def test_deleting_a_quant_chosen_by_hand(world: World) -> None:
    model_id = mirrored(world, {"a-Q2.gguf": blob("a"), "b-Q2.gguf": blob("b")})
    world.app.files.update_selection(model_id, {"add_quants": ["Q2"]})
    world.download()
    assert world.app.files.delete(model_id, {"quant": "Q2"})["deleted_files"] == 2
    assert selected(world) == set()


def test_deleting_part_of_a_download_cancels_it(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    ids = [world.file_id(model_id, "m-Q4_K_M.gguf")]
    assert world.app.files.delete(model_id, {"file_ids": ids}) == {"deleted_files": 0, "freed_bytes": 0}
    assert "Q4_K_M" not in world.units()
    assert world.app.files.delete(model_id, {"file_ids": []}) == {"deleted_files": 0, "freed_bytes": 0}


def test_a_conflicting_file_can_be_deleted(world: World) -> None:
    world.write("m-Q4_K_M.gguf", b"someone's")
    model_id = world.add(REPO, GGUF)
    ids = [world.file_id(model_id, "m-Q4_K_M.gguf")]
    assert world.app.files.delete(model_id, {"file_ids": ids})["freed_bytes"] == 9
    assert "m-Q4_K_M.gguf" not in world.disk()


def test_bad_deletions(world: World) -> None:
    model_id = mirrored(world)
    for request in ({}, {"file_ids": [1], "quant": "Q4_K_M"}):
        with pytest.raises(InvalidInput):
            world.app.files.delete(model_id, request)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        world.app.files.delete(model_id, {"quant": "Q2"})
    with pytest.raises(NotFound):
        world.app.files.delete(model_id, {"file_ids": [999]})
    assert set(world.disk()) == set(GGUF)


def test_a_file_that_cannot_be_deleted_is_reported(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = mirrored(world)

    def refuse(*_: object) -> int:
        raise OSError(13, "Denied")

    monkeypatch.setattr(world.app.storage, "delete", refuse)
    with pytest.raises(Conflict, match="Could not delete README.md"):
        world.app.files.delete(model_id, {"file_ids": [world.file_id(model_id, "README.md")]})
    assert world.file(model_id, "README.md")["local_state"] == "present"


def test_nothing_is_deleted_while_a_swap_cannot_finish(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = mirrored(world)

    def stuck(*_: object) -> None:
        raise Conflict("Files are being replaced.")

    monkeypatch.setattr(world.app.queue, "cancel_files", stuck)
    with pytest.raises(Conflict):
        world.app.files.delete(model_id, {"quant": "Q4_K_M"})
    with pytest.raises(Conflict):
        world.app.models.remove(model_id, True)
    assert set(world.disk()) == set(GGUF)
    assert world.db.scalar("SELECT count(*) FROM models") == 1


def edited(world: World) -> tuple[int, int]:
    """A file edited by hand while the source moved on."""
    model_id = mirrored(world)
    world.write("m-Q4_K_M.gguf", b"mine")
    world.push(REPO, {**GGUF, "m-Q4_K_M.gguf": blob("newer")})
    world.sync()
    return model_id, world.file_id(model_id, "m-Q4_K_M.gguf")


def test_download_over_a_conflict_records_what_is_there(world: World) -> None:
    model_id, file_id = edited(world)
    world.app.files.resolve(model_id, {"file_ids": [file_id], "action": "download"})
    row = world.file(model_id, "m-Q4_K_M.gguf")
    assert (row["local_state"], row["local_hash"], row["local_size"]) == ("present", sha(b"mine"), 4)
    assert world.disk()["m-Q4_K_M.gguf"] == b"mine"  # until the new one is verified
    assert world.units() == {"Q4_K_M": ["m-Q4_K_M.gguf"]}


def test_keep_mine_lasts_until_the_source_changes(world: World) -> None:
    model_id, file_id = edited(world)
    world.app.files.resolve(model_id, {"file_ids": [file_id], "action": "keep_local"})
    shown = listed(world, model_id)["m-Q4_K_M.gguf"]
    assert (shown["status"], shown["local_hash"]) == ("up_to_date", None)
    world.sync()
    assert world.units() == {}
    # Changed again by hand: ask again.
    world.write("m-Q4_K_M.gguf", b"mine, second edit")
    world.sync()
    assert listed(world, model_id)["m-Q4_K_M.gguf"]["status"] == "conflict"


def test_download_again_what_is_missing(world: World) -> None:
    model_id = mirrored(world)
    (world.repo() / "m-Q4_K_M.gguf").unlink()
    world.sync()
    file_id = world.file_id(model_id, "m-Q4_K_M.gguf")
    world.db.execute("UPDATE files SET override = 0 WHERE id = ?", (file_id,))
    world.db.execute("UPDATE files SET selected = 0 WHERE id = ?", (file_id,))
    world.app.files.resolve(model_id, {"file_ids": [file_id], "action": "download"})
    assert world.units() == {"Q4_K_M": ["m-Q4_K_M.gguf"]}


def test_resolving_what_cannot_be(world: World) -> None:
    model_id, file_id = edited(world)
    resolve = world.app.files.resolve
    world.db.execute("UPDATE models SET upstream_state = 'removed'")
    with pytest.raises(Conflict, match="Nothing can be downloaded"):
        resolve(model_id, {"file_ids": [file_id], "action": "download"})
    world.db.execute("UPDATE models SET upstream_state = 'ok'")
    for column, message in (("upstream = 0", "no longer available"), ("blocked = 1", "block list")):
        world.db.execute(f"UPDATE files SET {column} WHERE id = ?", (file_id,))
        with pytest.raises(Conflict, match=message):
            resolve(model_id, {"file_ids": [file_id], "action": "download"})
        world.db.execute("UPDATE files SET upstream = 1, blocked = 0 WHERE id = ?", (file_id,))
    (world.repo() / "m-Q4_K_M.gguf").unlink()
    with pytest.raises(Conflict, match="not there any more"):
        resolve(model_id, {"file_ids": [file_id], "action": "keep_local"})
    (world.repo() / "m-Q4_K_M.gguf").symlink_to("/etc/hostname")
    with pytest.raises(Conflict, match="in the way"):
        resolve(model_id, {"file_ids": [file_id], "action": "keep_local"})
    # A file without a question is left as it is.
    resolve(model_id, {"file_ids": [world.file_id(model_id, "README.md")], "action": "keep_local"})
    (world.repo() / "m-Q4_K_M.gguf").unlink()
    resolve(model_id, {"file_ids": [file_id], "action": "download"})
    assert world.units() == {"Q4_K_M": ["m-Q4_K_M.gguf"]}


def test_blocking_cancels_downloads_and_can_be_undone(world: World) -> None:
    model_id = world.add(REPO, parts(2, "x"))
    rule = world.app.files.add_block(model_id, "*00002*")
    # The set cannot be completed, but the part that may still be fetched is.
    assert "m-Q4_K_M-00002-of-00002.gguf" not in str(world.units())
    with pytest.raises(Conflict):
        world.app.files.add_block(model_id, "*00002*")
    world.app.files.remove_block(model_id, rule["id"])
    assert world.units() == {"Q4_K_M": sorted(parts(2, "x"))}
    with pytest.raises(NotFound):
        world.app.files.remove_block(model_id, rule["id"])


def test_listing_filters(world: World) -> None:
    model_id = mirrored(world)
    found = world.app.files.listing(
        model_id, q="mmproj", category="mmproj", status="up_to_date", selected=True, page=1, page_size=10
    )
    assert found["total"] == 1
    with pytest.raises(NotFound):
        world.app.files.blocks(999)
