from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from lllmm.config import Config
from lllmm.domain import InvalidInput, NotFound, Priority, UnitStatus
from lllmm.services.downloads import Downloads
from tests.support.fakehub import FakeHub
from tests.support.urlprovider import Bench, blob
from tests.support.waiting import eventually

S = UnitStatus


@pytest.fixture
def bench(config: Config, hub: FakeHub) -> Iterator[Bench]:
    bench = Bench(config, hub)
    yield bench
    bench.close()


@pytest.fixture
def downloads(bench: Bench) -> Downloads:
    return Downloads(bench.db, bench.queue)


def add(bench: Bench, name: str, priority: str = "normal") -> tuple[int, int]:
    model = bench.add_model(f"a/{name}", {f"{name}.gguf": blob()}, priority=priority)
    return model, bench.enqueue(model)


def order(downloads: Downloads) -> list[str]:
    return [g["repo_id"].removeprefix("a/") for g in downloads.listing(1, 50)["items"]]


def statuses(bench: Bench, model: int) -> list[str]:
    return [r["status"] for r in bench.db.all("SELECT status FROM units WHERE model_id = ? ORDER BY rank", (model,))]


def test_empty(downloads: Downloads) -> None:
    assert downloads.listing(1, 50) == {"items": [], "page": 1, "page_size": 50, "total": 0}


def test_lists_in_the_order_the_queue_runs(bench: Bench, downloads: Downloads) -> None:
    add(bench, "low", "low")
    add(bench, "first")
    add(bench, "second")
    _, held = add(bench, "held", "high")
    _, active = add(bench, "active", "low")
    add(bench, "high", "high")
    bench.queue.act(held, "pause")
    bench.db.execute("UPDATE units SET status = 'downloading' WHERE id = ?", (active,))
    assert order(downloads) == ["active", "high", "first", "second", "low", "held"]
    pages = [downloads.listing(page, 4) for page in (1, 2, 3)]
    assert [len(p["items"]) for p in pages] == [4, 2, 0]
    assert {p["total"] for p in pages} == {6}


def test_group_and_unit_totals(bench: Bench, downloads: Downloads) -> None:
    model = bench.add_model("a/a", {"x": blob(3000), "y": blob(2000), "z": blob(1000)})
    bench.enqueue(model, ["z"], key="z", rank=2)
    unit = bench.enqueue(model, ["y", "x"], key="xy", rank=1)
    bench.db.execute("UPDATE unit_files SET bytes_done = 700 WHERE unit_id = ?", (unit,))
    group = downloads.listing(1, 50)["items"][0]
    assert (group["model_id"], group["priority"], group["size"], group["bytes_done"]) == (
        model, Priority.NORMAL, 6000, 1400,
    )  # fmt: skip
    first, second = group["units"]
    assert (first["label"], first["size"], first["status"], first["reason"]) == ("xy", 5000, S.QUEUED, None)
    assert [f["path"] for f in first["files"]] == ["x", "y"] and second["label"] == "z"


def test_shows_the_reason(bench: Bench, downloads: Downloads) -> None:
    bench.settings.update({"quota_bytes": 100})
    _, unit = add(bench, "a")
    bench.queue.start()
    bench.wait(unit, S.WAITING_SPACE)
    shown = downloads.listing(1, 50)["items"][0]["units"][0]
    assert shown["reason"] == {"code": "quota", "text": "Needs 4 kB more quota."}


def test_finished_downloads_are_not_listed(bench: Bench, downloads: Downloads) -> None:
    _, unit = add(bench, "a")
    bench.queue.start()
    bench.wait(unit, S.DONE)
    assert downloads.listing(1, 50)["total"] == 0


def test_actions_on_a_model_skip_what_makes_no_sense(bench: Bench, downloads: Downloads) -> None:
    model = bench.add_model("a/a", {"x": blob(), "y": blob(), "z": blob()})
    x, y, z = (bench.enqueue(model, [p], key=p, rank=i) for i, p in enumerate("xyz"))
    bench.db.execute("UPDATE units SET status = 'failed' WHERE id = ?", (x,))
    bench.db.execute("UPDATE units SET status = 'swapping' WHERE id = ?", (z,))
    downloads.act_on_model(model, "pause")
    assert statuses(bench, model) == ["failed", "paused", "swapping"]
    downloads.act_on_model(model, "resume")
    assert statuses(bench, model) == ["failed", "queued", "swapping"]
    downloads.act_on_model(model, "retry")
    assert statuses(bench, model) == ["queued", "queued", "swapping"]
    downloads.act_on_model(model, "cancel")
    assert statuses(bench, model) == ["cancelled", "cancelled", "swapping"]
    assert bench.status(y) is S.CANCELLED


def test_action_on_one_unit(bench: Bench, downloads: Downloads) -> None:
    _, unit = add(bench, "a")
    downloads.act_on_unit(unit, "pause")
    assert bench.status(unit) is S.PAUSED


def test_move_to_top_stays_within_the_priority(bench: Bench, downloads: Downloads) -> None:
    add(bench, "high", "high")
    add(bench, "one")
    two, _ = add(bench, "two")
    low, _ = add(bench, "low", "low")
    downloads.act_on_model(two, "move_to_top")
    assert order(downloads) == ["high", "two", "one", "low"]
    downloads.act_on_model(two, "move_to_top")
    downloads.act_on_model(low, "move_to_top")
    assert order(downloads) == ["high", "two", "one", "low"]


def test_order_survives_a_restart(bench: Bench, downloads: Downloads) -> None:
    add(bench, "one")
    two, _ = add(bench, "two")
    downloads.act_on_model(two, "move_to_top")
    again: Any = Downloads(bench.db, bench.new_queue())
    assert order(again) == ["two", "one"]
    bench.settings.update({"parallel_downloads": 1})
    bench.queue = bench.new_queue()
    bench.queue.start()
    eventually(lambda: len(bench.provider.resolved) == 2)
    assert bench.provider.resolved == ["two.gguf", "one.gguf"]


@pytest.mark.parametrize("action", ["pause", "move_to_top"])
def test_unknown_model(downloads: Downloads, action: str) -> None:
    with pytest.raises(NotFound):
        downloads.act_on_model(9, action)


def test_unknown_action(bench: Bench, downloads: Downloads) -> None:
    model, _ = add(bench, "a")
    with pytest.raises(InvalidInput):
        downloads.act_on_model(model, "explode")
