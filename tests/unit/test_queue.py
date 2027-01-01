from __future__ import annotations

import errno
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from lllmm.config import Config
from lllmm.core.queue import UnitQueue
from lllmm.core.storage import PARTS, FileStorage
from lllmm.domain import (
    Conflict,
    InvalidInput,
    NotFound,
    ProviderError,
    RateLimited,
    RepoNotFound,
    UnitStatus,
)
from tests.support.fakehub import FakeHub
from tests.support.urlprovider import Bench, blob
from tests.support.waiting import eventually

S = UnitStatus


@pytest.fixture
def bench(config: Config, hub: FakeHub) -> Iterator[Bench]:
    bench = Bench(config, hub)
    yield bench
    bench.close()


def parts(bench: Bench) -> list[str]:
    folder = bench.root / PARTS
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def cleared(bench: Bench) -> None:
    """Partial files go just after the unit is recorded as done."""
    eventually(lambda: parts(bench) == [], what="partial files removed")


def started(bench: Bench) -> Bench:
    bench.queue.start()
    return bench


# Downloading


def test_downloads_a_unit_and_records_it(bench: Bench) -> None:
    files = {"model-00001.gguf": blob(), "model-00002.gguf": blob(), "sub/README.md": b"hi", "empty": b""}
    model = bench.add_model("a/a", files)
    unit = bench.enqueue(model)
    assert bench.status(unit) is S.QUEUED
    started(bench).wait(unit, S.DONE)
    for path, data in files.items():
        assert bench.path(model, path).read_bytes() == data
        row = bench.record(model, path)
        assert row["local_state"] == "present" and row["local_hash"] == row["hash"]
        assert row["local_size"] == len(data)
        assert row["local_mtime_ns"] == bench.path(model, path).stat().st_mtime_ns
        assert row["status"] == "up_to_date"
    info = bench.db.one("SELECT status, last_changed_at FROM models WHERE id = ?", (model,))
    assert info is not None and info["status"] == "up_to_date" and info["last_changed_at"]
    assert bench.messages()[-1] == "main: 4 files downloaded."
    cleared(bench)
    assert bench.unit(unit)["journal"] is None
    assert bench.space.snapshot()["reserved_bytes"] == 0
    assert bench.queue.speed() == 0


def test_one_model_fills_the_slots_before_the_next(bench: Bench) -> None:
    bench.provider.holding = True
    first = bench.add_model("a/first", {"a1": blob(), "a2": blob(), "a3": blob()})
    second = bench.add_model("a/second", {"b1": blob(), "b2": blob()})
    one = bench.enqueue(first)
    two = bench.enqueue(second)
    started(bench)
    assert sorted(bench.resolved(2)) == ["a1", "a2"]
    bench.provider.release("a1")
    assert bench.resolved(3)[2] == "a3"
    assert bench.status(two) is S.QUEUED
    # The first model now has fewer files left than there are slots.
    bench.provider.release("a2")
    assert bench.resolved(4)[3] == "b1"
    assert bench.status(one) is S.DOWNLOADING and bench.status(two) is S.DOWNLOADING
    bench.provider.release_all()
    bench.wait(two, S.DONE)
    bench.wait(one, S.DONE)


def test_units_of_a_model_run_by_rank(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 1})
    model = bench.add_model("a/a", {"x": blob(), "y": blob()})
    bench.enqueue(model, ["x"], key="x", rank=2)
    unit = bench.enqueue(model, ["y"], key="y", rank=1)
    started(bench).wait(unit, S.DONE)
    assert bench.resolved(2) == ["y", "x"]


def test_priority_then_position_and_no_interrupting(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 1})
    bench.provider.holding = True
    normal = bench.add_model("a/normal", {"n1": blob(), "n2": blob()})
    later = bench.add_model("a/later", {"l": blob()})
    low = bench.add_model("a/low", {"w": blob()}, priority="low")
    for model in (low, normal, later):
        bench.enqueue(model)
    started(bench)
    assert bench.resolved(1) == ["n1"]
    high = bench.add_model("a/high", {"h": blob()}, priority="high")
    bench.enqueue(high)
    bench.queue.move_to_top(later)
    assert bench.provider.resolved == ["n1"]
    for number, path in enumerate(["n1", "h", "l", "n2", "w"], start=1):
        assert bench.resolved(number)[-1] == path
        bench.provider.release(path)


def test_changing_the_limit_while_running(bench: Bench) -> None:
    bench.provider.holding = True
    bench.settings.update({"parallel_downloads": 1})
    model = bench.add_model("a/a", {f"f{i}": blob() for i in range(10)})
    unit = bench.enqueue(model)
    started(bench)
    assert bench.resolved(1) == ["f0"]
    bench.settings.update({"parallel_downloads": 8})
    assert len(bench.resolved(8)) == 8
    bench.settings.update({"parallel_downloads": 2})
    # Lowering lets the running files finish, and starts nothing until below the new limit.
    for i in range(6):
        bench.provider.release(f"f{i}")
    eventually(lambda: sum(1 for f in bench.db.all("SELECT verified FROM unit_files") if f[0]) == 6)
    bench.queue.poke()
    assert len(bench.provider.resolved) == 8
    bench.provider.release("f6")
    assert len(bench.resolved(9)) == 9
    bench.provider.release_all()
    bench.wait(unit, S.DONE)
    assert len(bench.provider.resolved) == 10


def test_speed_and_saved_progress_while_downloading(bench: Bench) -> None:
    bench.hub.bytes_per_second = 100_000
    model = bench.add_model("a/a", {"big": blob(400_000)})
    unit = bench.enqueue(model)
    started(bench)
    eventually(lambda: bench.queue.speed(unit) > 0)
    assert bench.queue.speed() >= bench.queue.speed(unit) * 0.5
    assert bench.queue.speed(unit + 1) == 0
    eventually(lambda: 0 < bench.db.scalar("SELECT bytes_done FROM unit_files") < 400_000)
    bench.queue.act(unit, "cancel")
    assert bench.status(unit) is S.CANCELLED


# Space


def test_two_large_units_compete_for_the_same_space(bench: Bench) -> None:
    bench.settings.update({"quota_bytes": 10_000})
    bench.provider.holding = True
    first = bench.add_model("a/first", {"a": blob(8000)})
    second = bench.add_model("a/second", {"b": blob(7000)})
    small = bench.add_model("a/small", {"c": blob(1500)})
    one, two, three = (bench.enqueue(m) for m in (first, second, small))
    started(bench)
    # The smaller one behind the held one still runs.
    assert sorted(bench.resolved(2)) == ["a", "c"]
    bench.wait(two, S.WAITING_SPACE)
    assert bench.reason(two) == "Needs 5 kB more quota."
    assert bench.record(second, "b")["status"] == "waiting_space"
    assert "main is waiting for space. Needs 5 kB more quota." in bench.messages()
    bench.provider.release_all()
    bench.wait(one, S.DONE)
    bench.wait(three, S.DONE)
    assert bench.status(two) is S.WAITING_SPACE

    # Space is freed: deleting a file and poking is all it takes.
    bench.storage.delete("huggingface", "a/first", ["a"])
    bench.db.execute("UPDATE files SET local_state = 'absent', local_size = NULL WHERE model_id = ?", (first,))
    bench.queue.poke()
    bench.wait(two, S.DONE)
    assert sum(1 for m in bench.messages() if "waiting for space" in m) == 1


def test_waiting_units_are_tried_again_now_and_then(bench: Bench) -> None:
    bench.options["recheck"] = 0.05
    bench.queue = bench.new_queue()
    bench.db.set_setting("quota_bytes", 10)
    unit = bench.enqueue(bench.add_model("a/a", {"a": blob()}))
    started(bench).wait(unit, S.WAITING_SPACE)
    bench.db.set_setting("quota_bytes", None)
    bench.wait(unit, S.DONE)


def test_disk_space_holds_a_unit(bench: Bench) -> None:
    bench.settings.update({"reserve_bytes": 10**18})
    unit = bench.enqueue(bench.add_model("a/a", {"a": blob()}))
    started(bench).wait(unit, S.WAITING_SPACE)
    assert "more free disk space" in bench.reason(unit)
    bench.settings.update({"reserve_bytes": 0})
    bench.wait(unit, S.DONE)


# Stopping and continuing


def test_stop_and_continue_from_the_partial_file(bench: Bench) -> None:
    data = blob(600_000)
    bench.hub.bytes_per_second = 400_000
    model = bench.add_model("a/a", {"big": data})
    unit = bench.enqueue(model)
    started(bench)
    part = bench.storage.part_path(unit, "big")
    eventually(lambda: part.exists() and part.stat().st_size > 100_000)
    bench.queue.stop()
    assert bench.status(unit) is S.QUEUED
    assert bench.space.snapshot()["reserved_bytes"] == 0
    have = part.stat().st_size
    assert bench.db.scalar("SELECT bytes_done FROM unit_files") > 0
    bench.hub.bytes_per_second = None
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    assert bench.path(model, "big").read_bytes() == data
    assert bench.provider.resolved == ["big", "big"]
    assert bench.hub.requests[-1].headers["range"] == f"bytes={have}-"


def test_finished_bytes_are_not_fetched_again(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 1})
    bench.provider.holding = True
    model = bench.add_model("a/a", {"one": blob(), "two": blob()})
    unit = bench.enqueue(model)
    started(bench)
    bench.provider.release("one")
    bench.resolved(2)
    bench.queue.stop()
    bench.provider.release_all()
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    assert bench.hub.bytes_sent == 8000 and bench.provider.resolved.count("one") == 1


def test_a_crash_leaves_downloading_units_and_start_resumes_them(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    bench.db.execute("UPDATE units SET status = 'downloading', disk_bytes = 5 WHERE id = ?", (unit,))
    (bench.root / PARTS / "999").mkdir(parents=True)
    started(bench).wait(unit, S.DONE)
    cleared(bench)


def test_cancel_files_stops_the_download_and_removes_parts(bench: Bench) -> None:
    bench.hub.bytes_per_second = 200_000
    model = bench.add_model("a/a", {"big": blob(2_000_000), "other": blob()})
    big = bench.enqueue(model, ["big"], key="big")
    other = bench.enqueue(model, ["other"], key="other", rank=1)
    started(bench)
    eventually(lambda: bench.storage.part_size(big, "big") > 0)
    bench.queue.cancel_files(model, ["big"])
    assert bench.status(big) is S.CANCELLED and str(big) not in parts(bench)
    assert bench.record(model, "big")["status"] == "not_downloaded"
    bench.wait(other, S.DONE)
    bench.queue.cancel_files(model)
    assert bench.status(other) is S.DONE


def test_cancel_files_without_a_folder(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    (bench.root / ".lllmm-root").unlink()
    bench.queue.cancel_files(model)
    assert bench.status(unit) is S.CANCELLED


def test_unmounted_folder_stops_everything(bench: Bench) -> None:
    bench.hub.bytes_per_second = 200_000
    data = blob(400_000)
    model = bench.add_model("a/a", {"big": data})
    unit = bench.enqueue(model)
    started(bench)
    eventually(lambda: bench.storage.part_size(unit, "big") > 0)
    (bench.root / ".lllmm-root").unlink()
    bench.wait(unit, S.QUEUED)
    assert bench.unit(unit)["attempts"] == 0
    bench.hub.bytes_per_second = None
    (bench.root / ".lllmm-root").touch()
    bench.wait(unit, S.DONE)


def test_a_rescan_after_a_folder_change_holds_downloads(bench: Bench) -> None:
    bench.db.set_setting("rescan_needed", True)
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench)
    assert bench.status(unit) is S.QUEUED and bench.provider.resolved == []
    bench.db.set_setting("rescan_needed", False)
    bench.queue.poke()
    bench.wait(unit, S.DONE)


def test_start_twice_and_stop_twice(bench: Bench) -> None:
    bench.queue.start()
    bench.queue.start()
    bench.queue.stop()
    bench.queue.stop()


# Failures


def waits(bench: Bench, unit: int, attempt: int) -> float:
    eventually(lambda: bench.unit(unit)["attempts"] == attempt and bench.status(unit) is S.QUEUED)
    return bench.clock.monotonic()


def test_retries_with_growing_waits_then_gives_up(bench: Bench) -> None:
    bench.provider.errors = [ProviderError("The source did not answer.") for _ in range(5)]
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    started(bench)
    for attempt, seconds in enumerate([10, 60, 300, 900], start=1):
        now = waits(bench, unit, attempt)
        due = bench.db.scalar("SELECT unixepoch(next_attempt_at) FROM units")
        assert seconds - 3 <= due - now <= seconds + 1
        assert bench.reason(unit) == "The source did not answer."
        assert len(bench.provider.resolved) == attempt
        bench.clock.extra += seconds
        bench.queue.poke()
    bench.wait(unit, S.FAILED)
    assert bench.reason(unit) == "The source did not answer. Stopped after 5 tries."
    assert bench.record(model, "f")["status"] == "failed"
    bench.queue.act(unit, "retry")
    bench.wait(unit, S.DONE)
    assert bench.unit(unit)["attempts"] == 0


def test_retry_now_skips_the_wait(bench: Bench) -> None:
    bench.hub.corrupt.add("f")
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench)
    waits(bench, unit, 1)
    assert "checksum" in bench.reason(unit)
    bench.hub.corrupt.clear()
    bench.queue.act(unit, "retry")
    bench.wait(unit, S.DONE)


def test_files_failing_together_count_once(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 4})
    bench.provider.holding = True
    bench.hub.cut_next = 4
    unit = bench.enqueue(bench.add_model("a/a", {f"f{i}": blob() for i in range(4)}))
    started(bench)
    bench.resolved(4)
    bench.provider.release_all()
    waits(bench, unit, 1)
    assert bench.unit(unit)["attempts"] == 1


@pytest.mark.parametrize(
    ("trouble", "code", "text"),
    [
        ("gone", "file_gone", "Sync this model again"),
        ("gated", "repo_gated", "Gated"),
        ("not_found", "repo_not_found", "Not found"),
    ],
)
def test_permanent_errors_fail_at_once(bench: Bench, trouble: str, code: str, text: str) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    if trouble == "gone":
        bench.hub.repos["a/a"].commits[bench.unit(unit)["commit_sha"]] = {}
    elif trouble == "gated":
        bench.hub.repos["a/a"].gated = True
    else:
        bench.provider.errors = [RepoNotFound("Not found, private or misspelled.")]
    started(bench).wait(unit, S.FAILED)
    assert bench.unit(unit)["reason_code"] == code and text in bench.reason(unit)
    assert len(bench.provider.resolved) == 1 and bench.unit(unit)["attempts"] == 0


def test_one_failed_file_stops_its_siblings_but_not_the_queue(bench: Bench) -> None:
    bench.provider.holding = True
    model = bench.add_model("a/a", {"a": blob(), "b": blob()})
    other = bench.enqueue(bench.add_model("a/b", {"c": blob()}))
    unit = bench.enqueue(model)
    bench.db.execute("UPDATE models SET position = 0 WHERE id = ?", (model,))
    started(bench)
    bench.resolved(2)
    del bench.hub.repos["a/a"].commits[bench.unit(unit)["commit_sha"]]["a"]
    bench.provider.release("a")
    bench.wait(unit, S.FAILED)
    bench.provider.release_all()
    bench.wait(other, S.DONE)


def test_unsafe_path_is_refused_before_downloading(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    bench.db.execute("UPDATE unit_files SET path = '../../escape'")
    started(bench).wait(unit, S.FAILED)
    assert bench.provider.resolved == [] and "not allowed" not in bench.reason(unit)


def test_unknown_source_and_unexpected_errors(bench: Bench) -> None:
    bench.provider.errors = [ValueError("boom")]
    first = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench)
    waits(bench, first, 1)
    assert "unexpected" in bench.reason(first)
    second = bench.add_model("a/b", {"g": blob()})
    bench.db.execute("UPDATE models SET provider = 'elsewhere' WHERE id = ?", (second,))
    unit = bench.enqueue(second)
    bench.wait(unit, S.FAILED)
    assert "no source" in bench.reason(unit)


def test_rate_limit_pauses_the_source_without_counting(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 1})
    bench.provider.errors = [RateLimited("slow down", retry_after=100)]
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    other = bench.enqueue(bench.add_model("a/b", {"g": blob()}))
    started(bench)
    eventually(lambda: bench.gate.remaining("huggingface") > 90 and bench.unit(unit)["reason_text"])
    bench.wait(unit, S.QUEUED)
    assert "slow down" in bench.reason(unit)
    assert bench.unit(unit)["attempts"] == 0 and bench.status(other) is S.QUEUED
    assert len(bench.provider.resolved) == 1
    bench.clock.extra += 101
    bench.queue.poke()
    bench.wait(unit, S.DONE)
    bench.wait(other, S.DONE)


def test_the_dispatcher_survives_its_own_errors(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    real = bench.space.reserve
    calls: list[int] = []

    def once_broken(unit_id: int) -> Any:
        calls.append(unit_id)
        if len(calls) == 1:
            raise RuntimeError("broken")
        return real(unit_id)

    monkeypatch.setattr(bench.space, "reserve", once_broken)
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench).wait(unit, S.DONE)


# Enqueue and actions


def test_same_content_changes_nothing(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    bench.queue.act(unit, "pause")
    again = bench.queue.enqueue(bench.request(model, rank=3))
    assert again == unit and bench.status(unit) is S.PAUSED and bench.unit(unit)["rank"] == 3


def test_new_content_replaces_the_unit_and_keeps_matching_parts(bench: Bench) -> None:
    bench.settings.update({"parallel_downloads": 1})
    bench.provider.holding = True
    same, changed = blob(), blob()
    model = bench.add_model("a/a", {"same": same, "x": changed})
    unit = bench.enqueue(model)
    started(bench)
    bench.provider.release("same")
    bench.resolved(2)
    part = bench.storage.part_path(unit, "x")
    part.write_bytes(changed[:10])
    newer = blob()
    bench.push(model, {"same": same, "x": newer, "y": b"new"})
    bench.provider.holding = False
    bench.provider.release_all()
    bench.queue.stop()
    assert bench.queue.enqueue(bench.request(model)) == unit
    rows = {r["path"]: r for r in bench.db.all("SELECT * FROM unit_files")}
    assert sorted(rows) == ["same", "x", "y"] and rows["same"]["verified"] and not rows["x"]["verified"]
    assert not part.exists() or part.read_bytes() != changed[:10]
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    assert bench.path(model, "x").read_bytes() == newer
    assert bench.provider.resolved.count("same") == 1


def test_enqueue_replaces_a_running_unit(bench: Bench) -> None:
    bench.hub.bytes_per_second = 200_000
    model = bench.add_model("a/a", {"f": blob(1_000_000)})
    unit = bench.enqueue(model)
    started(bench)
    eventually(lambda: bench.storage.part_size(unit, "f") > 0)
    newer = blob()
    bench.push(model, {"f": newer})
    bench.hub.bytes_per_second = None
    assert bench.queue.enqueue(bench.request(model)) == unit
    bench.wait(unit, S.DONE)
    assert bench.path(model, "f").read_bytes() == newer


def test_a_failed_unit_runs_again_for_a_new_commit(bench: Bench) -> None:
    data = blob()
    model = bench.add_model("a/a", {"f": data})
    unit = bench.enqueue(model)
    bench.db.execute("UPDATE units SET status = 'failed', attempts = 5 WHERE id = ?", (unit,))
    assert bench.queue.enqueue(bench.request(model)) == unit and bench.status(unit) is S.FAILED
    bench.push(model, {"f": data})
    bench.queue.enqueue(bench.request(model))
    assert bench.status(unit) is S.QUEUED and bench.unit(unit)["attempts"] == 0


def test_units_writing_the_same_path_do_not_coexist(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob(), "g": blob()})
    old = bench.enqueue(model, ["f"], key="old")
    new = bench.enqueue(model, ["f", "g"], key="new")
    assert bench.status(old) is S.CANCELLED and bench.status(new) is S.QUEUED
    bench.db.execute("UPDATE units SET status = 'swapping' WHERE id = ?", (new,))
    assert bench.queue.enqueue(bench.request(model, key="new")) is None
    assert bench.queue.enqueue(bench.request(model, ["g"], key="third")) is None


def test_actions_that_make_no_sense(bench: Bench) -> None:
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    for action in ("resume", "retry"):
        with pytest.raises(Conflict):
            bench.queue.act(unit, action)
    bench.queue.act(unit, "pause")
    for action in ("pause", "retry"):
        with pytest.raises(Conflict):
            bench.queue.act(unit, action)
    bench.queue.act(unit, "resume")
    assert bench.status(unit) is S.QUEUED
    bench.db.execute("UPDATE units SET status = 'swapping' WHERE id = ?", (unit,))
    with pytest.raises(Conflict, match="put in place"):
        bench.queue.act(unit, "cancel")
    bench.db.execute("UPDATE units SET status = 'done' WHERE id = ?", (unit,))
    with pytest.raises(Conflict, match="finished"):
        bench.queue.act(unit, "cancel")
    with pytest.raises(NotFound):
        bench.queue.act(999, "pause")
    with pytest.raises(InvalidInput):
        bench.queue.act(unit, "explode")
    with pytest.raises(NotFound):
        bench.queue.move_to_top(999)


def test_pause_stops_a_running_download(bench: Bench) -> None:
    bench.hub.bytes_per_second = 200_000
    data = blob(600_000)
    model = bench.add_model("a/a", {"f": data})
    unit = bench.enqueue(model)
    started(bench)
    eventually(lambda: bench.storage.part_size(unit, "f") > 0)
    bench.queue.act(unit, "pause")
    eventually(lambda: bench.queue.speed() == 0)
    assert bench.status(unit) is S.PAUSED and bench.record(model, "f")["status"] == "paused"
    bench.hub.bytes_per_second = None
    bench.queue.act(unit, "resume")
    bench.wait(unit, S.DONE)
    assert bench.path(model, "f").read_bytes() == data


def test_status_changes_follow_the_rules(bench: Bench) -> None:
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    with pytest.raises(Conflict, match="cannot go"):
        bench.queue._move(unit, S.DONE)  # pyright: ignore[reportPrivateUsage]
    bench.queue._move(999, S.DONE)  # pyright: ignore[reportPrivateUsage]


# Swapping

OLD = {"a.gguf": b"a-old" * 500, "b.gguf": b"b-old" * 500, "c.gguf": b"c-old" * 500}
NEW = {"a.gguf": b"a-new" * 600, "b.gguf": b"b-new" * 600, "sub/d.gguf": b"d-new" * 600}


def downloaded(bench: Bench) -> int:
    model = bench.add_model("a/a", OLD)
    unit = bench.enqueue(model)
    started(bench).wait(unit, S.DONE)
    bench.queue.stop()
    return model


def update(bench: Bench, model: int) -> int:
    bench.push(model, NEW)
    return bench.enqueue(model, removes=("c.gguf",))


def holds(bench: Bench, model: int, expected: dict[str, bytes]) -> None:
    folder = bench.root / "huggingface" / bench.repo(model)
    found = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert found == expected


def test_update_replaces_the_set_and_removes_old_parts(bench: Bench) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    holds(bench, model, NEW)
    removed = bench.record(model, "c.gguf")
    assert removed["local_state"] == "absent" and removed["local_size"] is None
    assert bench.messages()[-1] == "main: 3 files updated."
    cleared(bench)


def test_a_unit_that_only_removes(bench: Bench) -> None:
    model = downloaded(bench)
    unit = bench.enqueue(model, [], removes=("c.gguf", "never-there"), key="tidy")
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    holds(bench, model, {k: v for k, v in OLD.items() if k != "c.gguf"})


def edit(bench: Bench, model: int, path: str, data: bytes = b"mine") -> None:
    full = bench.path(model, path)
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(data)


@pytest.mark.parametrize("path", ["a.gguf", "c.gguf", "sub/d.gguf"])
def test_an_edited_or_unknown_file_is_never_touched(bench: Bench, path: str) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    edit(bench, model, path)
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.FAILED)
    assert bench.reason(unit).startswith(f"{path} was changed or put here outside LLLMM")
    holds(bench, model, {**OLD, path: b"mine"})
    assert bench.record(model, path)["local_state"] == "conflict"
    assert any("failed" in m and path in m for m in bench.messages())
    # Once it is out of the way, the parts already downloaded are used.
    bench.path(model, path).unlink()
    fetched = len(bench.provider.resolved)
    bench.queue.act(unit, "retry")
    bench.wait(unit, S.DONE)
    holds(bench, model, NEW)
    assert len(bench.provider.resolved) == fetched


def test_same_size_edit_is_found_by_hash(bench: Bench) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    edit(bench, model, "a.gguf", b"X" * len(OLD["a.gguf"]))
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.FAILED)


def test_a_touched_but_unchanged_file_is_replaced(bench: Bench) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    os.utime(bench.path(model, "a.gguf"), ns=(1, 1))
    os.utime(bench.path(model, "c.gguf"), ns=(1, 1))
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    holds(bench, model, NEW)


def test_an_unknown_file_with_the_new_content_is_taken_over(bench: Bench) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    edit(bench, model, "sub/d.gguf", NEW["sub/d.gguf"])
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.DONE)
    holds(bench, model, NEW)


@pytest.mark.parametrize("what", ["folder", "link"])
def test_something_else_in_the_way(bench: Bench, what: str, tmp_path: Path) -> None:
    model = downloaded(bench)
    unit = update(bench, model)
    target = bench.path(model, "sub/d.gguf")
    target.parent.mkdir()
    if what == "folder":
        target.mkdir()
    else:
        target.symlink_to(tmp_path / "elsewhere")
    bench.queue = bench.new_queue()
    started(bench).wait(unit, S.FAILED)
    assert ("folder" if what == "folder" else "symbolic link") in bench.reason(unit)
    assert bench.path(model, "a.gguf").read_bytes() == OLD["a.gguf"]


def test_names_that_differ_only_in_capitals(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FileStorage, "case_sensitive", lambda _: False)
    model = bench.add_model("a/a", {"README": b"one", "readme": b"two"})
    unit = bench.enqueue(model)
    started(bench).wait(unit, S.FAILED)
    assert "capital letters" in bench.reason(unit)


def test_lost_part_is_downloaded_again(bench: Bench) -> None:
    model = bench.add_model("a/a", {"f": blob()})
    unit = bench.enqueue(model)
    bench.db.execute("UPDATE unit_files SET verified = 1, bytes_done = size")
    started(bench).wait(unit, S.DONE)
    assert bench.provider.resolved == ["f"]


def test_unexpected_error_before_the_swap_is_retried(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> bool:
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(FileStorage, "case_sensitive", broken)
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench)
    waits(bench, unit, 1)
    assert "could not be put in place" in bench.reason(unit)


# Interrupted swaps


class Crash(BaseException):
    """The process dies here. Nothing catches it."""


def stage(bench: Bench) -> tuple[int, int]:
    """An update that is fully downloaded and about to be swapped in."""
    model = downloaded(bench)
    unit = update(bench, model)
    for path, data in NEW.items():
        part = bench.storage.part_path(unit, path)
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data)
    bench.db.execute("UPDATE unit_files SET verified = 1, bytes_done = size WHERE unit_id = ?", (unit,))
    bench.db.execute("UPDATE units SET status = 'downloading' WHERE id = ?", (unit,))
    bench.queue = bench.new_queue()
    return model, unit


def swap(queue: UnitQueue, unit: int) -> None:
    from lllmm.core.queue import _Task  # pyright: ignore[reportPrivateUsage]

    queue._swap(_Task(unit, None))  # pyright: ignore[reportPrivateUsage]


def crash_at(patch: pytest.MonkeyPatch, point: int) -> Callable[[], int]:
    """Die at the point'th boundary: before or after any change to the folder or the final commit."""
    seen = [0]

    def boundary() -> None:
        if seen[0] == point:
            seen[0] += 1
            raise Crash
        seen[0] += 1

    def wrap(owner: type, name: str) -> None:
        real = getattr(owner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            boundary()
            result = real(*args, **kwargs)
            boundary()
            return result

        patch.setattr(owner, name, call)

    for name in ("keep_old", "place", "delete", "unplace", "discard_parts"):
        wrap(FileStorage, name)
    for name in ("_commit", "_fail", "_save_journal"):
        wrap(UnitQueue, name)
    return lambda: seen[0]


def old_or_new_survives(bench: Bench, model: int, unit: int) -> None:
    for path in ("a.gguf", "b.gguf"):
        places = [bench.path(model, path), bench.storage.backup_path(unit, path)]
        assert any(p.is_file() and p.read_bytes() in (OLD[path], NEW[path]) for p in places), path


def no_links(*_: object) -> None:
    raise OSError(errno.EPERM, "no hard links here")


@pytest.mark.parametrize("links", [True, False])
def test_a_crash_at_every_step_of_a_swap_is_finished_at_start(
    config: Config, hub: FakeHub, tmp_path: Path, links: bool
) -> None:
    point = 0
    while True:
        share = tmp_path / f"run{point}"
        (share / "llm").mkdir(parents=True)
        (share / "config").mkdir()
        bench = Bench(Config(config_dir=share / "config", share=share), hub)
        with pytest.MonkeyPatch.context() as patch:
            if not links:
                patch.setattr(os, "link", no_links)
            model, unit = stage(bench)
            crash_at(patch, point)
            try:
                swap(bench.queue, unit)
                crashed = False
            except Crash:
                crashed = True
        if not crashed:
            bench.close()
            break
        if bench.status(unit) is S.SWAPPING:
            old_or_new_survives(bench, model, unit)
        bench.db.close()
        bench = Bench(bench.config, hub)
        bench.db.set_setting("setup_complete", False)  # Recovery only, no new work.
        with pytest.MonkeyPatch.context() as patch:
            if not links:
                patch.setattr(os, "link", no_links)
            started(bench)
        if bench.status(unit) is not S.DONE:
            # Died before the journal was written: nothing had been touched.
            holds(bench, model, OLD)
            bench.db.set_setting("setup_complete", True)
            bench.queue.poke()
            bench.wait(unit, S.DONE)
        holds(bench, model, NEW)
        assert bench.record(model, "a.gguf")["local_hash"] == bench.record(model, "a.gguf")["hash"]
        assert bench.record(model, "c.gguf")["local_state"] == "absent"
        cleared(bench)
        bench.close()
        point += 1
    assert point > 12


def fail_placing(patch: pytest.MonkeyPatch, path: str) -> None:
    """The new version of one file cannot be moved into place."""
    real = FileStorage.place

    def place(self: FileStorage, source: Path, provider: str, repo: str, target: str) -> None:
        if target == path and not source.name.endswith(".old"):
            raise OSError(errno.EACCES, "Permission denied")
        real(self, source, provider, repo, target)

    patch.setattr(FileStorage, "place", place)


@pytest.mark.parametrize("links", [True, False])
def test_a_swap_that_cannot_finish_is_undone(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    if not links:
        monkeypatch.setattr(os, "link", no_links)
    model, unit = stage(bench)
    with monkeypatch.context() as patch:
        fail_placing(patch, "sub/d.gguf")
        swap(bench.queue, unit)
    assert bench.status(unit) is S.FAILED and "Permission denied" in bench.reason(unit)
    holds(bench, model, OLD)
    assert bench.unit(unit)["journal"] is None
    verified = {r["path"]: r["verified"] for r in bench.db.all(
        "SELECT * FROM unit_files WHERE unit_id = ?", (unit,))}  # fmt: skip
    assert verified == {"a.gguf": 0, "b.gguf": 0, "sub/d.gguf": 1}
    bench.queue.act(unit, "retry")
    started(bench).wait(unit, S.DONE)
    holds(bench, model, NEW)


def test_a_new_file_is_taken_out_again_by_the_undo(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, unit = stage(bench)
    bench.db.execute("UPDATE unit_files SET path = 'z' || path WHERE path = 'b.gguf'")
    part = bench.storage.part_path(unit, "zb.gguf")
    part.write_bytes(NEW["b.gguf"])
    with monkeypatch.context() as patch:
        fail_placing(patch, "zb.gguf")
        swap(bench.queue, unit)
    holds(bench, model, OLD)
    assert bench.storage.part_size(unit, "sub/d.gguf") == len(NEW["sub/d.gguf"])


def test_a_crash_at_every_step_of_an_undo(config: Config, hub: FakeHub, tmp_path: Path) -> None:
    point = 0
    while True:
        share = tmp_path / f"run{point}"
        (share / "llm").mkdir(parents=True)
        (share / "config").mkdir()
        bench = Bench(Config(config_dir=share / "config", share=share), hub)
        model, unit = stage(bench)
        with pytest.MonkeyPatch.context() as patch:
            fail_placing(patch, "sub/d.gguf")
            crash_at(patch, point)
            try:
                swap(bench.queue, unit)
                crashed = False
            except Crash:
                crashed = True
        if not crashed:
            bench.close()
            break
        bench.db.close()
        bench = Bench(bench.config, hub)
        bench.db.set_setting("setup_complete", False)
        with pytest.MonkeyPatch.context() as patch:
            fail_placing(patch, "sub/d.gguf")
            started(bench)
        if bench.status(unit) is S.FAILED:
            holds(bench, model, OLD)
        else:
            assert bench.status(unit) is S.QUEUED
            holds(bench, model, OLD)
        bench.close()
        point += 1
    assert point > 6


def interrupted(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """A swap that died after replacing the first file."""
    model, unit = stage(bench)
    real = FileStorage.place

    def place(self: FileStorage, source: Path, provider: str, repo: str, target: str) -> None:
        if target == "b.gguf":
            raise Crash
        real(self, source, provider, repo, target)

    with monkeypatch.context() as patch:
        patch.setattr(FileStorage, "place", place)
        with pytest.raises(Crash):
            swap(bench.queue, unit)
    bench.db.set_setting("setup_complete", False)
    bench.queue = bench.new_queue()
    return model, unit


def test_recovery_waits_for_the_folder(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, unit = interrupted(bench, monkeypatch)
    (bench.root / ".lllmm-root").unlink()
    started(bench)
    assert bench.status(unit) is S.SWAPPING
    with pytest.raises(Conflict, match="cannot finish"):
        bench.queue.cancel_files(model)
    bench.db.set_setting("setup_complete", True)
    (bench.root / ".lllmm-root").touch()
    bench.queue.poke()
    bench.wait(unit, S.DONE)
    holds(bench, model, NEW)


def test_cancel_finishes_an_interrupted_swap_first(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, unit = interrupted(bench, monkeypatch)
    bench.queue.cancel_files(model)
    assert bench.status(unit) is S.DONE
    holds(bench, model, NEW)


def test_recovery_undoes_when_a_download_is_lost(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, unit = interrupted(bench, monkeypatch)
    bench.storage.part_path(unit, "sub/d.gguf").unlink()
    started(bench)
    assert bench.status(unit) is S.FAILED and "lost" in bench.reason(unit)
    holds(bench, model, OLD)


@pytest.mark.parametrize("path", ["b.gguf", "sub/d.gguf"])
def test_recovery_keeps_a_file_edited_since_the_crash(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    model, unit = interrupted(bench, monkeypatch)
    edit(bench, model, path)
    started(bench)
    assert bench.status(unit) is S.FAILED
    holds(bench, model, {**OLD, path: b"mine"})
    assert bench.record(model, path)["local_state"] == "conflict"


def test_an_edited_old_part_is_not_removed(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, unit = interrupted(bench, monkeypatch)
    edit(bench, model, "c.gguf")
    started(bench)
    assert bench.status(unit) is S.DONE
    holds(bench, model, {**NEW, "c.gguf": b"mine"})


def test_an_old_part_that_cannot_be_removed_is_reported(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_: object) -> int:
        raise OSError(errno.EACCES, "no")

    model, unit = stage(bench)
    with monkeypatch.context() as patch:
        patch.setattr(FileStorage, "delete", refused)
        swap(bench.queue, unit)
    assert bench.status(unit) is S.DONE and bench.record(model, "c.gguf")["local_state"] == "present"
    assert "The old file c.gguf could not be removed." in bench.messages()


def test_a_folder_change_does_not_leave_the_old_folder_half_swapped(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, unit = interrupted(bench, monkeypatch)
    other = bench.config.share / "other"
    other.mkdir()
    bench.storage.prepare(other)
    before = dict(bench.record(model, "c.gguf"))
    bench.db.set_setting("folder", "other")
    started(bench)
    assert bench.status(unit) is S.DONE
    assert list(other.iterdir()) == [other / ".lllmm-root"]
    # The records now describe the new folder, which the rescan looks at.
    assert dict(bench.record(model, "c.gguf"))["local_state"] == before["local_state"]
    bench.db.set_setting("folder", "llm")
    holds(bench, model, NEW)


def test_a_removed_folder_fails_the_open_swap(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    _, unit = interrupted(bench, monkeypatch)
    bench.root.rename(bench.config.share / "moved")
    started(bench)
    assert bench.status(unit) is S.FAILED and "folder was removed" in bench.reason(unit)


def test_an_error_during_recovery_is_tried_again(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("broken")

    model, unit = interrupted(bench, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(UnitQueue, "_commit", broken)
        bench.db.set_setting("setup_complete", True)
        started(bench)
        bench.queue.poke()
        eventually(lambda: bench.status(unit) is S.SWAPPING)
    bench.queue.poke()
    bench.wait(unit, S.DONE)
    holds(bench, model, NEW)


def test_recovery_knows_a_placed_file_by_its_time_or_its_hash(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, unit = interrupted(bench, monkeypatch)
    os.utime(bench.path(model, "a.gguf"), ns=(1, 1))
    started(bench)
    assert bench.status(unit) is S.DONE
    holds(bench, model, NEW)


def test_saved_progress_follows_the_file_on_disk(bench: Bench) -> None:
    bench.hub.corrupt.add("f")
    unit = bench.enqueue(bench.add_model("a/a", {"f": blob()}))
    started(bench)
    waits(bench, unit, 1)
    assert bench.db.scalar("SELECT bytes_done FROM unit_files") == 0
