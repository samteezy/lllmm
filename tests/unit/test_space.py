from __future__ import annotations

from collections.abc import Iterator

import pytest

from lllmm.config import Config
from lllmm.core.space import readable
from lllmm.domain import UnitStatus
from tests.support.fakehub import FakeHub
from tests.support.urlprovider import Bench

GB = 1000**3


@pytest.fixture
def bench(config: Config, hub: FakeHub) -> Iterator[Bench]:
    """The queue is never started here: units are moved by hand."""
    bench = Bench(config, hub)
    yield bench
    bench.close()


def unit(bench: Bench, repo: str, size: int, **options: object) -> tuple[int, int]:
    model = bench.add_model(repo, {"f": b"x" * 2000})
    unit_id = bench.enqueue(model)
    bench.db.execute("UPDATE unit_files SET size = ? WHERE unit_id = ?", (size, unit_id))
    return model, unit_id


def have(bench: Bench, model: int, path: str, size: int) -> None:
    bench.db.execute(
        "UPDATE files SET local_state = 'present', local_size = ? WHERE model_id = ? AND path = ?",
        (size, model, path),
    )


def disk(bench: Bench, monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr(bench.storage, "disk", lambda: (free, 100 * GB))


def run(bench: Bench, unit_id: int) -> None:
    bench.db.execute("UPDATE units SET status = 'downloading' WHERE id = ?", (unit_id,))


def test_readable() -> None:
    assert [readable(n) for n in (1, 999_999, 1_000_001, GB, 1_200_000_001, 12 * GB, 12 * GB + 1)] == [
        "1 kB", "1000 kB", "1.1 MB", "1 GB", "1.3 GB", "12 GB", "13 GB",
    ]  # fmt: skip
    assert readable(2 * 1000**4) == "2 TB"


def test_no_limit(bench: Bench) -> None:
    _, first = unit(bench, "a/a", 1000)
    assert bench.space.reserve(first).ok
    assert bench.space.reserve(first).ok, "repeating is harmless"
    assert bench.space.snapshot()["reserved_bytes"] == 1000


def test_quota_counts_running_units(bench: Bench) -> None:
    bench.settings.update({"quota_bytes": 20 * GB})
    _, first = unit(bench, "a/a", 15 * GB)
    _, second = unit(bench, "a/b", 17 * GB)
    assert bench.space.reserve(first).ok
    run(bench, first)
    check = bench.space.reserve(second)
    assert not check.ok and check.reason is not None
    assert (check.reason.code, check.reason.text) == ("quota", "Needs 12 GB more quota.")
    bench.space.release(first)
    assert bench.space.reserve(second).ok


def test_update_counts_by_its_change_in_size(bench: Bench) -> None:
    model, update = unit(bench, "a/a", 11 * GB)
    have(bench, model, "f", 10 * GB)
    bench.settings.update({"quota_bytes": 11 * GB})
    assert bench.space.reserve(update).ok
    bench.settings.update({"quota_bytes": 10 * GB})
    assert bench.space.reserve(update).reason is not None
    # A smaller new version is allowed even when usage is already over the quota.
    bench.settings.update({"quota_bytes": GB})
    bench.db.execute("UPDATE unit_files SET size = ?", (9 * GB,))
    assert bench.space.reserve(update).ok


def test_removed_files_count_as_freed(bench: Bench) -> None:
    model = bench.add_model("a/a", {"new": b"n" * 2000, "old": b"o" * 2000})
    have(bench, model, "old", 2000)
    unit_id = bench.enqueue(model, ["new"], removes=("old",))
    bench.settings.update({"quota_bytes": 2000})
    assert bench.space.reserve(unit_id).ok


def test_partial_files_of_stopped_units_count(bench: Bench) -> None:
    _, paused = unit(bench, "a/a", 5000)
    bench.db.execute("UPDATE units SET status = 'paused' WHERE id = ?", (paused,))
    part = bench.storage.part_path(paused, "f")
    part.parent.mkdir(parents=True)
    part.write_bytes(bytes(3000))
    _, second = unit(bench, "a/b", 5000)
    bench.settings.update({"quota_bytes": 7000})
    check = bench.space.reserve(second)
    assert check.reason is not None and check.reason.text == "Needs 1 kB more quota."
    snapshot = bench.space.snapshot()
    assert snapshot["used_bytes"] == 3000 and snapshot["reserved_bytes"] == 0


def test_disk_space_keeps_the_reserve_and_other_claims(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    bench.settings.update({"reserve_bytes": 10 * GB})
    _, first = unit(bench, "a/a", 30 * GB)
    _, second = unit(bench, "a/b", 30 * GB)
    disk(bench, monkeypatch, 40 * GB)
    assert bench.space.reserve(first).ok
    run(bench, first)
    check = bench.space.reserve(second)
    assert check.reason is not None
    assert (check.reason.code, check.reason.text) == ("disk_space", "Needs 30 GB more free disk space.")


def test_partial_bytes_are_not_claimed_twice(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    _, first = unit(bench, "a/a", 5000)
    part = bench.storage.part_path(first, "f")
    part.parent.mkdir(parents=True)
    part.write_bytes(bytes(4000))
    disk(bench, monkeypatch, 1000)
    assert bench.space.reserve(first).ok
    part.write_bytes(bytes(5000))
    disk(bench, monkeypatch, 0)
    bench.settings.update({"reserve_bytes": GB})
    assert bench.space.reserve(first).ok, "nothing left to write"


def test_update_needs_room_for_the_second_copy(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    model, update = unit(bench, "a/a", 10 * GB)
    have(bench, model, "f", 10 * GB)
    disk(bench, monkeypatch, 4 * GB)
    bench.settings.update({"quota_bytes": 10 * GB})
    check = bench.space.reserve(update)
    assert check.reason is not None and check.reason.text == "Needs 6 GB more free disk space."


def test_both_shortages_are_named(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    _, big = unit(bench, "a/a", 10 * GB)
    disk(bench, monkeypatch, 5 * GB)
    bench.settings.update({"quota_bytes": 8 * GB})
    check = bench.space.reserve(big)
    assert check.reason is not None
    assert check.reason.text == "Needs 2 GB more quota and 5 GB more free disk space."


@pytest.mark.parametrize("status", ["paused", "failed", "waiting_space", "done", "cancelled"])
def test_claims_of_units_that_stopped_are_ignored(bench: Bench, status: str) -> None:
    bench.settings.update({"quota_bytes": 10 * GB})
    _, first = unit(bench, "a/a", 8 * GB)
    _, second = unit(bench, "a/b", 8 * GB)
    assert bench.space.reserve(first).ok
    bench.db.execute("UPDATE units SET status = ? WHERE id = ?", (status, first))
    assert bench.space.reserve(second).ok
    assert bench.space.snapshot()["reserved_bytes"] == 8 * GB


def test_start_drops_claims_left_by_a_crash(bench: Bench) -> None:
    _, first = unit(bench, "a/a", 1000)
    bench.space.reserve(first)
    run(bench, first)
    bench.settings.update({"setup_complete": True})
    bench.db.set_setting("setup_complete", False)
    bench.queue.start()
    assert bench.status(first) is UnitStatus.QUEUED
    assert bench.space.snapshot()["reserved_bytes"] == 0


def test_unknown_unit(bench: Bench) -> None:
    check = bench.space.reserve(99)
    assert not check.ok and check.reason is not None and check.reason.code == "gone"


def test_unreadable_disk(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> tuple[int, int]:
        raise OSError("gone")

    _, first = unit(bench, "a/a", 1000)
    monkeypatch.setattr(bench.storage, "disk", broken)
    check = bench.space.reserve(first)
    assert check.reason is not None and check.reason.code == "disk_space"
    assert bench.space.snapshot()["disk_free_bytes"] is None


def test_unmounted_folder(bench: Bench) -> None:
    model, first = unit(bench, "a/a", 1000)
    have(bench, model, "f", 500)
    bench.db.execute("UPDATE unit_files SET bytes_done = 300")
    (bench.root / ".lllmm-root").unlink()
    check = bench.space.reserve(first)
    assert check.reason is not None and check.reason.code == "folder_not_mounted"
    snapshot = bench.space.snapshot()
    assert not snapshot["ready"] and snapshot["problem"] is not None
    assert snapshot["used_bytes"] == 800 and snapshot["disk_total_bytes"] is None


def test_snapshot_without_a_folder(bench: Bench) -> None:
    bench.db.execute("DELETE FROM settings WHERE key = 'folder'")
    snapshot = bench.space.snapshot()
    assert snapshot["root"] is None and not snapshot["ready"]
