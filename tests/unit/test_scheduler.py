from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from lllmm.container import Container
from lllmm.core.gate import RESCAN_NEEDED
from lllmm.core.scheduler import Scheduler, last_day, next_time
from lllmm.db import iso
from lllmm.domain import JobKind, Priority
from lllmm.interfaces import JobContext, JobWork
from tests.support.waiting import eventually

LONDON = ZoneInfo("Europe/London")
DAILY = {"every": "day", "weekday": 0, "time": "03:00"}
WEEKLY = {"every": "week", "weekday": 6, "time": "03:00"}


def at(text: str, zone: ZoneInfo = LONDON) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=zone).timestamp()


class Clock:
    def __init__(self, text: str) -> None:
        self.now = at(text)

    def __call__(self) -> float:
        return self.now

    def set(self, text: str) -> None:
        self.now = at(text)


class Jobs:
    """Runs the work when asked to, not before."""

    def __init__(self) -> None:
        self.open: dict[str, JobWork] = {}
        self.submitted: list[str] = []

    def submit(self, kind: JobKind, work: JobWork, *, dedupe_key: str | None = None) -> int:
        assert dedupe_key is not None
        self.open.setdefault(dedupe_key, work)
        self.submitted.append(dedupe_key)
        return 1

    def get(self, job_id: int) -> Any:
        raise NotImplementedError

    def run(self) -> None:
        for key in list(self.open):
            self.open.pop(key)(Ctx())


class Ctx:
    job_id = 1

    def progress(self, done: int, total: int, message: str | None = None) -> None:
        pass

    def cancelled(self) -> bool:
        return False


class Syncer:
    def __init__(self) -> None:
        self.synced: list[list[int]] = []
        self.fail = False
        self.unchecked: list[int] = []
        self.rescans = 0

    def sync_models(self, model_ids: Any, ctx: JobContext) -> list[int]:
        if self.fail:
            raise RuntimeError("stopped")
        self.synced.append(list(model_ids))
        return [i for i in self.unchecked if i in model_ids]

    def plan(self, model_id: int) -> None:
        pass

    def rescan(self, ctx: JobContext) -> None:
        self.rescans += 1


class World:
    def __init__(self, app: Container, start: str = "2027-03-01T12:00") -> None:
        self.app = app
        self.clock = Clock(start)
        self.jobs = Jobs()
        self.syncer = Syncer()
        self.scheduler = self.make()

    def make(self) -> Scheduler:
        return Scheduler(
            self.app.db, self.app.storage, self.app.settings, self.jobs, self.syncer,  # type: ignore[arg-type]
            clock=self.clock, zone=LONDON,
        )  # fmt: skip

    def model(self, priority: str) -> int:
        return self.app.db.insert(
            "INSERT INTO models (provider, repo_id, kind, priority, position, added_at) "
            "VALUES ('huggingface', ?, 'gguf', ?, 1, '2027-01-01')",
            (f"a/{priority}{self.app.db.scalar('SELECT count(*) FROM models')}", priority),
        )

    def run_at(self, text: str) -> list[list[int]]:
        self.clock.set(text)
        self.syncer.synced.clear()
        self.scheduler.tick()
        self.jobs.run()
        return self.syncer.synced


def test_each_priority_follows_its_schedule(app: Container) -> None:
    world = World(app)  # a Monday
    high, normal = world.model("high"), world.model("low")
    assert world.run_at("2027-03-01T12:00") == []  # counted from the first start
    assert world.run_at("2027-03-02T02:59") == []
    assert world.run_at("2027-03-02T03:00") == [[high]]
    assert world.run_at("2027-03-02T09:00") == []
    assert world.run_at("2027-03-07T03:00") == [[high], [normal]]


def test_a_run_missed_while_off_happens_once(app: Container) -> None:
    world = World(app)
    high = world.model("high")
    world.run_at("2027-03-01T12:00")
    world.scheduler = world.make()
    assert world.run_at("2027-03-09T10:00") == [[high]]
    assert world.run_at("2027-03-09T10:01") == []
    assert world.run_at("2027-03-10T03:00") == [[high]]


@pytest.mark.parametrize(
    ("before", "times"),
    [
        # The clocks go forward at 01:00 on the 28th: 01:30 does not exist.
        ("2027-03-27T12:00", ["2027-03-28T01:29+00:00", "2027-03-28T02:30+01:00", "2027-03-29T01:30+01:00"]),
        # They go back at 02:00 on the 31st: 01:30 happens twice.
        ("2027-10-30T12:00", ["2027-10-31T01:30+01:00", "2027-10-31T01:30+00:00", "2027-11-01T01:30+00:00"]),
    ],
    ids=["spring", "autumn"],
)
def test_daylight_saving_neither_skips_nor_repeats(app: Container, before: str, times: list[str]) -> None:
    app.settings.update({"schedule_high": {**DAILY, "time": "01:30"}})
    world = World(app, before)
    high = world.model("high")
    world.scheduler.tick()
    runs: list[list[list[int]]] = []
    for text in times:
        world.clock.now = datetime.fromisoformat(text).timestamp()
        world.syncer.synced.clear()
        world.scheduler.tick()
        world.jobs.run()
        runs.append(list(world.syncer.synced))
    expected = [[], [[high]], [[high]]] if "03" in before else [[[high]], [], [[high]]]
    assert runs == expected


def test_a_clock_set_back_does_not_run_twice_and_a_wild_one_recovers(app: Container) -> None:
    world = World(app)
    high = world.model("high")
    world.run_at("2027-03-01T12:00")
    assert world.run_at("2027-03-02T03:05") == [[high]]
    assert world.run_at("2027-03-02T02:00") == []
    assert world.run_at("2027-03-02T03:10") == []
    assert world.run_at("2090-01-01T03:10") == [[high]]
    assert world.run_at("2027-03-03T12:00") == []
    assert world.run_at("2027-03-04T03:00") == [[high]]


def test_a_changed_schedule_counts_from_now(app: Container) -> None:
    world = World(app)
    high = world.model("high")
    world.run_at("2027-03-01T12:00")
    app.settings.update({"schedule_high": {**DAILY, "time": "09:00"}})
    assert world.run_at("2027-03-03T12:00") == []
    assert world.run_at("2027-03-04T09:00") == [[high]]


def test_a_folder_that_is_not_ready_is_tried_again(app: Container) -> None:
    world = World(app)
    high = world.model("high")
    world.run_at("2027-03-01T12:00")
    marker = app.config.share / "llm" / ".lllmm-root"
    marker.unlink()
    assert world.run_at("2027-03-02T03:00") == []
    assert world.jobs.submitted == []
    marker.touch()
    assert world.run_at("2027-03-02T08:00") == [[high]]


def test_a_run_that_did_not_get_through_is_not_counted(app: Container) -> None:
    world = World(app)
    high = world.model("high")
    world.run_at("2027-03-01T12:00")
    world.syncer.fail = True
    with pytest.raises(RuntimeError):
        world.run_at("2027-03-02T03:00")
    world.syncer.fail = False
    assert world.run_at("2027-03-02T03:05") == []  # not at once
    assert world.run_at("2027-03-02T03:20") == [[high]]


def test_nothing_to_check_is_done_without_a_job(app: Container) -> None:
    world = World(app)
    world.run_at("2027-03-01T12:00")
    world.run_at("2027-03-02T03:00")
    assert world.jobs.submitted == []
    world.model("high")
    assert world.run_at("2027-03-02T04:00") == []


def test_a_rescan_left_over_starts_by_itself(app: Container) -> None:
    world = World(app)
    app.db.set_setting(RESCAN_NEEDED, True)
    world.scheduler.tick()
    world.scheduler.tick()
    assert world.jobs.submitted == ["rescan"]
    world.jobs.run()
    assert world.syncer.rescans == 1


def test_next_run(app: Container) -> None:
    world = World(app)
    scheduler = world.scheduler
    world.model("high")

    def when(text: str) -> str:
        return iso(datetime.fromtimestamp(at(text), ZoneInfo("UTC")))

    assert scheduler.next_run(Priority.HIGH) == when("2027-03-02T03:00")
    assert scheduler.next_run(Priority.NORMAL) == when("2027-03-07T03:00")
    scheduler.tick()
    assert scheduler.next_run(Priority.LOW) == when("2027-03-07T03:00")
    world.clock.set("2027-03-02T04:00")  # due, and not yet run
    assert scheduler.next_run(Priority.HIGH) == when("2027-03-02T04:00")
    scheduler.tick()
    world.jobs.run()
    assert scheduler.next_run(Priority.HIGH) == when("2027-03-03T03:00")


def test_before_the_setup_there_is_no_schedule(make_app: Any) -> None:
    world = World(make_app())
    world.scheduler.tick()
    assert world.scheduler.next_run(Priority.HIGH) is None
    assert world.jobs.submitted == []


def test_old_previews_and_jobs_are_cleared(app: Container) -> None:
    world = World(app)
    db = app.db
    for number, when in enumerate(("2027-02-01T00:00:00.000Z", "2027-03-01T11:00:00.000Z"), start=1):
        db.execute(
            "INSERT INTO jobs (id, kind, status, created_at, finished_at) VALUES (?, 'preview', 'done', ?, ?)",
            (number + 100, when, when),
        )
        db.execute("INSERT INTO previews (job_id, created_at) VALUES (?, ?)", (number + 100, when))
    world.scheduler.tick()
    assert [r["job_id"] for r in db.all("SELECT job_id FROM previews")] == [102]
    assert db.scalar("SELECT count(*) FROM jobs WHERE id IN (101, 102)") == 1


def test_days_and_times() -> None:
    assert last_day(WEEKLY, at("2027-03-07T02:59"), LONDON).isoformat() == "2027-02-28"
    after = last_day(DAILY, at("2027-03-07T12:00"), LONDON)
    assert next_time(WEEKLY, after, at("2027-03-07T12:00"), LONDON) == at("2027-03-14T03:00")
    # No zone: the system's local time.
    assert last_day(DAILY, datetime(2027, 3, 7, 12).timestamp(), None).isoformat() == "2027-03-07"


def test_the_thread_keeps_going(app: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(app)
    ticks: list[int] = []

    def tick() -> None:
        ticks.append(1)
        raise RuntimeError("boom")

    scheduler = Scheduler(
        app.db, app.storage, app.settings, world.jobs, world.syncer, clock=world.clock, tick=0.001  # type: ignore[arg-type]
    )
    monkeypatch.setattr(scheduler, "tick", tick)
    scheduler.start()
    eventually(lambda: len(ticks) > 2)
    scheduler.stop()


def test_models_that_could_not_be_checked_are_tried_again_soon(app: Container) -> None:
    world = World(app)
    good, bad = world.model("high"), world.model("high")
    world.run_at("2027-03-01T12:00")
    world.syncer.unchecked = [bad]
    assert world.run_at("2027-03-02T03:00") == [[good, bad]]
    assert world.scheduler.next_run(Priority.HIGH) == "2027-03-02T03:15:00.000Z"
    # Only that one, with waits that grow.
    assert world.run_at("2027-03-02T03:14") == []
    assert world.run_at("2027-03-02T03:15") == [[bad]]
    assert world.run_at("2027-03-02T03:44") == []
    world.syncer.unchecked = []
    assert world.run_at("2027-03-02T03:45") == [[bad]]
    assert world.run_at("2027-03-02T12:00") == []
    assert world.run_at("2027-03-03T03:00") == [[good, bad]]


def test_the_next_run_checks_everything_again(app: Container) -> None:
    world = World(app)
    good, bad = world.model("high"), world.model("high")
    world.run_at("2027-03-01T12:00")
    world.syncer.unchecked = [bad]
    assert world.run_at("2027-03-02T03:00") == [[good, bad]]
    assert world.run_at("2027-03-03T03:00") == [[good, bad]]
