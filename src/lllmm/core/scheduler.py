"""Runs the scheduled checks, in local time, and does the small chores.

A run is remembered by the calendar day it belonged to. That way a clock that jumps, or a day
that is 23 or 25 hours long, neither runs a schedule twice nor skips it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from lllmm.core.gate import RESCAN_NEEDED, hold_reason
from lllmm.db import Database, iso
from lllmm.domain import JobKind, Priority
from lllmm.interfaces import JobContext, Jobs, Storage, Syncer
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)

KEEP_DAYS = 3
"""How long previews and finished jobs stay."""
_AGAIN_AFTER = 900.0
"""Seconds before a job that did not get through is submitted again."""
_LONGEST_WAIT = 6 * 3600.0
"""The wait doubles each time models could not be checked, up to this."""
_CLEAN_EVERY = 3600.0
_NAMES = ("high", "normal")


def _at(day: date, schedule: Any, zone: tzinfo | None) -> float:
    """The moment a schedule falls on a day. A time the clocks skip over happens just after."""
    hour, minute = (int(x) for x in schedule["time"].split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone).timestamp()


def _falls_on(day: date, schedule: Any) -> bool:
    return schedule["every"] == "day" or day.weekday() == schedule["weekday"]


def last_day(schedule: Any, moment: float, zone: tzinfo | None) -> date:
    """The day of the latest run that is due at this moment or before."""
    day = datetime.fromtimestamp(moment, zone).date()
    while not (_falls_on(day, schedule) and _at(day, schedule, zone) <= moment):
        day -= timedelta(days=1)
    return day


def next_time(schedule: Any, after: date, moment: float, zone: tzinfo | None) -> float:
    """The first run later than this moment, on a day after `after`."""
    day = max(datetime.fromtimestamp(moment, zone).date(), after + timedelta(days=1))
    while not (_falls_on(day, schedule) and _at(day, schedule, zone) > moment):
        day += timedelta(days=1)
    return _at(day, schedule, zone)


class Scheduler:
    def __init__(
        self,
        db: Database,
        storage: Storage,
        settings: Settings,
        jobs: Jobs,
        syncer: Syncer,
        *,
        clock: Callable[[], float] = time.time,
        zone: tzinfo | None = None,
        tick: float = 30.0,
    ) -> None:
        """`zone` None means the system's local time, which follows TZ."""
        self._db = db
        self._storage = storage
        self._settings = settings
        self._jobs = jobs
        self._syncer = syncer
        self._clock = clock
        self._zone = zone
        self._tick = tick
        self._submitted: dict[str, float] = {}
        self._unchecked: dict[str, tuple[date, int, list[int]]] = {}
        """By schedule: the run's day, how often it was tried, and the models still to check."""
        self._cleaned: float | None = None
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stopping.clear()
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("The scheduler could not do its round")
            self._stopping.wait(self._tick)

    def tick(self) -> None:
        """One round. Safe to call at any time."""
        moment = self._clock()
        if self._cleaned is None or abs(moment - self._cleaned) >= _CLEAN_EVERY:
            self._cleaned = moment
            self._clean(moment)
        if not self._db.get_setting("setup_complete"):
            return
        self._rescan_if_needed(moment)
        for name in _NAMES:
            self._run_if_due(name, moment)

    def next_run(self, priority: Priority) -> str | None:
        """When models of this priority are checked next. None before the setup."""
        if not self._db.get_setting("setup_complete"):
            return None
        name = "high" if priority is Priority.HIGH else "normal"
        schedule = self._settings.value(f"schedule_{name}")
        moment = self._clock()
        state = self._db.get_setting(f"schedule_state_{name}")
        done = last_day(schedule, moment, self._zone)
        if state is not None and state["schedule"] == schedule:
            stored = date.fromisoformat(state["day"])
            # Overdue: it runs as soon as it can.
            if done > stored:
                again = moment
                if self._held_back(name, moment):
                    again = self._submitted[name] + self._wait_of(name)
                return iso(datetime.fromtimestamp(again, UTC))
            done = stored
        return iso(datetime.fromtimestamp(next_time(schedule, done, moment, self._zone), UTC))

    def _rescan_if_needed(self, moment: float) -> None:
        """After a restart, or when a folder change slipped in as a rescan was ending."""
        if not self._db.get_setting(RESCAN_NEEDED) or not self._storage.state().ready:
            return
        if self._held_back("rescan", moment):
            return
        self._submitted["rescan"] = moment
        self._jobs.submit(JobKind.RESCAN, self._syncer.rescan, dedupe_key="rescan")

    def _held_back(self, name: str, moment: float) -> bool:
        last = self._submitted.get(name)
        # abs: a clock set back must not hold things up until it has caught up.
        return last is not None and abs(moment - last) < self._wait_of(name)

    def _wait_of(self, name: str) -> float:
        tries = self._unchecked[name][1] if name in self._unchecked else 1
        return min(_AGAIN_AFTER * 2 ** min(tries - 1, 10), _LONGEST_WAIT)

    def _run_if_due(self, name: str, moment: float) -> None:
        schedule = self._settings.value(f"schedule_{name}")
        key = f"schedule_state_{name}"
        state = self._db.get_setting(key)
        due = last_day(schedule, moment, self._zone)
        today = datetime.fromtimestamp(moment, self._zone).date()
        # First start, a changed schedule, or a clock that was far ahead: count from now.
        if (
            state is None
            or state["schedule"] != schedule
            or date.fromisoformat(state["day"]) > today + timedelta(days=1)
        ):
            self._done(key, schedule, due)
            return
        if due <= date.fromisoformat(state["day"]):
            return
        if hold_reason(self._db, self._storage) is not None or self._held_back(name, moment):
            return
        high = name == "high"
        ids: Sequence[int] = [
            r["id"]
            for r in self._db.all(
                f"SELECT id FROM models WHERE priority {'=' if high else '!='} ? ORDER BY position, id",
                (Priority.HIGH,),
            )
        ]
        # After a run in which some models could not be checked, only those are tried again.
        day, tries, left = self._unchecked.get(name, (due, 0, ids))
        if day != due:
            tries, left = 0, ids
        ids = [i for i in ids if i in set(left)]
        if not ids:
            self._unchecked.pop(name, None)
            self._done(key, schedule, due)
            return

        def work(ctx: JobContext) -> None:
            # Raises when it is held or stopped, so the run is then not counted as done.
            failed = self._syncer.sync_models(ids, ctx)
            if failed:
                self._unchecked[name] = (due, tries + 1, failed)
                log.warning(
                    "Scheduled check: models that could not be checked: %d. Next try in about %d minutes",
                    len(failed), self._wait_of(name) / 60,
                )  # fmt: skip
                return
            self._unchecked.pop(name, None)
            self._done(key, schedule, due)

        self._submitted[name] = moment
        log.info(
            "Scheduled check of %s priority models is due. Models to check: %d",
            "high" if high else "normal and low", len(ids),
        )
        self._jobs.submit(JobKind.SYNC, work, dedupe_key=f"sync:schedule:{name}")

    def _done(self, key: str, schedule: Any, day: date) -> None:
        self._db.set_setting(key, {"schedule": schedule, "day": day.isoformat()})

    def _clean(self, moment: float) -> None:
        # The activity log is kept to a sensible size by record() itself.
        before = iso(datetime.fromtimestamp(moment, UTC) - timedelta(days=KEEP_DAYS))
        with self._db.tx():
            self._db.execute("DELETE FROM previews WHERE created_at < ?", (before,))
            self._db.execute(
                "DELETE FROM jobs WHERE status IN ('done', 'failed') AND finished_at < ? "
                "AND id NOT IN (SELECT job_id FROM previews)",
                (before,),
            )
