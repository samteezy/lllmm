from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from lllmm.api.format import speed, speed_rule
from lllmm.container import Container
from lllmm.core.speed import SpeedLimit, limit_at, limit_now
from lllmm.core.storage import CHUNK
from lllmm.domain import InvalidInput
from tests.support.waiting import eventually

WEEK = [0, 1, 2, 3, 4, 5, 6]
DAILY = {"days": WEEK, "start": "07:00", "end": "20:00", "limit_mbps": 50}
WORKDAYS = {"days": [0, 1, 2, 3, 4], "start": "08:00", "end": "18:00", "limit_mbps": 50}
NIGHT = {"days": [4], "start": "22:00", "end": "06:00", "limit_mbps": 50}
# 2027-01-01 is a Friday.


@pytest.mark.parametrize(
    ("window", "moment", "limit"),
    [
        (None, "2027-01-01 12:00", 9),
        (DAILY, "2027-01-01 06:59", 9), (DAILY, "2027-01-01 07:00", 50),
        (DAILY, "2027-01-03 19:59", 50), (DAILY, "2027-01-03 20:00", 9),
        (WORKDAYS, "2027-01-01 08:00", 50), (WORKDAYS, "2027-01-01 18:00", 9),
        (WORKDAYS, "2027-01-02 12:00", 9), (WORKDAYS, "2027-01-04 12:00", 50),
        # Past midnight it still belongs to Friday.
        (NIGHT, "2027-01-01 21:59", 9), (NIGHT, "2027-01-01 22:00", 50), (NIGHT, "2027-01-01 05:00", 9),
        (NIGHT, "2027-01-02 05:59", 50), (NIGHT, "2027-01-02 06:00", 9), (NIGHT, "2027-01-02 23:00", 9),
        # From Sunday into Monday.
        ({**NIGHT, "days": [6]}, "2027-01-04 05:00", 50), ({**NIGHT, "limit_mbps": None}, "2027-01-01 23:00", None),
    ],
)  # fmt: skip
def test_which_limit_applies(window: Any, moment: str, limit: int | None) -> None:
    assert limit_at(9, window, datetime.fromisoformat(moment)) == limit


def test_times_follow_the_local_clock_over_a_clock_change(app: Container) -> None:
    app.settings.update({"speed_window": {**DAILY, "start": "03:00", "end": "04:00"}})
    zone = ZoneInfo("Europe/Berlin")
    # 03:30 local time, the day before and the day of the change to summer time.
    for moment in (datetime(2027, 3, 27, 2, 30, tzinfo=UTC), datetime(2027, 3, 28, 1, 30, tzinfo=UTC)):
        assert limit_now(app.settings, moment.timestamp, zone) == 50  # type: ignore[arg-type]
        assert limit_now(app.settings, lambda m=moment: m.timestamp() + 3600, zone) is None  # type: ignore[arg-type,misc]


def test_settings(app: Container) -> None:
    saved = app.settings.update(
        {"speed_limit_mbps": 9, "speed_window": {**WORKDAYS, "days": [4, 0, 0]}}  # type: ignore[typeddict-item]
    )
    assert saved["speed_limit_mbps"] == 9 and saved["speed_window"] == {**WORKDAYS, "days": [0, 4]}
    with pytest.raises(InvalidInput, match="two different times"):
        app.settings.update({"speed_window": {**DAILY, "end": "07:00"}})  # type: ignore[typeddict-item]
    assert app.settings.update({"speed_window": None})["speed_window"] is None
    assert app.speed.mbps() == 9


@pytest.mark.parametrize(
    ("normal", "window", "text"),
    [
        (None, None, "No limit."),
        (1000, None, "1,000 Mbps at all times."),
        (None, DAILY, "50 Mbps every day, 07:00 to 20:00. No limit at other times."),
        (9, WORKDAYS, "50 Mbps on weekdays, 08:00 to 18:00. 9 Mbps at other times."),
        (None, {**DAILY, "days": [5, 6]}, "50 Mbps on weekends, 07:00 to 20:00. No limit at other times."),
        (9, {**NIGHT, "days": [0, 4], "limit_mbps": None},
         "No limit on Monday, Friday, 22:00 to 06:00 the next day. 9 Mbps at other times."),
    ],
)  # fmt: skip
def test_rule_in_words(normal: int | None, window: Any, text: str) -> None:
    assert speed_rule(normal, window) == text


@pytest.mark.parametrize(
    ("count", "text"),
    [(12_500_000, "12.5 MB/s (100 Mbps)"), (125_000, "125 kB/s (1.0 Mbps)"), (1_250_000_000, "1.2 GB/s (10,000 Mbps)")],
)
def test_speed_in_words(count: int, text: str) -> None:
    assert speed(count) == text


def never() -> bool:
    return False


class Readers:
    """Threads that read as fast as the limit lets them, in pieces a network might give."""

    def __init__(self, limit: SpeedLimit, count: int) -> None:
        self.total = 0
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._limit = limit
        self._threads = [threading.Thread(target=self._read, daemon=True) for _ in range(count)]
        for thread in self._threads:
            thread.start()

    def _read(self) -> None:
        while not self.stop.is_set():
            try:
                got = min(self._limit.wait(self.stop.is_set), 16384)
            except InterruptedError:
                return
            self._limit.spent(got)
            with self._lock:
                self.total += got

    def rate(self, seconds: float) -> float:
        before, began = self.total, time.monotonic()
        time.sleep(seconds)
        return (self.total - before) / (time.monotonic() - began)

    def end(self) -> None:
        self.stop.set()
        for thread in self._threads:
            thread.join(timeout=2)
            assert not thread.is_alive()


@pytest.mark.parametrize("count", [1, 8])
def test_the_limit_is_for_all_downloads_together(count: int) -> None:
    readers = Readers(SpeedLimit(lambda: 40), count)
    try:
        time.sleep(0.3)
        assert readers.rate(1.5) == pytest.approx(5_000_000, rel=0.15)
    finally:
        readers.end()


def test_a_new_limit_reaches_running_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lllmm.core.speed._LOOK_EVERY", 0.05)
    mbps: list[int | None] = [8]
    limit = SpeedLimit(lambda: mbps[0])
    readers = Readers(limit, 2)
    try:
        assert readers.rate(0.6) < 1_500_000
        mbps[0] = 80
        time.sleep(0.2)
        assert readers.rate(1) == pytest.approx(10_000_000, rel=0.2)
        mbps[0] = None
        eventually(lambda: limit.wait(never) == CHUNK)
    finally:
        readers.end()


def test_cancelling_does_not_wait_for_the_limit() -> None:
    limit = SpeedLimit(lambda: 1)
    limit.wait(never)
    limit.spent(10_000_000)
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    began = time.monotonic()
    with pytest.raises(InterruptedError):
        limit.wait(stop.is_set)
    assert time.monotonic() - began < 1


def test_unused_speed_is_not_saved_up() -> None:
    moment = [0.0]
    clock: Callable[[], float] = lambda: moment[0]
    limit = SpeedLimit(lambda: 8, clock=clock)
    threading.Timer(0.05, lambda: moment.__setitem__(0, 1000.0)).start()
    limit.wait(never)
    taken = 0
    stop = time.monotonic() + 0.3
    while time.monotonic() < stop:
        try:
            got = limit.wait(lambda: time.monotonic() >= stop)
        except InterruptedError:
            break
        limit.spent(got)
        taken += got
    assert 250_000 <= taken < 350_000
