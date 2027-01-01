"""The download speed limit: which limit applies now, and keeping all downloads together below it."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime, tzinfo
from typing import Any

from lllmm.core.storage import CHUNK
from lllmm.interfaces import Cancelled
from lllmm.services.settings import Settings

_LOOK_EVERY = 1.0
"""Seconds until a changed setting, or the start of a schedule, reaches running downloads."""
_BURST = 0.25
"""Seconds of unused speed that can be caught up on."""
_LONGEST_SLEEP = 0.1


def limit_at(normal: int | None, window: Any, moment: datetime) -> int | None:
    """The limit in Mbps at a local time. None: unlimited."""
    if window is None:
        return normal
    clock, today = moment.strftime("%H:%M"), moment.weekday()
    start, end, days = window["start"], window["end"], window["days"]
    if start < end:
        inside = today in days and start <= clock < end
    else:
        # Past midnight: the hours after it belong to the day before.
        inside = (today in days and clock >= start) or ((today - 1) % 7 in days and clock < end)
    return window["limit_mbps"] if inside else normal


def limit_now(
    settings: Settings, clock: Callable[[], float] = time.time, zone: tzinfo | None = None
) -> int | None:
    """`zone` None means the system's local time, which follows TZ."""
    moment = datetime.fromtimestamp(clock(), zone)
    return limit_at(settings.value("speed_limit_mbps"), settings.value("speed_window"), moment)


class SpeedLimit:
    """Shared by all downloads. Each asks before it reads, and says afterwards how much it got."""

    def __init__(
        self, mbps: Callable[[], int | None], *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.mbps = mbps
        """The limit in force now. None: unlimited."""
        self._clock = clock
        self._lock = threading.Lock()
        self._rate: float | None = None
        """Bytes per second."""
        self._looked: float | None = None
        self._credit = 0.0
        """Bytes that may be read now. Below zero after a read that got more."""
        self._filled = 0.0

    def wait(self, cancelled: Cancelled) -> int:
        """Return how much to read at most, as soon as anything may be read."""
        while True:
            if cancelled():
                raise InterruptedError
            with self._lock:
                self._refill()
                if self._rate is None:
                    return CHUNK
                if self._credit > 0:
                    # Small pieces, so that the speed is even and the downloads share it.
                    return min(CHUNK, max(4096, int(self._rate / 20)))
                pause = -self._credit / self._rate
            time.sleep(min(max(pause, 0.001), _LONGEST_SLEEP))

    def spent(self, count: int) -> None:
        with self._lock:
            if self._rate is not None:
                self._credit -= count

    def _refill(self) -> None:
        moment = self._clock()
        if self._looked is None or moment - self._looked >= _LOOK_EVERY:
            self._looked = moment
            mbps = self.mbps()
            rate = None if mbps is None else mbps * 1e6 / 8
            if rate != self._rate:
                self._rate, self._credit, self._filled = rate, 0.0, moment
        if self._rate is not None:
            earned = (moment - self._filled) * self._rate
            self._credit = min(self._credit + earned, self._rate * _BURST)
            self._filled = moment
