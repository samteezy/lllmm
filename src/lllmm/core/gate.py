"""Reasons for the whole app, or one source, to hold still."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from lllmm.db import Database
from lllmm.domain import Reason
from lllmm.interfaces import Storage

log = logging.getLogger(__name__)

RESCAN_NEEDED = "rescan_needed"
"""Setting: true from a folder change until the rescan that follows it has finished."""


def hold_reason(db: Database, storage: Storage) -> Reason | None:
    """Why no sync or download may run now. None: go ahead."""
    if not db.get_setting("setup_complete"):
        return Reason("setup_incomplete", "Finish the setup in Settings first.")
    problem = storage.state().problem
    if problem is not None:
        return problem
    if db.get_setting(RESCAN_NEEDED):
        return Reason(
            RESCAN_NEEDED, "The folder was changed. Downloads start again when the rescan is done."
        )
    return None


class ProviderGate:
    """Shared pause per source, so that one rate-limit reply stops every request to it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._until: dict[str, float] = {}
        self._lock = threading.Lock()

    def pause(self, provider: str, seconds: float) -> None:
        with self._lock:
            moment = self._clock()
            until = moment + max(seconds, 1.0)
            # Several requests are refused together. One line says it.
            if self._until.get(provider, 0.0) <= moment:
                log.warning("%s asked to slow down. Waiting %d seconds", provider, until - moment)
            self._until[provider] = max(until, self._until.get(provider, 0.0))

    def remaining(self, provider: str) -> float:
        """Seconds until the source may be used again. 0: now."""
        with self._lock:
            return max(0.0, self._until.get(provider, 0.0) - self._clock())
