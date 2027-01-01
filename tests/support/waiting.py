from __future__ import annotations

import time
from collections.abc import Callable


def eventually(check: Callable[[], object], timeout: float = 10, what: str = "") -> None:
    """Wait until check() is true. For things that happen in other threads."""
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError(f"Did not happen within {timeout} s: {what or check}")
        time.sleep(0.01)
