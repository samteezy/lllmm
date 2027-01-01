"""The container log: its format, and how errors are described in it.

Never log tokens, passwords or download addresses, which can be signed.
"""

from __future__ import annotations

import logging
import re
import urllib.error

from lllmm.domain import LllmmError

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class Formatter(logging.Formatter):
    """Keeps a message on one line, so that a name from outside cannot fake another entry."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        return _CONTROL.sub(lambda m: repr(m[0])[1:-1], super().formatMessage(record))


def configure() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def technical(error: BaseException) -> str:
    """What the system said, such as "gaierror: [Errno -2] Name or service not known"."""
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
        error = error.reason
    name = type(error).__name__
    # Other errors, such as http.client.InvalidURL, can quote an address or a header.
    return f"{name}: {error}" if isinstance(error, OSError | LllmmError) and str(error) else name


def cause(error: BaseException) -> str:
    """The technical reason behind an error meant for people, as " (reason)", or nothing."""
    return "" if error.__cause__ is None else f" ({technical(error.__cause__)})"


def size(number: int) -> str:
    """Decimal units, as on the web page."""
    value, unit = float(number), "B"
    for larger in ("kB", "MB", "GB", "TB"):
        if value < 1000:
            break
        value, unit = value / 1000, larger
    return f"{number} B" if unit == "B" else f"{value:.1f} {unit}"
