"""Sizes and status names in words, shared by banners and pages."""

from __future__ import annotations

from lllmm import dto
from lllmm.domain import Category, FileStatus, ModelKind, ModelStatus, Priority, UnitStatus

_UNITS = ((10**9, "GB"), (10**6, "MB"), (10**3, "kB"))


def size(count: int | None) -> str:
    """Decimal units, as drive makers and Hugging Face use them."""
    if count is None:
        return "–"
    for scale, unit in _UNITS:
        if count >= scale:
            value = count / scale
            return f"{value:,.0f} {unit}" if value >= 99.95 else f"{value:.1f} {unit}"
    return f"{count} B"



def speed(count: int) -> str:
    """In bytes, like file sizes, and in megabits, like internet connections and the speed limit."""
    mbps = count * 8 / 1e6
    return f"{size(count)}/s ({mbps:,.{0 if mbps >= 9.95 else 1}f} Mbps)"


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
DAY_SETS: dict[str, tuple[int, ...]] = {
    "every": (0, 1, 2, 3, 4, 5, 6),
    "weekdays": (0, 1, 2, 3, 4),
    "weekends": (5, 6),
}
"""Shortcuts in the speed limit form. Any other set of days is "chosen"."""


def day_set(days: list[int]) -> str:
    return next((name for name, known in DAY_SETS.items() if tuple(days) == known), "chosen")


def _limit(mbps: int | None) -> str:
    return "No limit" if mbps is None else f"{mbps:,} Mbps"


def speed_rule(normal: int | None, window: dto.SpeedWindow | None) -> str:
    """The speed limit settings as a sentence."""
    if window is None:
        return "No limit." if normal is None else f"{_limit(normal)} at all times."
    named = {"every": "every day", "weekdays": "on weekdays", "weekends": "on weekends"}
    days = named.get(day_set(window["days"])) or "on " + ", ".join(WEEKDAYS[d] for d in window["days"])
    until = window["end"] + (" the next day" if window["end"] < window["start"] else "")
    return (
        f"{_limit(window['limit_mbps'])} {days}, {window['start']} to {until}. "
        f"{_limit(normal)} at other times."
    )


MODEL_STATUS: dict[str, str] = {
    ModelStatus.NOT_CHECKED: "Not checked",
    ModelStatus.NEEDS_SELECTION: "Needs selection",
    ModelStatus.INCOMPLETE: "Incomplete",
    ModelStatus.QUEUED: "Queued",
    ModelStatus.DOWNLOADING: "Downloading",
    ModelStatus.WAITING_SPACE: "Waiting for space",
    ModelStatus.PAUSED: "Paused",
    ModelStatus.FAILED: "Failed",
    ModelStatus.UP_TO_DATE: "Up to date",
    ModelStatus.MISSING_LOCAL: "Missing locally",
    ModelStatus.CONFLICT: "Conflict",
    ModelStatus.GATED: "Gated",
    ModelStatus.REMOVED_UPSTREAM: "Removed upstream",
    ModelStatus.REPLACED_UPSTREAM: "Replaced upstream",
}
FILE_STATUS: dict[str, str] = {
    FileStatus.NOT_SELECTED: "Not selected",
    FileStatus.BLOCKED: "Blocked",
    FileStatus.NOT_DOWNLOADED: "Not downloaded",
    FileStatus.UPDATE_AVAILABLE: "Update available",
    FileStatus.QUEUED: "Queued",
    FileStatus.DOWNLOADING: "Downloading",
    FileStatus.WAITING_SPACE: "Waiting for space",
    FileStatus.PAUSED: "Paused",
    FileStatus.FAILED: "Failed",
    FileStatus.UP_TO_DATE: "Up to date",
    FileStatus.MISSING_LOCAL: "Missing locally",
    FileStatus.CONFLICT: "Conflict",
    FileStatus.REMOVED_UPSTREAM: "Removed upstream",
}
UNIT_STATUS: dict[str, str] = {
    UnitStatus.QUEUED: "Queued",
    UnitStatus.WAITING_SPACE: "Waiting for space",
    UnitStatus.DOWNLOADING: "Downloading",
    UnitStatus.SWAPPING: "Finishing",
    UnitStatus.PAUSED: "Paused",
    UnitStatus.FAILED: "Failed",
    UnitStatus.DONE: "Done",
    UnitStatus.CANCELLED: "Cancelled",
}
KIND: dict[str, str] = {
    ModelKind.GGUF: "GGUF",
    ModelKind.SAFETENSORS: "Safetensors",
    ModelKind.LORA: "LoRA",
    ModelKind.OTHER: "Other",
}
CATEGORY: dict[str, str] = {
    Category.WEIGHTS: "Weights",
    Category.MMPROJ: "Vision (mmproj)",
    Category.DRAFT: "Draft",
    Category.ENGRAM: "Engram",
    Category.LORA: "LoRA",
    Category.IMATRIX: "Calibration data",
    Category.SMALL: "Small file",
    Category.OTHER: "Unrecognised",
}
PRIORITY: dict[str, str] = {Priority.HIGH: "High", Priority.NORMAL: "Normal", Priority.LOW: "Low"}
