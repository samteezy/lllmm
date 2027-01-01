"""What GET /status reports: the banners, storage use and what the queue is doing."""

from __future__ import annotations

from lllmm import __version__, dto
from lllmm.container import Container
from lllmm.core.gate import RESCAN_NEEDED
from lllmm.domain import Level
from lllmm.api.format import size

DEFAULT_SOURCE = "huggingface"


def _banner(level: Level, code: str, text: str) -> dto.Banner:
    return {"level": level, "code": code, "text": text}


def _banners(app: Container, storage: dto.Storage, complete: bool, held: int) -> list[dto.Banner]:
    banners: list[dto.Banner] = []
    if not complete:
        banners.append(
            _banner(
                Level.WARNING,
                "setup_incomplete",
                "Setup is not finished. Nothing is downloaded until you finish it.",
            )
        )
    elif storage["problem"] is not None:
        banners.append(_banner(Level.ERROR, storage["problem"]["code"], storage["problem"]["text"]))
    if app.db.get_setting(RESCAN_NEEDED):
        banners.append(
            _banner(
                Level.WARNING,
                RESCAN_NEEDED,
                "The folder was changed. Downloads start again when the rescan is done. "
                "You can start a rescan in Settings.",
            )
        )
    if held:
        what = "1 download is" if held == 1 else f"{held} downloads are"
        banners.append(
            _banner(
                Level.WARNING,
                "downloads_held",
                f"{what} waiting for space. Free up space or raise the quota.",
            )
        )
    quota = storage["quota_bytes"]
    if quota is not None and storage["used_bytes"] > quota:
        banners.append(
            _banner(
                Level.WARNING,
                "over_quota",
                f"Using {size(storage['used_bytes'])} of a {size(quota)} quota. "
                "Nothing is deleted automatically. Delete files or raise the quota.",
            )
        )
    sources = {DEFAULT_SOURCE} | {r[0] for r in app.db.all("SELECT DISTINCT provider FROM models")}
    for source in sorted(sources):
        seconds = app.gate.remaining(source)
        if seconds > 0:
            wait = f"{int(seconds // 60) + 1} minutes" if seconds >= 60 else "less than a minute"
            name = "Hugging Face" if source == DEFAULT_SOURCE else source
            banners.append(
                _banner(
                    Level.WARNING,
                    "rate_limited",
                    f"{name} asked us to slow down. Requests start again in {wait}.",
                )
            )
    return banners


def build_status(app: Container, *, login_required: bool, logged_in: bool) -> dto.Status:
    complete = bool(app.db.get_setting("setup_complete"))
    if not logged_in:
        # The operation is public, so say nothing about folders, sizes or downloads.
        return {
            "version": __version__,
            "setup_complete": complete,
            "login_required": login_required,
            "logged_in": False,
            "banners": [],
            "storage": {
                "root": None,
                "ready": False,
                "problem": None,
                "used_bytes": 0,
                "reserved_bytes": 0,
                "quota_bytes": None,
                "disk_free_bytes": None,
                "disk_total_bytes": None,
                "reserve_bytes": 0,
            },
            "downloads": {"active": 0, "queued": 0, "held": 0, "failed": 0, "bytes_per_second": 0, "limit_mbps": None},
        }
    counts = {
        r["status"]: r["n"]
        for r in app.db.all("SELECT status, count(*) AS n FROM units GROUP BY status")
    }
    held = counts.get("waiting_space", 0)
    storage = app.space.snapshot()
    return {
        "version": __version__,
        "setup_complete": complete,
        "login_required": login_required,
        "logged_in": True,
        "banners": _banners(app, storage, complete, held),
        "storage": storage,
        "downloads": {
            "active": counts.get("downloading", 0) + counts.get("swapping", 0),
            "queued": counts.get("queued", 0),
            "held": held,
            "failed": counts.get("failed", 0),
            "bytes_per_second": app.queue.speed(),
            "limit_mbps": app.speed.mbps(),
        },
    }
