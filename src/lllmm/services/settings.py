"""The user's settings, with defaults and checks that go beyond the contract."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from lllmm import dto
from lllmm.config import Config
from lllmm.core.gate import RESCAN_NEEDED
from lllmm.db import Database
from lllmm.domain import ActivityKind, InvalidInput
from lllmm.interfaces import Storage
from lllmm.services.activity import record

DEFAULTS: dict[str, Any] = {
    "folder": None,
    "default_quants": [],
    "mmproj_preference": ["F16", "BF16", "Q8_0"],
    "draft_preference": ["Q8_0", "BF16", "F16"],
    "engram_preference": ["Q8_0", "BF16"],
    "include_loras": True,
    "schedule_high": {"every": "day", "weekday": 0, "time": "03:00"},
    "schedule_normal": {"every": "week", "weekday": 6, "time": "03:00"},
    "parallel_downloads": 2,
    "speed_limit_mbps": None,
    "speed_window": None,
    "quota_bytes": None,
    "reserve_bytes": 10 * 1000**3,
    "setup_complete": False,
}
TOKEN = "hf_token"


def _upper(labels: list[str]) -> list[str]:
    return list(dict.fromkeys(label.upper() for label in labels))


class Settings:
    def __init__(self, db: Database, config: Config, storage: Storage) -> None:
        self._db = db
        self._config = config
        self._storage = storage
        self.on_change: list[Callable[[set[str]], None]] = []
        """Called after a change with the names of the changed settings."""

    def value(self, key: str) -> Any:
        stored = self._db.get_setting(key)
        return DEFAULTS[key] if stored is None else stored

    def token(self) -> str | None:
        """For the provider only. Must never reach a log, a page or the API."""
        return self._config.hf_token or self._db.get_setting(TOKEN)

    def get(self) -> dto.Settings:
        if self._config.hf_token:
            source = "environment"
        else:
            source = "settings" if self._db.get_setting(TOKEN) else None
        values = {key: self.value(key) for key in DEFAULTS}
        values["token"] = {"set": source is not None, "source": source}
        values["timezone"] = time.tzname[time.localtime().tm_isdst > 0]
        return cast(dto.Settings, values)

    def update(self, patch: dto.SettingsPatch) -> dto.Settings:
        new: dict[str, Any] = dict(patch)
        if "default_quants" in new:
            new["default_quants"] = [_upper(slot) for slot in new["default_quants"]]
        for key in ("mmproj_preference", "draft_preference", "engram_preference"):
            if key in new:
                new[key] = _upper(new[key])
        window = new.get("speed_window")
        if window is not None:
            if window["start"] == window["end"]:
                raise InvalidInput(
                    "The speed limit needs two different times. For a whole day, use 00:00 to 23:59."
                )
            new["speed_window"] = {**window, "days": sorted(set(window["days"]))}
        if TOKEN in new:
            if self._config.hf_token:
                raise InvalidInput(
                    "The token is set by the HF_TOKEN environment variable and can only be changed there."
                )
            if new[TOKEN] is not None:
                new[TOKEN] = new[TOKEN].strip()
                if not new[TOKEN].isascii() or not new[TOKEN].isprintable() or " " in new[TOKEN]:
                    raise InvalidInput("That does not look like a token.")

        folder: str | None = new.get("folder", self.value("folder"))
        if folder is None and (new.get("setup_complete") or self.value("setup_complete")):
            raise InvalidInput("Choose a folder first.")
        if folder is not None and folder != self.value("folder"):
            root = self.resolve_folder(folder)
            new["folder"] = folder = root.relative_to(self._config.share.resolve()).as_posix()
            if folder == ".":
                new["folder"] = folder = ""
            self._storage.prepare(root)

        changed = {
            k for k, v in new.items() if v != (self._db.get_setting(k) if k == TOKEN else self.value(k))
        }
        if not changed:
            return self.get()
        with self._db.tx():
            for key in changed:
                self._db.set_setting(key, new[key])
            if "folder" in changed and self._db.scalar("SELECT count(*) FROM models"):
                self._db.set_setting(RESCAN_NEEDED, True)
            names = ", ".join(sorted(k.replace("_", " ") for k in changed))
            record(self._db, ActivityKind.SETTINGS, f"Changed: {names}.")
        for listener in self.on_change:
            listener(changed)
        return self.get()

    def resolve_folder(self, relative: str) -> Path:
        """An existing folder inside the mounted share."""
        share = self._config.share.resolve()
        if "\0" in relative:
            raise InvalidInput("That folder name is not valid.")
        try:
            path = (share / relative.strip("/")).resolve()
            found = path.is_dir()
        except (OSError, UnicodeError, RuntimeError):
            # Too long, a loop of links, or characters the file system cannot hold.
            raise InvalidInput("That folder name is not valid.") from None
        if not path.is_relative_to(share):
            raise InvalidInput("The folder must be inside the mounted share.")
        if not found:
            raise InvalidInput(f"There is no folder {share / relative.strip('/')}.")
        return path
