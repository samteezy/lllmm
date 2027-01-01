"""Quota and disk space. Thin version: reports, and always says yes."""

from __future__ import annotations

from lllmm import dto
from lllmm.db import Database
from lllmm.interfaces import SpaceCheck, Storage
from lllmm.services.settings import Settings


class SpaceLedger:
    def __init__(self, db: Database, storage: Storage, settings: Settings) -> None:
        self._db = db
        self._storage = storage
        self._settings = settings

    def reserve(self, unit_id: int) -> SpaceCheck:
        return SpaceCheck(True)

    def release(self, unit_id: int) -> None:
        self._db.execute("UPDATE units SET quota_bytes = 0, disk_bytes = 0 WHERE id = ?", (unit_id,))

    def snapshot(self) -> dto.Storage:
        state = self._storage.state()
        free, total = self._storage.disk() if state.ready else (None, None)
        used = self._db.scalar("SELECT coalesce(sum(local_size), 0) FROM files WHERE local_state = 'present'")
        problem = state.problem
        return {
            "root": None if state.root is None else str(state.root),
            "ready": state.ready,
            "problem": None if problem is None else {"code": problem.code, "text": problem.text},
            "used_bytes": used,
            "reserved_bytes": self._db.scalar("SELECT coalesce(sum(quota_bytes), 0) FROM units"),
            "quota_bytes": self._settings.value("quota_bytes"),
            "disk_free_bytes": free,
            "disk_total_bytes": total,
            "reserve_bytes": self._settings.value("reserve_bytes"),
        }
