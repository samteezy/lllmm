"""Quota and disk space, reserved for a whole unit before it starts.

Nothing is counted up or down. Every answer is worked out from the records and the partial files,
so usage cannot drift after a crash or a failed download.

Quota is what the mirror will hold once the running downloads are swapped in. Disk space is what
is still to be written, including the temporary second copy of a file that is being updated.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from lllmm import dto
from lllmm.db import Database
from lllmm.domain import LllmmError, Reason, UnitStatus
from lllmm.interfaces import SpaceCheck, Storage
from lllmm.services.settings import Settings

_CLAIMING = (UnitStatus.QUEUED, UnitStatus.DOWNLOADING, UnitStatus.SWAPPING)
_HELD_FILES = "('present', 'conflict')"


def readable(size: int) -> str:
    """A number of bytes in words, rounded up so that freeing that much is enough."""
    for unit, factor in (("TB", 1000**4), ("GB", 1000**3), ("MB", 1000**2)):
        if size >= factor:
            if size >= 10 * factor:
                return f"{-(-size // factor)} {unit}"
            return f"{-(-size * 10 // factor) / 10:g} {unit}"
    return f"{-(-size // 1000)} kB"


@dataclass(frozen=True, slots=True)
class _Unit:
    id: int
    status: UnitStatus
    claimed: bool
    size: int
    written: int
    """Bytes of its partial files."""
    replaced: int
    """Bytes of the local files its swap will replace or remove."""

    @property
    def growth(self) -> int:
        return self.size - self.replaced

    @property
    def pending(self) -> int:
        return max(0, self.size - self.written)


class SpaceLedger:
    def __init__(self, db: Database, storage: Storage, settings: Settings) -> None:
        self._db = db
        self._storage = storage
        self._settings = settings
        self._lock = threading.Lock()

    def reserve(self, unit_id: int) -> SpaceCheck:
        with self._lock:
            state = self._storage.state()
            if state.problem is not None:
                return SpaceCheck(False, state.problem)
            units, local = self._read()
            mine = next((u for u in units if u.id == unit_id), None)
            if mine is None:
                return SpaceCheck(False, Reason("gone", "This download no longer exists."))
            others = [u for u in units if u.id != unit_id]
            running = [u for u in others if u.claimed]
            short: list[tuple[str, str]] = []

            quota: int | None = self._settings.value("quota_bytes")
            if quota is not None and mine.growth > 0:
                after = (
                    local
                    + mine.growth
                    + sum(max(0, u.growth) for u in running)
                    # Partial files of stopped downloads take up room too.
                    + sum(max(0, u.written - u.replaced) for u in others if not u.claimed)
                )
                if after > quota:
                    short.append(("quota", f"{readable(after - quota)} more quota"))
            if mine.pending:
                try:
                    free, _ = self._storage.disk()
                except (OSError, LllmmError):
                    return SpaceCheck(False, Reason("disk_space", "The free disk space cannot be read."))
                missing = (
                    mine.pending
                    + sum(u.pending for u in running)
                    + self._settings.value("reserve_bytes")
                    - free
                )
                if missing > 0:
                    short.append(("disk_space", f"{readable(missing)} more free disk space"))

            if short:
                self.release(unit_id)
                text = "Needs " + " and ".join(words for _, words in short) + "."
                return SpaceCheck(False, Reason(short[0][0], text))
            self._db.execute(
                "UPDATE units SET quota_bytes = ?, disk_bytes = ? WHERE id = ?",
                (max(0, mine.growth), mine.pending, unit_id),
            )
            return SpaceCheck(True)

    def release(self, unit_id: int) -> None:
        self._db.execute("UPDATE units SET quota_bytes = 0, disk_bytes = 0 WHERE id = ?", (unit_id,))

    def snapshot(self) -> dto.Storage:
        state = self._storage.state()
        free: int | None = None
        total: int | None = None
        if state.ready:
            try:
                free, total = self._storage.disk()
            except (OSError, LllmmError):
                pass
        units, local = self._read()
        problem = state.problem
        return {
            "root": None if state.root is None else str(state.root),
            "ready": state.ready,
            "problem": None if problem is None else {"code": problem.code, "text": problem.text},
            "used_bytes": local + sum(u.written for u in units),
            "reserved_bytes": sum(u.pending for u in units if u.claimed),
            "quota_bytes": self._settings.value("quota_bytes"),
            "disk_free_bytes": free,
            "disk_total_bytes": total,
            "reserve_bytes": self._settings.value("reserve_bytes"),
        }

    def _read(self) -> tuple[list[_Unit], int]:
        """Every open unit, and the bytes of the mirrored files."""
        with self._db.tx():
            local: int = self._db.scalar(
                f"SELECT coalesce(sum(local_size), 0) FROM files WHERE local_state IN {_HELD_FILES}"
            )
            rows = self._db.all("SELECT * FROM units WHERE status NOT IN ('done', 'cancelled')")
            files: dict[int, list[Any]] = {}
            for row in self._db.all(
                "SELECT uf.* FROM unit_files uf JOIN units u ON u.id = uf.unit_id "
                "WHERE u.status NOT IN ('done', 'cancelled')"
            ):
                files.setdefault(row["unit_id"], []).append(row)
            held: dict[int, dict[str, int]] = {}
            for row in self._db.all(
                f"SELECT model_id, path, local_size FROM files WHERE local_state IN {_HELD_FILES} "
                "AND model_id IN (SELECT model_id FROM units WHERE status NOT IN ('done', 'cancelled'))"
            ):
                held.setdefault(row["model_id"], {})[row["path"]] = row["local_size"] or 0

        units: list[_Unit] = []
        for row in rows:
            own = files.get(row["id"], [])
            paths = {f["path"] for f in own} | set(json.loads(row["removes"]))
            status = UnitStatus(row["status"])
            units.append(
                _Unit(
                    id=row["id"],
                    status=status,
                    claimed=status in _CLAIMING and bool(row["quota_bytes"] or row["disk_bytes"]),
                    size=sum(f["size"] for f in own),
                    written=sum(self._written(row["id"], f) for f in own),
                    replaced=sum(held.get(row["model_id"], {}).get(p, 0) for p in paths),
                )
            )
        return units, local

    def _written(self, unit_id: int, file: Any) -> int:
        try:
            return min(self._storage.part_path(unit_id, file["path"]).stat().st_size, file["size"])
        except FileNotFoundError:
            return 0
        except (OSError, LllmmError):
            # Not mounted: the last recorded progress is the best there is.
            return int(file["bytes_done"])
