"""The Downloads page: the queue grouped by model, in the order it runs."""

from __future__ import annotations

from contextlib import suppress
from typing import Any, Protocol

from lllmm import dto
from lllmm.db import Database
from lllmm.domain import Conflict, InvalidInput, NotFound, Priority, UnitStatus
from lllmm.interfaces import DownloadQueue

_OPEN = "u.status NOT IN ('done', 'cancelled')"
# Models with something running come first, then those waiting for a slot, then those held back.
# Within each, the order is the one the queue follows: priority, then position.
_GROUPS = f"""
SELECT m.id, m.repo_id, m.priority FROM models m JOIN units u ON u.model_id = m.id AND {_OPEN}
GROUP BY m.id
ORDER BY min(CASE
    WHEN u.status IN ('downloading', 'swapping') THEN 0
    WHEN u.status = 'queued' THEN 1
    ELSE 2 END),
  CASE m.priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, m.position, m.id
LIMIT ? OFFSET ?
"""


class ControllableQueue(DownloadQueue, Protocol):
    def act(self, unit_id: int, action: str) -> None: ...

    def move_to_top(self, model_id: int) -> None: ...


class Downloads:
    def __init__(self, db: Database, queue: ControllableQueue) -> None:
        self._db = db
        self._queue = queue

    def listing(self, page: int, page_size: int) -> dto.DownloadList:
        with self._db.tx():
            total = self._db.scalar(f"SELECT count(DISTINCT u.model_id) FROM units u WHERE {_OPEN}")
            groups = self._db.all(_GROUPS, (page_size, (page - 1) * page_size))
            rows = [
                (
                    model,
                    [
                        (unit, self._db.all(
                            "SELECT * FROM unit_files WHERE unit_id = ? ORDER BY path", (unit["id"],)
                        ))
                        for unit in self._db.all(
                            f"SELECT * FROM units u WHERE model_id = ? AND {_OPEN} ORDER BY rank, id",
                            (model["id"],),
                        )
                    ],
                )
                for model in groups
            ]  # fmt: skip
        # Speeds come from the queue, which has its own lock: ask outside the transaction.
        items = [self._group(model, units) for model, units in rows]
        return {"items": items, "page": page, "page_size": page_size, "total": total}

    def _group(self, model: Any, rows: list[tuple[Any, list[Any]]]) -> dto.DownloadGroup:
        units = [self._unit(unit, files) for unit, files in rows]
        return {
            "model_id": model["id"],
            "repo_id": model["repo_id"],
            "priority": Priority(model["priority"]),
            "size": sum(u["size"] for u in units),
            "bytes_done": sum(u["bytes_done"] for u in units),
            "bytes_per_second": sum(u["bytes_per_second"] for u in units),
            "units": units,
        }

    def _unit(self, unit: Any, files: list[Any]) -> dto.DownloadUnit:
        return {
            "id": unit["id"],
            "label": unit["label"],
            "status": UnitStatus(unit["status"]),
            "reason": None
            if unit["reason_code"] is None
            else {"code": unit["reason_code"], "text": unit["reason_text"]},
            "size": sum(f["size"] for f in files),
            "bytes_done": sum(f["bytes_done"] for f in files),
            "bytes_per_second": self._queue.speed(unit["id"]),
            "next_attempt_at": unit["next_attempt_at"],
            "files": [
                {
                    "path": f["path"],
                    "size": f["size"],
                    "bytes_done": f["bytes_done"],
                    "verified": bool(f["verified"]),
                }
                for f in files
            ],
        }

    def act_on_unit(self, unit_id: int, action: str) -> None:
        self._queue.act(unit_id, action)

    def act_on_model(self, model_id: int, action: str) -> None:
        if self._db.one("SELECT id FROM models WHERE id = ?", (model_id,)) is None:
            raise NotFound("No such model.")
        if action == "move_to_top":
            self._queue.move_to_top(model_id)
            return
        if action not in ("pause", "resume", "retry", "cancel"):
            raise InvalidInput("Unknown action.")
        for row in self._db.all(
            f"SELECT id FROM units u WHERE model_id = ? AND {_OPEN} ORDER BY rank, id", (model_id,)
        ):
            # Units for which the action makes no sense are left as they are.
            with suppress(Conflict, NotFound):
                self._queue.act(row["id"], action)
