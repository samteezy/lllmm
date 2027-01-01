"""The Downloads page: the queue grouped by model. Thin version."""

from __future__ import annotations

from lllmm import dto
from lllmm.core.status import refresh_model
from lllmm.db import Database
from lllmm.domain import NotFound, Priority, UnitStatus
from lllmm.interfaces import DownloadQueue

_STATUS = {"pause": "paused", "resume": "queued", "retry": "queued", "cancel": "cancelled"}


class Downloads:
    def __init__(self, db: Database, queue: DownloadQueue) -> None:
        self._db = db
        self._queue = queue

    def listing(self, page: int, page_size: int) -> dto.DownloadList:
        groups = self._db.all(
            "SELECT * FROM models m WHERE EXISTS (SELECT 1 FROM units u WHERE u.model_id = m.id "
            "AND u.status NOT IN ('done', 'cancelled')) "
            "ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, position"
        )
        items: list[dto.DownloadGroup] = []
        for m in groups[(page - 1) * page_size : page * page_size]:
            units: list[dto.DownloadUnit] = []
            for u in self._db.all(
                "SELECT * FROM units WHERE model_id = ? AND status NOT IN ('done', 'cancelled') ORDER BY rank, id",
                (m["id"],),
            ):
                files = self._db.all("SELECT * FROM unit_files WHERE unit_id = ? ORDER BY path", (u["id"],))
                units.append(
                    {
                        "id": u["id"],
                        "label": u["label"],
                        "status": UnitStatus(u["status"]),
                        "reason": None
                        if u["reason_code"] is None
                        else {"code": u["reason_code"], "text": u["reason_text"]},
                        "size": sum(f["size"] for f in files),
                        "bytes_done": sum(f["bytes_done"] for f in files),
                        "bytes_per_second": self._queue.speed(u["id"]),
                        "next_attempt_at": u["next_attempt_at"],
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
                )
            items.append(
                {
                    "model_id": m["id"],
                    "repo_id": m["repo_id"],
                    "priority": Priority(m["priority"]),
                    "size": sum(u["size"] for u in units),
                    "bytes_done": sum(u["bytes_done"] for u in units),
                    "bytes_per_second": sum(u["bytes_per_second"] for u in units),
                    "units": units,
                }
            )
        return {"items": items, "page": page, "page_size": page_size, "total": len(groups)}

    def act_on_unit(self, unit_id: int, action: str) -> None:
        row = self._db.one("SELECT model_id FROM units WHERE id = ?", (unit_id,))
        if row is None:
            raise NotFound("No such download.")
        self._db.execute("UPDATE units SET status = ? WHERE id = ?", (_STATUS[action], unit_id))
        refresh_model(self._db, row["model_id"])

    def act_on_model(self, model_id: int, action: str) -> None:
        if action != "move_to_top":
            for row in self._db.all(
                "SELECT id FROM units WHERE model_id = ? AND status NOT IN ('done', 'cancelled')", (model_id,)
            ):
                self.act_on_unit(row["id"], action)
