"""The history shown on the Activity page."""

from __future__ import annotations

import logging
from typing import Any

from lllmm import dto
from lllmm.db import Database, now
from lllmm.domain import ActivityKind, Level

log = logging.getLogger(__name__)

KEEP = 20_000
_LEVELS = {Level.INFO: logging.INFO, Level.WARNING: logging.WARNING, Level.ERROR: logging.ERROR}


def record(
    db: Database,
    kind: ActivityKind,
    message: str,
    *,
    level: Level = Level.INFO,
    model_id: int | None = None,
    repo_id: str | None = None,
) -> None:
    """Add an entry, also to the container log. Never put tokens, signed URLs or full exception texts in the message."""
    with db.tx():
        if model_id is not None and repo_id is None:
            repo_id = db.scalar("SELECT repo_id FROM models WHERE id = ?", (model_id,))
        entry = db.insert(
            "INSERT INTO activity (at, kind, level, model_id, repo_id, message) VALUES (?, ?, ?, ?, ?, ?)",
            (now(), kind, level, model_id, repo_id, message),
        )
        db.execute("DELETE FROM activity WHERE id <= ?", (entry - KEEP,))
    log.log(_LEVELS[level], "%s%s", f"{repo_id}: " if repo_id else "", message)


class ActivityLog:
    def __init__(self, db: Database) -> None:
        self._db = db

    def listing(
        self, page: int, page_size: int, model_id: int | None, level: str | None, kind: str | None
    ) -> dto.ActivityList:
        where, params = ["1 = 1"], list[Any]()
        for column, value in (("model_id", model_id), ("level", level), ("kind", kind)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        clause = " AND ".join(where)
        total = self._db.scalar(f"SELECT count(*) FROM activity WHERE {clause}", params)
        rows = self._db.all(
            f"SELECT * FROM activity WHERE {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        return {
            "items": [
                {
                    "id": r["id"],
                    "at": r["at"],
                    "kind": ActivityKind(r["kind"]),
                    "level": Level(r["level"]),
                    "model_id": r["model_id"],
                    "repo_id": r["repo_id"],
                    "message": r["message"],
                }
                for r in rows
            ],
            "page": page,
            "page_size": page_size,
            "total": total,
        }
