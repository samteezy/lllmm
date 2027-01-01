"""The download queue. Thin version: keeps the records but downloads nothing."""

from __future__ import annotations

import json
from collections.abc import Iterable

from lllmm.core.status import refresh_model
from lllmm.db import Database, now
from lllmm.interfaces import UnitRequest


class UnitQueue:
    def __init__(self, db: Database) -> None:
        self._db = db

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def enqueue(self, request: UnitRequest) -> int | None:
        with self._db.tx():
            self._db.execute(
                "DELETE FROM units WHERE model_id = ? AND unit_key = ? AND status NOT IN ('done', 'cancelled')",
                (request.model_id, request.unit_key),
            )
            unit_id = self._db.insert(
                "INSERT INTO units (model_id, unit_key, label, rank, commit_sha, removes, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request.model_id, request.unit_key, request.label, request.rank,
                    request.commit, json.dumps(request.removes), now(),
                ),
            )  # fmt: skip
            for f in request.files:
                self._db.execute(
                    "INSERT INTO unit_files (unit_id, path, size, hash_algo, hash) VALUES (?, ?, ?, ?, ?)",
                    (unit_id, f.path, f.size, f.hash.algo, f.hash.value),
                )
            refresh_model(self._db, request.model_id)
        return unit_id

    def cancel_files(self, model_id: int, paths: Iterable[str] | None = None) -> None:
        wanted = None if paths is None else set(paths)
        with self._db.tx():
            for row in self._db.all(
                "SELECT uf.path, u.id FROM units u JOIN unit_files uf ON uf.unit_id = u.id "
                "WHERE u.model_id = ? AND u.status NOT IN ('done', 'cancelled')",
                (model_id,),
            ):
                if wanted is None or row["path"] in wanted:
                    self._db.execute("UPDATE units SET status = 'cancelled' WHERE id = ?", (row["id"],))
            refresh_model(self._db, model_id)

    def poke(self) -> None:
        pass

    def speed(self, unit_id: int | None = None) -> int:
        return 0
