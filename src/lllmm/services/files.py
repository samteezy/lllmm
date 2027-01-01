"""One model's files: listing, choosing, deleting, blocking. Reading is complete, changing is thin."""

from __future__ import annotations

import json
from typing import Any

from lllmm import dto
from lllmm.core.status import refresh_model
from lllmm.db import Database, now
from lllmm.domain import Category, Conflict, FileStatus, HashAlgo, NotFound
from lllmm.interfaces import DownloadQueue, Storage, Syncer
from lllmm.services.models import like


class Files:
    def __init__(self, db: Database, storage: Storage, queue: DownloadQueue, syncer: Syncer) -> None:
        self._db = db
        self._storage = storage
        self._queue = queue
        self._syncer = syncer

    def listing(
        self,
        model_id: int,
        *,
        q: str | None,
        category: str | None,
        status: str | None,
        selected: bool | None,
        page: int,
        page_size: int,
    ) -> dto.FileList:
        self._model(model_id)
        where, params = ["model_id = ?"], list[Any]([model_id])
        if q:
            where.append("path LIKE ? ESCAPE '\\'")
            params.append(like(q))
        for column, value in (("category", category), ("status", status), ("selected", selected)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        clause = " AND ".join(where)
        rows = self._db.all(
            f"SELECT * FROM files WHERE {clause} ORDER BY path LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        return {
            "items": [self._file(r) for r in rows],
            "page": page,
            "page_size": page_size,
            "total": self._db.scalar(f"SELECT count(*) FROM files WHERE {clause}", params),
        }

    def _model(self, model_id: int) -> Any:
        row = self._db.one("SELECT * FROM models WHERE id = ?", (model_id,))
        if row is None:
            raise NotFound("No such model.")
        return row

    @staticmethod
    def _file(r: Any) -> dto.File:
        return {
            "id": r["id"],
            "path": r["path"],
            "category": Category(r["category"]),
            "category_overridden": r["category_override"] is not None,
            "quant": r["quant"],
            "size": r["size"],
            "hash_algo": HashAlgo(r["hash_algo"]),
            "hash": r["hash"],
            "upstream": bool(r["upstream"]),
            "selected": bool(r["selected"]),
            "blocked": bool(r["blocked"]),
            "status": FileStatus(r["status"]),
            "reason": None
            if r["reason_code"] is None
            else {"code": r["reason_code"], "text": r["reason_text"]},
            "local_bytes": r["local_size"] if r["local_state"] in ("present", "conflict") else None,
            "local_hash": r["local_hash"],
        }

    def update_selection(self, model_id: int, patch: dto.SelectionPatch) -> None:
        model = self._model(model_id)
        wanted: list[list[str]] = json.loads(model["wanted"])
        removed = {q.upper() for q in patch.get("remove_quants", [])}
        wanted = [slot for slot in wanted if not removed & set(slot)]
        for quant in patch.get("add_quants", []):
            if [quant.upper()] not in wanted:
                wanted.append([quant.upper()])
        with self._db.tx():
            self._db.execute("UPDATE models SET wanted = ? WHERE id = ?", (json.dumps(wanted), model_id))
            for ids, value in ((patch.get("select_files", []), 1), (patch.get("deselect_files", []), 0)):
                for file_id in ids:
                    self._db.execute(
                        "UPDATE files SET override = ? WHERE id = ? AND model_id = ?", (value, file_id, model_id)
                    )
        self._syncer.plan(model_id)

    def set_category(self, model_id: int, file_id: int, category: str | None) -> dto.File:
        self._db.execute(
            "UPDATE files SET category_override = ? WHERE id = ? AND model_id = ?", (category, file_id, model_id)
        )
        self._syncer.plan(model_id)
        row = self._db.one("SELECT * FROM files WHERE id = ? AND model_id = ?", (file_id, model_id))
        if row is None:
            raise NotFound("No such file.")
        return self._file(row)

    def delete(self, model_id: int, request: dto.DeletionRequest) -> dto.DeletionResult:
        self._model(model_id)
        freed = 0
        ids = request.get("file_ids", [])
        with self._db.tx():
            for file_id in ids:
                row = self._db.one("SELECT * FROM files WHERE id = ? AND model_id = ?", (file_id, model_id))
                if row is not None:
                    freed += row["local_size"] or 0
                    self._db.execute(
                        "UPDATE files SET local_state = 'absent', local_size = NULL, local_hash = NULL WHERE id = ?",
                        (file_id,),
                    )
            refresh_model(self._db, model_id)
        return {"deleted_files": len(ids), "freed_bytes": freed}

    def resolve(self, model_id: int, request: dto.ResolveRequest) -> None:
        self._model(model_id)
        self._syncer.plan(model_id)

    def blocks(self, model_id: int) -> dto.BlockRuleList:
        self._model(model_id)
        rows = self._db.all("SELECT * FROM block_rules WHERE model_id = ? ORDER BY pattern", (model_id,))
        return {
            "items": [{"id": r["id"], "pattern": r["pattern"], "created_at": r["created_at"]} for r in rows]
        }

    def add_block(self, model_id: int, pattern: str) -> dto.BlockRule:
        self._model(model_id)
        if self._db.scalar(
            "SELECT count(*) FROM block_rules WHERE model_id = ? AND pattern = ?", (model_id, pattern)
        ):
            raise Conflict("That is already on the block list.")
        created = now()
        block_id = self._db.insert(
            "INSERT INTO block_rules (model_id, pattern, created_at) VALUES (?, ?, ?)", (model_id, pattern, created)
        )
        self._syncer.plan(model_id)
        return {"id": block_id, "pattern": pattern, "created_at": created}

    def remove_block(self, model_id: int, block_id: int) -> None:
        self._model(model_id)
        if not self._db.execute(
            "DELETE FROM block_rules WHERE id = ? AND model_id = ?", (block_id, model_id)
        ).rowcount:
            raise NotFound("No such block rule.")
        self._syncer.plan(model_id)
