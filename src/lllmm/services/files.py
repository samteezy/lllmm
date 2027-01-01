"""One model's files: listing, choosing, deleting, blocking.

Changes to records and disk are made while holding the syncer's lock, so that nothing worked out
from older records is queued afterwards. Queueing itself, which may hash, is left to the background.
"""

from __future__ import annotations

import logging
from typing import Any

from lllmm import dto
from lllmm.core.records import KEPT, drop_quant, reselect, set_local, set_wanted, wanted_of
from lllmm.core.status import refresh_model
from lllmm.core.sync import ModelSyncer
from lllmm.db import Database, now
from lllmm.domain import (
    ActivityKind,
    Category,
    Conflict,
    FileStatus,
    HashAlgo,
    InvalidInput,
    LocalState,
    NotFound,
    UpstreamState,
)
from lllmm.interfaces import DownloadQueue, FileContent, FoundFile, FoundFileList, Storage
from lllmm.logs import technical
from lllmm.services.activity import record
from lllmm.services.models import like
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)


class Files:
    def __init__(
        self, db: Database, storage: Storage, queue: DownloadQueue, syncer: ModelSyncer, settings: Settings
    ) -> None:
        self._db = db
        self._settings = settings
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

    def search(
        self,
        *,
        q: str | None,
        model_id: int | None,
        category: str | None,
        status: str | None,
        on_disk: bool | None,
        page: int,
        page_size: int,
    ) -> FoundFileList:
        if model_id is not None:
            self._model(model_id)
        where, params = ["1 = 1"], list[Any]()
        for word in (q or "").split():
            where.append("m.repo_id || '/' || f.path LIKE ? ESCAPE '\\'")
            params.append(like(word))
        for column, value in (("model_id", model_id), ("category", category), ("status", status)):
            if value is not None:
                where.append(f"f.{column} = ?")
                params.append(value)
        if on_disk is not None:
            where.append(f"f.local_state {'IN' if on_disk else 'NOT IN'} ('present', 'conflict')")
        source = f"FROM files f JOIN models m ON m.id = f.model_id WHERE {' AND '.join(where)}"
        rows = self._db.all(
            f"SELECT f.*, m.repo_id {source} ORDER BY m.repo_id COLLATE NOCASE, m.id, f.path LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        items: list[FoundFile] = [
            {"model_id": r["model_id"], "repo_id": r["repo_id"], **self._file(r)} for r in rows
        ]
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": self._db.scalar(f"SELECT count(*) {source}", params),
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
            # For a kept file it is a note of what was declined, not the hash of what is on disk.
            "local_hash": None
            if r["local_hash_algo"] == KEPT or r["local_state"] == LocalState.ABSENT
            else r["local_hash"],
        }

    def read(self, model_id: int, file_id: int, limit: int) -> FileContent:
        model = self._model(model_id)
        path = self._rows(model_id, [file_id])[0]["path"]
        place = (model["provider"], model["repo_id"], path)
        try:
            found = self._storage.stat(*place)
            data = self._storage.read(*place, limit)
        except OSError as error:
            raise Conflict(f"{path} could not be read. Check its permissions.") from error
        if found is None or data is None:
            raise NotFound(f"{path} is not on disk.")
        return FileContent(model["repo_id"], path, found.size, data)

    def _rows(self, model_id: int, file_ids: list[int]) -> list[Any]:
        """The files with these IDs, or NotFound if one of them is not this model's."""
        rows: list[Any] = []
        for file_id in dict.fromkeys(file_ids):
            row = self._db.one("SELECT * FROM files WHERE id = ? AND model_id = ?", (file_id, model_id))
            if row is None:
                raise NotFound("No such file in this model. Reload the page.")
            rows.append(row)
        return rows

    def _quant_rows(self, model_id: int, quant: str) -> list[Any]:
        return self._db.all(
            "SELECT * FROM files WHERE model_id = ? AND category = 'weights' AND quant = ? ORDER BY path",
            (model_id, quant),
        )

    def _override(self, rows: list[Any], value: bool | None) -> None:
        for row in rows:
            self._db.execute("UPDATE files SET override = ? WHERE id = ?", (value, row["id"]))

    def _reselect(self, model_id: int) -> None:
        reselect(self._db, self._settings, model_id)
        refresh_model(self._db, model_id)

    def update_selection(self, model_id: int, patch: dto.SelectionPatch) -> None:
        removed = [q.upper() for q in patch.get("remove_quants", [])]
        added = [q.upper() for q in patch.get("add_quants", [])]
        with self._syncer.lock, self._db.tx():
            self._model(model_id)
            chosen = self._rows(model_id, patch.get("select_files", []))
            dropped = self._rows(model_id, patch.get("deselect_files", []))
            reselect(self._db, self._settings, model_id)
            wanted = wanted_of(self._db, model_id)
            for quant in removed:
                wanted = drop_quant(wanted, quant)
                self._override(self._quant_rows(model_id, quant), None)
            for quant in added:
                if [quant] not in wanted:
                    wanted.append([quant])
                self._override([r for r in self._quant_rows(model_id, quant) if r["override"] == 0], None)
            set_wanted(self._db, model_id, wanted)
            reselect(self._db, self._settings, model_id)
            for quant in removed:
                self._override([r for r in self._quant_rows(model_id, quant) if r["selected"]], False)
            for quant in added:
                rows = self._quant_rows(model_id, quant)
                if rows and not any(r["selected"] for r in rows):
                    # Several models share this label, so it cannot stand as a quant choice.
                    self._override(rows, True)
                    set_wanted(self._db, model_id, drop_quant(wanted_of(self._db, model_id), quant))
            self._override(chosen, True)
            self._override(dropped, False)
            self._reselect(model_id)
        self._syncer.plan_later(model_id)

    def set_category(self, model_id: int, file_id: int, category: str | None) -> dto.File:
        with self._syncer.lock, self._db.tx():
            self._model(model_id)
            self._rows(model_id, [file_id])
            self._db.execute("UPDATE files SET category_override = ? WHERE id = ?", (category, file_id))
            self._reselect(model_id)
        self._syncer.plan_later(model_id)
        return self._file(self._rows(model_id, [file_id])[0])

    # Deleting

    def delete(self, model_id: int, request: dto.DeletionRequest) -> dto.DeletionResult:
        self._model(model_id)
        ids = request.get("file_ids")
        quant = request.get("quant")
        block = request.get("block", False)
        if (ids is None) == (quant is None):
            raise InvalidInput("Say which files to delete, or which quant.")
        self._storage.require()
        quant = None if quant is None else quant.upper()
        deleted = freed = 0
        failed: list[str] = []
        with self._syncer.lock:
            # It may have been removed or renamed while we waited.
            model = self._model(model_id)
            provider, repo = model["provider"], model["repo_id"]
            # Settles which list chose which quant, so that the right one is dropped.
            self._reselect(model_id)
            rows = self._rows(model_id, ids or []) if quant is None else self._quant_rows(model_id, quant)
            if quant is not None and not rows:
                raise NotFound(f"This model has no {quant}.")
            paths = [r["path"] for r in rows]
            if not paths:
                return {"deleted_files": 0, "freed_bytes": 0}
            # Waits for running downloads and swaps, so the records are read again afterwards.
            self._queue.cancel_files(model_id, paths)
            gone: list[Any] = []
            for row in self._rows(model_id, [r["id"] for r in rows]):
                if row["local_state"] != LocalState.ABSENT:
                    try:
                        there = self._storage.stat(provider, repo, row["path"]) is not None
                        freed += self._storage.delete(provider, repo, [row["path"]])
                        deleted += there
                    except (InvalidInput, Conflict, OSError) as error:
                        log.warning("%s: could not delete %s: %s", repo, row["path"], technical(error))
                        failed.append(row["path"])
                        continue
                gone.append(row)
            with self._db.tx():
                for row in gone:
                    set_local(self._db, row["id"], LocalState.ABSENT)
                self._deselect(model_id, gone, quant, block)
                if deleted:
                    record(
                        self._db, ActivityKind.DELETED,
                        f"Deleted {quant + ', ' if quant else ''}{deleted} file{'' if deleted == 1 else 's'}.",
                        model_id=model_id,
                    )  # fmt: skip
        self._syncer.plan_later(model_id)
        if failed:
            raise Conflict(
                f"Could not delete {', '.join(failed[:3])}. Something is in the way, "
                "or the folder does not allow it."
            )
        return {"deleted_files": deleted, "freed_bytes": freed}

    def _deselect(self, model_id: int, rows: list[Any], quant: str | None, block: bool) -> None:
        """Make sure deleted files do not come back with the next sync."""
        if quant is not None:
            set_wanted(self._db, model_id, drop_quant(wanted_of(self._db, model_id), quant))
            self._override(rows, None)
        if block:
            for row in rows:
                self._db.execute(
                    "INSERT OR IGNORE INTO block_rules (model_id, pattern, created_at) VALUES (?, ?, ?)",
                    (model_id, row["path"], now()),
                )
            record(
                self._db, ActivityKind.BLOCKED,
                f"{len(rows)} file{'' if len(rows) == 1 else 's'} added to the block list.",
                model_id=model_id,
            )  # fmt: skip
        elif quant is None:
            self._override(rows, False)
        reselect(self._db, self._settings, model_id)
        if quant is not None and not block:
            left = {r["id"] for r in rows}
            self._override([r for r in self._quant_rows(model_id, quant) if r["id"] in left and r["selected"]], False)
        self._reselect(model_id)

    # Missing and conflicting files

    def resolve(self, model_id: int, request: dto.ResolveRequest) -> None:
        self._storage.require()
        ids = [r["id"] for r in self._rows(model_id, request["file_ids"])]
        if request["action"] == "keep_local":
            self._keep_local(model_id, ids)
            self._syncer.plan_later(model_id)
            return
        with self._syncer.lock, self._db.tx():
            model = self._model(model_id)
            rows = [
                r for r in self._rows(model_id, ids)
                if r["local_state"] in (LocalState.CONFLICT, LocalState.MISSING)
            ]  # fmt: skip
            self._check_downloadable(model, rows)
            for row in rows:
                if row["local_state"] == LocalState.MISSING:
                    set_local(self._db, row["id"], LocalState.ABSENT)
                if not row["selected"]:
                    self._override([row], True)
            self._reselect(model_id)
        # Hashes what is in the way, which for a large file happens in the background.
        self._syncer.overwrite(model_id, [r["id"] for r in rows])

    def _keep_local(self, model_id: int, ids: list[int]) -> None:
        with self._syncer.lock:
            model = self._model(model_id)
            rows = [r for r in self._rows(model_id, ids) if r["local_state"] == LocalState.CONFLICT]
            if not rows:
                return
            # A download on its way to this file must not arrive after the user said no.
            self._queue.cancel_files(model_id, [r["path"] for r in rows])
            with self._db.tx():
                for row in self._rows(model_id, [r["id"] for r in rows]):
                    if row["local_state"] != LocalState.CONFLICT:
                        continue
                    try:
                        found = self._storage.stat(model["provider"], model["repo_id"], row["path"])
                    except (InvalidInput, Conflict) as error:
                        raise Conflict(f"Something is in the way of {row['path']}. {error.message}") from error
                    if found is None:
                        raise Conflict(f"{row['path']} is not there any more. Download it again.")
                    set_local(
                        self._db, row["id"], LocalState.PRESENT, digest=row["hash"], algo=KEPT,
                        size=found.size, mtime_ns=found.mtime_ns,
                    )  # fmt: skip
                self._reselect(model_id)

    def _check_downloadable(self, model: Any, rows: list[Any]) -> None:
        if rows and model["upstream_state"] != UpstreamState.OK:
            raise Conflict("Nothing can be downloaded for this model now. See its status.")
        for row in rows:
            if not row["upstream"]:
                raise Conflict(f"{row['path']} is no longer available at the source.")
            if row["blocked"]:
                raise Conflict(f"{row['path']} is on the block list. Remove it there first.")

    # The block list

    def blocks(self, model_id: int) -> dto.BlockRuleList:
        self._model(model_id)
        rows = self._db.all("SELECT * FROM block_rules WHERE model_id = ? ORDER BY pattern", (model_id,))
        return {
            "items": [{"id": r["id"], "pattern": r["pattern"], "created_at": r["created_at"]} for r in rows]
        }

    def add_block(self, model_id: int, pattern: str) -> dto.BlockRule:
        created = now()
        with self._syncer.lock:
            self._model(model_id)
            with self._db.tx():
                if self._db.scalar(
                    "SELECT count(*) FROM block_rules WHERE model_id = ? AND pattern = ?", (model_id, pattern)
                ):
                    raise Conflict("That is already on the block list.")
                block_id = self._db.insert(
                    "INSERT INTO block_rules (model_id, pattern, created_at) VALUES (?, ?, ?)",
                    (model_id, pattern, created),
                )
                self._reselect(model_id)
                record(self._db, ActivityKind.BLOCKED, f"Blocked {pattern}.", model_id=model_id)
            blocked = self._db.all("SELECT path FROM files WHERE model_id = ? AND blocked", (model_id,))
            if blocked:
                self._queue.cancel_files(model_id, [r["path"] for r in blocked])
        self._syncer.plan_later(model_id)
        return {"id": block_id, "pattern": pattern, "created_at": created}

    def remove_block(self, model_id: int, block_id: int) -> None:
        self._model(model_id)
        with self._syncer.lock, self._db.tx():
            if not self._db.execute(
                "DELETE FROM block_rules WHERE id = ? AND model_id = ?", (block_id, model_id)
            ).rowcount:
                raise NotFound("No such block rule.")
            self._reselect(model_id)
        self._syncer.plan_later(model_id)
