"""Models: previews, adding, listing, removing. Reading is complete, changing is a thin version."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from lllmm import dto
from lllmm.core import classify, selection
from lllmm.core.records import reselect, rules_for, store_listing
from lllmm.db import Database, now
from lllmm.domain import (
    PRIORITY_RANK,
    Category,
    InvalidInput,
    JobKind,
    LllmmError,
    ModelKind,
    ModelStatus,
    NotFound,
    Priority,
    RemoteFile,
    UpstreamState,
)
from lllmm.interfaces import JobContext, Jobs, Provider, Space, Storage, Syncer
from lllmm.services.settings import Settings

_SORT = {
    "repo_id": "m.repo_id COLLATE NOCASE",
    "status": "m.status",
    "priority": "CASE m.priority " + " ".join(f"WHEN '{p}' THEN {r}" for p, r in PRIORITY_RANK.items()) + " END",
    "local_bytes": "local_bytes",
    "last_checked_at": "m.last_checked_at",
    "last_changed_at": "m.last_changed_at",
    "added_at": "m.added_at",
}
_SELECT = """
SELECT m.*,
  (SELECT coalesce(sum(local_size), 0) FROM files f
    WHERE f.model_id = m.id AND f.local_state IN ('present', 'conflict')) AS local_bytes,
  (SELECT coalesce(sum(size), 0) FROM files f WHERE f.model_id = m.id AND f.selected) AS selected_bytes,
  (SELECT json_group_array(DISTINCT quant) FROM files f
    WHERE f.model_id = m.id AND f.category = 'weights' AND f.quant IS NOT NULL
      AND (f.selected OR f.local_state = 'present')) AS quants
FROM models m
"""


def like(text: str) -> str:
    """A LIKE pattern for 'contains text'. Use with ESCAPE '\\'."""
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


class Models:
    def __init__(
        self,
        db: Database,
        providers: Mapping[str, Provider],
        settings: Settings,
        storage: Storage,
        space: Space,
        jobs: Jobs,
        syncer: Syncer,
    ) -> None:
        self._db = db
        self._providers = providers
        self._settings = settings
        self._storage = storage
        self._space = space
        self._jobs = jobs
        self._syncer = syncer

    # Reading

    def listing(
        self,
        *,
        q: str | None,
        status: str | None,
        kind: str | None,
        priority: str | None,
        sort: str,
        order: str,
        page: int,
        page_size: int,
    ) -> dto.ModelList:
        where, params = ["1 = 1"], list[Any]()
        if q:
            where.append("m.repo_id LIKE ? ESCAPE '\\'")
            params.append(like(q))
        for column, value in (("status", status), ("kind", kind), ("priority", priority)):
            if value is not None:
                where.append(f"m.{column} = ?")
                params.append(value)
        clause = " AND ".join(where)
        direction = "DESC" if order == "desc" else "ASC"
        rows = self._db.all(
            f"{_SELECT} WHERE {clause} ORDER BY {_SORT[sort]} {direction}, m.id LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        return {
            "items": [self._model(r) for r in rows],
            "page": page,
            "page_size": page_size,
            "total": self._db.scalar(f"SELECT count(*) FROM models m WHERE {clause}", params),
        }

    def detail(self, model_id: int) -> dto.ModelDetail:
        row = self._row(model_id)
        quants = self._db.all(
            "SELECT quant, sum(size * upstream) AS size, count(*) AS files, max(selected) AS selected, "
            "max(upstream) AS upstream, coalesce(sum(local_size), 0) AS local_bytes "
            "FROM files WHERE model_id = ? AND category = 'weights' AND quant IS NOT NULL "
            "GROUP BY quant ORDER BY size, quant",
            (model_id,),
        )
        blocks = self._db.all("SELECT * FROM block_rules WHERE model_id = ? ORDER BY pattern", (model_id,))
        return {
            "model": self._model(row),
            "commit": row["commit_sha"],
            "wanted_quants": json.loads(row["wanted"]),
            "quants": [
                {
                    "quant": r["quant"],
                    "size": r["size"],
                    "local_bytes": r["local_bytes"],
                    "files": r["files"],
                    "selected": bool(r["selected"]),
                    "upstream": bool(r["upstream"]),
                }
                for r in quants
            ],
            "blocks": [
                {"id": r["id"], "pattern": r["pattern"], "created_at": r["created_at"]} for r in blocks
            ],
        }

    def _row(self, model_id: int) -> Any:
        row = self._db.one(f"{_SELECT} WHERE m.id = ?", (model_id,))
        if row is None:
            raise NotFound("No such model.")
        return row

    def _model(self, r: Any) -> dto.Model:
        return {
            "id": r["id"],
            "provider": r["provider"],
            "repo_id": r["repo_id"],
            "url": self._providers[r["provider"]].repo_url(r["repo_id"]),
            "kind": ModelKind(r["kind"]),
            "priority": Priority(r["priority"]),
            "status": ModelStatus(r["status"]),
            "reason": None
            if r["reason_code"] is None
            else {"code": r["reason_code"], "text": r["reason_text"]},
            "upstream_state": UpstreamState(r["upstream_state"]),
            "quants": sorted(json.loads(r["quants"])),
            "base_models": json.loads(r["base_models"]),
            "local_bytes": r["local_bytes"],
            "selected_bytes": r["selected_bytes"],
            "added_at": r["added_at"],
            "last_checked_at": r["last_checked_at"],
            "last_changed_at": r["last_changed_at"],
            "next_check_at": None,
        }

    # Changing

    def create_preview(self, refs: Sequence[str]) -> dto.Preview:
        def work(ctx: JobContext) -> None:
            items: list[dto.PreviewItem] = []
            for done, ref in enumerate(refs):
                ctx.progress(done, len(refs))
                items.append(self._look_up(ref))
                self._db.execute(
                    "UPDATE previews SET items = ? WHERE job_id = ?", (json.dumps(items), ctx.job_id)
                )

        with self._db.tx():
            job_id = self._jobs.submit(JobKind.PREVIEW, work)
            preview_id = self._db.insert(
                "INSERT INTO previews (job_id, created_at) VALUES (?, ?)", (job_id, now())
            )
        return self.get_preview(preview_id)

    def _look_up(self, ref: str) -> dto.PreviewItem:
        item: dto.PreviewItem = {
            "ref": ref, "repo_id": None, "kind": None, "already_added": False, "gated": False,
            "base_models": [], "problem": None, "selected_bytes": 0, "quants": [], "files": [],
        }  # fmt: skip
        try:
            provider = self._providers["huggingface"]
            info = provider.get_repo(provider.parse_ref(ref))
            files = classify.classify(provider.list_files(info.repo_id, info.commit))
        except LllmmError as error:
            item["problem"] = {"code": error.code, "text": error.message}
            return item
        chosen = selection.select(files, rules_for(self._db, self._settings, None))
        sizes: dict[str, int] = {}
        picked: set[str] = set()
        for f in files:
            if f.category is Category.WEIGHTS and f.quant:
                sizes[f.quant] = sizes.get(f.quant, 0) + f.file.size
                if f.file.path in chosen.selected:
                    picked.add(f.quant)
        item["repo_id"] = info.repo_id
        item["kind"] = classify.kind(files)
        item["gated"] = info.gated
        item["base_models"] = list(info.base_models)
        item["already_added"] = bool(
            self._db.scalar("SELECT count(*) FROM models WHERE repo_id = ?", (info.repo_id,))
        )
        if chosen.problem:
            item["problem"] = {"code": chosen.problem.code, "text": chosen.problem.text}
        item["selected_bytes"] = sum(f.file.size for f in files if f.file.path in chosen.selected)
        item["quants"] = [{"quant": q, "size": s, "selected": q in picked} for q, s in sizes.items()]
        item["files"] = [
            {
                "path": f.file.path,
                "size": f.file.size,
                "category": f.category,
                "quant": f.quant,
                "selected": f.file.path in chosen.selected,
            }
            for f in files
        ]
        return item

    def get_preview(self, preview_id: int) -> dto.Preview:
        row = self._db.one("SELECT * FROM previews WHERE id = ?", (preview_id,))
        if row is None:
            raise NotFound("No such preview.")
        items: list[dto.PreviewItem] = json.loads(row["items"])
        return {
            "id": preview_id,
            "job": self._jobs.get(row["job_id"]),
            "items": items,
            "selected_bytes": sum(i["selected_bytes"] for i in items),
            "storage": self._space.snapshot(),
        }

    def add(self, request: dto.AddModelsRequest) -> dto.AddModelsResult:
        preview = self.get_preview(request["preview_id"])
        known = {i["repo_id"]: i for i in preview["items"]}
        ids: list[int] = []
        for wanted in request["items"]:
            if wanted["repo_id"] not in known:
                raise InvalidInput(f"{wanted['repo_id']} is not in this preview.")
            ids.append(self._add_one(wanted["repo_id"], wanted.get("priority", Priority.NORMAL), wanted.get("selected")))
        return {"items": [self._model(self._row(i)) for i in ids]}

    def _add_one(self, repo_id: str, priority: str, chosen: list[str] | None) -> int:
        existing = self._db.scalar("SELECT id FROM models WHERE repo_id = ?", (repo_id,))
        if existing is not None:
            return int(existing)
        provider = self._providers["huggingface"]
        info = provider.get_repo(repo_id)
        listing: list[RemoteFile] = provider.list_files(repo_id, info.commit)
        with self._db.tx():
            model_id = self._db.insert(
                "INSERT INTO models (provider, repo_id, upstream_id, kind, priority, position, commit_sha, "
                "upstream_state, base_models, wanted, added_at, last_checked_at) "
                "VALUES (?, ?, ?, 'other', ?, (SELECT coalesce(max(position), 0) + 1 FROM models), ?, 'ok', ?, ?, ?, ?)",
                (
                    provider.name, info.repo_id, info.upstream_id, priority, info.commit,
                    json.dumps(info.base_models), json.dumps(self._settings.value("default_quants")), now(), now(),
                ),
            )  # fmt: skip
            store_listing(self._db, model_id, listing)
            reselect(self._db, self._settings, model_id)
            if chosen is not None:
                wanted = set(chosen)
                for row in self._db.all("SELECT id, path, selected FROM files WHERE model_id = ?", (model_id,)):
                    if bool(row["selected"]) != (row["path"] in wanted):
                        self._db.execute(
                            "UPDATE files SET override = ? WHERE id = ?", (row["path"] in wanted, row["id"])
                        )
        self._syncer.plan(model_id)
        return model_id

    def update(self, model_id: int, patch: dto.ModelPatch) -> dto.Model:
        self._row(model_id)
        self._db.execute("UPDATE models SET priority = ? WHERE id = ?", (patch["priority"], model_id))
        return self._model(self._row(model_id))

    def remove(self, model_id: int, delete_files: bool) -> dto.DeletionResult:
        self._row(model_id)
        self._db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        return {"deleted_files": 0, "freed_bytes": 0}

    def accept_upstream(self, model_id: int) -> dto.Job:
        self._row(model_id)
        return self.start_sync([model_id])

    def start_sync(self, model_ids: Sequence[int] | None) -> dto.Job:
        key = "all" if model_ids is None else ",".join(str(i) for i in sorted(model_ids))
        return self._jobs.get(
            self._jobs.submit(
                JobKind.SYNC, lambda ctx: self._syncer.sync_models(model_ids, ctx), dedupe_key=f"sync:{key}"
            )
        )

    def start_rescan(self) -> dto.Job:
        return self._jobs.get(self._jobs.submit(JobKind.RESCAN, self._syncer.rescan, dedupe_key="rescan"))

