"""Turns a source's file listing into rows of the files table. Used when adding and syncing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from lllmm.core import classify, selection
from lllmm.db import Database
from lllmm.domain import Category, ClassifiedFile, FileHash, HashAlgo, RemoteFile
from lllmm.interfaces import SelectionRules
from lllmm.services.settings import Settings


def rules_for(db: Database, settings: Settings, model_id: int | None) -> SelectionRules:
    """One model's own choices, or the defaults for a model that is not added yet."""
    wanted: list[list[str]] = settings.value("default_quants")
    overrides: dict[str, bool] = {}
    blocked: list[str] = []
    if model_id is not None:
        wanted = json.loads(db.scalar("SELECT wanted FROM models WHERE id = ?", (model_id,)))
        for row in db.all(
            "SELECT path, override FROM files WHERE model_id = ? AND override IS NOT NULL", (model_id,)
        ):
            overrides[row["path"]] = bool(row["override"])
        blocked = [
            r["pattern"] for r in db.all("SELECT pattern FROM block_rules WHERE model_id = ?", (model_id,))
        ]
    return SelectionRules(
        wanted=tuple(tuple(slot) for slot in wanted),
        mmproj=tuple(settings.value("mmproj_preference")),
        draft=tuple(settings.value("draft_preference")),
        include_loras=settings.value("include_loras"),
        overrides=overrides,
        blocked=tuple(blocked),
    )


def remote_file(row: Any) -> RemoteFile:
    return RemoteFile(row["path"], row["size"], FileHash(HashAlgo(row["hash_algo"]), row["hash"]))


def store_listing(db: Database, model_id: int, files: Sequence[RemoteFile]) -> None:
    """Record what the repo holds now. Files that are gone stay, marked as gone."""
    with db.tx():
        db.execute("UPDATE files SET upstream = 0 WHERE model_id = ?", (model_id,))
        for f in files:
            db.execute(
                "INSERT INTO files (model_id, path, category, unit_key, size, hash_algo, hash) "
                "VALUES (?, ?, ?, '', ?, ?, ?) ON CONFLICT (model_id, path) DO UPDATE SET "
                "size = excluded.size, hash_algo = excluded.hash_algo, "
                # A hidden hash says nothing new, so the known one stays.
                "hash = iif(excluded.hash = '', hash, excluded.hash), upstream = 1",
                (model_id, f.path, Category.OTHER, f.size, f.hash.algo, f.hash.value),
            )


def reselect(db: Database, settings: Settings, model_id: int) -> list[ClassifiedFile]:
    """Classify a model's files again and apply its rules. Call after the listing, the model's
    choices, a file's type or the block list changed, then refresh_model() or Syncer.plan()."""
    with db.tx():
        rows = db.all("SELECT * FROM files WHERE model_id = ? ORDER BY path", (model_id,))
        forced = {r["path"]: Category(r["category_override"]) for r in rows if r["category_override"]}
        # Files gone upstream keep their classification, but must not be chosen for a quant.
        current = classify.classify([remote_file(r) for r in rows if r["upstream"]], forced)
        rules = rules_for(db, settings, model_id)
        chosen = selection.select(current, rules)
        gone = selection.select(
            classify.classify([remote_file(r) for r in rows if not r["upstream"]], forced), rules
        )
        for f in current:
            db.execute(
                "UPDATE files SET category = ?, quant = ?, unit_key = ?, variant = ?, part_index = ?, "
                "part_count = ?, selected = ?, blocked = ? WHERE model_id = ? AND path = ?",
                (
                    f.category, f.quant, f.unit_key, f.variant, f.part_index, f.part_count,
                    f.file.path in chosen.selected, f.file.path in chosen.blocked, model_id, f.file.path,
                ),
            )  # fmt: skip
        for row in rows:
            if not row["upstream"]:
                keep = row["selected"] if row["override"] is None else row["override"]
                is_blocked = row["path"] in gone.blocked
                db.execute(
                    "UPDATE files SET selected = ?, blocked = ? WHERE id = ?",
                    (bool(keep) and not is_blocked, is_blocked, row["id"]),
                )
        problem = chosen.problem
        db.execute(
            "UPDATE models SET kind = ?, wanted = ?, problem_code = ?, problem_text = ? WHERE id = ?",
            (
                classify.kind(current) if current else db.scalar("SELECT kind FROM models WHERE id = ?", (model_id,)),
                json.dumps(chosen.wanted),
                problem.code if problem else None,
                problem.text if problem else None,
                model_id,
            ),
        )
    return current
