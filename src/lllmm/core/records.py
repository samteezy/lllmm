"""Turns a source's file listing into rows of the files table. Used when adding and syncing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from lllmm.core import classify, selection
from lllmm.core.status import refresh_model
from lllmm.db import Database, now
from lllmm.domain import (
    Category,
    ClassifiedFile,
    FileHash,
    HashAlgo,
    LocalState,
    RemoteFile,
    RepoInfo,
    UpstreamState,
)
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
        engram=tuple(settings.value("engram_preference")),
        include_loras=settings.value("include_loras"),
        overrides=overrides,
        blocked=tuple(blocked),
    )


def model_exists(db: Database, model_id: int) -> bool:
    return db.one("SELECT 1 FROM models WHERE id = ?", (model_id,)) is not None


def remote_file(row: Any) -> RemoteFile:
    return RemoteFile(row["path"], row["size"], FileHash(HashAlgo(row["hash_algo"]), row["hash"]))


def store_listing(db: Database, model_id: int, files: Sequence[RemoteFile]) -> None:
    """Record what the repo holds now. Files that are gone stay, marked as gone."""
    with db.tx():
        if not model_exists(db, model_id):
            return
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
        # Long tasks go through many models, and the user may remove one meanwhile.
        if not model_exists(db, model_id):
            return []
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


# What is known about the file on disk

KEPT = "kept"
"""In local_hash_algo: a file the user chose to keep although it differs. local_hash then holds the
upstream hash it was accepted against, so that it counts as up to date until upstream changes."""


def set_local(
    db: Database,
    file_id: int,
    state: LocalState,
    *,
    digest: str | None = None,
    algo: str | None = None,
    size: int | None = None,
    mtime_ns: int | None = None,
    overwrite: bool = False,
) -> None:
    db.execute(
        "UPDATE files SET local_state = ?, local_hash = ?, local_hash_algo = ?, local_size = ?, "
        "local_mtime_ns = ?, overwrite = ? WHERE id = ?",
        (state, digest, algo, size, mtime_ns, overwrite, file_id),
    )


# Adding a model

_LARGE_HASH_HIDDEN = ""


def hidden_hashes(files: Sequence[RemoteFile]) -> bool:
    """The source hides some hashes, as Hugging Face does for gated repos without access."""
    return any(f.hash.value == _LARGE_HASH_HIDDEN for f in files)


def create_model(
    db: Database,
    settings: Settings,
    provider: str,
    info: RepoInfo,
    files: Sequence[RemoteFile],
    priority: str,
    chosen: set[str] | None = None,
) -> int:
    """Record a new model with its listing. `chosen`: the exact files the user wants, if they said."""
    hidden = hidden_hashes(files)
    with db.tx():
        model_id = db.insert(
            "INSERT INTO models (provider, repo_id, upstream_id, kind, priority, position, commit_sha, "
            "upstream_state, base_models, wanted, added_at, last_checked_at) "
            "VALUES (?, ?, ?, 'other', ?, (SELECT coalesce(max(position), 0) + 1 FROM models), "
            "?, ?, ?, ?, ?, ?)",
            (
                provider,
                info.repo_id,
                info.upstream_id,
                priority,
                # Not seen until every hash is known, so that the listing is fetched again.
                None if hidden else info.commit,
                UpstreamState.GATED if hidden else UpstreamState.OK,
                json.dumps(info.base_models),
                json.dumps(settings.value("default_quants")),
                now(),
                now(),
            ),
        )
        store_listing(db, model_id, files)
        reselect(db, settings, model_id)
        if chosen is not None:
            choose_exactly(db, settings, model_id, chosen)
        refresh_model(db, model_id)
    return model_id


def find_model(db: Database, provider: str, repo_id: str, upstream_id: str) -> int | None:
    """The model that already mirrors this repo, under this name or an earlier one."""
    found = db.scalar(
        "SELECT id FROM models WHERE provider = ? AND (repo_id = ? OR upstream_id = ?) "
        "ORDER BY repo_id = ? DESC, id",
        (provider, repo_id, upstream_id, repo_id),
    )
    return None if found is None else int(found)


# The user's choices


def drop_quant(wanted: list[list[str]], quant: str) -> list[list[str]]:
    """The wanted lists without this quant. A list that had chosen it goes altogether, so that
    the next fallback is not picked up in its place."""
    result: list[list[str]] = []
    for slot in wanted:
        rest = [label for label in slot if label.upper() != quant.upper()]
        if rest:
            result.append(rest)
    return result


def wanted_of(db: Database, model_id: int) -> list[list[str]]:
    return json.loads(db.scalar("SELECT wanted FROM models WHERE id = ?", (model_id,)))


def set_wanted(db: Database, model_id: int, wanted: list[list[str]]) -> None:
    db.execute("UPDATE models SET wanted = ? WHERE id = ?", (json.dumps(wanted), model_id))


def choose_exactly(db: Database, settings: Settings, model_id: int, chosen: set[str]) -> None:
    """Make `chosen` the selection. Whole quants become quant choices, so that later versions with
    other file names follow them; everything else becomes a choice about that one file."""
    with db.tx():
        reselect(db, settings, model_id)
        quants: dict[str, list[Any]] = {}
        for row in db.all(
            "SELECT path, quant, variant, selected FROM files "
            "WHERE model_id = ? AND upstream AND category = 'weights' AND quant IS NOT NULL ORDER BY path",
            (model_id,),
        ):
            quants.setdefault(row["quant"], []).append(row)
        wanted = wanted_of(db, model_id)
        for quant, rows in quants.items():
            # One label for several models in a repo cannot be a quant choice: it would be ambiguous.
            if len({r["variant"] for r in rows}) > 1:
                continue
            ticked = [r["path"] in chosen for r in rows]
            picked = any(r["selected"] for r in rows)
            if all(ticked) and not picked and [quant] not in wanted:
                wanted.append([quant])
            elif not any(ticked) and picked:
                wanted = drop_quant(wanted, quant)
        set_wanted(db, model_id, wanted)
        reselect(db, settings, model_id)
        # An override beats every rule, so a second round finds nothing left to change.
        for row in db.all("SELECT id, path, selected FROM files WHERE model_id = ? AND upstream", (model_id,)):
            if bool(row["selected"]) != (row["path"] in chosen):
                db.execute("UPDATE files SET override = ? WHERE id = ?", (row["path"] in chosen, row["id"]))
        reselect(db, settings, model_id)
