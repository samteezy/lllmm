"""Fills a database with many models in every state, for the GUI and the API."""

from __future__ import annotations

import json
import random
from typing import Any

from lllmm.container import Container
from lllmm.core.records import reselect, store_listing
from lllmm.core.status import refresh_model
from lllmm.core.sync import _labels  # pyright: ignore[reportPrivateUsage]
from lllmm.db import now
from lllmm.domain import ActivityKind, Level, Priority
from lllmm.services.activity import record
from tests.support import listings


def seed(app: Container, models: int = 300) -> None:
    """Models copy the recorded listings under made-up owners. No files are written."""
    pick = random.Random(1)
    db = app.db
    with db.tx():
        db.set_setting("setup_complete", True)
        db.set_setting("default_quants", [["UD-Q4_K_M", "Q4_K_M"], ["Q8_0"]])
        for number in range(models):
            source = listings.REPOS[number % len(listings.REPOS)]
            owner, name = source.split("/")
            repo_id = source if number < len(listings.REPOS) else f"{owner}-{number:03}/{name}"
            model_id = db.insert(
                "INSERT INTO models (provider, repo_id, upstream_id, kind, priority, position, commit_sha, "
                "upstream_state, wanted, added_at, last_checked_at, last_changed_at, base_models) "
                "VALUES (?, ?, ?, 'other', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    next(iter(PROVIDERS)), repo_id, f"id-{number}",
                    pick.choices(list(Priority), weights=[1, 8, 1])[0], number,
                    listings.raw(source)["sha"],
                    pick.choices(["ok", "gated", "removed", "replaced"], weights=[40, 1, 1, 1])[0],
                    json.dumps(db.get_setting("default_quants")), now(), now(), now(), "[]",
                ),
            )  # fmt: skip
            store_listing(db, model_id, listings.files(source))
            reselect(db, app.settings, model_id)  # type: ignore[arg-type]
            kind = number % 10
            if kind != 9:
                db.execute(
                    "UPDATE files SET local_state = 'present', local_hash = hash, local_hash_algo = hash_algo, "
                    "local_size = size, local_mtime_ns = 0 WHERE model_id = ? AND selected",
                    (model_id,),
                )
            if kind in (6, 7):
                state = "missing" if kind == 6 else "conflict"
                db.execute(
                    "UPDATE files SET local_state = ? WHERE id = (SELECT max(id) FROM files WHERE model_id = ? AND selected)",
                    (state, model_id),
                )
            if kind == 9:
                _queue(app, model_id, pick.choice(["queued", "downloading", "waiting_space", "paused", "failed"]))
            refresh_model(db, model_id)
            record(
                db,
                pick.choice([ActivityKind.SYNCED, ActivityKind.DOWNLOADED, ActivityKind.ERROR]),
                f"Example entry {number}.",
                level=pick.choice(list(Level)),
                model_id=model_id,
            )


PROVIDERS = ("huggingface",)


def _queue(app: Container, model_id: int, status: str) -> None:
    db = app.db
    reason = {
        "waiting_space": ("quota", "Needs 12 GB more quota."),
        "failed": ("hash_mismatch", "The download did not match its checksum after 5 tries."),
    }.get(status, (None, None))
    units: dict[str, list[Any]] = {}
    for row in db.all("SELECT * FROM files WHERE model_id = ? ORDER BY path", (model_id,)):
        units.setdefault(row["unit_key"], []).append(row)
    labels = _labels(units)
    keys = [
        r["unit_key"]
        for r in db.all("SELECT DISTINCT unit_key FROM files WHERE model_id = ? AND selected", (model_id,))
    ]
    for rank, key in enumerate(keys):
        unit = db.insert(
            "INSERT INTO units (model_id, unit_key, label, rank, commit_sha, status, reason_code, reason_text, created_at) "
            "VALUES (?, ?, ?, ?, 'abc', ?, ?, ?, ?)",
            (model_id, key, labels[key], rank, status if rank == 0 else "queued", *(reason if rank == 0 else (None, None)), now()),
        )
        for f in db.all("SELECT * FROM files WHERE model_id = ? AND unit_key = ? AND selected", (model_id, key)):
            done = f["size"] // 3 if status in ("downloading", "paused") and rank == 0 else 0
            db.execute(
                "INSERT INTO unit_files (unit_id, path, size, hash_algo, hash, bytes_done) VALUES (?, ?, ?, ?, ?, ?)",
                (unit, f["path"], f["size"], f["hash_algo"], f["hash"], done),
            )
