"""Works out the status of files and models from what is known, in one place.

Call refresh_model() after changing anything about a model, its files or its units.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lllmm.core.storage import name_problem
from lllmm.db import Database
from lllmm.domain import (
    Category,
    FileStatus,
    LocalState,
    ModelStatus,
    Reason,
    UnitStatus,
    UpstreamState,
)

_UNIT_TO_FILE: dict[UnitStatus, FileStatus] = {
    UnitStatus.QUEUED: FileStatus.QUEUED,
    UnitStatus.WAITING_SPACE: FileStatus.WAITING_SPACE,
    UnitStatus.DOWNLOADING: FileStatus.DOWNLOADING,
    UnitStatus.SWAPPING: FileStatus.DOWNLOADING,
    UnitStatus.PAUSED: FileStatus.PAUSED,
    UnitStatus.FAILED: FileStatus.FAILED,
}

_UPSTREAM: dict[UpstreamState, tuple[ModelStatus, Reason]] = {
    UpstreamState.REPLACED: (
        ModelStatus.REPLACED_UPSTREAM,
        Reason(
            "replaced_upstream",
            "The repo was deleted and a different one now has its name. "
            "Your files are kept and nothing is updated until you accept the new repo.",
        ),
    ),
    UpstreamState.REMOVED: (
        ModelStatus.REMOVED_UPSTREAM,
        Reason("repo_not_found", "Not found at the source: deleted, private or misspelled."),
    ),
    UpstreamState.GATED: (
        ModelStatus.GATED,
        Reason(
            "gated",
            "Gated: needs a Hugging Face token from an account that has accepted the terms.",
        ),
    ),
}

# What needs the user comes first, then what is going on, then the quiet states.
_ORDER: tuple[tuple[FileStatus, ModelStatus], ...] = (
    (FileStatus.CONFLICT, ModelStatus.CONFLICT),
    (FileStatus.MISSING_LOCAL, ModelStatus.MISSING_LOCAL),
    (FileStatus.FAILED, ModelStatus.FAILED),
    (FileStatus.DOWNLOADING, ModelStatus.DOWNLOADING),
    (FileStatus.WAITING_SPACE, ModelStatus.WAITING_SPACE),
    (FileStatus.QUEUED, ModelStatus.QUEUED),
    (FileStatus.PAUSED, ModelStatus.PAUSED),
    (FileStatus.NOT_DOWNLOADED, ModelStatus.INCOMPLETE),
    (FileStatus.UPDATE_AVAILABLE, ModelStatus.INCOMPLETE),
)

# For one file, and for several.
_TEXT: dict[FileStatus, tuple[str, str]] = {
    FileStatus.CONFLICT: (
        "1 file was changed or put here outside LLLMM. Choose what to do with it.",
        "{n} files were changed or put here outside LLLMM. Choose what to do with them.",
    ),
    FileStatus.MISSING_LOCAL: (
        "1 file was removed outside LLLMM. Download it again or block it.",
        "{n} files were removed outside LLLMM. Download them again or block them.",
    ),
    FileStatus.NOT_DOWNLOADED: (
        "1 selected file is not downloaded yet. Sync to get it.",
        "{n} selected files are not downloaded yet. Sync to get them.",
    ),
    FileStatus.UPDATE_AVAILABLE: (
        "1 file has a newer version. Sync to get it.",
        "{n} files have a newer version. Sync to get them.",
    ),
}


@dataclass(frozen=True, slots=True)
class FileFacts:
    selected: bool
    blocked: bool
    upstream: bool
    hash: str
    local_state: LocalState
    local_hash: str | None
    unit_status: UnitStatus | None = None
    unit_reason: Reason | None = None


def file_status(f: FileFacts) -> tuple[FileStatus, Reason | None]:
    # A download that failed on a changed local file needs the user's choice, not a retry.
    stuck = f.unit_status is UnitStatus.FAILED and f.local_state is LocalState.CONFLICT
    if f.unit_status is not None and not stuck:
        return _UNIT_TO_FILE[f.unit_status], f.unit_reason
    if f.local_state is LocalState.CONFLICT:
        return FileStatus.CONFLICT, Reason(
            "conflict",
            "This file was changed or put here outside LLLMM. "
            "Download the upstream version over it, or keep yours.",
        )
    if f.blocked:
        return FileStatus.BLOCKED, None
    if not f.selected:
        return FileStatus.NOT_SELECTED, None
    if f.local_state is LocalState.MISSING:
        return FileStatus.MISSING_LOCAL, Reason(
            "missing_local", "Removed outside LLLMM. Download it again, or block it."
        )
    if not f.upstream:
        return FileStatus.REMOVED_UPSTREAM, Reason(
            "file_removed_upstream",
            "No longer available at the source. Your copy is kept."
            if f.local_state is LocalState.PRESENT
            else "No longer available at the source.",
        )
    if f.local_state is LocalState.ABSENT:
        return FileStatus.NOT_DOWNLOADED, None
    if f.local_hash != f.hash:
        return FileStatus.UPDATE_AVAILABLE, None
    return FileStatus.UP_TO_DATE, None


def model_status(
    upstream: UpstreamState,
    problem: Reason | None,
    files: Sequence[tuple[FileStatus, Reason | None]],
) -> tuple[ModelStatus, Reason | None]:
    if upstream is UpstreamState.REPLACED:
        return _UPSTREAM[upstream]
    counts: dict[FileStatus, int] = {}
    first: dict[FileStatus, Reason] = {}
    for status, reason in files:
        counts[status] = counts.get(status, 0) + 1
        if reason is not None:
            first.setdefault(status, reason)

    def found(status: FileStatus, result: ModelStatus) -> tuple[ModelStatus, Reason | None]:
        text = _TEXT.get(status)
        if text is not None:
            return result, Reason(str(status), text[counts[status] > 1].format(n=counts[status]))
        return result, first.get(status)

    for status, result in _ORDER[:3]:
        if status in counts:
            return found(status, result)
    if upstream in _UPSTREAM:
        return _UPSTREAM[upstream]
    if problem is not None:
        kind = (
            ModelStatus.INCOMPLETE
            if problem.code == "parts_missing_upstream"
            else ModelStatus.NEEDS_SELECTION
        )
        return kind, problem
    for status, result in _ORDER[3:]:
        if status in counts:
            return found(status, result)
    if FileStatus.UP_TO_DATE in counts:
        return ModelStatus.UP_TO_DATE, None
    if FileStatus.REMOVED_UPSTREAM in counts:
        return ModelStatus.REMOVED_UPSTREAM, first.get(FileStatus.REMOVED_UPSTREAM)
    if upstream is UpstreamState.NOT_CHECKED:
        return ModelStatus.NOT_CHECKED, None
    return ModelStatus.NEEDS_SELECTION, Reason(
        "nothing_selected", "Nothing is selected. Choose what to keep."
    )


def _reason(code: str | None, text: str | None) -> Reason | None:
    return None if code is None else Reason(code, text or "")


def refresh_model(db: Database, model_id: int) -> None:
    """Recompute and store the status of a model and all its files."""
    with db.tx():
        model = db.one(
            "SELECT upstream_state, problem_code, problem_text FROM models WHERE id = ?", (model_id,)
        )
        if model is None:
            return
        units = {
            row["path"]: (UnitStatus(row["status"]), _reason(row["reason_code"], row["reason_text"]))
            for row in db.all(
                "SELECT uf.path, u.status, u.reason_code, u.reason_text FROM unit_files uf "
                "JOIN units u ON u.id = uf.unit_id "
                "WHERE u.model_id = ? AND u.status NOT IN ('done', 'cancelled')",
                (model_id,),
            )
        }
        results: list[tuple[FileStatus, Reason | None]] = []
        for row in db.all("SELECT * FROM files WHERE model_id = ?", (model_id,)):
            unit_status, unit_reason = units.get(row["path"], (None, None))
            status, reason = file_status(
                FileFacts(
                    selected=bool(row["selected"]),
                    blocked=bool(row["blocked"]),
                    upstream=bool(row["upstream"]),
                    hash=row["hash"],
                    local_state=LocalState(row["local_state"]),
                    local_hash=row["local_hash"],
                    unit_status=unit_status,
                    unit_reason=unit_reason,
                )
            )
            if status is FileStatus.NOT_SELECTED and row["category"] == Category.SMALL:
                problem = name_problem(row["path"])
                reason = Reason("bad_name", f"Cannot be stored. {problem}") if problem else None
            results.append((status, reason))
            code, text = (reason.code, reason.text) if reason else (None, None)
            if (status, code, text) != (row["status"], row["reason_code"], row["reason_text"]):
                db.execute(
                    "UPDATE files SET status = ?, reason_code = ?, reason_text = ? WHERE id = ?",
                    (status, code, text, row["id"]),
                )
        status, reason = model_status(
            UpstreamState(model["upstream_state"]),
            _reason(model["problem_code"], model["problem_text"]),
            results,
        )
        db.execute(
            "UPDATE models SET status = ?, reason_code = ?, reason_text = ? WHERE id = ?",
            (status, reason.code if reason else None, reason.text if reason else None, model_id),
        )
