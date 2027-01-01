"""Shared vocabulary: enums, value types and errors. Nothing here does I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class HashAlgo(StrEnum):
    SHA256 = "sha256"
    """Plain SHA-256 of the content."""
    GIT_SHA1 = "git-sha1"
    """Git blob SHA-1: sha1(b"blob <size>\\0" + content)."""


class Category(StrEnum):
    WEIGHTS = "weights"
    MMPROJ = "mmproj"
    DRAFT = "draft"
    ENGRAM = "engram"
    """An n-gram lookup table kept apart from the model, in one of several precisions."""
    LORA = "lora"
    IMATRIX = "imatrix"
    SMALL = "small"
    """README, licence, config, tokenizer, templates."""
    OTHER = "other"
    """Unrecognised. Never selected automatically."""


class ModelKind(StrEnum):
    GGUF = "gguf"
    SAFETENSORS = "safetensors"
    LORA = "lora"
    OTHER = "other"


class Priority(StrEnum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


PRIORITY_RANK: dict[Priority, int] = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}


class UpstreamState(StrEnum):
    """What the last check said about the repo itself."""

    NOT_CHECKED = "not_checked"
    OK = "ok"
    GATED = "gated"
    REMOVED = "removed"
    """Gone, private or misspelled. The source gives the same answer for all three."""
    REPLACED = "replaced"
    """Same name, different internal ID. Frozen until the user accepts it."""


class LocalState(StrEnum):
    """What is on disk for one file."""

    ABSENT = "absent"
    """Not here and not expected: never downloaded, or deleted in the app."""
    PRESENT = "present"
    MISSING = "missing"
    """Was downloaded, but something outside the app removed it."""
    CONFLICT = "conflict"
    """A file is here that the app did not write, or that was edited since."""


class FileStatus(StrEnum):
    NOT_SELECTED = "not_selected"
    BLOCKED = "blocked"
    NOT_DOWNLOADED = "not_downloaded"
    UPDATE_AVAILABLE = "update_available"
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    WAITING_SPACE = "waiting_space"
    PAUSED = "paused"
    FAILED = "failed"
    UP_TO_DATE = "up_to_date"
    MISSING_LOCAL = "missing_local"
    CONFLICT = "conflict"
    REMOVED_UPSTREAM = "removed_upstream"


class ModelStatus(StrEnum):
    NOT_CHECKED = "not_checked"
    NEEDS_SELECTION = "needs_selection"
    INCOMPLETE = "incomplete"
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    WAITING_SPACE = "waiting_space"
    PAUSED = "paused"
    FAILED = "failed"
    UP_TO_DATE = "up_to_date"
    MISSING_LOCAL = "missing_local"
    CONFLICT = "conflict"
    GATED = "gated"
    REMOVED_UPSTREAM = "removed_upstream"
    REPLACED_UPSTREAM = "replaced_upstream"


class UnitStatus(StrEnum):
    """One download unit: files that are verified and swapped in together."""

    QUEUED = "queued"
    WAITING_SPACE = "waiting_space"
    DOWNLOADING = "downloading"
    SWAPPING = "swapping"
    PAUSED = "paused"
    FAILED = "failed"
    DONE = "done"
    CANCELLED = "cancelled"


_U = UnitStatus
UNIT_TRANSITIONS: dict[UnitStatus, frozenset[UnitStatus]] = {
    _U.QUEUED: frozenset({_U.DOWNLOADING, _U.WAITING_SPACE, _U.PAUSED, _U.CANCELLED}),
    _U.WAITING_SPACE: frozenset({_U.QUEUED, _U.DOWNLOADING, _U.PAUSED, _U.CANCELLED}),
    # Back to queued: shutdown, or a retry after a temporary error.
    _U.DOWNLOADING: frozenset({_U.QUEUED, _U.SWAPPING, _U.PAUSED, _U.FAILED, _U.CANCELLED}),
    # A swap is never cancelled half way. It finishes, or is undone and fails.
    _U.SWAPPING: frozenset({_U.DONE, _U.FAILED}),
    _U.PAUSED: frozenset({_U.QUEUED, _U.CANCELLED}),
    _U.FAILED: frozenset({_U.QUEUED, _U.CANCELLED}),
    _U.DONE: frozenset(),
    _U.CANCELLED: frozenset(),
}
OPEN_UNIT_STATUSES: frozenset[UnitStatus] = frozenset(
    {_U.QUEUED, _U.WAITING_SPACE, _U.DOWNLOADING, _U.SWAPPING, _U.PAUSED, _U.FAILED}
)


class JobKind(StrEnum):
    PREVIEW = "preview"
    SYNC = "sync"
    RESCAN = "rescan"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ActivityKind(StrEnum):
    MODEL_ADDED = "model_added"
    MODEL_REMOVED = "model_removed"
    SYNCED = "synced"
    DOWNLOADED = "downloaded"
    UPDATED = "updated"
    DELETED = "deleted"
    BLOCKED = "blocked"
    UPSTREAM_CHANGED = "upstream_changed"
    CONFLICT = "conflict"
    MISSING = "missing"
    HELD = "held"
    ERROR = "error"
    SETTINGS = "settings"


class Level(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class FileHash:
    algo: HashAlgo
    value: str
    """Empty if the source hides it, as Hugging Face does for gated repos without access."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    path: str
    size: int
    hash: FileHash


@dataclass(frozen=True, slots=True)
class RepoInfo:
    repo_id: str
    """Current name. Differs from the one asked for if the repo was renamed."""
    upstream_id: str
    """The source's permanent ID for the repo. Survives renames, not re-creation."""
    commit: str
    gated: bool = False
    base_models: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DownloadTarget:
    url: str
    headers: dict[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True, slots=True)
class ClassifiedFile:
    file: RemoteFile
    category: Category
    quant: str | None = None
    """Upper-case quant label such as Q4_K_M or UD-Q4_K_XL."""
    unit_key: str = ""
    """Files with the same key are downloaded, verified and swapped together."""
    variant: str = ""
    """The file's name without quant and part number. Tells apart different models in one repo."""
    part_index: int | None = None
    part_count: int | None = None


@dataclass(frozen=True, slots=True)
class Reason:
    """Why something is not up to date, in words the user can act on."""

    code: str
    text: str


class LllmmError(Exception):
    """An error with a stable code and a message meant for the user."""

    code = "internal_error"
    http_status = 500

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class InvalidInput(LllmmError):
    code = "invalid_input"
    http_status = 400


class NotFound(LllmmError):
    code = "not_found"
    http_status = 404


class Conflict(LllmmError):
    code = "conflict"
    http_status = 409


class StorageNotReady(LllmmError):
    code = "storage_not_ready"
    http_status = 503


class InvalidRef(InvalidInput):
    code = "invalid_ref"


class ProviderError(LllmmError):
    """The source could not answer. Temporary unless a subclass says otherwise."""

    code = "provider_error"
    http_status = 502


class RepoNotFound(ProviderError):
    code = "repo_not_found"


class RepoGated(ProviderError):
    code = "repo_gated"


class FileGone(ProviderError):
    """The file does not exist at the pinned commit any more."""

    code = "file_gone"


class RateLimited(ProviderError):
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after
