"""API shapes, one per object schema in contracts/openapi.json. A test keeps the two equal."""

from __future__ import annotations

from typing import NotRequired, TypedDict

from lllmm.domain import (
    ActivityKind,
    Category,
    FileStatus,
    JobKind,
    JobStatus,
    Level,
    ModelKind,
    ModelStatus,
    Priority,
    UnitStatus,
    UpstreamState,
)


class Activity(TypedDict):
    id: int
    at: str
    kind: ActivityKind
    level: Level
    model_id: int | None
    repo_id: str | None
    message: str


class ActivityList(TypedDict):
    items: list[Activity]
    page: int
    page_size: int
    total: int


class AddModelsRequestItems(TypedDict):
    repo_id: str
    priority: NotRequired[Priority]
    selected: NotRequired[list[str]]


class AddModelsRequest(TypedDict):
    preview_id: int
    items: list[AddModelsRequestItems]


class AddModelsResult(TypedDict):
    items: list[Model]


class Banner(TypedDict):
    level: Level
    code: str
    text: str


class BlockRule(TypedDict):
    id: int
    pattern: str
    created_at: str


class BlockRuleList(TypedDict):
    items: list[BlockRule]


class BlockRuleRequest(TypedDict):
    pattern: str


class DeletionRequest(TypedDict):
    """Give file_ids or quant, not both. Deleting a quant also deselects it."""

    file_ids: NotRequired[list[int]]
    quant: NotRequired[str]
    block: NotRequired[bool]


class DeletionResult(TypedDict):
    deleted_files: int
    freed_bytes: int


class DownloadFile(TypedDict):
    path: str
    size: int
    bytes_done: int
    verified: bool


class DownloadGroup(TypedDict):
    model_id: int
    repo_id: str
    priority: Priority
    size: int
    bytes_done: int
    bytes_per_second: int
    units: list[DownloadUnit]


class DownloadList(TypedDict):
    items: list[DownloadGroup]
    page: int
    page_size: int
    total: int


class DownloadUnit(TypedDict):
    id: int
    label: str
    status: UnitStatus
    reason: Reason | None
    size: int
    bytes_done: int
    bytes_per_second: int
    next_attempt_at: str | None
    files: list[DownloadFile]


class ErrorErrorDetails(TypedDict):
    location: str
    message: str


class ErrorError(TypedDict):
    code: str
    message: str
    details: list[ErrorErrorDetails]


class Error(TypedDict):
    error: ErrorError


class File(TypedDict):
    id: int
    path: str
    category: Category
    category_overridden: bool
    quant: str | None
    size: int
    hash_algo: str
    hash: str
    upstream: bool
    selected: bool
    blocked: bool
    status: FileStatus
    reason: Reason | None
    local_bytes: int | None
    local_hash: str | None


class FileList(TypedDict):
    items: list[File]
    page: int
    page_size: int
    total: int


class FilePatch(TypedDict):
    category: str | None


class FolderFolders(TypedDict):
    name: str
    path: str


class Folder(TypedDict):
    path: str
    parent: str | None
    writable: bool
    folders: list[FolderFolders]


class Job(TypedDict):
    id: int
    kind: JobKind
    status: JobStatus
    message: str | None
    done: int
    total: int
    created_at: str
    finished_at: str | None


class LoginRequest(TypedDict):
    password: str


class Model(TypedDict):
    id: int
    provider: str
    repo_id: str
    url: str
    kind: ModelKind
    priority: Priority
    status: ModelStatus
    reason: Reason | None
    upstream_state: UpstreamState
    quants: list[str]
    base_models: list[str]
    local_bytes: int
    selected_bytes: int
    added_at: str
    last_checked_at: str | None
    last_changed_at: str | None
    next_check_at: str | None


class ModelDetail(TypedDict):
    model: Model
    commit: str | None
    wanted_quants: list[list[str]]
    quants: list[QuantSummary]
    blocks: list[BlockRule]


class ModelDownloadAction(TypedDict):
    action: str


class ModelList(TypedDict):
    items: list[Model]
    page: int
    page_size: int
    total: int


class ModelPatch(TypedDict):
    priority: Priority


class Preview(TypedDict):
    id: int
    job: Job
    items: list[PreviewItem]
    selected_bytes: int
    storage: Storage


class PreviewFile(TypedDict):
    path: str
    size: int
    category: Category
    quant: str | None
    selected: bool
    companion: bool
    has_engram: bool


class PreviewItemQuants(TypedDict):
    quant: str
    size: int
    selected: bool


class PreviewItem(TypedDict):
    ref: str
    repo_id: str | None
    kind: ModelKind | None
    already_added: bool
    gated: bool
    base_models: list[str]
    problem: Reason | None
    selected_bytes: int
    quants: list[PreviewItemQuants]
    files: list[PreviewFile]


class PreviewRequest(TypedDict):
    refs: list[str]


class QuantSummary(TypedDict):
    quant: str
    size: int
    local_bytes: int
    files: int
    selected: bool
    upstream: bool


class Reason(TypedDict):
    """Why something is not up to date."""

    code: str
    text: str


class ResolveRequest(TypedDict):
    file_ids: list[int]
    action: str


class Schedule(TypedDict):
    every: str
    weekday: int
    time: str


class SelectionPatch(TypedDict):
    """Takes effect at once. Deselecting does not delete anything."""

    add_quants: NotRequired[list[str]]
    remove_quants: NotRequired[list[str]]
    select_files: NotRequired[list[int]]
    deselect_files: NotRequired[list[int]]


class RefusedClient(TypedDict):
    address: str
    at: str


class Sharing(TypedDict):
    """Serving the mirrored files to other machines. Never contains the keys."""

    enabled: bool
    allowed: list[str]
    keys: list[ShareKey]
    port: int
    gateway: str | None
    last_refused: RefusedClient | None
    warnings: list[str]


class ShareKey(TypedDict):
    id: int
    name: str
    created_at: str


class NewShareKey(TypedDict):
    """The only answer that contains the key itself."""

    id: int
    name: str
    created_at: str
    key: str


class ShareKeyRequest(TypedDict):
    name: str


class SharingPatch(TypedDict):
    enabled: NotRequired[bool]
    allowed: NotRequired[list[str]]


class SpeedWindow(TypedDict):
    """When another speed limit applies. Local time."""

    days: list[int]
    start: str
    end: str
    limit_mbps: int | None


class SettingsToken(TypedDict):
    """Never contains the token itself."""

    set: bool
    source: str | None


class Settings(TypedDict):
    folder: str | None
    default_quants: list[list[str]]
    mmproj_preference: list[str]
    draft_preference: list[str]
    engram_preference: list[str]
    include_loras: bool
    schedule_high: Schedule
    schedule_normal: Schedule
    parallel_downloads: int
    speed_limit_mbps: int | None
    speed_window: SpeedWindow | None
    quota_bytes: int | None
    reserve_bytes: int
    setup_complete: bool
    token: SettingsToken
    timezone: str


class SettingsPatch(TypedDict):
    folder: NotRequired[str | None]
    default_quants: NotRequired[list[list[str]]]
    mmproj_preference: NotRequired[list[str]]
    draft_preference: NotRequired[list[str]]
    engram_preference: NotRequired[list[str]]
    include_loras: NotRequired[bool]
    schedule_high: NotRequired[Schedule]
    schedule_normal: NotRequired[Schedule]
    parallel_downloads: NotRequired[int]
    speed_limit_mbps: NotRequired[int | None]
    speed_window: NotRequired[SpeedWindow | None]
    quota_bytes: NotRequired[int | None]
    reserve_bytes: NotRequired[int]
    setup_complete: NotRequired[bool]
    hf_token: NotRequired[str | None]


class StatusDownloads(TypedDict):
    active: int
    queued: int
    held: int
    failed: int
    bytes_per_second: int
    limit_mbps: int | None


class Status(TypedDict):
    version: str
    setup_complete: bool
    login_required: bool
    logged_in: bool
    banners: list[Banner]
    storage: Storage
    downloads: StatusDownloads


class Storage(TypedDict):
    root: str | None
    ready: bool
    problem: Reason | None
    used_bytes: int
    reserved_bytes: int
    quota_bytes: int | None
    disk_free_bytes: int | None
    disk_total_bytes: int | None
    reserve_bytes: int


class SyncRequest(TypedDict):
    model_ids: NotRequired[list[int]]


class UnitAction(TypedDict):
    action: str


class UntrackedFolder(TypedDict):
    provider: str
    repo_id: str
    path: str
    size: int
    files: int


class UntrackedList(TypedDict):
    items: list[UntrackedFolder]


class UntrackedRequest(TypedDict):
    path: str
