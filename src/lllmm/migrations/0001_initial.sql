CREATE TABLE settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL            -- JSON
);

CREATE TABLE models (
    id              INTEGER PRIMARY KEY,
    provider        TEXT NOT NULL,
    repo_id         TEXT NOT NULL COLLATE NOCASE,
    upstream_id     TEXT,          -- the source's permanent ID
    kind            TEXT NOT NULL,
    priority        TEXT NOT NULL DEFAULT 'normal',
    position        REAL NOT NULL, -- order within a priority, low first
    commit_sha      TEXT,          -- last commit seen
    upstream_state  TEXT NOT NULL DEFAULT 'not_checked',
    base_models     TEXT NOT NULL DEFAULT '[]',
    wanted          TEXT NOT NULL DEFAULT '[]', -- JSON list of fallback lists of quants
    status          TEXT NOT NULL DEFAULT 'not_checked', -- derived, see core/status.py
    reason_code     TEXT,
    reason_text     TEXT,
    problem_code    TEXT,          -- what the last selection could not resolve
    problem_text    TEXT,
    added_at        TEXT NOT NULL,
    last_checked_at TEXT,
    last_changed_at TEXT,
    UNIQUE (provider, repo_id)
);
CREATE INDEX models_queue ON models (priority, position);
CREATE INDEX models_status ON models (status);

CREATE TABLE files (
    id                INTEGER PRIMARY KEY,
    model_id          INTEGER NOT NULL REFERENCES models (id) ON DELETE CASCADE,
    path              TEXT NOT NULL,
    category          TEXT NOT NULL,
    category_override TEXT,
    quant             TEXT,
    unit_key          TEXT NOT NULL,
    variant           TEXT NOT NULL DEFAULT '',
    part_index        INTEGER,
    part_count        INTEGER,
    size              INTEGER NOT NULL,  -- upstream
    hash_algo         TEXT NOT NULL,
    hash              TEXT NOT NULL,
    upstream          INTEGER NOT NULL DEFAULT 1, -- 0: gone from the repo
    selected          INTEGER NOT NULL DEFAULT 0, -- result of defaults plus overrides
    override          INTEGER,           -- 1 or 0: the user's own choice for this file
    blocked           INTEGER NOT NULL DEFAULT 0, -- matches a block rule
    local_state       TEXT NOT NULL DEFAULT 'absent',
    local_hash        TEXT,              -- same algorithm as hash, set when we verified it
    local_hash_algo   TEXT,
    local_size        INTEGER,
    local_mtime_ns    INTEGER,
    overwrite         INTEGER NOT NULL DEFAULT 0, -- the user's own file, which a download may replace
    status            TEXT NOT NULL DEFAULT 'not_selected', -- derived
    reason_code       TEXT,
    reason_text       TEXT,
    UNIQUE (model_id, path)
);
CREATE INDEX files_unit ON files (model_id, unit_key);

CREATE TABLE block_rules (
    id         INTEGER PRIMARY KEY,
    model_id   INTEGER NOT NULL REFERENCES models (id) ON DELETE CASCADE,
    pattern    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (model_id, pattern)
);

CREATE TABLE units (
    id              INTEGER PRIMARY KEY,
    model_id        INTEGER NOT NULL REFERENCES models (id) ON DELETE CASCADE,
    unit_key        TEXT NOT NULL,
    label           TEXT NOT NULL,
    rank            INTEGER NOT NULL DEFAULT 0, -- order within the model, low first
    commit_sha      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued',
    reason_code     TEXT,
    reason_text     TEXT,
    removes         TEXT NOT NULL DEFAULT '[]', -- JSON paths the new set supersedes
    quota_bytes     INTEGER NOT NULL DEFAULT 0, -- reserved while running
    disk_bytes      INTEGER NOT NULL DEFAULT 0, -- reserved while running
    journal         TEXT,                       -- JSON swap plan while swapping
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT,
    created_at      TEXT NOT NULL,
    finished_at     TEXT
);
CREATE INDEX units_status ON units (status);
CREATE UNIQUE INDEX units_open ON units (model_id, unit_key)
    WHERE status NOT IN ('done', 'cancelled');

CREATE TABLE unit_files (
    id         INTEGER PRIMARY KEY,
    unit_id    INTEGER NOT NULL REFERENCES units (id) ON DELETE CASCADE,
    path       TEXT NOT NULL,
    size       INTEGER NOT NULL,
    hash_algo  TEXT NOT NULL,
    hash       TEXT NOT NULL,
    bytes_done INTEGER NOT NULL DEFAULT 0,
    verified   INTEGER NOT NULL DEFAULT 0,
    UNIQUE (unit_id, path)
);

CREATE TABLE jobs (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    dedupe_key  TEXT,
    params      TEXT NOT NULL DEFAULT '{}',
    message     TEXT,
    done        INTEGER NOT NULL DEFAULT 0,
    total       INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE UNIQUE INDEX jobs_open ON jobs (dedupe_key) WHERE status IN ('queued', 'running');

CREATE TABLE previews (
    id         INTEGER PRIMARY KEY,
    job_id     INTEGER NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    items      TEXT NOT NULL DEFAULT '[]', -- JSON
    created_at TEXT NOT NULL
);

CREATE TABLE activity (
    id       INTEGER PRIMARY KEY,
    at       TEXT NOT NULL,
    kind     TEXT NOT NULL,
    level    TEXT NOT NULL,
    model_id INTEGER,                      -- kept after the model is removed
    repo_id  TEXT,
    message  TEXT NOT NULL
);
CREATE INDEX activity_model ON activity (model_id, id);
