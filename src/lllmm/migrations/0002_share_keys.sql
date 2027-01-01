CREATE TABLE share_keys (
    -- AUTOINCREMENT: an old page must not delete a newer key that got the same ID.
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL COLLATE NOCASE UNIQUE,
    hash       TEXT NOT NULL UNIQUE, -- SHA-256 of the key, which itself is not stored
    created_at TEXT NOT NULL
);
