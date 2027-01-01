"""Real repo listings, recorded from Hugging Face. See tests/fixtures/listings."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from lllmm.domain import FileHash, HashAlgo, RemoteFile

FOLDER = Path(__file__).parents[1] / "fixtures/listings"
REPOS = sorted(p.stem.replace("__", "/") for p in FOLDER.glob("*.json"))


@cache
def raw(repo_id: str) -> dict[str, Any]:
    """As the API returned it, cut down to the fields we use."""
    return json.loads((FOLDER / f"{repo_id.replace('/', '__')}.json").read_text())


def files(repo_id: str) -> list[RemoteFile]:
    return [
        RemoteFile(
            f["path"],
            f["size"],
            FileHash(HashAlgo.SHA256, f["lfs"]["oid"].replace("*", ""))  # hidden in gated repos
            if "lfs" in f
            else FileHash(HashAlgo.GIT_SHA1, f["oid"]),
        )
        for f in raw(repo_id)["files"]
    ]
