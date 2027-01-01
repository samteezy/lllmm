"""The file server for other machines: who gets in, and what they can see and read."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import pytest
from flask.testing import FlaskClient

from lllmm.container import Container
from lllmm.core.records import KEPT, create_model, set_local
from lllmm.core.storage import new_digest
from lllmm.domain import (
    Conflict,
    FileHash,
    HashAlgo,
    InvalidInput,
    LocalState,
    NotFound,
    RemoteFile,
    RepoInfo,
)
from lllmm.services.sharing import gateway
from lllmm.share import catalog
from lllmm.share.app import create_share_app

REPO = "acme/model"
BIG = os.urandom(3_000_000)
FILES = {"README.md": b"# hi\n", "empty.txt": b"", "sub/deep/model-Q4_K_M.gguf": BIG, "sub/x.json": b"{}"}
LARGE = "sub/deep/model-Q4_K_M.gguf"


def digest(path: str, data: bytes) -> FileHash:
    algo = HashAlgo.SHA256 if path.endswith(".gguf") else HashAlgo.GIT_SHA1
    found = new_digest(algo, len(data))
    found.update(data)
    return FileHash(algo, found.hexdigest())


class Share:
    def __init__(self, app: Container) -> None:
        self.app = app
        self.key = app.sharing.add_key("pc")["key"]
        app.sharing.update({"allowed": ["127.0.0.1"], "enabled": True})
        self.client: FlaskClient = create_share_app(app.db, app.storage, app.sharing).test_client()
        self.folder = app.config.share / "llm/huggingface" / REPO
        remote = [RemoteFile(p, len(d), digest(p, d)) for p, d in FILES.items()]
        self.model_id = create_model(
            app.db, app.settings, "huggingface", RepoInfo(REPO, "id-1", "c" * 40, base_models=("x/base",)),
            remote, "normal",
        )  # type: ignore[arg-type]  # fmt: skip
        for path, data in FILES.items():
            self.write(path, data)

    def write(self, path: str, data: bytes) -> None:
        """Put a file in place the way a finished download does."""
        full = self.folder / path
        full.parent.mkdir(parents=True, exist_ok=True)
        new = full.with_name("new")
        new.write_bytes(data)
        new.replace(full)
        known = digest(path, data)
        set_local(
            self.app.db, self.file_id(path), LocalState.PRESENT, digest=known.value, algo=known.algo,
            size=len(data), mtime_ns=full.stat().st_mtime_ns,
        )  # fmt: skip

    def file_id(self, path: str) -> int:
        return self.app.db.scalar("SELECT id FROM files WHERE path = ?", (path,))

    def __call__(self, path: str, method: str = "GET", **headers: str) -> Any:
        sent = {"Authorization": f"Bearer {self.key}", **{k.replace("_", "-"): v for k, v in headers.items()}}
        return self.client.open(path, method=method, headers=sent)

    def file(self, path: str, revision: str = "main", **options: Any) -> Any:
        return self(f"/{REPO}/resolve/{revision}/{path}", **options)

    def sha(self) -> str:
        return self(f"/api/models/{REPO}").get_json()["sha"]


@pytest.fixture
def share(app: Container) -> Share:
    return Share(app)


# Who gets in


def test_off_until_there_is_a_key_and_an_address(app: Container) -> None:
    sharing = app.sharing
    assert not sharing.get()["enabled"]
    with pytest.raises(InvalidInput, match="at least one"):
        sharing.update({"enabled": True})
    sharing.update({"allowed": ["10.0.0.1"]})
    with pytest.raises(InvalidInput, match="key"):
        sharing.update({"enabled": True})
    key = sharing.add_key("pc")["key"]
    assert sharing.update({"enabled": True})["enabled"]
    with pytest.raises(InvalidInput, match="at least one"):
        sharing.update({"allowed": []})
    assert sharing.get()["allowed"] == ["10.0.0.1"]
    sharing.update({"allowed": [], "enabled": False})
    stored = repr([tuple(r) for t in ("settings", "share_keys") for r in app.db.all(f"SELECT * FROM {t}")])
    log = repr(app.activity.listing(1, 50, None, None, None))
    assert key not in stored + log + repr(sharing.get())


@pytest.mark.parametrize(
    ("given", "kept", "warned"),
    [
        (" 192.168.1.20 ", "192.168.1.20", None), ("192.168.1.77/24", "192.168.1.0/24", None),
        ("10.0.0.0/8", "10.0.0.0/8", "very wide"), ("0.0.0.0/0", "0.0.0.0/0", "every address"),
        ("::/0", "::/0", "every address"), ("8.8.8.8", "8.8.8.8", "public internet"),
        ("fd00::1", "fd00::1", None),
    ],
)  # fmt: skip
def test_addresses_are_tidied_and_wide_ones_warned_about(
    app: Container, given: str, kept: str, warned: str | None
) -> None:
    result = app.sharing.update({"allowed": [given, kept]})
    assert result["allowed"] == [kept]
    assert len(result["warnings"]) == (warned is not None)
    assert warned is None or warned in result["warnings"][0]


@pytest.mark.parametrize("bad", ["nas", "192.168.1", "192.168.1.1/33", "1.2.3.4-9", ""])
def test_refuses_what_is_not_an_address(app: Container, bad: str) -> None:
    with pytest.raises(InvalidInput, match="not an IP address"):
        app.sharing.update({"allowed": [bad]})


def test_matching_addresses(app: Container) -> None:
    app.sharing.update({"allowed": ["192.168.1.0/24", "fd00::/64"]})
    for address in ("192.168.1.9", "::ffff:192.168.1.9", "fd00::5"):
        assert app.sharing.admits(address)
    assert app.sharing.get()["last_refused"] is None
    for address in ("192.168.2.9", "::ffff:10.0.0.1", "", "nonsense"):
        assert not app.sharing.admits(address)
    refused = app.sharing.get()["last_refused"]
    assert refused is not None and refused["address"] == "10.0.0.1"


def test_every_request_needs_the_address_and_a_key(share: Share) -> None:
    paths = [f"/api/models/{REPO}", f"/{REPO}/resolve/main/README.md", "/", "/api/whoami-v2", "//x"]
    for path in paths:
        for header in ("", "Bearer", "Bearer wrong", f"Basic {share.key}", "Bearer \xff"):
            response = share(path, Authorization=header)
            assert response.status_code == 401, (path, header)
            assert "X-Repo-Commit" not in response.headers

    share.app.sharing.update({"allowed": ["10.0.0.0/24"]})
    for path in paths:
        # What a proxy, or anyone, claims about the address does not count.
        response = share(path, X_Forwarded_For="10.0.0.1")
        assert response.status_code == 403 and "127.0.0.1" in response.get_json()["error"]
    share.app.sharing.update({"allowed": ["127.0.0.1"], "enabled": False})
    assert all(share(path).status_code == 403 for path in paths)


def test_each_key_works_until_it_is_deleted(share: Share) -> None:
    sharing = share.app.sharing
    path = f"/api/models/{REPO}"
    second = sharing.add_key(" laptop ")
    assert [k["name"] for k in sharing.get()["keys"]] == ["laptop", "pc"]
    assert "key" not in sharing.get()["keys"][0]

    def status(key: str) -> int:
        return share(path, Authorization=f"Bearer {key}").status_code

    assert (status(share.key), status(second["key"])) == (200, 200)
    sharing.remove_key(second["id"])
    assert (status(share.key), status(second["key"])) == (200, 401)
    with pytest.raises(NotFound):
        sharing.remove_key(second["id"])
    assert sharing.add_key("laptop")["id"] > second["id"]
    # The last one can go while serving is on, and the addresses can still be changed then.
    for key in sharing.get()["keys"]:
        sharing.remove_key(key["id"])
    assert status(share.key) == 401
    assert sharing.update({"allowed": ["127.0.0.1", "10.0.0.1"]})["enabled"]


def test_key_names(app: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    app.sharing.add_key("pc")
    with pytest.raises(Conflict, match="this name"):
        app.sharing.add_key("PC ")
    for bad in ("  ", "a\nb"):
        with pytest.raises(InvalidInput):
            app.sharing.add_key(bad)
    monkeypatch.setattr("lllmm.services.sharing.MAX_KEYS", 1)
    with pytest.raises(Conflict, match="Delete one"):
        app.sharing.add_key("other")


def test_nothing_can_be_changed(share: Share) -> None:
    for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
        assert share.file("README.md", method=method).status_code == 405
    # The web page and its API are not on this port.
    for path in ("/api/v1/settings", "/settings", "/static/app.js", "/models"):
        assert share(path).status_code == 404


def test_the_key_looks_like_a_hugging_face_token(app: Container) -> None:
    """llama.cpp ignores any other kind."""
    assert re.fullmatch(r"hf_[A-Za-z0-9]{34,253}", app.sharing.add_key("pc")["key"])


def test_gateway(tmp_path: Path) -> None:
    table = tmp_path / "route"
    table.write_text(
        "Iface\tDestination\tGateway\tFlags\n"
        "eth0\t000011AC\t00000000\t0001\n"
        "eth0\t00000000\t010011AC\t0003\n"
    )
    assert gateway(table) == "172.17.0.1"
    table.write_text("Iface\tDestination\tGateway\tFlags\n")
    assert gateway(table) is None and gateway(tmp_path / "none") is None


# What is served


@pytest.mark.parametrize("path", FILES)
def test_a_whole_file(share: Share, path: str) -> None:
    for method in ("GET", "HEAD"):
        response = share.file(path, method=method)
        assert response.status_code == 200
        assert response.data == (FILES[path] if method == "GET" else b"")
        assert response.headers["Content-Length"] == str(len(FILES[path]))
        assert response.headers["ETag"] == f'"{digest(path, FILES[path]).value}"'
        assert response.headers["X-Repo-Commit"] == share.sha()
        assert response.headers["Accept-Ranges"] == "bytes"


@pytest.mark.parametrize(
    ("asked", "start", "stop"),
    [("bytes=0-0", 0, 1), ("bytes=5-", 5, None), ("bytes=10-2000000", 10, 2_000_001), ("bytes=-7", -7, None),
     ("bytes=2999999-9999999", 2_999_999, None)],
)  # fmt: skip
def test_a_range(share: Share, asked: str, start: int, stop: int | None) -> None:
    response = share.file(LARGE, Range=asked)
    assert response.status_code == 206
    assert response.data == BIG[start:stop]
    first = start % len(BIG)
    last = first + len(response.data) - 1
    assert response.headers["Content-Range"] == f"bytes {first}-{last}/{len(BIG)}"


def test_ranges_that_do_not_apply(share: Share) -> None:
    for asked in ("bytes=1-2,4-5", "lines=1-2", "bytes=x", "bytes=5-2"):
        response = share.file(LARGE, Range=asked)
        assert (response.status_code, len(response.data)) == (200, len(BIG)), asked
    for path, asked in ((LARGE, f"bytes={len(BIG)}-"), ("empty.txt", "bytes=0-")):
        response = share.file(path, Range=asked)
        assert response.status_code == 416
        assert response.headers["Content-Range"] == f"bytes */{len(FILES[path])}"
    tag = digest(LARGE, BIG).value
    assert share.file(LARGE, Range="bytes=5-", If_Range=f'"{tag}"').status_code == 206
    assert share.file(LARGE, Range="bytes=5-", If_Range='"old"').status_code == 200
    assert share.file(LARGE, Range="bytes=5-", If_Range="Fri, 01 Jan 2027 00:00:00 GMT").status_code == 200


def test_listings(share: Share) -> None:
    sha = share.sha()
    info = share(f"/api/models/Acme/MODEL/revision/{sha}?blobs=true").get_json()
    assert (info["id"], info["sha"], info["tags"]) == (REPO, sha, ["base_model:x/base"])
    assert {s["rfilename"]: s["size"] for s in info["siblings"]} == {p: len(d) for p, d in FILES.items()}
    refs = share(f"/api/models/{REPO}/refs").get_json()
    assert refs["branches"] == [{"name": "main", "ref": "refs/heads/main", "targetCommit": sha}]

    def tree(rest: str) -> dict[str, Any]:
        return {e["path"]: e for e in share(f"/api/models/{REPO}/tree/{rest}").get_json()}

    everything = tree("main?recursive=true")
    assert {p for p, e in everything.items() if e["type"] == "file"} == set(FILES)
    assert {p for p, e in everything.items() if e["type"] == "directory"} == {"sub", "sub/deep"}
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(BIG).hexdigest()}\nsize {len(BIG)}\n"
    assert everything[LARGE]["lfs"] == {
        "oid": hashlib.sha256(BIG).hexdigest(), "size": len(BIG), "pointerSize": len(pointer),
    }  # fmt: skip
    assert everything[LARGE]["oid"] == digest("x", pointer.encode()).value
    assert everything["README.md"]["oid"] == digest("README.md", FILES["README.md"]).value
    assert set(tree(sha)) == {"README.md", "empty.txt", "sub"}
    assert set(tree("main/sub")) == {"sub/deep", "sub/x.json"}
    assert share(f"/api/models/{REPO}/tree/main/nope").headers["X-Error-Code"] == "EntryNotFound"


def test_errors_use_hugging_faces_codes(share: Share) -> None:
    for path, code in (
        ("/acme/other/resolve/main/README.md", "RepoNotFound"),
        ("/api/models/acme/other", "RepoNotFound"),
        # The upstream commit: the mirror may hold only a part of it.
        (f"/{REPO}/resolve/{'c' * 40}/README.md", "RevisionNotFound"),
        (f"/{REPO}/resolve/main/nope.gguf", "EntryNotFound"),
    ):
        response = share(path)
        assert (response.status_code, response.headers["X-Error-Code"]) == (404, code)


@pytest.mark.parametrize(
    "path", ["../model/README.md", "sub/../README.md", "%2e%2e/%2e%2e/%2e%2e/.lllmm-root", "/etc/passwd", "sub", "a%00b"]
)
def test_only_recorded_paths_are_opened(share: Share, path: str) -> None:
    assert share.file(path).status_code == 404


def test_only_verified_files_that_did_not_change(share: Share) -> None:
    db = share.app.db
    target = share.folder / "README.md"
    known = digest("README.md", FILES["README.md"])

    def record(state: LocalState = LocalState.PRESENT, **change: Any) -> None:
        values = {"digest": known.value, "algo": known.algo, "size": 5, "mtime_ns": target.stat().st_mtime_ns}
        set_local(db, share.file_id("README.md"), state, **{**values, **change})

    for state in (LocalState.CONFLICT, LocalState.MISSING, LocalState.ABSENT):
        record(state)
        assert share.file("README.md").status_code == 404, state
    for change in ({"algo": KEPT}, {"algo": None}, {"digest": None}, {"digest": ""}, {"mtime_ns": None}):
        record(**change)
        assert share.file("README.md").status_code == 404, change
        names = [s["rfilename"] for s in share(f"/api/models/{REPO}").get_json()["siblings"]]
        assert "README.md" not in names
    record()
    assert share.file("README.md").status_code == 200

    # Changed on disk, and not noticed by a rescan yet.
    target.write_bytes(b"# ho\n")
    os.utime(target, ns=(1, 1))
    assert share.file("README.md").status_code == 503
    target.unlink()
    assert share.file("README.md").status_code == 503
    target.symlink_to("/etc/passwd")
    assert share.file("README.md").status_code == 503
    target.unlink()
    os.mkfifo(target)
    assert share.file("README.md").status_code == 503


def test_a_client_is_not_cut_off_when_the_repo_changes(share: Share, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = share.sha()
    share.write("README.md", b"# new\n")
    now = share.sha()
    assert now != sha
    assert share.file("sub/x.json", sha).headers["X-Repo-Commit"] == sha
    # The old content is gone, and the new one must not pass for it.
    assert share.file("README.md", sha).status_code == 404
    assert share.file("README.md", now).data == b"# new\n"
    monkeypatch.setattr(catalog, "REMEMBERED", 1)
    share.sha()
    assert share.file("sub/x.json", sha).headers["X-Error-Code"] == "RevisionNotFound"


def test_a_file_being_sent_survives_its_replacement(share: Share) -> None:
    response = share.client.get(
        f"/{REPO}/resolve/main/{LARGE}", headers={"Authorization": f"Bearer {share.key}"}, buffered=False
    )
    parts = iter(response.response)
    got = next(parts)
    share.write(LARGE, b"x" * 10)
    assert got + b"".join(parts) == BIG
    response.close()


def test_nothing_is_served_while_the_folder_is_away(share: Share) -> None:
    (share.app.config.share / "llm/.lllmm-root").unlink()
    for path in (f"/api/models/{REPO}", f"/{REPO}/resolve/main/README.md"):
        response = share(path)
        assert response.status_code == 503 and "not mounted" in response.get_json()["error"]


def test_an_unexpected_error_says_nothing_about_itself(share: Share, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(catalog.Catalog, "repo", broken)
    response = share(f"/api/models/{REPO}")
    assert response.status_code == 500 and b"secret" not in response.data
