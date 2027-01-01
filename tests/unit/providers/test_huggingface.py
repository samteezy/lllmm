from __future__ import annotations

import email.utils
import hashlib
import json
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from lllmm.domain import (
    FileGone,
    FileHash,
    HashAlgo,
    InvalidRef,
    ProviderError,
    RateLimited,
    RepoGated,
    RepoNotFound,
)
from lllmm.providers.huggingface import HuggingFace
from tests.support.fakehub import FakeHub
from tests.support.provider_contract import ProviderContract

BIG = b"g" * 5000
SMALL = b"hello"


def filled(hub: FakeHub) -> FakeHub:
    hub.push("owner/repo", {"README.md": SMALL, "sub dir/model #1?.gguf": BIG, "small é.txt": b"x"})
    hub.push("owner/gated", {"model.gguf": BIG, "README.md": SMALL}, gated=True)
    hub.push("owner/before", {"README.md": SMALL, "model.gguf": BIG})
    hub.rename("owner/before", "owner/after")
    return hub


def client(hub: FakeHub, token: str | None = None) -> HuggingFace:
    return HuggingFace(lambda: token, endpoint=hub.url)


class TestContract(ProviderContract):
    @pytest.fixture
    def provider(self, hub: FakeHub) -> HuggingFace:
        filled(hub)
        return client(hub)

    @pytest.fixture
    def repo(self) -> str:
        return "owner/repo"

    @pytest.fixture
    def gated_repo(self) -> str:
        return "owner/gated"

    @pytest.fixture
    def renamed(self) -> tuple[str, str]:
        return "owner/before", "owner/after"

    @pytest.fixture
    def good_refs(self) -> list[tuple[str, str]]:
        return [("a/b", "a/b"), (" https://huggingface.co/a/b ", "a/b")]


@pytest.mark.parametrize(
    "text",
    [
        "owner/Repo-1.5_x",
        "owner/Repo-1.5_x/",
        "huggingface.co/owner/Repo-1.5_x",
        "hf.co/owner/Repo-1.5_x",
        "www.huggingface.co/owner/Repo-1.5_x/",
        "https://huggingface.co/owner/Repo-1.5_x",
        "HTTP://HuggingFace.co/owner/Repo-1.5_x?library=gguf#quants",
        "https://huggingface.co/owner/Repo-1.5_x/tree/main",
        "https://huggingface.co/owner/Repo-1.5_x/tree/main/sub/folder/",
        "https://huggingface.co/owner/Repo-1.5_x/blob/main/README.md",
        "https://hf.co/owner/Repo-1.5_x/resolve/abc123/model.gguf?download=true",
    ],
)
def test_parses_slugs_and_addresses(text: str) -> None:
    assert HuggingFace(lambda: None).parse_ref(text) == "owner/Repo-1.5_x"


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("https://huggingface.co/datasets/owner/name", "dataset"),
        ("huggingface.co/spaces/owner/name", "space"),
        ("datasets/owner/name", "dataset"),
        ("gpt2", "no owner"),
        ("https://huggingface.co/gpt2", "no owner"),
        ("https://github.com/owner/name", "Only Hugging Face"),
        ("https://user@huggingface.co/owner/name", "Only Hugging Face"),
        ("https://huggingface.co.evil.test/owner/name", "Only Hugging Face"),
        ("ssh://huggingface.co/owner/name", "Only Hugging Face"),
        ("https://[broken/owner/name", "not valid"),
        ("https://huggingface.co/owner/name/../../x", "not a Hugging Face model"),
        ("https://huggingface.co/owner/%2e%2e", "not a Hugging Face model"),
        ("https://huggingface.co/owner/name/discussions", "not a Hugging Face model"),
        ("https://huggingface.co/collections/owner/name-123", "not a Hugging Face model"),
        ("https://huggingface.co/", "not a Hugging Face model"),
        ("owner/name/tree/main", "not a Hugging Face model"),
        ("owner name/repo", "not a Hugging Face model"),
        ("owner/na..me", "not a Hugging Face model"),
        ("", "No repo given"),
    ],
)
def test_refuses_with_a_helpful_message(text: str, says: str) -> None:
    with pytest.raises(InvalidRef) as error:
        HuggingFace(lambda: None).parse_ref(text)
    assert says in error.value.message


def test_accepts_addresses_of_a_configured_endpoint() -> None:
    mirror = HuggingFace(lambda: None, endpoint="http://mirror.lan:8080/hf/")
    assert mirror.parse_ref("http://mirror.lan:8080/hf/owner/name/tree/main") == "owner/name"
    assert mirror.parse_ref("mirror.lan:8080/hf/owner/name") == "owner/name"
    assert mirror.parse_ref("https://huggingface.co/owner/name") == "owner/name"
    assert mirror.repo_url("owner/name") == "http://mirror.lan:8080/hf/owner/name"


def test_repo_details_and_base_models(hub: FakeHub) -> None:
    hub.push(
        "owner/repo",
        {"a": b"a"},
        tags=["gguf", "base_model:Org/Base", "base_model:quantized:Org/Base", "base_model:adapter:Org/Other"],
    )
    info = client(hub).get_repo("owner/repo")
    assert info.base_models == ("Org/Base", "Org/Other")
    assert info.commit == hub.repos["owner/repo"].head
    assert info.upstream_id == hub.repos["owner/repo"].upstream_id
    assert not info.gated


def test_listing_hashes_pages_and_folders(hub: FakeHub) -> None:
    filled(hub)
    hub.page_size = 1
    files = {f.path: f for f in client(hub).list_files("owner/repo", "main")}
    assert set(files) == {"README.md", "sub dir/model #1?.gguf", "small é.txt"}
    assert files["sub dir/model #1?.gguf"].hash == FileHash(HashAlgo.SHA256, hashlib.sha256(BIG).hexdigest())
    assert files["sub dir/model #1?.gguf"].size == len(BIG)
    assert files["README.md"].hash == FileHash(
        HashAlgo.GIT_SHA1, hashlib.sha1(b"blob 5\0" + SMALL).hexdigest()
    )
    assert len(hub.paths("api")) == 3


def fetch(url: str, headers: dict[str, str]) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as answer:
        return answer.read()


def test_token_never_reaches_the_file_host(hub: FakeHub) -> None:
    filled(hub)
    provider = client(hub, "hf_valid")
    commit = provider.get_repo("owner/repo").commit

    large = provider.resolve_download("owner/repo", commit, "sub dir/model #1?.gguf")
    assert large.url.startswith(hub.cdn_url) and large.headers == {}
    assert fetch(large.url, large.headers) == BIG

    small = provider.resolve_download("owner/repo", commit, "small é.txt")
    assert small.url.startswith(hub.url)
    assert small.headers == {"Authorization": "Bearer hf_valid"}
    assert fetch(small.url, small.headers) == b"x"

    assert all("authorization" not in r.headers for r in hub.requests if r.host == "cdn")
    assert all(r.headers["authorization"] == "Bearer hf_valid" for r in hub.requests if r.host == "api")


def test_without_a_token_nothing_is_sent(hub: FakeHub) -> None:
    filled(hub)
    provider = client(hub, "  ")
    target = provider.resolve_download("owner/repo", "main", "README.md")
    assert target.headers == {}
    assert "authorization" not in hub.requests[-1].headers


def test_the_right_token_opens_a_gated_repo(hub: FakeHub) -> None:
    filled(hub)
    assert client(hub, "hf_valid").resolve_download("owner/gated", "main", "model.gguf").url
    with pytest.raises(RepoGated) as error:
        client(hub, "hf_wrong").resolve_download("owner/gated", "main", "model.gguf")
    assert "hf_wrong" not in error.value.message


def test_renamed_repo_downloads_under_the_old_name(hub: FakeHub) -> None:
    filled(hub)
    target = client(hub, "hf_valid").resolve_download("owner/before", "main", "README.md")
    assert "/owner/after/" in target.url
    assert client(hub).list_files("owner/before", "main")


def test_missing_commit_and_file(hub: FakeHub) -> None:
    filled(hub)
    provider = client(hub)
    with pytest.raises(FileGone):
        provider.list_files("owner/repo", "0" * 40)
    with pytest.raises(FileGone):
        provider.resolve_download("owner/repo", "0" * 40, "README.md")
    with pytest.raises(RepoNotFound):
        provider.resolve_download("owner/none", "main", "README.md")


def test_rate_limit_says_how_long(hub: FakeHub) -> None:
    filled(hub)
    hub.rate_limit_next = 1
    hub.rate_limit_seconds = 42
    with pytest.raises(RateLimited) as error:
        client(hub).get_repo("owner/repo")
    assert error.value.retry_after == 42


def test_server_trouble_is_temporary(hub: FakeHub) -> None:
    filled(hub)
    hub.fail_next = 1
    with pytest.raises(ProviderError) as error:
        client(hub).get_repo("owner/repo")
    assert type(error.value) is ProviderError
    assert client(hub).get_repo("owner/repo")


def test_nobody_listening(hub: FakeHub) -> None:
    provider = HuggingFace(lambda: "hf_secret", endpoint="http://127.0.0.1:1")
    with pytest.raises(ProviderError) as error:
        provider.get_repo("owner/repo")
    assert "Could not reach" in error.value.message
    assert "hf_secret" not in str(error.value)
    assert error.value.__cause__ is None


@pytest.mark.parametrize("token", ["hf_se\ncret", "hf_se cret", "hf_sécret"])
def test_a_broken_token_is_not_repeated_back(hub: FakeHub, token: str) -> None:
    with pytest.raises(ProviderError) as error:
        client(hub, token).get_repo("owner/repo")
    assert "cret" not in error.value.message
    assert not hub.requests


# Answers that the fake hub never gives.

Script = Callable[[str], tuple[int, dict[str, str], bytes]]


class Scripted:
    def __init__(self) -> None:
        self.script: Script = lambda path: (500, {}, b"")
        self.paths: list[str] = []
        self.release = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_HEAD(self) -> None:
                self.do_GET()

            def do_GET(self) -> None:
                outer.paths.append(self.path)
                status, headers, body = outer.script(self.path)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        serve = self.server.serve_forever
        threading.Thread(target=serve, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def answer(self, status: int, headers: dict[str, str] | None = None, body: bytes = b"") -> HuggingFace:
        self.script = lambda path: (status, headers or {}, body)
        return HuggingFace(lambda: "hf_secret", endpoint=self.url)


@pytest.fixture
def site() -> Iterator[Scripted]:
    site = Scripted()
    yield site
    site.release.set()
    site.server.shutdown()
    site.server.server_close()


@pytest.mark.parametrize(
    ("status", "headers", "expected", "says"),
    [
        (401, {}, RepoNotFound, "misspelled"),
        (404, {"X-Error-Code": "RepoNotFound"}, RepoNotFound, "misspelled"),
        (404, {"X-Error-Code": "EntryNotFound"}, RepoNotFound, "misspelled"),
        (404, {}, ProviderError, "404"),
        (403, {"X-Error-Code": "GatedRepo"}, RepoGated, "token"),
        (403, {}, ProviderError, "403"),
        (502, {}, ProviderError, "502"),
        (302, {}, ProviderError, "302"),
        (302, {"Location": "https://elsewhere.test/x?signature=abc"}, ProviderError, "another site"),
        (302, {"Location": "http://[broken"}, ProviderError, "could not be read"),
    ],
)
def test_error_answers(
    site: Scripted, status: int, headers: dict[str, str], expected: type[Exception], says: str
) -> None:
    with pytest.raises(ProviderError) as error:
        site.answer(status, headers).get_repo("owner/repo")
    assert type(error.value) is expected
    assert says in error.value.message
    assert "hf_secret" not in error.value.message and "signature" not in error.value.message


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"ratelimit": '"api";r=0;t=7'}, 7),
        ({"Retry-After": "12"}, 12),
        ({"ratelimit": '"api";r=0;t=7', "Retry-After": "90"}, 90),
        ({"Retry-After": "soon"}, 60),
        ({}, 60),
    ],
)
def test_retry_after(site: Scripted, headers: dict[str, str], seconds: int) -> None:
    with pytest.raises(RateLimited) as error:
        site.answer(429, headers).get_repo("owner/repo")
    assert error.value.retry_after == seconds


def test_retry_after_as_a_date(site: Scripted) -> None:
    later = email.utils.formatdate(time.time() + 300, usegmt=True)
    with pytest.raises(RateLimited) as error:
        site.answer(429, {"Retry-After": later}).get_repo("owner/repo")
    assert 250 < error.value.retry_after <= 300


def test_redirect_loop_ends(site: Scripted) -> None:
    provider = site.answer(307, {"Location": "/again"})
    with pytest.raises(ProviderError, match="too many times"):
        provider.get_repo("owner/repo")
    assert len(site.paths) == 6


def test_redirect_to_something_that_is_not_the_web(site: Scripted) -> None:
    with pytest.raises(ProviderError):
        site.answer(302, {"Location": "file:///etc/passwd"}).resolve_download("o/r", "main", "a")


@pytest.mark.parametrize("body", [b"not json", b"[]", b"{}", b'{"id": "a/b"}', b'{"tags": 5}'])
def test_unreadable_repo_answer(site: Scripted, body: bytes) -> None:
    with pytest.raises(ProviderError, match="could not be read"):
        site.answer(200, body=body).get_repo("owner/repo")


@pytest.mark.parametrize("body", [b"5", b'[{"type": "file"}]', b'["x"]'])
def test_unreadable_listing(site: Scripted, body: bytes) -> None:
    with pytest.raises(ProviderError, match="could not be read"):
        site.answer(200, body=body).list_files("owner/repo", "main")


@pytest.mark.parametrize(
    ("link", "says"),
    [
        ('<http://localhost:1/next>; rel="next"', "another site"),
        ('<http://[broken>; rel="next"', "could not be read"),
    ],
)
def test_next_page_elsewhere_is_not_followed(site: Scripted, link: str, says: str) -> None:
    with pytest.raises(ProviderError, match=says):
        site.answer(200, {"Link": link}, b"[]").list_files("owner/repo", "main")
    assert len(site.paths) == 1


def test_next_page_that_repeats_ends(site: Scripted) -> None:
    def script(path: str) -> tuple[int, dict[str, str], bytes]:
        return 200, {"Link": '<?page=2>; rel="next"'}, json.dumps([]).encode()

    provider = site.answer(200)
    site.script = script
    with pytest.raises(ProviderError):
        provider.list_files("owner/repo", "main")
    assert len(site.paths) == 2


def test_slow_server_times_out(site: Scripted) -> None:
    def script(path: str) -> tuple[int, dict[str, str], bytes]:
        site.release.wait(5)
        return 200, {}, b"{}"

    site.script = script
    provider = HuggingFace(lambda: None, endpoint=site.url, timeout=0.05)
    with pytest.raises(ProviderError, match="Could not reach"):
        provider.get_repo("owner/repo")


def test_hashes_of_gated_repos_are_unknown_without_access(hub: FakeHub) -> None:
    hub.push("acme/gated", {"config.json": b"{}", "model.safetensors": b"x" * 5000}, gated=True)
    for token, known in (("", False), (hub.token, True)):
        provider = HuggingFace(lambda token=token: token, hub.url)
        found = {f.path: f.hash.value for f in provider.list_files("acme/gated", provider.get_repo("acme/gated").commit)}
        assert found["config.json"]
        assert bool(found["model.safetensors"]) is known
