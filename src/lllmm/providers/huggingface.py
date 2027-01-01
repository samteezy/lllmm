"""Hugging Face over urllib.

Redirects are followed by hand, because the token must only ever reach the endpoint's own host.
"""

from __future__ import annotations

import email.utils
import http.client
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from email.message import Message
from typing import IO, Any, cast

from lllmm.domain import (
    DownloadTarget,
    FileGone,
    FileHash,
    HashAlgo,
    InvalidRef,
    ProviderError,
    RateLimited,
    RemoteFile,
    RepoGated,
    RepoInfo,
    RepoNotFound,
)
from lllmm.logs import technical

log = logging.getLogger(__name__)

_PUBLIC_HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co")
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
_NOT_OWNERS = frozenset({"api", "blog", "collections", "docs", "organizations", "papers"})
_BEHIND_REPO = frozenset({"tree", "blob", "resolve"})
_MAX_REDIRECTS = 5
_MAX_PAGES = 10_000
_DEFAULT_WAIT = 60.0

_NOT_FOUND = "Not found, private or misspelled."
_GATED = "Gated: needs a Hugging Face token from an account that has accepted the terms."
_BAD_ANSWER = "Hugging Face sent an answer that could not be read. Try again later."


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Leaves 3xx answers alone, so that urllib neither follows them nor judges their Location."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> None:
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


@dataclass(frozen=True, slots=True)
class _Response:
    url: str
    status: int
    headers: Message
    body: bytes


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urllib.parse.urlsplit(url)
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, port


def _retry_after(headers: Message) -> float:
    """The longest wait either header asks for."""
    waits = [float(t) for t in re.findall(r";\s*t=(\d+)", headers.get("ratelimit", ""))]
    after = headers.get("Retry-After", "").strip()
    if after.isdigit():
        waits.append(float(after))
    elif after:
        try:
            waits.append(email.utils.parsedate_to_datetime(after).timestamp() - time.time())
        except ValueError:
            pass
    longest = max(waits, default=0.0)
    return longest if longest > 0 else _DEFAULT_WAIT


def _error(status: int, headers: Message) -> ProviderError:
    # Messages are fixed text: a URL in one could be signed, and a header could hold the token.
    code = headers.get("X-Error-Code", "")
    if status == 429:
        wait = _retry_after(headers)
        return RateLimited(
            f"Hugging Face asked to slow down. Trying again in {int(wait)} seconds.", retry_after=wait
        )
    if code == "GatedRepo":
        return RepoGated(_GATED)
    if code in ("EntryNotFound", "RevisionNotFound"):
        return FileGone("The file is not in the repo at this version any more. Sync the model again.")
    if status == 401 or code == "RepoNotFound":
        return RepoNotFound(_NOT_FOUND)
    if status >= 500:
        return ProviderError(f"Hugging Face is having trouble (error {status}). Try again later.")
    return ProviderError(f"Hugging Face refused the request (error {status}).")


def _sha256(text: str) -> str:
    # Without access to a gated repo the listing holds asterisks instead of the hash.
    return text if re.fullmatch(r"[0-9a-f]{64}", text) else ""


class HuggingFace:
    name = "huggingface"

    def __init__(
        self,
        token: Callable[[], str | None],
        endpoint: str = "https://huggingface.co",
        *,
        timeout: float = 30.0,
    ) -> None:
        self._token = token
        self._endpoint = endpoint.rstrip("/")
        self._timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    # References

    def parse_ref(self, text: str) -> str:
        ref = text.strip()
        example = "Give it as owner/repo, or paste the address of its Hugging Face page."
        if not ref:
            raise InvalidRef(f"No repo given. {example}")
        segments = self._url_segments(ref)
        from_url = segments is not None
        if segments is None:
            segments = ref.removesuffix("/").split("/")
        if segments and segments[0] in ("datasets", "spaces"):
            raise InvalidRef(f"That is a {segments[0][:-1]}, not a model. Only models can be mirrored.")
        if len(segments) == 1 and _SEGMENT.fullmatch(segments[0]):
            raise InvalidRef(f"Give the full name, owner/repo. {segments[0]!r} has no owner.")
        behind = segments[2:]
        if (
            len(segments) < 2
            or (behind and not (from_url and behind[0] in _BEHIND_REPO))
            or ".." in segments
            or segments[0] in _NOT_OWNERS
            or not all(_SEGMENT.fullmatch(s) and ".." not in s for s in segments[:2])
        ):
            raise InvalidRef(f"This is not a Hugging Face model. {example}")
        return f"{segments[0]}/{segments[1]}"

    def _url_segments(self, ref: str) -> list[str] | None:
        """The path of a model page's address, or None if the text is not an address."""
        own = urllib.parse.urlsplit(self._endpoint)
        hosts = {*_PUBLIC_HOSTS, own.netloc.lower()}
        if "://" not in ref:
            if ref.split("/", 1)[0].lower() not in hosts:
                return None
            ref = f"https://{ref}"
        try:
            parts = urllib.parse.urlsplit(ref)
        except ValueError:
            raise InvalidRef("That address is not valid.") from None
        host = parts.netloc.lower()
        if parts.scheme.lower() not in ("http", "https") or host not in hosts:
            raise InvalidRef("Only Hugging Face addresses work, such as https://huggingface.co/owner/repo.")
        path = parts.path
        if host == own.netloc.lower() and own.path:
            path = path.removeprefix(own.path)
        path = path.removeprefix("/").removesuffix("/")
        return [urllib.parse.unquote(s) for s in path.split("/")] if path else []

    def repo_url(self, repo_id: str) -> str:
        return f"{self._endpoint}/{urllib.parse.quote(repo_id)}"

    # Requests

    def _auth(self) -> dict[str, str]:
        token = (self._token() or "").strip()
        if not token:
            return {}
        # http.client would quote a bad header value, token and all, in its own error.
        if not (token.isascii() and token.isprintable()) or " " in token:
            raise ProviderError("The Hugging Face token has characters that do not belong. Enter it again.")
        return {"Authorization": f"Bearer {token}"}

    def _send(self, method: str, url: str, headers: dict[str, str]) -> _Response:
        request = urllib.request.Request(
            url, headers={"User-Agent": "lllmm", **headers}, method=method
        )
        try:
            try:
                with self._opener.open(request, timeout=self._timeout) as answer:
                    return _Response(url, answer.status, answer.headers, answer.read())
            except urllib.error.HTTPError as error:
                error.close()
                return _Response(url, error.code, error.headers, b"")
        except (OSError, http.client.HTTPException, ValueError) as error:
            log.warning(
                "Could not reach Hugging Face: %s %s: %s",
                method, urllib.parse.urlsplit(url).path, technical(error),
            )  # fmt: skip
            raise ProviderError(
                "Could not reach Hugging Face. Check the network connection; it will be tried again."
            ) from None

    def _request(self, method: str, url: str) -> _Response:
        """Follows redirects that stay on the endpoint. One that leaves it is returned as it is."""
        headers = self._auth()
        for _ in range(_MAX_REDIRECTS + 1):
            response = self._send(method, url, headers)
            if 200 <= response.status < 300:
                return response
            location = response.headers.get("Location")
            if not (300 <= response.status < 400 and location):
                log.warning(
                    "Hugging Face answered %d to %s %s. Code: %s",
                    response.status, method, urllib.parse.urlsplit(url).path,
                    response.headers.get("X-Error-Code", "none"),
                )  # fmt: skip
                raise _error(response.status, response.headers)
            try:
                target = urllib.parse.urljoin(url, location)
                same = _origin(target) == _origin(self._endpoint)
            except ValueError:
                raise ProviderError(_BAD_ANSWER) from None
            if not same:
                return response
            url = target
        raise ProviderError("Hugging Face redirected too many times. Try again later.")

    def _get_json(self, url: str) -> tuple[Any, Message]:
        response = self._request("GET", url)
        if response.status >= 300:
            raise ProviderError("Hugging Face redirected to another site, which is not followed.")
        try:
            return json.loads(response.body), response.headers
        except ValueError:
            raise ProviderError(_BAD_ANSWER) from None

    # Repos

    def get_repo(self, repo_id: str) -> RepoInfo:
        url = f"{self._endpoint}/api/models/{urllib.parse.quote(repo_id)}"
        try:
            data, _ = self._get_json(url)
        except FileGone:
            raise RepoNotFound(_NOT_FOUND) from None
        try:
            tags = cast("list[str]", data.get("tags") or [])
            bases = dict.fromkeys(t.rsplit(":", 1)[-1] for t in tags if t.startswith("base_model:"))
            info = RepoInfo(
                str(data["id"]), str(data["_id"]), str(data["sha"]), bool(data.get("gated")), tuple(bases)
            )
        except (AttributeError, KeyError, TypeError):
            raise ProviderError(_BAD_ANSWER) from None
        return info

    def list_files(self, repo_id: str, commit: str) -> list[RemoteFile]:
        url: str | None = (
            f"{self._endpoint}/api/models/{urllib.parse.quote(repo_id)}"
            f"/tree/{urllib.parse.quote(commit, safe='')}?recursive=true"
        )
        files: list[RemoteFile] = []
        seen: set[str] = set()
        while url is not None:
            if url in seen or len(seen) >= _MAX_PAGES:
                raise ProviderError(_BAD_ANSWER)
            seen.add(url)
            entries, headers = self._get_json(url)
            try:
                for entry in entries:
                    if entry["type"] != "file":
                        continue
                    lfs = entry.get("lfs")
                    digest = (
                        FileHash(HashAlgo.SHA256, _sha256(str(lfs["oid"])))
                        if lfs
                        else FileHash(HashAlgo.GIT_SHA1, str(entry["oid"]))
                    )
                    files.append(RemoteFile(str(entry["path"]), int(entry["size"]), digest))
            except (KeyError, TypeError, ValueError):
                raise ProviderError(_BAD_ANSWER) from None
            url = self._next_page(url, headers)
        return files

    def _next_page(self, url: str, headers: Message) -> str | None:
        found = re.search(r'<([^>]*)>\s*;\s*rel="next"', headers.get("Link", ""))
        if found is None:
            return None
        try:
            target = urllib.parse.urljoin(url, found[1])
            same = _origin(target) == _origin(self._endpoint)
        except ValueError:
            raise ProviderError(_BAD_ANSWER) from None
        # Stopping quietly would make the missing files look removed.
        if not same:
            raise ProviderError("The file list continues on another site, which is not followed.")
        return target

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        url = (
            f"{self._endpoint}/{urllib.parse.quote(repo_id)}/resolve/"
            f"{urllib.parse.quote(commit, safe='')}/{urllib.parse.quote(path)}"
        )
        response = self._request("HEAD", url)
        if response.status >= 300:
            # Another host: its address is signed, and it must not see the token.
            target = urllib.parse.urljoin(response.url, response.headers["Location"])
            if urllib.parse.urlsplit(target).scheme not in ("http", "https"):
                raise ProviderError(_BAD_ANSWER)
            return DownloadTarget(target)
        return DownloadTarget(response.url, self._auth())
