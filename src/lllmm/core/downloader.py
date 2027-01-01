"""Fetches one file to its part path: resumes, checks size and hash, and stops when asked.

One call is one attempt. The queue decides about retries.

http.client is used rather than urllib so that a cancelled download can break a blocked read, and
so that headers with a token are never sent on to another host by a redirect.
"""

from __future__ import annotations

import base64
import errno
import http.client
import os
import re
import socket
import ssl
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from lllmm import __version__
from lllmm.core.speed import SpeedLimit
from lllmm.core.storage import CHUNK, new_digest, sync_folder
from lllmm.domain import (
    DownloadTarget,
    FileGone,
    FileHash,
    InvalidInput,
    ProviderError,
    RateLimited,
    RepoGated,
)
from lllmm.interfaces import Cancelled

_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_WATCH_SECONDS = 0.1


class DownloadFailed(ProviderError):
    """This attempt failed. Another one may work."""

    code = "download_failed"


class _Watch:
    """Breaks the connection when the download is cancelled, even while a read is blocked."""

    def __init__(self, cancelled: Cancelled) -> None:
        self._cancelled = cancelled
        self._socket: socket.socket | None = None
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="download-watch", daemon=True)

    def __enter__(self) -> _Watch:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        self._thread.join()

    def use(self, sock: socket.socket) -> None:
        with self._lock:
            self._socket = sock
        self.check()

    def check(self) -> None:
        if self._cancelled():
            raise InterruptedError

    def _run(self) -> None:
        while not self._done.wait(_WATCH_SECONDS):
            if self._cancelled():
                with self._lock:
                    if self._socket is not None:
                        try:
                            # The plain socket call: the TLS one also changes the reader's state.
                            socket.socket.shutdown(self._socket, socket.SHUT_RDWR)
                        except OSError:
                            pass
                        self._socket = None


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


class Downloader:
    def __init__(
        self,
        *,
        connect_timeout: float = 15,
        stall_timeout: float = 60,
        limit: SpeedLimit | None = None,
    ) -> None:
        self._connect_timeout = connect_timeout
        self._stall_timeout = stall_timeout
        self._limit = limit or SpeedLimit(lambda: None)

    def fetch(
        self,
        resolve: Callable[[], DownloadTarget],
        part: Path,
        size: int,
        expected: FileHash,
        cancelled: Cancelled,
        progress: Callable[[int], None],
    ) -> None:
        """Leave the complete, verified file at part. progress gets the bytes on disk so far.

        Raises InterruptedError when cancelled, keeping the partial file, and a ProviderError
        when the attempt failed. A file that does not match its hash is deleted.
        """
        try:
            self._fetch(resolve, part, size, expected, cancelled, progress)
        except (InterruptedError, ProviderError, InvalidInput):
            raise
        except OSError as error:
            if error.errno in (errno.ENOSPC, errno.EDQUOT):
                raise DownloadFailed("The disk is full. Free some space.") from error
            reason = error.strerror or "unknown error"
            raise DownloadFailed(f"Could not write the file: {reason}.") from error

    def _fetch(
        self,
        resolve: Callable[[], DownloadTarget],
        part: Path,
        size: int,
        expected: FileHash,
        cancelled: Cancelled,
        progress: Callable[[int], None],
    ) -> None:
        part.parent.mkdir(parents=True, exist_ok=True)
        # Appending, never truncating on open: what is there is the resume point.
        with os.fdopen(os.open(part, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666), "r+b") as file:
            have = os.fstat(file.fileno()).st_size
            if have > size:
                file.truncate(0)
                have = 0
            digest = new_digest(expected.algo, size)
            left = have
            while left:
                if cancelled():
                    raise InterruptedError
                chunk = file.read(min(CHUNK, left))
                if not chunk:
                    raise DownloadFailed("The partial file changed while it was read.")
                digest.update(chunk)
                left -= len(chunk)
            file.seek(have)
            progress(have)
            if have < size:
                with _Watch(cancelled) as watch:
                    try:
                        connection, response = self._open(resolve(), have, watch)
                        try:
                            if response.status == 200 and have:
                                # The server ignored the range and is sending everything.
                                file.seek(0)
                                file.truncate(0)
                                have = 0
                                digest = new_digest(expected.algo, size)
                                progress(0)
                            self._check_length(response, have, size, part)
                            while chunk := self._read(response, watch, cancelled):
                                if have + len(chunk) > size:
                                    part.unlink(missing_ok=True)
                                    raise DownloadFailed("The server sent more data than the file holds.")
                                file.write(chunk)
                                file.flush()
                                digest.update(chunk)
                                have += len(chunk)
                                progress(have)
                        finally:
                            connection.close()
                    except DownloadFailed as error:
                        if error.code == "bad_range":
                            part.unlink(missing_ok=True)
                        raise
                    except (http.client.HTTPException, OSError) as error:
                        watch.check()
                        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
                            raise
                        if isinstance(error, TimeoutError):
                            raise DownloadFailed("The download stopped: no data from the server.") from error
                        raise DownloadFailed("The connection to the server failed.") from error
                    watch.check()
            if have < size:
                raise DownloadFailed("The connection closed before the file was complete.")
            if digest.hexdigest() != expected.value.lower():
                part.unlink(missing_ok=True)
                raise DownloadFailed("The download did not match its checksum.", code="hash_mismatch")
            os.fsync(file.fileno())
        sync_folder(part.parent)

    def _read(self, response: http.client.HTTPResponse, watch: _Watch, cancelled: Cancelled) -> bytes:
        chunk = response.read1(self._limit.wait(cancelled))
        self._limit.spent(len(chunk))
        # A broken connection looks like the end of the file, and must not be written after.
        watch.check()
        return chunk

    @staticmethod
    def _check_length(response: http.client.HTTPResponse, have: int, size: int, part: Path) -> None:
        if response.status == 206:
            found = re.fullmatch(r"bytes (\d+)-\d+/(\d+|\*)", response.headers.get("Content-Range", ""))
            if not found or int(found[1]) != have or found[2] not in ("*", str(size)):
                part.unlink(missing_ok=True)
                raise DownloadFailed("The server sent a different part of the file than was asked for.")
        elif response.length is not None and response.length != size:
            part.unlink(missing_ok=True)
            raise DownloadFailed("The file on the server does not have the expected size.")

    def _open(
        self, target: DownloadTarget, have: int, watch: _Watch
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        url, headers = target.url, dict(target.headers)
        for _ in range(_MAX_REDIRECTS + 1):
            watch.check()
            sent = {"User-Agent": f"lllmm/{__version__}", "Accept-Encoding": "identity", **headers}
            if have:
                sent["Range"] = f"bytes={have}-"
            connection, path = self._connect(url)
            try:
                connection.connect()
                sock: socket.socket = connection.sock
                sock.settimeout(self._stall_timeout)
                watch.use(sock)
                connection.request("GET", path, headers=sent)
                response = connection.getresponse()
                if response.status in (200, 206) and (response.status == 200 or have):
                    return connection, response
                location = response.headers.get("Location")
                if response.status not in _REDIRECTS or not location:
                    raise self._refusal(response)
            except BaseException:
                connection.close()
                raise
            connection.close()
            new = urllib.parse.urljoin(url, location)
            if _origin(new) != _origin(url):
                # They may hold a token meant only for the first host.
                headers = {}
            url = new
        raise DownloadFailed("The server redirected too many times.")

    def _connect(self, url: str) -> tuple[http.client.HTTPConnection, str]:
        scheme, host, port = _origin(url)
        if scheme not in ("http", "https") or not host or port is None:
            raise DownloadFailed("The download address is not a web address.")
        parts = urllib.parse.urlsplit(url)
        path = urllib.parse.urlunsplit(("", "", parts.path or "/", parts.query, ""))
        proxy = urllib.request.getproxies().get(scheme)
        if host in _LOOPBACK or urllib.request.proxy_bypass(host):
            proxy = None
        address, number = host, port
        tunnel: dict[str, str] = {}
        if proxy:
            through = urllib.parse.urlsplit(proxy if "//" in proxy else f"//{proxy}")
            if not through.hostname:
                raise DownloadFailed("The proxy setting is not a valid address.")
            address, number = through.hostname, through.port or 80
            if through.username:
                login = f"{through.username}:{through.password or ''}"
                tunnel["Proxy-Authorization"] = "Basic " + base64.b64encode(login.encode()).decode()
        if scheme == "https":
            secure = http.client.HTTPSConnection(
                address, number, timeout=self._connect_timeout, context=ssl.create_default_context()
            )
            if proxy:
                secure.set_tunnel(host, port, headers=tunnel)
            return secure, path
        return http.client.HTTPConnection(address, number, timeout=self._connect_timeout), url if proxy else path

    @staticmethod
    def _refusal(response: http.client.HTTPResponse) -> ProviderError:
        status = response.status
        code = response.headers.get("X-Error-Code")
        if code == "GatedRepo":
            return RepoGated("Gated: needs a Hugging Face token from an account that has accepted the terms.")
        if code in ("EntryNotFound", "RevisionNotFound"):
            return FileGone("The file is not there any more.")
        if status == 429:
            wait = re.search(r"\bt=(\d+)", response.headers.get("ratelimit", ""))
            text = response.headers.get("Retry-After", "")
            seconds = float(wait[1]) if wait else float(text) if text.isdigit() else 60.0
            return RateLimited("The server asked to slow down.", retry_after=seconds)
        if status == 416:
            return DownloadFailed("The server could not continue the partial file.", code="bad_range")
        return DownloadFailed(f"The server answered with error {status}.")
