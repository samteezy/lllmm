"""Starts the app: reads the environment, builds the parts, serves until told to stop."""

from __future__ import annotations

import logging
import os
import platform
import signal
import socket
import threading
import time
from types import FrameType

from waitress import wasyncore
from waitress.server import create_server

from lllmm import __version__, logs
from lllmm.api.security import MAX_BODY
from lllmm.config import Config
from lllmm.container import Container, build
from lllmm.share.app import create_share_app
from lllmm.web.app import create_app

log = logging.getLogger("lllmm")

THREADS = 8
SHARE_THREADS = 4
"""Enough for many clients: files are sent without keeping a thread busy."""


def _stop(signum: int, frame: FrameType | None) -> None:
    # waitress catches this, finishes the requests in hand and returns from run().
    raise SystemExit(0)


class ShareServer:
    """The file server for other machines. Without its port, the rest of the app still works."""

    def __init__(self, container: Container) -> None:
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        port = container.config.share_port
        # Its own map: this server runs its loop in its own thread.
        self._map: dict[int, socket.socket] = {}
        try:
            self._server = create_server(
                create_share_app(container.db, container.storage, container.sharing),
                map=self._map,
                host="0.0.0.0",
                port=port,
                threads=SHARE_THREADS,
                ident=None,
                max_request_body_size=0x10000,
            )
        except OSError as error:
            log.error("Cannot serve files to other machines: port %d: %s", port, error.strerror)
            container.sharing.problem = (
                f"Port {port} could not be opened, so no files are served. "
                "Another program may be using it. Set LLLMM_SHARE_PORT to another port."
            )
            return
        self._thread = threading.Thread(target=self._run, name="share", daemon=True)

    def start(self) -> None:
        if self._thread is not None:
            self._thread.start()

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                wasyncore.loop(timeout=0.5, map=self._map, count=1)
            except Exception:
                log.exception("The file server had a problem")
                self._stopping.wait(1)
        self._server.task_dispatcher.shutdown()
        self._server.close()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10)


def main() -> None:
    logs.configure()
    config = Config.from_env()
    log.info(
        "LLLMM %s on Python %s, as user ID %d, group ID %d. Time zone: %s",
        __version__, platform.python_version(), os.getuid(), os.getgid(), time.strftime("%Z"),
    )  # fmt: skip
    log.info(
        "Config: %s. Models: %s. Password: %s. Token from the environment: %s. Extra host names: %s",
        config.config_dir, config.share, "on" if config.password else "off",
        "yes" if config.hf_token else "no", ", ".join(config.hosts) or "none",
    )  # fmt: skip
    config.config_dir.mkdir(parents=True, exist_ok=True)
    container = build(config)
    server = create_server(
        create_app(container),
        host="0.0.0.0",
        port=config.port,
        threads=THREADS,
        ident=None,
        # Above the app's own limit, so that the app can answer in its own error format.
        max_request_body_size=2 * MAX_BODY,
    )
    share = ShareServer(container)
    signals = (signal.SIGTERM, signal.SIGINT)
    for number in signals:
        signal.signal(number, _stop)
    try:
        container.start()
        share.start()
        log.info("Listening on port %d", config.port)
        server.run()
    finally:
        # A second signal must not cut the clean stop short.
        for number in signals:
            signal.signal(number, signal.SIG_IGN)
        server.close()
        log.info("Stopping")
        share.stop()
        container.stop()
        log.info("Stopped")


if __name__ == "__main__":
    main()
