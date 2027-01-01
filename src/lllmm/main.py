"""Starts the app: reads the environment, builds the parts, serves until told to stop."""

from __future__ import annotations

import logging
import os
import platform
import signal
import time
from types import FrameType

from waitress.server import create_server

from lllmm import __version__, logs
from lllmm.api.security import MAX_BODY
from lllmm.config import Config
from lllmm.container import build
from lllmm.web.app import create_app

log = logging.getLogger("lllmm")

THREADS = 8


def _stop(signum: int, frame: FrameType | None) -> None:
    # waitress catches this, finishes the requests in hand and returns from run().
    raise SystemExit(0)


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
    signals = (signal.SIGTERM, signal.SIGINT)
    for number in signals:
        signal.signal(number, _stop)
    try:
        container.start()
        log.info("Listening on port %d", config.port)
        server.run()
    finally:
        # A second signal must not cut the clean stop short.
        for number in signals:
            signal.signal(number, signal.SIG_IGN)
        server.close()
        log.info("Stopping")
        container.stop()
        log.info("Stopped")


if __name__ == "__main__":
    main()
