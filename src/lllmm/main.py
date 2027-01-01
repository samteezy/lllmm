"""Starts the app: reads the environment, builds the parts, serves until told to stop."""

from __future__ import annotations

import logging
import signal
from types import FrameType

from waitress.server import create_server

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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = Config.from_env()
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


if __name__ == "__main__":
    main()
