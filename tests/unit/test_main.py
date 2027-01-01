"""Starting and stopping the real thing."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from lllmm import main
from tests.support.waiting import eventually


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def answers(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/status", timeout=5) as response:
            return "version" in json.load(response)
    except OSError:
        return False


def environment(tmp_path: Path, port: int) -> dict[str, str]:
    (tmp_path / "share").mkdir()
    return {
        # Not there yet: it must be created.
        "LLLMM_CONFIG_DIR": str(tmp_path / "config/new"),
        "LLLMM_MODELS_DIR": str(tmp_path / "share"),
        "LLLMM_PORT": str(port),
    }


@pytest.fixture
def signals() -> Iterator[None]:
    saved = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_serves_until_signalled_and_then_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signals: None, number: signal.Signals
) -> None:
    port = free_port()
    for key, value in environment(tmp_path, port).items():
        monkeypatch.setenv(key, value)
    seen: list[bool] = []

    def client() -> None:
        eventually(lambda: answers(port), what="the server answers")
        seen.append(True)
        os.kill(os.getpid(), number)

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    main.main()
    thread.join(timeout=10)
    assert seen == [True]
    assert (tmp_path / "config/new/lllmm.db").is_file()
    assert not answers(port)
    # The workers are gone.
    assert not [t for t in threading.enumerate() if t.name.startswith("jobs-")]


def test_the_process_exits_with_success_on_sigterm(tmp_path: Path) -> None:
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "lllmm.main"],
        env={**os.environ, **environment(tmp_path, port)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        eventually(lambda: answers(port) or process.poll() is not None)
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=20)
    finally:
        process.kill()
    assert process.returncode == 0, output
    assert "Stopping" in output and "Traceback" not in output
