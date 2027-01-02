"""Smoke test of a built image: python3 tests/docker/smoke.py IMAGE

Needs only Docker and the standard library. Containers run without a network and are asked
over their own loopback, so the test does not depend on free ports or on the internet.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

GRACE_SECONDS = 30
"""The same as stop_grace_period in docker-compose.yml."""

REQUEST = """
import sys, urllib.request as u
method, path, body = sys.argv[1:]
request = u.Request('http://127.0.0.1:8484' + path, body.encode() or None,
                    {'Content-Type': 'application/json'}, method=method)
print(u.build_opener(u.ProxyHandler({})).open(request, timeout=5).read().decode())
"""

image = sys.argv[1]
prefix = f"lllmm-smoke-{uuid.uuid4().hex[:8]}"
containers: list[str] = []
volumes: list[str] = []


def docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120, check=False)
    if check and done.returncode != 0:
        raise AssertionError(f"docker {' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return (done.stdout + done.stderr).strip()


def volume() -> str:
    name = f"{prefix}-v{len(volumes)}"
    docker("volume", "create", name)
    volumes.append(name)
    return name


def in_volume(name: str, script: str) -> str:
    return docker("run", "--rm", "--network", "none", "-v", f"{name}:/config",
                  "--entrypoint", "sh", image, "-c", script)  # fmt: skip


def start(config: str, models: str, *options: str) -> str:
    name = f"{prefix}-c{len(containers)}"
    containers.append(name)
    docker("run", "-d", "--name", name, "--network", "none", "--health-interval", "2s",
           "--security-opt", "no-new-privileges:true",
           "-v", f"{config}:/config", "-v", models, *options, image)  # fmt: skip
    healthy(name)
    return name


def healthy(name: str) -> None:
    def check() -> bool:
        state = json.loads(docker("inspect", "--format", "{{json .State}}", name))
        if not state["Running"]:
            raise AssertionError(f"The container stopped:\n{docker('logs', name)}")
        return state["Health"]["Status"] == "healthy"

    wait(check, f"{name} to be healthy", lambda: docker("logs", name))


def wait(check: Callable[[], bool], what: str, details: Callable[[], str]) -> None:
    deadline = time.monotonic() + 60
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError(f"Timed out waiting for {what}.\n{details()}")
        time.sleep(0.2)


def api(name: str, method: str, path: str, body: Any = None) -> Any:
    text = "" if body is None else json.dumps(body)
    return json.loads(docker("exec", name, "python", "-c", REQUEST, method, path, text))


def identity(name: str) -> tuple[str, str, str]:
    """User IDs, group IDs and supplementary groups of the app process."""
    lines = docker("exec", name, "cat", "/proc/1/status").splitlines()
    fields = {key: " ".join(value.split()) for key, _, value in (line.partition(":") for line in lines)}
    return fields["Uid"], fields["Gid"], fields["Groups"]


def owners(name: str) -> dict[str, str]:
    lines = docker("exec", name, "find", "/config", "-maxdepth", "1", "-printf", "%f %U:%G\\n")
    return dict(line.split(" ", 1) for line in lines.splitlines())


def stop(name: str) -> None:
    began = time.monotonic()
    docker("stop", "--time", str(GRACE_SECONDS), name)
    took = time.monotonic() - began
    code = docker("inspect", "--format", "{{.State.ExitCode}}", name)
    assert code == "0", f"Exit code {code} after {took:.1f} s, wanted 0.\n{docker('logs', name)}"
    assert took < GRACE_SECONDS, f"Stopping took {took:.1f} s."


def snapshot(folder: Path) -> dict[str, tuple[int, int, int]]:
    paths = [folder, *sorted(folder.rglob("*"))]
    return {str(p): (p.stat().st_uid, p.stat().st_gid, p.stat().st_mode) for p in paths}


def default_ids_stop_and_restart(models: Path) -> None:
    config = volume()
    in_volume(config, "touch /config/not-ours")
    # A volume that root owns gives the default IDs.
    empty = start(volume(), f"{volume()}:/models")
    assert identity(empty) == ("1000 1000 1000 1000", "1000 1000 1000 1000", ""), identity(empty)
    assert "cannot write to /models" in docker("logs", empty)
    stop(empty)

    app = start(config, f"{models}:/models", "-e", "PUID=1000", "-e", "PGID=1000")
    found = owners(app)
    assert found["config"] == found["lllmm.db"] == "1000:1000", found
    assert found["not-ours"] == "0:0", f"A file that is not ours changed owner: {found}"
    environ = docker("exec", "-u", "1000:1000", app, "cat", "/proc/1/environ").split("\0")
    assert "HOME=/config" in environ, environ
    assert "cannot write" not in docker("logs", app)

    api(app, "PATCH", "/api/v1/settings", {"parallel_downloads": 5})
    stop(app)
    docker("start", app)
    healthy(app)
    assert api(app, "GET", "/api/v1/settings")["parallel_downloads"] == 5
    stop(app)


def serves_files_on_its_own_port(models: Path) -> None:
    app = start(volume(), f"{models}:/models", "-e", "PUID=1000", "-e", "PGID=1000")
    script = """
import urllib.error, urllib.request as u
try:
    u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:8485/api/models/a/b', timeout=5)
except urllib.error.HTTPError as error:
    print(error.code, error.headers['X-Error-Message'])
"""
    answer = docker("exec", app, "python", "-c", script)
    assert answer == "403 Serving files is turned off in LLLMM.", answer
    stop(app)


def help_is_in_the_image(models: Path) -> None:
    app = start(volume(), f"{models}:/models")
    script = """
import sys, urllib.request as u
for path in sys.argv[1:]:
    answer = u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:8484' + path, timeout=5)
    print(answer.status, answer.headers.get_content_type())
"""
    answer = docker("exec", app, "python", "-c", script, "/help", "/help/installation", "/help/images/setup.png")
    assert answer.splitlines() == ["200 text/html", "200 text/html", "200 image/png"], answer
    stop(app)


def ids_of_the_folder(_: Path) -> None:
    share = volume()
    in_volume(share, "touch /config/keep && chown 1026:100 /config && chmod 755 /config")
    for options, uid, gid in (
        ((), "1026", "100"),
        (("-e", "PUID=", "-e", "PGID="), "1026", "100"),
        (("-e", "PGID=2345"), "1026", "2345"),
        (("-e", "PUID=1234"), "1234", "1000"),
    ):
        app = start(volume(), f"{share}:/models", *options)
        assert identity(app) == (" ".join([uid] * 4), " ".join([gid] * 4), ""), (options, identity(app))
        assert ("cannot write" in docker("logs", app)) == (uid != "1026"), docker("logs", app)
        stop(app)


def chosen_ids(models: Path) -> None:
    config = volume()
    first = start(config, f"{models}:/models")
    stop(first)
    app = start(config, f"{models}:/models", "-e", "PUID=1234", "-e", "PGID=2345")
    assert identity(app) == ("1234 1234 1234 1234", "2345 2345 2345 2345", ""), identity(app)
    found = owners(app)
    assert {found["config"], found["lllmm.db"]} == {"1234:2345"}, found
    stop(app)


def unwritable_models(models: Path) -> None:
    # Once read-only, once without permission.
    for mount, ids in ((f"{models}:/models:ro", "1234"), (f"{models}:/models", "4321")):
        if mount.endswith("/models"):
            models.chmod(0o755)
        app = start(volume(), mount, "-e", f"PUID={ids}", "-e", f"PGID={ids}")
        log = docker("logs", app)
        stat = models.stat()
        assert "cannot write to /models" in log, log
        assert f"runs as user ID {ids}, group ID {ids}" in log, log
        assert f"belongs to user ID {stat.st_uid}, group ID {stat.st_gid}" in log, log
        api(app, "GET", "/api/v1/status")
        stop(app)
    models.chmod(0o777)


def root_and_other_users(models: Path) -> None:
    app = start(volume(), f"{models}:/models", "-e", "PUID=0")
    assert identity(app)[:2] == ("0 0 0 0", "0 0 0 0"), identity(app)
    assert "runs as root" in docker("logs", app)
    stop(app)

    config = volume()
    # Docker gives an empty volume the image's owner again, so the folder must hold a file.
    in_volume(config, "touch /config/not-ours && chown 5000:5001 /config")
    app = start(config, f"{models}:/models", "--user", "5000:5001")
    assert identity(app)[:2] == ("5000 5000 5000 5000", "5001 5001 5001 5001"), identity(app)
    stop(app)


def bad_input_and_time_zone() -> None:
    for name, value in (("PUID", "me"), ("PGID", "-1"), ("PUID", "4294967295")):
        log = docker("run", "--rm", "--network", "none", "-e", f"{name}={value}", image, "true", check=False)
        assert f"{name} must be a number" in log, log
    zone = docker("run", "--rm", "--network", "none", "-e", "TZ=Asia/Tokyo", image,
                  "python", "-c", "import time; print(time.timezone)")  # fmt: skip
    assert "-32400" in zone.splitlines(), zone


def main() -> None:
    with tempfile.TemporaryDirectory() as temp:
        models = Path(temp) / "models"
        (models / "sub").mkdir(parents=True)
        (models / "sub/weights.gguf").write_bytes(b"x")
        (models / "sub/weights.gguf").chmod(0o640)
        models.chmod(0o777)
        before = snapshot(models)
        try:
            for step in (
                default_ids_stop_and_restart, serves_files_on_its_own_port, help_is_in_the_image, ids_of_the_folder,
                chosen_ids, unwritable_models, root_and_other_users,
            ):  # fmt: skip
                step(models)
                assert snapshot(models) == before, f"The model folder changed during {step.__name__}."
                print(f"ok  {step.__name__}")
            bad_input_and_time_zone()
            print("ok  bad_input_and_time_zone")
        finally:
            if containers:
                docker("rm", "--force", *containers, check=False)
            if volumes:
                docker("volume", "rm", "--force", *volumes, check=False)


if __name__ == "__main__":
    os.umask(0o022)
    main()
