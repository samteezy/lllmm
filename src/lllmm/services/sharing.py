"""Who may download the mirrored files from this machine: on or off, allowed addresses and the keys."""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import socket
import struct
import threading
from pathlib import Path
from typing import Any

from lllmm import dto
from lllmm.db import Database, now
from lllmm.domain import ActivityKind, Conflict, InvalidInput, NotFound
from lllmm.services.activity import record

ENABLED = "sharing_enabled"
ALLOWED = "sharing_allowed"
MAX_KEYS = 50
ROUTES = Path("/proc/net/route")
_WIDE = {4: 16, 6: 48}
"""Shorter prefixes than these hold more addresses than a home or office network."""

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def _hash(key: str) -> str:
    # WSGI hands header bytes over as Latin-1.
    return hashlib.sha256(key.encode("latin-1", "replace")).hexdigest()


def _network(text: str) -> Network:
    try:
        return ipaddress.ip_network(text.strip(), strict=False)
    except ValueError:
        raise InvalidInput(
            f"{text.strip()[:64]!r} is not an IP address or subnet. "
            "Write it like 192.168.1.20 or 192.168.1.0/24."
        ) from None


def _text(network: Network) -> str:
    return str(network.network_address if network.num_addresses == 1 else network)


def _warning(network: Network) -> str | None:
    if network.prefixlen == 0:
        return f"{network} is every address there is. Anyone who can reach the port can try to connect."
    if network.network_address.is_global or network.broadcast_address.is_global:
        return f"{_text(network)} is on the public internet, not on your network."
    if network.prefixlen < _WIDE[network.version]:
        return f"{network} is a very wide range: {network.num_addresses:,} addresses."
    return None


def gateway(routes: Path = ROUTES) -> str | None:
    """The address of the default gateway. In a container with Docker's default network, that is
    Docker itself, and some hosts make every client appear to come from there."""
    try:
        lines = routes.read_text().splitlines()[1:]
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) > 2 and fields[1] == "00000000" and fields[2] != "00000000":
            return socket.inet_ntoa(struct.pack("=L", int(fields[2], 16)))
    return None


class Sharing:
    def __init__(self, db: Database, port: int) -> None:
        self._db = db
        self._port = port
        self._lock = threading.Lock()
        self._refused: dto.RefusedClient | None = None
        self.problem: str | None = None
        """Why the port is not open, if it is not. Set by whoever starts the server."""

    def get(self) -> dto.Sharing:
        allowed = self._allowed()
        warnings = [w for w in map(_warning, map(_network, allowed)) if w is not None]
        if self.problem is not None:
            warnings.insert(0, self.problem)
        with self._lock:
            refused = self._refused
        return {
            "enabled": self.enabled,
            "allowed": allowed,
            "keys": [
                {"id": r["id"], "name": r["name"], "created_at": r["created_at"]}
                for r in self._db.all("SELECT * FROM share_keys ORDER BY name")
            ],
            "port": self._port,
            "gateway": gateway(),
            "last_refused": refused,
            "warnings": warnings,
        }

    def update(self, patch: dto.SharingPatch) -> dto.Sharing:
        new: dict[str, Any] = {}
        if "allowed" in patch:
            new[ALLOWED] = list(dict.fromkeys(_text(_network(a)) for a in patch["allowed"]))
        if "enabled" in patch:
            new[ENABLED] = patch["enabled"]
        with self._db.tx():
            if new.get(ENABLED, self.enabled):
                if not new.get(ALLOWED, self._allowed()):
                    raise InvalidInput("Allow at least one IP address or subnet, or turn serving off.")
                # While it is on, the last key may go: that must never be refused.
                if not self.enabled and not self._db.scalar("SELECT count(*) FROM share_keys"):
                    raise InvalidInput("Create a key first.")
            before = {ALLOWED: self._allowed(), ENABLED: self.enabled}
            changed = {k: v for k, v in new.items() if v != before[k]}
            for key, value in changed.items():
                self._db.set_setting(key, value)
            if ALLOWED in changed:
                self._note(f"Addresses that may download files: {', '.join(changed[ALLOWED]) or 'none'}.")
            if ENABLED in changed:
                self._note(f"Serving files to other machines: {'on' if changed[ENABLED] else 'off'}.")
        return self.get()

    def add_key(self, name: str) -> dto.NewShareKey:
        """One for each machine, so that one can be taken back alone. Only shown this once."""
        name = name.strip()
        if not name or not name.isprintable():
            raise InvalidInput("Give the key a name, such as the machine that will use it.")
        # Shaped like a Hugging Face token: llama.cpp does not send anything else.
        key = "hf_lllmm" + secrets.token_hex(24)
        with self._db.tx():
            if self._db.one("SELECT 1 FROM share_keys WHERE name = ?", (name,)) is not None:
                raise Conflict("There already is a key with this name.")
            if self._db.scalar("SELECT count(*) FROM share_keys") >= MAX_KEYS:
                raise Conflict(f"There can be {MAX_KEYS} keys. Delete one first.")
            created = now()
            key_id = self._db.insert(
                "INSERT INTO share_keys (name, hash, created_at) VALUES (?, ?, ?)",
                (name, _hash(key), created),
            )
            self._note(f"Created the key {name} for downloading files.")
        return {"id": key_id, "name": name, "created_at": created, "key": key}

    def remove_key(self, key_id: int) -> None:
        """It stops working at once."""
        with self._db.tx():
            name = self._db.scalar("SELECT name FROM share_keys WHERE id = ?", (key_id,))
            if name is None:
                raise NotFound("No such key.")
            self._db.execute("DELETE FROM share_keys WHERE id = ?", (key_id,))
            self._note(f"Deleted the key {name} for downloading files.")

    def _note(self, message: str) -> None:
        record(self._db, ActivityKind.SETTINGS, message)

    def _allowed(self) -> list[str]:
        return self._db.get_setting(ALLOWED) or []

    # Asked for every request to the file server

    @property
    def enabled(self) -> bool:
        return bool(self._db.get_setting(ENABLED))

    def admits(self, address: str) -> bool:
        """Whether this client's address is on the list. Remembers the last one that was not."""
        try:
            client = ipaddress.ip_address(address)
        except ValueError:
            return False
        if isinstance(client, ipaddress.IPv6Address) and client.ipv4_mapped is not None:
            client = client.ipv4_mapped
        if any(client in _network(a) for a in self._allowed()):
            return True
        with self._lock:
            self._refused = {"address": str(client), "at": now()}
        return False

    def unlocks(self, key: str) -> bool:
        # Looked up by hash, so the time it takes says nothing about the key.
        return self._db.one("SELECT 1 FROM share_keys WHERE hash = ?", (_hash(key),)) is not None
