"""Settings that come from the environment and need a restart to change."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Config:
    config_dir: Path
    """Holds the database."""
    share: Path
    """The mounted share. The mirror folder is this or a folder below it."""
    port: int = 8484
    share_port: int = 8485
    """Where other machines download the mirrored files, if that is turned on."""
    password: str | None = field(default=None, repr=False)
    hosts: tuple[str, ...] = ()
    """Extra host names the app answers to, besides IP addresses and local names."""
    hf_token: str | None = field(default=None, repr=False)
    hf_endpoint: str = "https://huggingface.co"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env
        return cls(
            config_dir=Path(env.get("LLLMM_CONFIG_DIR", "/config")),
            share=Path(env.get("LLLMM_MODELS_DIR", "/models")),
            port=int(env.get("LLLMM_PORT", "8484")),
            share_port=int(env.get("LLLMM_SHARE_PORT", "8485")),
            password=env.get("LLLMM_PASSWORD") or None,
            hosts=tuple(h.strip().lower() for h in env.get("LLLMM_HOSTS", "").split(",") if h.strip()),
            hf_token=env.get("HF_TOKEN", "").strip() or None,
            hf_endpoint=env.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/"),
        )
