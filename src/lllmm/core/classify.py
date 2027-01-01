"""Recognises what each file in a repo is. Thin version."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from lllmm.domain import Category, ClassifiedFile, ModelKind, RemoteFile

_QUANT = re.compile(r"(?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)", re.I)


def classify(
    files: Sequence[RemoteFile], overrides: dict[str, Category] | None = None
) -> list[ClassifiedFile]:
    result: list[ClassifiedFile] = []
    for file in files:
        name = file.path.rsplit("/", 1)[-1]
        quant = None
        if name.endswith(".gguf"):
            found = _QUANT.findall(name)
            quant = found[-1].upper() if found else None
            category = Category.MMPROJ if name.startswith("mmproj") else Category.WEIGHTS
        elif name.endswith(".safetensors"):
            category = Category.WEIGHTS
        else:
            category = Category.SMALL if file.size < 64_000_000 else Category.OTHER
        item = ClassifiedFile(file, category, quant, f"{category}:{quant or ''}")
        if overrides and file.path in overrides:
            item = replace(item, category=overrides[file.path])
        result.append(item)
    return result


def kind(files: Sequence[ClassifiedFile]) -> ModelKind:
    paths = [f.file.path for f in files]
    if any(p.endswith(".gguf") for p in paths):
        return ModelKind.GGUF
    return ModelKind.SAFETENSORS if any(p.endswith(".safetensors") for p in paths) else ModelKind.OTHER


def missing_parts(files: Sequence[ClassifiedFile]) -> dict[str, list[int]]:
    return {}
