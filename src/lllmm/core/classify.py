"""Recognises what each file in a repo is, from the listing alone (names, folders, sizes)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice

from lllmm.domain import Category, ClassifiedFile, ModelKind, RemoteFile

_SMALL_LIMIT = 100_000_000
"""Text files above this size are not taken for granted. The largest tokenizers are about 35 MB."""

_QUANT = re.compile(
    r"(?<![A-Za-z0-9])(?:UD[-_])?"
    r"(?:(?:I|T)?Q\d+(?:_(?:XXXS|XXS|XS|XL|NL|K|S|M|L|0|1|4|8)(?![A-Za-z0-9]))*"
    r"|MXFP\d+(?:_MOE)?|NVFP\d+|BF16|FP16|FP32|FP8|F16|F32)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_GGUF = re.compile(r"\.gguf(?:|\.part\d+of\d+|-split-[a-z])$", re.IGNORECASE)
_NUMBERED = re.compile(
    r"^(?P<stem>.*?)-(?P<index>\d{3,6})-of-(?P<count>\d{3,6})\.(?P<ext>gguf|safetensors|bin|pth)$", re.I
)
_PART_OF = re.compile(r"^(?P<stem>.*?)\.gguf\.part(?P<index>\d{1,6})of(?P<count>\d{1,6})$", re.I)
_SPLIT_LETTER = re.compile(r"^(?P<stem>.*?)\.gguf-split-(?P<letter>[a-z])$", re.I)

_MMPROJ = re.compile(r"(?:^|[-_.])mmproj(?:[-_.]|$)", re.I)
_LORA_NAME = re.compile(r"(?<![A-Za-z])(?:lora|adapter)s?(?![a-z])", re.I)
_DRAFT_PREFIXES = ("mtp-", "dflash-", "dspark-", "eagle3-")
_DRAFT_FOLDERS = frozenset({"mtp", "dflash", "dspark", "eagle3"})
_LORA_FOLDERS = frozenset({"lora", "loras", "adapter", "adapters"})
_TABLE_FOLDERS = frozenset({"ngram", "engram"})
"""Lookup tables split off a model. They are named like quants but cannot be used alone."""
_TABLE_SUFFIX = ".gguf_file"
"""Given to tables so that tools do not take them for models."""
_TABLE_NAME = re.compile(r"(?:^|[-_.])(?:en|n)gram(?:[-_.]|$)", re.I)

_ADAPTER_WEIGHTS = re.compile(r"^(?:adapter_model|adapters)(?:[-.].*)?\.(?:safetensors|bin)$", re.I)
_MODEL_WEIGHTS = re.compile(r"^(?:pytorch_model|diffusion_pytorch_model|model|consolidated)[-._]", re.I)
_TRAINING_FILE = re.compile(
    r"^(?:(?:optimizer|scheduler|scaler|rng_state)[-_\d]*\.(?:pt|pth|bin|safetensors)"
    r"|training_args\.bin|trainer_state\.json)$",
    re.I,
)
_TRAINING_FOLDER = re.compile(r"^(?:checkpoint-.*|global_step.*|runs)$", re.I)

_SMALL_SUFFIXES = (".md", ".txt", ".json", ".jinja", ".yaml", ".yml", ".py", ".model", ".tiktoken")
_SMALL_NAMES = frozenset({".gitattributes", "params", "template", "system", "modelfile"})
_SMALL_WORDS = ("license", "licence", "notice", "readme", "use_policy", "usage_policy", "tokenizer")


@dataclass(frozen=True, slots=True)
class _Name:
    folders: tuple[str, ...]
    name: str
    stem: str
    """Name without extension and part number."""
    gguf: bool
    part_index: int | None
    part_count: int | None
    lettered: bool

    @property
    def folder(self) -> str:
        return "/".join(self.folders)

    def in_folder(self, names: frozenset[str]) -> bool:
        return any(folder.lower() in names for folder in self.folders)


def _parse(path: str) -> _Name:
    *folders, name = path.split("/")
    gguf = _GGUF.search(name) is not None
    index: int | None = None
    count: int | None = None
    lettered = False
    if (found := _NUMBERED.match(name)) or (found := _PART_OF.match(name)):
        stem = found["stem"]
        index, count = int(found["index"]), int(found["count"])
    elif found := _SPLIT_LETTER.match(name):
        stem = found["stem"]
        index = ord(found["letter"].lower()) - ord("a") + 1
        lettered = True
    else:
        stem = name[:-5] if gguf else name.rsplit(".", 1)[0]
    return _Name(tuple(folders), name, stem, gguf, index, count, lettered)


def _strip_quant(text: str) -> tuple[str | None, str]:
    """(quant label, the text without it). The last label in a name is the one that counts."""
    matches = list(_QUANT.finditer(text))
    if not matches:
        return None, text
    last = matches[-1]
    label = last.group().upper()
    if label.startswith("UD_"):
        label = "UD-" + label[3:]
    rest = text[: last.start()] + text[last.end() :]
    return label, re.sub(r"([-_.])[-_.]+", r"\1", rest).strip("-_.")


def _quant_and_variant(n: _Name) -> tuple[str | None, str]:
    quant, base = _strip_quant(n.stem)
    kept: list[str] = []
    folder_quant: str | None = None
    for folder in n.folders:
        label, rest = _strip_quant(folder)
        if label is not None:
            folder_quant = label
            # "Q8_0/" or "Model-Q8_0/" says nothing about which model this is.
            if not rest or base.startswith(rest):
                continue
        elif folder.lower() in _DRAFT_FOLDERS | _TABLE_FOLDERS:
            continue
        kept.append(rest)
    return quant or folder_quant, "/".join([*kept, base])


def _is_small(name: str, size: int) -> bool:
    lower = name.lower()
    if size >= _SMALL_LIMIT:
        return False
    return (
        lower in _SMALL_NAMES
        or lower.endswith(_SMALL_SUFFIXES)
        or any(word in lower for word in _SMALL_WORDS)
    )


def _category(n: _Name, size: int, adapter_folders: set[str], model_folders: set[str]) -> Category:
    lower = n.name.lower()
    if any(_TRAINING_FOLDER.match(f) for f in n.folders) or _TRAINING_FILE.match(n.name):
        return Category.OTHER
    if n.gguf:
        quant, _ = _strip_quant(n.stem)
        if "imatrix" in lower and (quant is None or n.stem.lower().endswith("imatrix")):
            return Category.IMATRIX
        if n.in_folder(_TABLE_FOLDERS):
            return Category.ENGRAM
        if _MMPROJ.search(n.stem):
            return Category.MMPROJ
        if lower.startswith(_DRAFT_PREFIXES) or n.in_folder(_DRAFT_FOLDERS):
            return Category.DRAFT
        if _LORA_NAME.search(n.stem) or n.in_folder(_LORA_FOLDERS):
            return Category.LORA
        return Category.WEIGHTS
    if "imatrix" in lower and lower.endswith((".dat", ".imatrix", ".gguf_file", ".bin")):
        return Category.IMATRIX
    if lower.endswith(_TABLE_SUFFIX) and (n.in_folder(_TABLE_FOLDERS) or _TABLE_NAME.search(n.stem)):
        return Category.ENGRAM
    if lower.endswith((".safetensors", ".bin", ".pth", ".pt")):
        if _ADAPTER_WEIGHTS.match(n.name):
            return Category.LORA
        if _MODEL_WEIGHTS.match(n.name):
            return Category.WEIGHTS
        if not lower.endswith(".safetensors"):
            return Category.OTHER
        if _LORA_NAME.search(n.stem) and n.part_index is None:
            return Category.LORA
        if n.folder in adapter_folders and n.folder not in model_folders:
            return Category.LORA
        return Category.WEIGHTS
    if lower == "adapter_config.json" and n.folder in adapter_folders:
        return Category.LORA
    return Category.SMALL if _is_small(n.name, size) else Category.OTHER


def _family(name: str) -> str:
    """Which set of full weights a file belongs to. Each set in a folder is swapped as one."""
    lower = name.lower()
    if lower.startswith("consolidated"):
        return "consolidated"
    return "safetensors" if ".safetensors" in lower else "bin"


def _has_variants(n: _Name, category: Category) -> bool:
    """Whether the name says which quant of what this is."""
    return category is Category.ENGRAM or (
        n.gguf and category in (Category.WEIGHTS, Category.MMPROJ, Category.DRAFT)
    )


def _unit_key(path: str, n: _Name, category: Category, families: dict[str, set[str]]) -> str:
    # Nothing here may depend on the number of parts: a new version can split differently.
    match category:
        case _ if _has_variants(n, category):
            quant, variant = _quant_and_variant(n)
            return f"{category}:{variant}:{quant or ''}"
        case Category.WEIGHTS:
            return f"{_family(n.name)}:{n.folder}"
        case Category.LORA:
            if _ADAPTER_WEIGHTS.match(n.name) or n.name.lower() == "adapter_config.json":
                return f"adapter:{n.folder}"
            quant, variant = _quant_and_variant(n)
            return f"lora:{variant}:{quant or ''}"
        case Category.SMALL:
            here = families.get(n.folder, set[str]())
            lower = n.name.lower()
            if lower.endswith(".index.json") and _family(n.name) in here:
                return f"{_family(n.name)}:{n.folder}"
            if lower == "config.json":
                for family in ("safetensors", "bin", "consolidated"):
                    if family in here:
                        return f"{family}:{n.folder}"
            return "small"
        case _:
            return f"{category}:{path}"


def _separate_copies(items: list[ClassifiedFile], names: list[_Name]) -> dict[int, str]:
    """A repo may hold the same GGUF twice, say at the root and in a folder. Each copy is its own
    unit. The one nearest the root keeps the plain key, so that it stays put if the other goes."""
    sets: defaultdict[str, defaultdict[tuple[int, str, bool], list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, (item, n) in enumerate(zip(items, names, strict=True)):
        if _has_variants(n, item.category):
            sets[item.unit_key][(len(n.folders), n.folder, item.part_count is not None)].append(i)
    renamed: dict[int, str] = {}
    for key, copies in sets.items():
        places = sorted(copies)
        for place in places[1:]:
            _, folder, split = place
            shared = sum(other[1] == folder for other in places) > 1
            for i in copies[place]:
                renamed[i] = f"{key}@{folder}#split" if shared and split else f"{key}@{folder}"
    return renamed


def classify(
    files: Sequence[RemoteFile], overrides: dict[str, Category] | None = None
) -> list[ClassifiedFile]:
    names = [_parse(f.path) for f in files]
    adapter_folders = {n.folder for n in names if _ADAPTER_WEIGHTS.match(n.name)}
    model_folders = {
        n.folder for n in names if not n.gguf and n.part_index is not None and _MODEL_WEIGHTS.match(n.name)
    }
    categories = [
        _category(n, f.size, adapter_folders, model_folders) for f, n in zip(files, names, strict=True)
    ]

    # Several quants of one "lora" name are a model that was merged with a LoRA, not an adapter.
    lora_quants: defaultdict[str, set[str]] = defaultdict(set)
    for n, category in zip(names, categories, strict=True):
        quant, variant = _quant_and_variant(n)
        if n.gguf and category is Category.LORA and quant:
            lora_quants[variant].add(quant)
    for i, n in enumerate(names):
        several = len(lora_quants.get(_quant_and_variant(n)[1], ())) > 1
        if n.gguf and categories[i] is Category.LORA and several:
            categories[i] = Category.WEIGHTS

    if overrides:
        categories = [overrides.get(f.path, c) for f, c in zip(files, categories, strict=True)]

    families: defaultdict[str, set[str]] = defaultdict(set)
    letters: defaultdict[tuple[str, str], int] = defaultdict(lambda: 2)
    for n, category in zip(names, categories, strict=True):
        if category is Category.WEIGHTS and not n.gguf:
            families[n.folder].add(_family(n.name))
        if n.lettered:
            key = (n.folder, n.stem)
            letters[key] = max(letters[key], n.part_index or 0)

    items: list[ClassifiedFile] = []
    for file, n, category in zip(files, names, categories, strict=True):
        quant: str | None = None
        variant = ""
        if _has_variants(n, category):
            quant, variant = _quant_and_variant(n)
        items.append(
            ClassifiedFile(
                file,
                category,
                quant,
                _unit_key(file.path, n, category, families),
                variant,
                n.part_index,
                letters[(n.folder, n.stem)] if n.lettered else n.part_count,
            )
        )
    for i, key in _separate_copies(items, names).items():
        old = items[i]
        items[i] = ClassifiedFile(
            old.file, old.category, old.quant, key, old.variant, old.part_index, old.part_count
        )
    return items


def is_gguf(path: str) -> bool:
    return _GGUF.search(path) is not None


def kind(files: Sequence[ClassifiedFile]) -> ModelKind:
    categories = {(f.category, is_gguf(f.file.path)) for f in files}
    if (Category.WEIGHTS, True) in categories:
        return ModelKind.GGUF
    if (Category.WEIGHTS, False) in categories:
        return ModelKind.SAFETENSORS
    # A repo of only projectors or drafts is still a GGUF repo.
    if (Category.MMPROJ, True) in categories or (Category.DRAFT, True) in categories:
        return ModelKind.GGUF
    if any(category is Category.LORA for category, _ in categories):
        return ModelKind.LORA
    return ModelKind.OTHER


MISSING_LISTED = 10
"""How many missing parts of a set are named."""


def bundled_tables(files: Sequence[ClassifiedFile]) -> dict[str, set[str]]:
    """Parts of split models that are an engram table, each with the variants of that table. Names
    do not tell which part it is, but it is as large to the byte as the same table kept apart."""
    tables: defaultdict[int, set[str]] = defaultdict(set)
    for f in files:
        if f.category is Category.ENGRAM:
            tables[f.file.size].add(f.variant)
    return {
        f.file.path: tables[f.file.size]
        for f in files
        if f.category is Category.WEIGHTS and f.part_index is not None and f.file.size in tables
    }


def needs_table(files: Sequence[ClassifiedFile]) -> set[str]:
    """Unit keys of split models whose last part is a table that the repo keeps apart, once for all
    quants. If any quant brings its own table, a part that is not there is really missing."""
    if not any(f.category is Category.ENGRAM for f in files) or bundled_tables(files):
        return set()
    missing = _gaps(files)
    return {
        f.unit_key
        for f in files
        if f.category is Category.WEIGHTS and is_gguf(f.file.path) and missing.get(f.unit_key) == [f.part_count]
    }


def missing_parts(files: Sequence[ClassifiedFile]) -> dict[str, list[int]]:
    """Unit keys of split sets that the repo itself does not hold completely, each with the first
    numbers that are missing: up to one more than MISSING_LISTED."""
    apart = needs_table(files)
    return {key: parts for key, parts in _gaps(files).items() if key not in apart}


def _gaps(files: Sequence[ClassifiedFile]) -> dict[str, list[int]]:
    sets: defaultdict[tuple[str, str], defaultdict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for f in files:
        if f.part_index is not None and f.part_count is not None:
            n = _parse(f.file.path)
            sets[(f.unit_key, f"{n.folder}/{n.stem}")][f.part_count].add(f.part_index)
    missing: defaultdict[str, set[int]] = defaultdict(set)
    for (key, _), counts in sets.items():
        gaps: list[tuple[int, int, int, set[int]]] = []
        for count, present in counts.items():
            # Some repos number from zero: 00000-of-00002 up to 00002-of-00002.
            first = 0 if 0 in present else 1
            held = sum(first <= index <= count for index in present)
            gaps.append((count - first + 1 - held, first, count, present))
        if all(number > 0 for number, *_ in gaps):
            # The count comes from a file name, so it can be anything. Do not list every number.
            _, first, count, present = min(gaps, key=lambda gap: gap[0])
            absent = (n for n in range(first, count + 1) if n not in present)
            missing[key].update(islice(absent, MISSING_LISTED + 1))
    return {key: sorted(parts)[: MISSING_LISTED + 1] for key, parts in missing.items()}
