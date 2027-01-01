"""Chooses which files of a repo to keep: block list first, then the user's choices, then rules."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

from lllmm.core import classify
from lllmm.core.storage import name_problem
from lllmm.domain import Category, ClassifiedFile, ModelKind, Reason
from lllmm.interfaces import Selection, SelectionRules

_COPY_FOLDERS = frozenset({"original", "metal"})


def _folder(path: str) -> str:
    return path.rpartition("/")[0]


def _matcher(patterns: Sequence[str]) -> re.Pattern[str] | None:
    """Only * and ? are special, and * also crosses slashes."""
    if not patterns:
        return None
    return re.compile("|".join(f"(?:{_regex(pattern)})" for pattern in patterns), re.DOTALL)


def _regex(pattern: str) -> str:
    """Each * but the last takes the first match for good: (?>...). Trying every combination
    would take exponential time, and the first match is as good as any."""
    texts = ["".join("." if c == "?" else re.escape(c) for c in text) for text in pattern.split("*")]
    if len(texts) == 1:
        return texts[0]
    first, *middle, last = texts
    return first + "".join(f"(?>.*?{text})" for text in middle if text) + ".*" + last


def _units(files: Sequence[ClassifiedFile]) -> dict[str, list[ClassifiedFile]]:
    units: defaultdict[str, list[ClassifiedFile]] = defaultdict(list)
    for f in files:
        units[f.unit_key].append(f)
    return units


def _first_copy(keys: Sequence[str]) -> str:
    # classify marks further copies of the same file with "@".
    return min(keys, key=lambda key: ("@" in key, key))


def _preferred(
    files: Sequence[ClassifiedFile], preference: Sequence[str], *, else_largest: bool = True
) -> set[str]:
    """One projector, draft or table per variant: the first preferred quant there is, else the largest."""
    variants: defaultdict[tuple[Category, str], list[ClassifiedFile]] = defaultdict(list)
    for f in files:
        variants[(f.category, f.variant)].append(f)
    chosen: set[str] = set()
    for group in variants.values():
        units = _units(group)
        for label in preference:
            keys = [key for key, unit in units.items() if unit[0].quant == label.upper()]
            if keys:
                key = _first_copy(keys)
                break
        else:
            if not else_largest:
                continue
            key = max(sorted(units), key=lambda k: ("@" not in k, sum(f.file.size for f in units[k])))
        chosen.update(f.file.path for f in units[key])
    return chosen


def _with_table(files: Sequence[ClassifiedFile], tables: Sequence[ClassifiedFile]) -> dict[str, set[str]]:
    """Paths of model files that bring a table at least as large as the chosen ones, each with the
    chosen tables they make unnecessary."""
    sizes: defaultdict[str, int] = defaultdict(int)
    for f in tables:
        sizes[f.variant] += f.file.size
    size_of = {f.file.path: f.file.size for f in files}
    found: dict[str, set[str]] = {}
    for path, variants in classify.bundled_tables(files).items():
        covered = {f.file.path for f in tables if f.variant in variants and size_of[path] >= sizes[f.variant]}
        if covered:
            found[path] = covered
    return found


def _extra_copies(weights: Sequence[ClassifiedFile]) -> set[str]:
    """Second copies of full weights. Only ever extra when something else is the main copy."""
    with_safetensors = {_folder(f.file.path) for f in weights if f.file.path.endswith(".safetensors")}
    extra: set[str] = set()
    for f in weights:
        path = f.file.path
        *folders, name = path.split("/")
        if (
            _COPY_FOLDERS.intersection(x.lower() for x in folders)
            or name.lower().startswith("consolidated")
            or (name.lower().endswith((".bin", ".pth", ".pt")) and _folder(path) in with_safetensors)
        ):
            extra.add(path)
    return extra if len(extra) < len(weights) else set()


def _quant_list(quants: Sequence[str]) -> str:
    return ", ".join(sorted(quants))


def _choose_quants(
    weights: Sequence[ClassifiedFile], wanted: tuple[tuple[str, ...], ...]
) -> tuple[set[str], tuple[tuple[str, ...], ...], Reason | None]:
    """(paths to take, the wanted lists cut down to what they chose, why the user must choose)."""
    quants: defaultdict[str, defaultdict[str, list[ClassifiedFile]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for f in weights:
        if f.quant:
            quants[f.quant][f.variant].append(f)
    paths: set[str] = set()
    cut: list[tuple[str, ...]] = []
    ambiguous: list[str] = []
    matched = False
    for slot in wanted:
        hit = next((label for label in (x.upper() for x in slot) if label in quants), None)
        if hit is None:
            cut.append(slot)
        elif len(quants[hit]) > 1:
            cut.append(slot)
            ambiguous.append(f"{hit} matches several models here: {', '.join(sorted(quants[hit]))}.")
        else:
            cut.append((hit,))
            matched = True
            units = _units(next(iter(quants[hit].values())))
            paths.update(f.file.path for f in units[_first_copy(list(units))])

    problem = None
    if ambiguous:
        text = " ".join(dict.fromkeys(ambiguous))
        problem = Reason("ambiguous_quant", f"{text} Choose which to keep.")
    elif not matched:
        if not quants:
            text = "The model files here have no quant label. Choose which to keep."
        elif not any(wanted):
            there = _quant_list(list(quants))
            text = f"No quant is set to be kept. Available: {there}. Choose which to keep."
        else:
            asked = " or ".join(dict.fromkeys(label for slot in wanted for label in slot))
            text = f"No {asked} here. Available: {_quant_list(list(quants))}. Choose which to keep."
        problem = Reason("no_quant_match", text)
    return paths, tuple(cut), problem


def _missing_reason(files: Sequence[ClassifiedFile], selected: frozenset[str]) -> Reason | None:
    missing = classify.missing_parts(files)
    for f in files:
        if f.file.path in selected and f.unit_key in missing:
            listed = missing[f.unit_key]
            numbers = ", ".join(str(n) for n in listed[: classify.MISSING_LISTED])
            if len(listed) > classify.MISSING_LISTED:
                numbers += " and more"
            name = f.quant or f.file.path
            return Reason(
                "parts_missing_upstream",
                f"{name} is incomplete at the source: part {numbers} of {f.part_count} is not there. "
                "Choose another quant, or wait until the source adds it.",
            )
    return None


def select(files: Sequence[ClassifiedFile], rules: SelectionRules) -> Selection:
    block = _matcher(rules.blocked)
    blocked = frozenset(f.file.path for f in files if block and block.fullmatch(f.file.path))
    weights = [f for f in files if f.category is Category.WEIGHTS]
    gguf_repo = classify.kind(files) is ModelKind.GGUF
    gguf_weights = [f for f in weights if classify.is_gguf(f.file.path)]
    plain_weights = [f for f in weights if not classify.is_gguf(f.file.path)]
    extra = set[str]() if gguf_repo else _extra_copies(plain_weights)

    picked: set[str] = set()
    wanted = rules.wanted
    problem: Reason | None = None
    if gguf_weights:
        picked, wanted, problem = _choose_quants(gguf_weights, rules.wanted)
    if not gguf_repo:
        picked |= {f.file.path for f in plain_weights if f.file.path not in extra}
    by_hand = any(rules.overrides.get(f.file.path) for f in weights)
    # A projector or draft is no use without the model it belongs to.
    companions = _preferred([f for f in files if f.category is Category.MMPROJ], rules.mmproj)
    companions |= _preferred([f for f in files if f.category is Category.DRAFT], rules.draft)
    if picked or by_hand or not weights:
        picked |= companions
    engrams = [f for f in files if f.category is Category.ENGRAM]
    tables = _preferred(engrams, rules.engram, else_largest=bool(classify.needs_table(files)))
    with_table = _with_table(files, [f for f in engrams if f.file.path in tables])
    kept = {
        f.file.path
        for f in weights
        if f.file.path not in blocked and rules.overrides.get(f.file.path, f.file.path in picked)
    }
    if kept or not weights:
        picked |= tables.difference(*(with_table[path] for path in kept & with_table.keys()))
    companions |= tables
    if rules.include_loras or not weights:
        picked |= {f.file.path for f in files if f.category is Category.LORA}

    # Config and tokenizer files go with the weights in their folder: without them they are no use.
    weight_folders = {_folder(f.file.path) for f in plain_weights} - {""}
    kept_folders = {
        _folder(f.file.path) for f in plain_weights if rules.overrides.get(f.file.path, f.file.path in picked)
    }
    for f in files:
        if f.category is not Category.SMALL:
            continue
        path = f.file.path
        folder = _folder(path)
        in_copy = bool(extra) and bool(_COPY_FOLDERS.intersection(x.lower() for x in folder.split("/")))
        if folder in kept_folders or not (folder in weight_folders or in_copy):
            picked.add(path)

    selected = frozenset(
        f.file.path
        for f in files
        if f.file.path not in blocked
        and rules.overrides.get(f.file.path, f.file.path in picked)
        # One small file that cannot be stored must not hold up the others.
        and not (f.category is Category.SMALL and name_problem(f.file.path))
    )
    # Once the user has chosen model files by hand, unmatched quants are no longer news.
    if by_hand:
        problem = None
    problem = problem or _missing_reason(files, selected)
    return Selection(selected, blocked, wanted, problem, frozenset(companions - blocked), frozenset(with_table))
