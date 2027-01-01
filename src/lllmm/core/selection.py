"""Chooses which files of a repo to keep. Thin version."""

from __future__ import annotations

from collections.abc import Sequence

from lllmm.domain import Category, ClassifiedFile, Reason
from lllmm.interfaces import Selection, SelectionRules


def select(files: Sequence[ClassifiedFile], rules: SelectionRules) -> Selection:
    quants = {f.quant for f in files if f.category is Category.WEIGHTS and f.quant}
    chosen: list[tuple[str, ...]] = []
    for slot in rules.wanted:
        hit = next((q for q in slot if q in quants), None)
        chosen.append((hit,) if hit else slot)
    keep = {slot[0] for slot in chosen if slot[0] in quants}
    selected = {
        f.file.path
        for f in files
        if rules.overrides.get(
            f.file.path,
            f.category in (Category.SMALL, Category.MMPROJ)
            or (f.category is Category.WEIGHTS and (f.quant in keep or not quants)),
        )
    }
    problem = None
    if quants and not keep:
        problem = Reason("no_quant_match", "None of your quants here. Available: " + ", ".join(sorted(quants)))
    return Selection(frozenset(selected), frozenset(), tuple(chosen), problem)
