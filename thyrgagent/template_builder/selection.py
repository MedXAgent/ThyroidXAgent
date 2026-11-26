"""Count-aware choice of nodule templates for corpus profiles (opt-in: profile.json "selection": {"count_aware": true}).

The default generator chooses a nodule template among those of the top BM25 matches of an SMU-HMC-style query and only
penalises 多个 / 多发 templates for a single nodule. For a corpus written differently, a lobe with several nodules is
then written with a single-nodule template (可见一…结节, the largest nodule only). Like the lexicon, this wraps functions
of the profile's own copy of the generator; the generator file and the default profile are not changed. When a lobe
has several nodules, every template of the bank is a candidate and templates are scored by the count they state.
"""

from __future__ import annotations

from typing import Any

from .quality import GENERIC_PLURAL, NUMERAL_COUNT, SINGULAR

NUMERALS = {"两": 2, "二": 2, "三": 3, "四": 4, "五": 5}


def stated_count(text: str) -> int | str | None:
    """The nodule count a template or sentence states: "several", a number, 1, or None when it states none."""
    if GENERIC_PLURAL.search(text or ""):
        return "several"
    m = NUMERAL_COUNT.search(text or "")
    if m:
        return NUMERALS[m.group(1)]
    return 1 if SINGULAR.search(text or "") else None


def count_score(text: str, nodules: int) -> float:
    stated = stated_count(text)
    if nodules <= 0:
        return 0.0
    if nodules == 1:
        return 0.0 if stated in (None, 1) else -5.0
    if stated == 1:
        return -5.0
    if stated == "several" or stated == nodules or (stated is None and "<SIZES>" in (text or "")):
        return 1.0  # states several nodules, or lists the size of each
    return 0.0 if stated is None else -5.0  # no count stated, or another number


def for_several(text: str) -> bool:
    """A template that suits a lobe with several nodules: it states several nodules or lists the size of each."""
    stated = stated_count(text)
    return stated not in (None, 1) or (stated is None and "<SIZES>" in (text or ""))


def apply_count_aware_selection(module: Any) -> None:
    score, pick = module.slot_compat_score, module.pick_best_nodule_template

    def slot_compat_score(tpl_text, facts, slots=None, _f=score):
        return _f(tpl_text, facts, slots) + count_score(tpl_text, int((facts or {}).get("total_nodules") or 0))

    def pick_best_nodule_template(bank_type, query, facts, slots=None, topk_docs=7, _f=pick):
        if int((facts or {}).get("total_nodules") or 0) >= 2:
            topk_docs = max(topk_docs, len((bank_type or {}).get("docs_counts") or []))
        return _f(bank_type, query, facts, slots=slots, topk_docs=topk_docs)

    slot_compat_score.__wrapped__ = score
    pick_best_nodule_template.__wrapped__ = pick
    module.slot_compat_score = slot_compat_score
    module.pick_best_nodule_template = pick_best_nodule_template
