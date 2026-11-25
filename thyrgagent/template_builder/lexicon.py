"""Slot wording of a corpus ("lexicon").

The default generator fills slots with SMU-HMC wording (e.g. 边界清/欠清, CDFI：其内可见血流信号, 左叶). A lexicon maps
each of these values to the wording most often used for the same value in the corpus' own nodule sentences, so
that a profile built from another corpus also fills slots in that corpus' wording. The generator code is not
changed: a corpus profile loads its own copy of the generator module and wraps the mapping functions.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

# SMU-HMC value -> candidate wordings of the same value. Regex groups capture the wording after the cue.
SLOT_GROUPS: dict[str, dict[str, Any]] = {
    "<MARGIN>": {"cue": re.compile(r"边界(尚清晰|欠清晰|不清晰|清晰|尚清楚|欠清楚|不清楚|清楚|欠清|不清|尚清|清)"),
                 "values": {"清": ["清", "清晰", "清楚"], "欠清": ["欠清", "欠清晰", "不清", "不清晰", "欠清楚", "不清楚"]}},
    "<FORM>": {"cue": re.compile(r"形态(尚规则|欠规则|不规则|规则|尚规整|欠规整|不规整|规整)"),
               "values": {"规则": ["规则", "规整"], "欠规则": ["欠规则", "欠规整", "不规则", "不规整"]}},
    "<INTERNAL>": {"cue": re.compile(r"内部回声(稍欠均匀|欠均匀|稍不均匀|不均匀|尚均匀|均匀)"),
                   "values": {"均匀": ["均匀"], "尚均匀": ["尚均匀"], "欠均匀": ["欠均匀", "不均匀"]}},
    "<LOC>": {"cue": re.compile(r"甲状腺(左侧叶|左叶|右侧叶|右叶|峡部)"),
              "values": {"左叶": ["左叶", "左侧叶"], "右叶": ["右叶", "右侧叶"], "峡部": ["峡部"]}},
}
CDFI_CLAUSE = re.compile(r"CDFI[：:]([^。；]*)")
CDFI_POS, CDFI_NEG = "其内可见血流信号", "其内未见血流信号"
# Functions of the default generator whose return values are SMU-HMC slot wording.
WRAPPED = {"map_margin": "<MARGIN>", "map_form": "<FORM>", "safe_internal": "<INTERNAL>", "decide_cdfi": "<CDFI>",
           "region_to_loc": "<LOC>"}


def nodule_sentences(delex_jsonl: str | Path) -> list[str]:
    """Findings sentences that the original sentence-type rules classify as nodule descriptions."""
    from .legacy.step5_stats import classify_seen

    out = []
    with open(delex_jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            for sent in json.loads(line).get("seen_delex", []):
                if classify_seen(sent) == "seen_nodule":
                    out.append("".join(sent))
    return out


def derive_lexicon(sentences: list[str], render_replacements: list[list[str]] | None = None) -> dict[str, Any]:
    slot_values: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for slot, spec in SLOT_GROUPS.items():
        c = Counter(m.group(1) for s in sentences for m in spec["cue"].finditer(s))
        counts[slot] = dict(c.most_common())
        mapping = {}
        for smu_value, candidates in spec["values"].items():
            best = max(candidates, key=lambda w: (c.get(w, 0), w == smu_value))
            if c.get(best, 0) and best != smu_value:
                mapping[smu_value] = best
        if mapping:
            slot_values[slot] = mapping
    clauses = Counter(m.group(1).strip("，, ") for s in sentences for m in CDFI_CLAUSE.finditer(s))
    clauses = Counter({k: v for k, v in clauses.items() if k and "<" not in k and not re.search(r"\d", k) and "血流" in k})
    neg = [k for k, _ in clauses.most_common() if re.search(r"未见|未探及|无明显|无血流", k)]
    pos = [k for k, _ in clauses.most_common() if k not in neg and re.search(r"可见|探及|见", k)]
    cdfi = {}
    if pos and pos[0] != CDFI_POS:
        cdfi[CDFI_POS] = pos[0]
    if neg and neg[0] != CDFI_NEG:
        cdfi[CDFI_NEG] = neg[0]
    if cdfi:
        slot_values["<CDFI>"] = cdfi
    counts["<CDFI>"] = dict(clauses.most_common(10))
    return {"slot_values": slot_values, "render_replacements": render_replacements or [], "counts": counts,
            "sentences": len(sentences)}


def apply_lexicon(module: Any, lexicon: dict[str, Any] | None) -> None:
    """Wrap the slot-wording functions of a (private) generator module instance."""
    slot_values = (lexicon or {}).get("slot_values") or {}
    for name, slot in WRAPPED.items():
        mapping = slot_values.get(slot)
        original = getattr(module, name, None)
        if not mapping or original is None:
            continue

        def wrapped(*args, _f=original, _m=dict(mapping), **kwargs):
            value = _f(*args, **kwargs)
            return _m.get(value, value)

        setattr(module, name, wrapped)


def render(text: str, lexicon: dict[str, Any] | None) -> str:
    for old, new in (lexicon or {}).get("render_replacements") or []:
        text = text.replace(old, new)
    return text
