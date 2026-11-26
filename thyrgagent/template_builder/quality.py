"""Checks for new corpora: language, unslotted facts in nodule templates, coverage of the original rules, and
wording the original rules do not recognise. Used by the build (gates) and by ``inspect --dry-run``.

All checks are switched off in configs/smu_hmc.json, so the SMU-HMC reference build is unchanged.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

SLOT = re.compile(r"<[A-Z_0-9]+>")
CJK = re.compile(r"[一-鿿]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
# Latin words that occur in Chinese ultrasound reports
REPORT_LATIN = {"CDFI", "TI", "RADS", "TIRADS", "ACR", "TR", "MM", "CM", "PSV", "EDV", "RI", "PI", "CDI", "DFI",
                "ADLER", "ML", "KPA", "SWE", "CEUS", "ROI", "BI", "MHZ", "FNA", "FNAB", "CA", "PW"}
# Characters used only in Traditional Chinese (their simplified forms differ); common in ultrasound reports
TRADITIONAL_ONLY = set("狀葉聲見結節邊規則雙側頸腫團體內號顯異實質勻約峽類級點無處鈣個與區測徑診斷檢臨壓較圓橢條環緣細"
                       "擴張數現發範圍間為說長寬層樣構稱進強彌鄰動脈靜術後殘餘損傷縮變議隨訪複")


def script_profile(texts: Iterable[str], sample: int = 3000) -> dict[str, Any]:
    """Share of Chinese characters among letters, and share of Traditional-only characters among them."""
    cjk = trad = latin = 0
    for i, text in enumerate(texts):
        if i >= sample:
            break
        cjk += len(CJK.findall(text))
        trad += sum(1 for ch in text if ch in TRADITIONAL_ONLY)
        latin += sum(len(w) for w in LATIN_WORD.findall(text) if w.upper() not in REPORT_LATIN)
    cjk_share = cjk / (cjk + latin) if cjk + latin else 0.0
    trad_share = trad / cjk if cjk else 0.0
    verdict = "not_chinese" if cjk_share < 0.6 else ("traditional" if trad_share >= 0.01 else "simplified")
    return {"verdict": verdict, "chinese_share": round(cjk_share, 4), "traditional_share": round(trad_share, 4)}


def language_error(profile: dict[str, Any]) -> str | None:
    if profile["verdict"] == "not_chinese":
        return (f"the reports are not in Chinese (Chinese characters are {profile['chinese_share']:.0%} of the letters); "
                "the template builder supports Simplified Chinese thyroid ultrasound reports only")
    if profile["verdict"] == "traditional":
        return (f"the reports are in Traditional Chinese ({profile['traditional_share']:.1%} of the characters are "
                "Traditional forms such as 狀, 葉, 結); the template builder supports Simplified Chinese only, "
                "so convert the reports to Simplified Chinese first")
    return None


# Words for facts the generator fills from tool outputs. Shared by the template rules below, validate.py and the
# count-aware template choice (selection.py); add a corpus' own variants here when validate shows wording they miss.
LOBE = re.compile(r"左侧?叶|右侧?叶|峡部|[左右]侧甲状腺|甲状腺[左右]侧|[左右]侧腺体")
MIXED_COMPOSITION = re.compile(r"囊实|混合性?回声|混杂回声|以实性为主|以囊性为主")
# nodule counts; a count of echogenic foci (内见一点状强回声, 多个强回声光点) is not a nodule count
_NOT_FOCI = r"(?!点状|强回声|钙化|粗大|光点|光斑)"
GENERIC_PLURAL = re.compile(r"(?:多个|多发|数个|多枚|数枚|多处|若干|散在|几个)" + _NOT_FOCI)
NUMERAL_COUNT = re.compile(r"([两二三四五])[个枚处]" + _NOT_FOCI)
SINGULAR = re.compile(r"(?:(?:可探及|探及|可见|另见|见)(?:一个|一枚|一)(?![侧过般])|单发|单个)" + _NOT_FOCI)

# Nodule templates must leave the facts that the generator fills from tool outputs to slots. A template that writes
# them as text states the same lobe, margin, shape or vascularity for every case it is used for.
_NODULE_RULES: list[tuple[str, Any]] = [
    ("lobe written without a location slot", lambda t, r: "<LOC>" not in t and LOBE.search(r)),
    # e.g. 甲状腺<LOC>可见多个结节，左叶大者… (the location slot came from 双侧叶); two-lobe templates keep their lobe names
    ("lobe named besides the location slot",
     lambda t, r: "<LOC>" in t and LOBE.search(r) and not re.search(r"<SIZES_[LR]>", t)),
    ("neck or lymph-node description", lambda t, r: re.search(r"颈部|淋巴", r)),
    ("margin written instead of a slot", lambda t, r: re.search(r"边界(?!§|处)", r)),
    ("shape written instead of a slot", lambda t, r: re.search(r"形态(?!§)", r)),
    ("vascularity written instead of a slot", lambda t, r: re.search(r"CDFI(?![：:]?§)", r)),
    ("echogenicity written instead of a slot",
     lambda t, r: re.search(r"(?:混合性回声|混合回声|低回声|无回声|等回声|高回声)(?:结节|光团|团块|肿块)", r)),
    # the generator keeps 囊性 / 实性 templates away from nodules of the other kind, but not mixed ones
    ("mixed composition written instead of a slot", lambda t, r: MIXED_COMPOSITION.search(r)),
    ("slot splits a word", lambda t, r: re.search(r"<(?:MARGIN|FORM)>[一-鿿]", t)),
]


def nodule_template_problems(template: str) -> list[str]:
    rest = SLOT.sub("§", template)
    return [name for name, rule in _NODULE_RULES if rule(template, rest)]


# Section headings that look like a heading but were not mapped to 超声发现 / 超声提示
_HEADING_LIKE = re.compile(r"(?:^|[\s。；;])([一-鿿]{2,8})\s*[:：]")
_HEADING_END = re.compile(r"(提示|诊断|结论|意见|印象|所见|描述|表现|发现)$")


def heading_candidates(texts: dict[str, str]) -> list[dict[str, Any]]:
    seen: Counter = Counter()
    for text in texts.values():
        names = {m.group(1) for m in _HEADING_LIKE.finditer(text) if _HEADING_END.search(m.group(1))}
        seen.update(n for n in names if n not in ("超声发现", "超声提示"))
    n = max(len(texts), 1)
    return [{"heading": h, "reports": c, "share": round(c / n, 4)} for h, c in seen.most_common(10)]


def _sentences(delex_path: Path, field: str) -> Iterable[tuple[str, list[str]]]:
    with open(delex_path, encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            for tokens in obj.get(field, []) or []:
                yield obj.get("case_id", ""), tokens


def coverage(delex_path: Path, classify_seen: Any) -> dict[str, Any]:
    """How much of the corpus the original rules recognise (findings sentence types, numbers left after the size and
    TI-RADS slots, reports with findings and impression sentences)."""
    reports: dict[str, dict[str, int]] = {}
    types: Counter = Counter()
    other: Counter = Counter()
    numbers: Counter = Counter()
    total = numbers_left = 0
    with open(delex_path, encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            reports[obj.get("case_id", "")] = {"findings": len(obj.get("seen_delex") or []), "impression": len(obj.get("imp_delex") or [])}
    for _, tokens in _sentences(delex_path, "seen_delex"):
        total += 1
        t = classify_seen(tokens)
        types[t] += 1
        text = "".join(tokens)
        if t == "seen_other":
            other[text[:40]] += 1
        if re.search(r"\d", SLOT.sub("", text).replace("TI-RADS", "")):
            numbers_left += 1
            numbers[re.sub(r"\d+(\.\d+)?", "N", text)[:40]] += 1
    n = max(len(reports), 1)
    return {
        "reports": len(reports),
        "findings_report_share": round(sum(1 for r in reports.values() if r["findings"]) / n, 4),
        "impression_report_share": round(sum(1 for r in reports.values() if r["impression"]) / n, 4),
        "findings_sentences": total,
        "sentence_types": dict(types.most_common()),
        "unrecognised_share": round(types.get("seen_other", 0) / max(total, 1), 4),
        "unrecognised_examples": [k for k, _ in other.most_common(8)],
        "numbers_left_share": round(numbers_left / max(total, 1), 4),
        "numbers_left_examples": [k for k, _ in numbers.most_common(8)],
    }


_NODULE_NOUN = re.compile(r"结节|光团|团块|肿块|暗区|回声区|无回声|低回声|高回声|等回声|混合回声|<ECHO>|<SIZE2>")
_NECK = re.compile(r"颈部|淋巴")
_GLAND = re.compile(r"甲状腺|腺体|双侧叶|两侧叶")


def _describes_gland(part: str, start: int) -> bool:
    """The word at ``start`` belongs to a gland description (甲状腺大小形态如常): its clause names the gland and no nodule
    noun follows that name."""
    clause = re.split(r"[，。；：:,;]", part[:start])[-1]
    gland = [m.end() for m in _GLAND.finditer(clause)]
    return bool(gland) and not _NODULE_NOUN.search(clause[gland[-1]:])


def unknown_wording(delex_path: Path, margin_known: Iterable[str], form_known: Iterable[str]) -> dict[str, Any]:
    """Wording next to 边界 / 形态 in nodule descriptions that the slot lists do not contain, and sentences that start with
    a lobe instead of 甲状腺 (the location slot is only made for 甲状腺 + lobe). Candidates for the corpus vocabulary.
    Only the part of a sentence after the first nodule noun is searched, and neither sentences about the neck or lymph
    nodes (形态饱满, 淋巴门) nor clauses about the gland (甲状腺大小形态如常) are counted."""
    margin_known = sorted(set(margin_known), key=len, reverse=True)
    form_known = sorted(set(form_known), key=len, reverse=True)
    margin: Counter = Counter()
    form: Counter = Counter()
    lobe_first: Counter = Counter()
    examples: dict[str, dict[str, list[str]]] = {"margin": {}, "shape": {}}
    for _, tokens in _sentences(delex_path, "seen_delex"):
        s = "".join(tokens)
        noun = _NODULE_NOUN.search(s)
        if noun and not _NECK.search(s):
            part = s[noun.start():]
            for m in re.finditer(r"边界(?!处)([^，。；、,;<]{1,6})", part):
                if _describes_gland(part, m.start()):
                    continue
                if not any(m.group(1).startswith(k) for k in margin_known):
                    margin[m.group(1)] += 1
                    ex = examples["margin"].setdefault(m.group(1), [])
                    if len(ex) < 2 and part[:80] not in ex:
                        ex.append(part[:80])
            for m in re.finditer(r"形态([^，。；、,;<]{1,6})", part):
                if _describes_gland(part, m.start()):
                    continue
                if not any(m.group(1).startswith(k) for k in form_known):
                    form[m.group(1)] += 1
                    ex = examples["shape"].setdefault(m.group(1), [])
                    if len(ex) < 2 and part[:80] not in ex:
                        ex.append(part[:80])
        m = re.match(r"(左侧?叶|右侧?叶|峡部|[左右]侧甲状腺)[^，。；]{0,6}?(可见|见|探及)", s)
        if m:
            lobe_first[m.group(0)] += 1
    keep_m, keep_f = dict(margin.most_common(15)), dict(form.most_common(15))
    return {"margin": keep_m, "shape": keep_f,
            "examples": {"margin": {k: v for k, v in examples["margin"].items() if k in keep_m},
                         "shape": {k: v for k, v in examples["shape"].items() if k in keep_f}},
            "lobe_first_sentences": sum(lobe_first.values()), "lobe_first_examples": [k for k, _ in lobe_first.most_common(5)]}


def describe_unknown(unknown: dict[str, Any]) -> str:
    parts = []
    if unknown.get("margin"):
        parts.append("margin wording " + ", ".join(f"边界{k} ×{v}" for k, v in list(unknown["margin"].items())[:4]))
    if unknown.get("shape"):
        parts.append("shape wording " + ", ".join(f"形态{k} ×{v}" for k, v in list(unknown["shape"].items())[:4]))
    if unknown.get("lobe_first_sentences"):
        parts.append(f"{unknown['lobe_first_sentences']} nodule sentences start with the lobe (e.g. "
                     f"{(unknown.get('lobe_first_examples') or [''])[0]})")
    return "; ".join(parts)
