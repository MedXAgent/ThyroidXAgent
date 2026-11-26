"""Check a built profile by generating reports for synthetic tool results.

The cases vary what the generator fills from tool outputs: nodules in the left lobe, the right lobe, both lobes or two
in one lobe (left or right); margin; colour Doppler images of the nodule; composition and echogenicity; echogenic foci;
TI-RADS level; lymph nodes; and a case without nodules. No patient data are used. Each report is checked for
- slots or masking tokens left, Traditional Chinese characters, Latin words that do not belong in a report;
- empty findings, or an empty impression when the profile writes impressions;
- a lobe with nodules but no nodule sentence, and nodule or impression sentences naming a lobe without nodules;
- a gland sentence stating that there is no lesion (未见明确占位性病变) where the tool found nodules;
- margin, shape, vascularity, echogenicity, composition, nodule count, TI-RADS or lymph-node wording that differs
  from the tool result;
- a slot value followed by its own last character (边界清晰晰).
Each problem names the template that produced the sentence; nodule templates can be excluded with
``nodule_bank.exclude_texts`` and the profile rebuilt. Every build runs this check and saves it as build/validation.json.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .lexicon import CDFI_NEG, CDFI_POS, SLOT_GROUPS, render
from .quality import CJK, LATIN_WORD, LOBE, REPORT_LATIN, SLOT, TRADITIONAL_ONLY
from .selection import stated_count

MASK = re.compile(r"_[A-Za-z0-9]+_")
ECHO = re.compile(r"极低回声|低回声|无回声|等回声|高回声")
# composition words -> the classes of the TI-RADS feature classifier (longest first: 囊实性 is mixed, not 实性)
COMPOSITION = re.compile(r"囊实性|囊实|混合性|混合|混杂|以实性为主|以囊性为主|实质性|实性|囊性|液性")
COMPOSITION_CLASS = {"实质性": "实性", "实性": "实性", "囊性": "囊性", "液性": "囊性"}  # the others: 混合性
# a position within the lobe (大者位于中部, 上极); the tools do not report it, so the template states it for every case
POSITION = re.compile(r"中上部|中下部|[上中下][极段部份]|近峡部|背侧|腹侧")
CDFI_CLAUSE = re.compile(r"CDFI[：:]?([^。；]*)")
NEGATIVE_FLOW = re.compile(r"未见|未探及|未显示|未及|无明显|无血流")
POSITIVE_FLOW = re.compile(r"见|探及|丰富|增多")
TIRADS = re.compile(r"RADS\s*[:：]?\s*(\d)")
DOUBLED = re.compile(r"晰晰|楚楚|整整|则则|滑滑")

# Labels of the TI-RADS feature classifier (the generator reads class_name_cn)
MARGINS = ("边界光滑", "边界模糊")
TISSUES = (("实性", "低回声"), ("囊性", "无回声"), ("混合性", "等回声"))
FOCI = ("无", "点状强回声", "粗大钙化")
LAYOUTS = {"left lobe": ["left"], "right lobe": ["right"], "both lobes": ["left", "right"],
           "two in the left lobe": ["left", "left"], "two in the right lobe": ["right", "right"]}
# gland descriptions of the gland-caption tool: homogeneous and heterogeneous parenchyma
CAPTIONS = ("甲状腺实质回声均匀，CDFI：腺体内未见明显异常血流信号。", "甲状腺实质回声增粗，分布不均匀，CDFI：腺体内血流信号未见明显增多。")
HETEROGENEOUS = re.compile(r"不均匀|欠均匀|粗糙|增粗")

CHECKS = {
    "slot_left": "a slot is left in the report",
    "mask_left": "a masking token is left in the report",
    "traditional_characters": "Traditional Chinese characters",
    "latin_words": "Latin words that do not belong in a report",
    "empty_findings": "no findings",
    "empty_impression": "no impression although the profile writes impressions",
    "nodule_sentence_missing": "a lobe with nodules has no nodule sentence",
    "lobe_without_nodule": "a sentence names a lobe without nodules",
    "lesion_denied": "a gland sentence states that there is no lesion where the tool found nodules",
    "parenchyma_differs": "the gland sentence describes the parenchyma (均匀 / 不均匀) differently from the gland description",
    "margin_differs": "margin wording differs from the tool result",
    "shape_differs": "shape wording differs from the tool result",
    "vascularity_differs": "vascularity wording differs from the tool result",
    "echogenicity_differs": "echogenicity wording differs from the tool result",
    "composition_differs": "composition wording (实性 / 囊性 / 囊实混合) differs from the tool result",
    "nodule_count_differs": "the sentence states another number of nodules than the tool found in the lobe (e.g. 可见一… for two)",
    "position_stated": "the sentence states a position within the lobe (上极, 中部 ...) that the tools do not report (review)",
    "tirads_differs": "TI-RADS category differs from the tool result",
    "lymph_node_differs": "lymph-node sentence differs from the tool result",
    "doubled_character": "a character is doubled after a slot value (e.g. 边界清晰晰)",
}


def cases() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"name": "no nodule", "nodules": [], "lymph_node": False, "caption": CAPTIONS[0]}]
    i = 0
    for layout, regions in LAYOUTS.items():
        for margin in MARGINS:
            for doppler in (False, True):
                comp, echo = TISSUES[i % len(TISSUES)]
                nodules = [{"region": r, "w": 14.0 - 4 * k, "h": 9.0 - 3 * k, "margin": margin, "doppler": doppler,
                            "composition": comp, "echo": echo, "foci": FOCI[(i + k) % len(FOCI)], "tirads": 3 + (i + k) % 3}
                           for k, r in enumerate(regions)]
                out.append({"name": f"{layout}; {margin}; {'Doppler' if doppler else 'no Doppler'}; {comp}{echo}"
                                    f"; {'heterogeneous' if i % 2 else 'homogeneous'} gland",
                            "nodules": nodules, "lymph_node": False, "caption": CAPTIONS[i % 2]})
                i += 1
    out.append({"name": "right lobe; abnormal lymph node; heterogeneous gland", "lymph_node": True, "caption": CAPTIONS[1],
                "nodules": [{"region": "right", "w": 11.0, "h": 7.0, "margin": MARGINS[1], "doppler": True,
                             "composition": "实性", "echo": "低回声", "foci": "点状强回声", "tirads": 5}]})
    return out


def context(case: dict[str, Any]) -> dict[str, Any]:
    """Tool results in the form the generator reads (fused nodules, per-image features, TI-RADS, gland, lymph nodes)."""
    infos = {f"g_{code}": {"image_id": f"g_{code}", "modal": "original", "region": code, "has_nodule": False}
             for code in ("LL", "LR", "M")}
    cls, seg, fused = [], [], []
    for k, n in enumerate(case["nodules"]):
        code = "LL" if n["region"] == "left" else "LR"
        img = f"n{k}"
        infos[img] = {"image_id": img, "modal": "original", "region": code, "has_nodule": True}
        images = {img: [0]}
        if n["doppler"]:
            infos[f"{img}_cdfi"] = {"image_id": f"{img}_cdfi", "modal": "cdfi", "region": code, "has_nodule": True}
            images[f"{img}_cdfi"] = [0]
        cls.append({"success": True, "image_id": img, "classifications": {
            "composition": {"class_name_cn": n["composition"]}, "echogenicity": {"class_name_cn": n["echo"]},
            "echogenic_foci": {"class_name_cn": n["foci"]}, "margin": {"class_name_cn": n["margin"]},
            "shape": {"class_name_cn": "纵横比<1"}}})
        seg.append({"success": True, "image_id": img, "nodule_detected": True, "tirads_level": n["tirads"]})
        fused.append({"nodule_id": k + 1, "region": n["region"], "size": {"horizontal_mm": n["w"], "vertical_mm": n["h"]},
                      "images_map": images})
    return {
        "image_infos": infos,
        "gland_measure_result": {"success": True,
                                 "measurement_text": "甲状腺左叶大小约45×15×14mm，右叶大小约46×16×15mm，峡部厚约3.0mm。",
                                 "measurements": {"left_lobe": "45×15×14", "right_lobe": "46×16×15", "isthmus": 3.0}},
        "gland_caption": {"success": True, "caption": case["caption"]},
        "fusion_result": {"success": True, "fused_nodules": fused},
        "classification_results": cls,
        "segment_results": seg,
        "nkl_results": [{"success": True, "has_lymph_node": case["lymph_node"]}],
    }


def _original(fn: Any) -> Any:
    """The generator function before the lexicon wrapped it (it then returns the SMU-HMC value)."""
    return getattr(fn, "__wrapped__", fn)


def _wordings(lexicon: dict[str, Any], vocabulary: dict[str, Any], slot: str, category: str) -> dict[str, str]:
    """Wording -> SMU-HMC value, from the built-in variants, the lexicon and the corpus vocabulary of this profile."""
    words: dict[str, set[str]] = {v: set(ws) for v, ws in SLOT_GROUPS[slot]["values"].items()}
    for value, word in ((lexicon.get("slot_values") or {}).get(slot) or {}).items():
        words.setdefault(value, set()).add(word)
    for phrase, value in (vocabulary.get(category) or {}).items():
        words.setdefault(value, set()).add(phrase)
    index: dict[str, str] = {}
    for value, ws in words.items():
        for w in ws:
            index[w] = value if index.get(w, value) == value else ""  # a wording of two values is ambiguous
    return {w: v for w, v in index.items() if v}


def _values_after(anchor: str, sentence: str, index: dict[str, str]) -> list[tuple[str, str]]:
    if not index:
        return []
    pattern = anchor + "(" + "|".join(re.escape(w) for w in sorted(index, key=len, reverse=True)) + ")"
    return [(m.group(1), index[m.group(1)]) for m in re.finditer(pattern, sentence)]


def _sections(report: str) -> tuple[str, str]:
    findings, _, impression = report.partition("超声提示：")
    return findings.replace("超声所见：", "").strip(), impression.strip()


def _lobes(text: str) -> set[str]:
    """Lobes named in a text: left, right or mid (isthmus)."""
    return {"left" if "左" in w else "right" if "右" in w else "mid" for w in LOBE.findall(text or "")}


def run(adapter: Any, profile_dir: str | Path | None = None) -> dict[str, Any]:
    """Generate and check the reports of all cases with a loaded corpus-profile adapter."""
    lexicon = adapter.lexicon or {}
    vocabulary: dict[str, Any] = {}
    if profile_dir and (Path(profile_dir) / "build/vocabulary.json").is_file():
        vocabulary = json.loads((Path(profile_dir) / "build/vocabulary.json").read_text(encoding="utf-8")).get("vocabulary") or {}
    margin_words = _wordings(lexicon, vocabulary, "<MARGIN>", "margin")
    form_words = _wordings(lexicon, vocabulary, "<FORM>", "shape")
    module = adapter.module
    writes_impression = (adapter.sections or {}).get("impression", True)
    # the generator's pattern for clauses such as 甲状腺右叶未见明显异常回声 / 未见明确占位性病变 (and the lobes they name)
    negative_lesion, regions_of = getattr(module, "NEG_LESION_RE", None), getattr(module, "regions_of", None)

    problems: list[dict[str, Any]] = []
    wording: dict[str, Counter] = {"margin": Counter(), "shape": Counter(), "vascularity": Counter()}
    templates: Counter = Counter()
    sources: Counter = Counter()
    reports = []
    for case in cases():
        ctx = context(case)
        report, debug = adapter.generate(ctx)
        reports.append({"case": case["name"], "report": report})
        sources[debug.get("imp_source", "")] += 1

        def flag(check: str, text: str, template: str | None = None, _case: str = case["name"]) -> None:
            problems.append({"check": check, "case": _case, "text": text[:160], **({"template": template} if template else {})})

        if SLOT.search(report):
            flag("slot_left", report)
        if MASK.search(report):
            flag("mask_left", report)
        if any(ch in TRADITIONAL_ONLY for ch in report):
            flag("traditional_characters", report)
        if [w for w in LATIN_WORD.findall(report) if w.upper() not in REPORT_LATIN]:
            flag("latin_words", report)
        if DOUBLED.search(report):
            flag("doubled_character", report)
        findings, impression = _sections(report)
        if not findings:
            flag("empty_findings", report)
        if writes_impression and not impression:
            flag("empty_impression", report)

        regions = {n["region"] for n in case["nodules"]}
        levels = {n["tirads"] for n in case["nodules"]}
        infos = ctx["image_infos"]
        covered: set[str] = set()
        for pick in debug.get("nodule_pick") or []:
            mode, tpl = pick.get("mode"), pick.get("tpl")
            sentence = render(pick.get("sentence") or "", lexicon)
            templates[tpl] += 1
            scope = {"left", "right"} if mode == "bilateral" else {mode}
            covered |= scope
            nodules = [n for n in case["nodules"] if n["region"] in scope]
            named = _lobes(sentence)
            if named - scope:
                flag("lobe_without_nodule", sentence, tpl)
            if not nodules:
                continue
            rep = max(nodules, key=lambda n: max(n["w"], n["h"]))
            margin = _original(module.map_margin)(rep["margin"])
            form = _original(module.map_form)(rep["margin"])
            images = {img: idx for n in ctx["fusion_result"]["fused_nodules"] if n["region"] in scope
                      for img, idx in n["images_map"].items()}
            flow = _original(module.decide_cdfi)(images, infos)
            for word, value in _values_after("边界", sentence, margin_words):
                wording["margin"][word] += 1
                if value != margin:
                    flag("margin_differs", sentence, tpl)
            for word, value in _values_after("形态", sentence, form_words):
                wording["shape"][word] += 1
                if value != form:
                    flag("shape_differs", sentence, tpl)
            for m in CDFI_CLAUSE.finditer(sentence):
                clause = m.group(1).strip("，, ")
                wording["vascularity"][clause] += 1
                negative = bool(NEGATIVE_FLOW.search(clause))
                positive = not negative and bool(POSITIVE_FLOW.search(clause))
                if (flow == CDFI_POS and negative) or (flow == CDFI_NEG and positive):
                    flag("vascularity_differs", sentence, tpl)
            if set(ECHO.findall(sentence)) - {rep["echo"]}:
                flag("echogenicity_differs", sentence, tpl)
            found = {COMPOSITION_CLASS.get(w, "混合性") for w in COMPOSITION.findall(sentence)}
            if found and rep["composition"] not in found:
                flag("composition_differs", sentence, tpl)
            stated = stated_count(sentence)
            if stated is not None and (stated != len(nodules) if isinstance(stated, int) else len(nodules) < 2):
                flag("nodule_count_differs", sentence, tpl)
            if POSITION.search(sentence):
                flag("position_stated", sentence, tpl)
            for value in (pick.get("slots") or {}).values():
                if isinstance(value, str) and value and CJK.match(value[-1]) and value + value[-1] in sentence:
                    flag("doubled_character", sentence, tpl)
                    break
        if regions - covered:
            flag("nodule_sentence_missing", findings)
        gland = next((u for u in debug.get("units") or [] if u.get("unit") == "gland"), None)
        if gland and "均匀" in render(gland.get("text") or "", lexicon):
            if bool(HETEROGENEOUS.search(case["caption"])) != bool(HETEROGENEOUS.search(render(gland["text"], lexicon))):
                flag("parenchyma_differs", render(gland["text"], lexicon), gland.get("template") or None)
        if regions and negative_lesion is not None and regions_of is not None:
            for unit in debug.get("units") or []:
                if unit.get("unit") not in ("measurement", "gland"):
                    continue
                for part in re.split(r"[，,；;。]", render(unit.get("text") or "", lexicon)):
                    m = negative_lesion.match(part)
                    if m and (set(regions_of(m.group("regs"))) if m.group("regs") else {"left", "right", "mid"}) & regions:
                        flag("lesion_denied", part, unit.get("template") or None)
        if impression:
            if _lobes(impression) - regions:
                flag("lobe_without_nodule", impression, debug.get("imp_tpl") or None)
            if {int(x) for x in TIRADS.findall(impression)} - levels:
                flag("tirads_differs", impression, debug.get("imp_tpl") or None)
        ln = next((u.get("text", "") for u in debug.get("units") or [] if u.get("unit") == "lymph_node"), "")
        ln_negative = bool(NEGATIVE_FLOW.search(ln) or "无异常" in ln)
        if ln and case["lymph_node"] == ln_negative:
            flag("lymph_node_differs", ln, debug.get("ln_tpl") or None)

    checks: dict[str, dict[str, Any]] = {}
    for p in problems:
        entry = checks.setdefault(p["check"], {"meaning": CHECKS[p["check"]], "count": 0, "examples": []})
        entry["count"] += 1
        if len(entry["examples"]) < 3:
            entry["examples"].append({k: v for k, v in p.items() if k != "check"})
    return {
        "cases": len(reports),
        "verdict": "pass" if not problems else "review",
        "problems": len(problems),
        "checks": checks,
        "wording": {k: dict(v.most_common()) for k, v in wording.items()},
        "nodule_templates_used": [{"template_text": t, "sentences": n} for t, n in templates.most_common()],
        "impression_sources": dict(sources),
        "reports": reports,
    }


def validate_profile(profile_dir: str | Path) -> dict[str, Any]:
    from thyrgagent.report_profiles import load_corpus_profile_adapter

    profile_dir = Path(profile_dir)
    result = run(load_corpus_profile_adapter(profile_dir), profile_dir)
    return {"profile": profile_dir.name, **result}
