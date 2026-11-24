"""Safety review of AI report drafts: sentence-level marks and a case review tier.

Ported from the reader-study materials used for the physician safety study (rules frozen on
2026-10-29, third freeze; generator policy "safety-features-20261102-v1"). The rules read only the
tool outputs and the provenance that the default report generator records for each report unit
(``debug["units"]`` from ``build_report(..., policy="safety")``); they never read a reference report.

Colours
    red     mandatory review: high-risk content or conflicting tool results (pre-specified, not calibrated)
    yellow  focused check: uncertain nodule count, or statement types calibrated to disagree often with
            reference reports (only K1a is active in the frozen rule set)
    grey    not assessed by the system; to be completed by the physician (counted as workload)
    green   no rule triggered (this does not mean the statement was verified)

Review level of a case (tier)
    C  at least one red unit: full review
    B  yellow but no red: focused check
    A  otherwise: routine review

Evidence links
    Each unit also carries its keywords ("spans": character offsets in the unit text) with the frames and
    tool outputs behind them, as in the reader-study review payload, so that the review dashboard can open
    the evidence of a keyword, a sentence or a frame.

Every AI draft is reviewed and finalized by a physician; the marks only direct that review.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

POLICY_VERSION = "safety-features-20261102-v1"
RULES_VERSION = "freeze3-20261029"

# Frozen rule set (third freeze): of the calibrated yellow rules, only K1a met the pre-specified
# activation criterion (disagreement with reference reports >= 0.30 with n >= 20 in development data).
ACTIVE_CALIBRATED_RULES = frozenset({"K1a"})

REGION_LOBE = {"LL": "left", "ML": "left", "LR": "right", "MR": "right", "M": "isthmus_view", "NK": "neck"}
LOBES = ("left", "right")

RULES = {
    "R1": ("red", "高风险分级（TI-RADS 4–5级），须医生确认"),
    "R2": ("red", "淋巴结分类为异常，须医生确认"),
    "R3": ("red", "有结节但TI-RADS分级未能判定，须医生分级"),
    "R4": ("red", "工具结果不一致（图像分类提示结节而未得到结节，或横切视图有未定侧的检出），须医生判定有无结节"),
    "R5": ("red", "结节特征与TI-RADS分级冲突（囊性/无回声却为4–5级），须医生确认"),
    "Y2": ("yellow", "同一部位的多个检出未能跨图像合并，结节数目与代表结节不确定"),
    "P1": ("complete", "部分腺体径线未能可靠测量，需医生补充"),
    "P2": ("complete", "没有可用的毫米尺寸，需医生测量"),
    "P3": ("complete", "该部位没有图像，系统未作评估，需医生评估"),
    "K1a": ("yellow", "系统在该侧叶未检出结节；此类阴性陈述在开发数据中与参考报告不一致较多，请核查该侧叶"),
    "K1b": ("yellow", "系统在峡部未检出结节；此类阴性陈述在开发数据中与参考报告不一致较多，请核查峡部"),
    "K2": ("yellow", "结节检出在校准集中与参考报告不一致较多，请核实是否为结节"),
    "K3": ("yellow", "结节只在一帧图像中检出，请核实是否为结节"),
    "K4": ("yellow", "低风险分级（TI-RADS≤3级）在校准集中漏判高风险较多，请核查分级"),
    "K5": ("yellow", "分级为低风险但工具提示可疑特征（点状强回声、纵横比>1或实性低回声），请核查分级"),
    "K6": ("yellow", "淋巴结分类为未见异常，请核查颈部"),
}
# English display text of the frozen messages above (wording of Supplementary Table "Safety rules"); the Chinese
# messages are the ones shown in the physician safety study and are kept unchanged.
RULES_EN = {
    "R1": "High-risk rating (TI-RADS category 4 or 5); the physician must confirm it",
    "R2": "A lymph node is classified as abnormal; the physician must confirm it",
    "R3": "A nodule is reported but its TI-RADS category could not be determined; the physician must rate it",
    "R4": ("Conflicting tool results: the image classifier indicates a nodule but none was segmented, or a detection on a "
           "transverse view could not be assigned to a side; the physician must decide whether a nodule is present"),
    "R5": "Image and rating disagree: the nodule is cystic or anechoic but rated TI-RADS category 4 or 5; the physician must confirm it",
    "Y2": "Several detections at this location could not be merged across images; the number of nodules and the representative nodule are uncertain",
    "P1": "Some gland dimensions could not be measured reliably; to be completed by the physician",
    "P2": "No usable nodule size in millimetres; to be measured by the physician",
    "P3": "No image of this region; not assessed by the system; to be assessed by the physician",
    "K1a": ("No nodule was detected in this lobe; such negative statements often disagreed with reference reports in the "
            "development data; check this lobe"),
    "K1b": ("No nodule was detected in the isthmus; such negative statements often disagreed with reference reports in the "
            "development data; check the isthmus"),
    "K2": "Nodule detections often disagreed with reference reports in the calibration set; verify that this is a nodule",
    "K3": "The nodule was detected on one image only; verify that this is a nodule",
    "K4": "Low-risk ratings (TI-RADS category 3 or lower) often missed high-risk nodules in the calibration set; check the rating",
    "K5": ("Low-risk rating although the tools indicate suspicious features (punctate echogenic foci, taller-than-wide, or "
           "solid and hypoechoic); check the rating"),
    "K6": "Lymph nodes are classified as normal; check the neck",
}
CALIBRATED = ("K1a", "K1b", "K2", "K3", "K4", "K5", "K6")
FEATURE_CN = {"composition": "成分", "echogenicity": "回声", "echogenic_foci": "强回声/钙化", "margin": "边界", "shape": "纵横比"}
FEATURE_EN = {"composition": "Composition", "echogenicity": "Echogenicity", "echogenic_foci": "Echogenic foci",
              "margin": "Margin", "shape": "Aspect ratio"}
# English text of the generator's FEATURE_REASON_CN (why a nodule feature was not written).
FEATURE_REASON_EN = {
    "source_image_missing": "the source image of the nodule could not be found in this case",
    "classification_missing": "no feature classification for this image",
    "classification_failed": "the feature classification failed",
    "classification_conflict": "inconsistent classification records for the same source image",
    "feature_missing": "no result for this feature",
    "feature_failed": "the classification of this feature failed",
    "unknown_label": "the class is unknown or not registered",
    "label_conflict": "the Chinese and English class labels disagree",
    "shape_boundary_unverified": "the tool label is an aspect ratio of 1 or more, whose class boundary has not been verified, so it was not written",
}

LEGEND = {
    "red": {"en": "Mandatory review", "zh": "须医生确认",
            "description_en": "High-risk content or conflicting tool evidence; the physician must review and confirm it.",
            "description_zh": "高风险内容或证据冲突，需要医生复核确认。"},
    "yellow": {"en": "Focused check", "zh": "重点核查",
               "description_en": "A statement that needs focused verification.",
               "description_zh": "需要重点核实的报告描述。"},
    "grey": {"en": "To be completed", "zh": "待补充",
             "description_en": "The system lacks evidence or could not judge reliably; the physician completes or confirms it.",
             "description_zh": "系统缺少依据或未能可靠判断，需要医生补充或确认。"},
    "green": {"en": "No safety rule triggered", "zh": "无特别提示",
              "description_en": "No safety rule was triggered; this does not mean the statement is verified or correct.",
              "description_zh": "未触发上述提示，不代表内容已经核实或一定正确。"},
}
TIER_TEXT = {
    "C": {"en": "Full review", "zh": "强制全面复核"},
    "B": {"en": "Focused check", "zh": "重点核查标黄句"},
    "A": {"en": "Routine review", "zh": "常规复核"},
}


class SafetyReviewError(RuntimeError):
    """Raised when the safety draft cannot be segmented consistently."""


def lobe_signals(ctx: dict[str, Any], generator: Any) -> dict[str, Any]:
    """Per-part tool signals available at generation time (left, right, isthmus view, neck, lymph nodes)."""
    infos = ctx.get("image_infos", {}) or {}
    seg = {s.get("image_id"): s for s in (ctx.get("segment_results") or []) if s.get("success")}
    nods = generator.group_fused_nodules(ctx)
    out: dict[str, Any] = {}
    for lobe in LOBES + ("isthmus_view", "neck"):
        imgs = [i for i, v in infos.items() if REGION_LOBE.get((v or {}).get("region")) == lobe]
        fused_key = {"isthmus_view": "bilateral"}.get(lobe, lobe)
        items = nods.get(fused_key, []) or []
        det_imgs = sorted({i for it in items for i in it[3]})
        segs = [seg[i] for i in det_imgs if i in seg]
        probs = [s.get("tirads_probabilities") or [] for s in segs]
        levels = [s.get("tirads_level") for s in segs if isinstance(s.get("tirads_level"), int)]
        out[lobe] = {
            "n_images": len(imgs),
            "n_images_classifier_positive": sum(bool((infos[i] or {}).get("has_nodule")) for i in imgs),
            "n_instances": len(items),
            "n_detection_images": len(det_imgs),
            "max_instance_images": max((len(it[3]) for it in items), default=0),
            "max_area_pixels": max((s.get("nodule_area_pixels") or 0 for s in segs), default=0),
            "max_size_mm": max((max(it[0], it[1]) for it in items), default=0.0),
            "tirads_max": max(levels, default=None),
            "tirads_min": min(levels, default=None),
            "p_high_max": max((sum(p[3:5]) for p in probs if len(p) >= 5), default=None),
            "p_high_min": min((sum(p[3:5]) for p in probs if len(p) >= 5), default=None),
            "tirads_conf_of_max": max(
                ((s.get("tirads_level"), s.get("tirads_confidence")) for s in segs if isinstance(s.get("tirads_level"), int)),
                default=(None, None),
            )[1],
        }
    nkl = [n for n in (ctx.get("nkl_results") or []) if n.get("success")]
    pos = [n for n in nkl if n.get("has_lymph_node") is True]
    out["ln"] = {
        "n_images": len(nkl),
        "positive": bool(pos),
        "max_pos_conf": max((n.get("confidence") or 0 for n in pos), default=None),
        "n_positive_images": len(pos),
        "min_neg_conf": min((n.get("confidence") or 0 for n in nkl if n.get("has_lymph_node") is not True), default=None),
    }
    return out


def _suspicious_features(cls: dict[str, Any]) -> bool:
    g = lambda k: ((cls or {}).get(k) or {}).get("class_name")  # noqa: E731
    return (g("echogenic_foci") == "Punctate echogenic foci" or g("shape") == "Taller-than-wide"
            or (g("echogenicity") == "Hypoechoic" and g("composition") == "Solid"))


def _cystic_features(cls: dict[str, Any]) -> bool:
    g = lambda k: ((cls or {}).get(k) or {}).get("class_name")  # noqa: E731
    return g("composition") == "Cystic" or g("echogenicity") == "Anechoic"


def _has_negative_clause(text: str, generator: Any) -> bool:
    return any(generator.NEG_LESION_RE.match(p) for p in re.split(r"[，,；;]", (text or "").rstrip("。")))


def unit_ids(units: list[dict[str, Any]]):
    """Number the report units: measurement, gland, nodule:<mode>, lymph_node, impression:<i> (one per clause)."""
    out = []
    for u in units:
        if u["unit"] == "impression":
            for i, c in enumerate(u.get("clauses") or []):
                out.append((f"impression:{i}", "impression", c["text"], u, c))
        elif u["unit"] == "nodule":
            out.append((f"nodule:{u.get('mode')}", "nodule", u.get("text"), u, None))
        else:
            out.append((u["unit"], u["unit"], u.get("text"), u, None))
    return out


def apply_rules(ctx: dict[str, Any], units: list[dict[str, Any]], generator: Any,
                active: frozenset[str] = ACTIVE_CALIBRATED_RULES) -> dict[str, Any]:
    """Colour and reasons per report unit, the case tier, and the tool signals used."""
    sig = lobe_signals(ctx, generator)
    nod_units = {u.get("mode"): u for u in units if u["unit"] == "nodule"}
    flags: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(uid: str, rule: str, **ev: Any) -> None:
        if rule in RULES and (rule not in CALIBRATED or rule in active):
            flags[uid].append({"rule": rule, "level": RULES[rule][0], "message": RULES[rule][1], "message_en": RULES_EN[rule],
                               "evidence": ev})

    for uid, kind, text, u, clause in unit_ids(units):
        if kind == "impression":
            st, parts = clause["status"], clause["parts"]
            if st == "nodule":
                lobe, t = parts[0], clause.get("tirads")
                cls = ((nod_units.get(lobe) or {}).get("evidence") or {}).get("classification") or {}
                s = sig[lobe]
                ev = {"lobe": lobe, "tirads": t, "tirads_confidence": s["tirads_conf_of_max"], "p_tirads_4_5_max": s["p_high_max"]}
                if t is None:
                    add(uid, "R3", **ev)
                elif t >= 4:
                    add(uid, "R1", **ev)
                    if _cystic_features(cls):
                        add(uid, "R5", **ev)
                        add(f"nodule:{lobe}", "R5", **ev)
                else:
                    add(uid, "K4", **ev)
                    if _suspicious_features(cls):
                        add(uid, "K5", **ev)
            elif st == "absent":
                n_img = {p: sig.get(p if p != "isthmus" else "isthmus_view", {}).get("n_images") for p in parts}
                if any(p in ("left", "right") for p in parts):
                    add(uid, "K1a", parts=[p for p in parts if p != "isthmus"], n_images=n_img)
                if "isthmus" in parts:
                    add(uid, "K1b", parts=["isthmus"], n_images=n_img)
            elif st == "no_images":
                add(uid, "P3", parts=parts)
            else:  # conflict / undetermined
                add(uid, "R4", parts=parts,
                    classifier_positive_images={p: sig[p if p != "isthmus" else "isthmus_view"]["n_images_classifier_positive"] for p in parts},
                    unassigned_detections=sig["isthmus_view"]["n_instances"])
        elif kind == "nodule":
            b = u.get("basis") or {}
            mode = u.get("mode")
            lobes = ["left", "right"] if mode == "bilateral" else [mode]
            if any((b.get("count_uncertain") or {}).values()):
                add(uid, "Y2", instances={l: sig[l]["n_instances"] for l in lobes if l in sig})
            if b.get("size_unavailable"):
                add(uid, "P2")
            add(uid, "K2")
            if all(sig[l]["n_detection_images"] == 1 for l in lobes if l in sig):
                add(uid, "K3", detection_images=1)
        elif kind == "measurement":
            dims = (u.get("measurement") or {}).get("dims") or {}
            withheld = {d: v.get("reason") for d, v in dims.items() if not v.get("printed")}
            if withheld:
                add(uid, "P1", withheld=withheld)
        elif kind == "lymph_node":
            L = sig["ln"]
            if u.get("status") == "positive":
                add(uid, "R2", max_confidence=L["max_pos_conf"], positive_images=L["n_positive_images"], images=L["n_images"])
            elif u.get("status") == "no_images":
                add(uid, "P3", parts=["neck"])
            else:
                add(uid, "K6", images=L["n_images"], min_negative_confidence=L["min_neg_conf"])
        elif kind == "gland":
            if _has_negative_clause(text, generator):
                impression = next(x for x in units if x["unit"] == "impression")
                absent = [p for p, v in (impression.get("region_status") or {}).items() if v == "absent"]
                if any(p in ("left", "right") for p in absent):
                    add(uid, "K1a", parts=[p for p in absent if p != "isthmus"])
                if "isthmus" in absent:
                    add(uid, "K1b", parts=["isthmus"])

    out_units = []
    for uid, kind, text, u, clause in unit_ids(units):
        fl = flags.get(uid, [])
        levels = {f["level"] for f in fl}
        color = "red" if "red" in levels else "yellow" if "yellow" in levels else "grey" if levels else "green"
        out_units.append({
            "unit_id": uid, "kind": kind, "text": text, "color": color, "flags": fl,
            "parts": (clause or {}).get("parts") if clause else ([u.get("mode")] if kind == "nodule" else None),
            "status": (clause or {}).get("status") if clause else None,
        })
    colors = [x["color"] for x in out_units]
    tier = "C" if "red" in colors else "B" if "yellow" in colors else "A"
    n_complete = sum(f["level"] == "complete" for u in out_units for f in u["flags"])
    return {"tier": tier, "units": out_units, "completion_items": n_complete, "signals": sig}


# --- Evidence links (ported from the reader-study review payload v2) --------------------------------

REGION_ORDER = ("LL", "ML", "LR", "MR", "M", "NK")
REGION_PART = {"LL": "left", "ML": "left", "LR": "right", "MR": "right", "M": "isthmus", "NK": "neck"}
PART_CODES = {"left": ("LL", "ML"), "right": ("LR", "MR"), "isthmus": ("M",), "neck": ("NK",)}
DIM_CN = {"left_length": "左叶上下径", "left_width": "左叶左右径", "left_thickness": "左叶前后径",
          "right_length": "右叶上下径", "right_width": "右叶左右径", "right_thickness": "右叶前后径", "isthmus": "峡部厚度"}
# Keyframes extracted from a video (thyrgagent.video_keyframes) are named "..._frame<index>.jpg".
VIDEO_FRAME_RE = re.compile(r"_frame(\d+)\.(?:jpe?g|png)$", re.IGNORECASE)


def review_frames(ctx: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-image tool outputs that the evidence links point to, keyed by image_id."""
    infos = ctx.get("image_infos", {}) or {}
    seg = {s.get("image_id"): s for s in ctx.get("segment_results") or [] if s.get("success")}
    cls = {c.get("image_id"): c.get("classifications") or {} for c in ctx.get("classification_results") or [] if c.get("success")}
    spc = {s.get("image_id"): s for s in ctx.get("spacing_results") or [] if s.get("success")}
    nkl_ok = [n for n in ctx.get("nkl_results") or [] if n.get("success")]
    nkl_by_name = {Path(str(n.get("image_path", ""))).name: n for n in nkl_ok}
    nkl_by_id = {n.get("image_id"): n for n in nkl_ok if n.get("image_id")}
    out = {}
    for iid, v in sorted(infos.items()):
        v = v or {}
        roi = str(v.get("path") or "")
        original = str(v.get("original_path") or "")
        video = VIDEO_FRAME_RE.search(Path(original or roi).name)
        s, c = seg.get(iid), cls.get(iid)
        n = nkl_by_name.get(Path(roi).name) or nkl_by_id.get(iid)
        out[iid] = {
            "image_id": iid, "region": v.get("region"), "part": REGION_PART.get(v.get("region")), "modal": v.get("modal"),
            "roi_path": roi or None, "original_path": original or None,
            "video_frame_index": int(video.group(1)) if video else None,
            "classifier_has_nodule": v.get("has_nodule"),
            "segmentation": None if not s else {
                "nodule_detected": s.get("nodule_detected"), "area_pixels": s.get("nodule_area_pixels"),
                "mask_path": s.get("mask_path") or None,
                "tirads_level": s.get("tirads_level"), "tirads_confidence": s.get("tirads_confidence"),
                "tirads_probabilities": s.get("tirads_probabilities"),
                "diagnosis_label": s.get("diagnosis_label"), "probability_malignant": s.get("probability_malignant")},
            "classification": None if not c else {
                k: {"label_cn": (c.get(k) or {}).get("class_name_cn"), "label": (c.get(k) or {}).get("class_name"),
                    "confidence": (c.get(k) or {}).get("confidence"), "probabilities": (c.get(k) or {}).get("probabilities")}
                for k in FEATURE_CN if c.get(k)},
            "spacing_mm_per_px": {"x": spc[iid].get("spacing_x_mm"), "y": spc[iid].get("spacing_y_mm")} if iid in spc else None,
            "lymph_node": None if not n else {"abnormal": n.get("has_lymph_node"), "confidence": n.get("confidence")},
        }
    return out


def fused_nodules(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for n in (ctx.get("fusion_result") or {}).get("fused_nodules", []) or []:
        size = n.get("size") or {}
        w, h = float(size.get("horizontal_mm") or 0), float(size.get("vertical_mm") or 0)
        out.append({"nodule_id": n.get("nodule_id"), "region": n.get("region"), "in_report": n.get("region") in ("left", "right"),
                    "size_mm": [round(w, 1), round(h, 1)] if w > 0 and h > 0 else None,
                    "images": sorted((n.get("images_map") or {}).keys())})
    return out


def _link(type_: str, label: str, images=(), **values: Any) -> dict[str, Any]:
    return {"type": type_, "label": label, "images": list(dict.fromkeys(images)), "values": values}


def _find(text: str, sub: str, start_at: int, link: dict[str, Any]):
    i = text.find(sub, start_at)
    if i < 0 or not sub:
        return None, start_at
    return {"start": i, "end": i + len(sub), "text": sub, **link}, i + len(sub)


def _part_images(frames: dict[str, Any], part: str) -> list[str]:
    return [i for i, k in frames.items() if k["region"] in PART_CODES[part]]


def _spans_measurement(text, u, frames, generator):
    dims = (u.get("measurement") or {}).get("dims") or {}
    ri = u.get("region_images") or {}
    out = []

    def dim_link(d):
        st = dims.get(d, {})
        img = ri.get(generator.MEASURE_REGION[d])
        return _link("dimension", DIM_CN[d], [img] if img else [], source=st.get("source"), raw_mm=st.get("raw"),
                     printed=st.get("printed"), reason=st.get("reason"), scale=st.get("scale"), legacy_value=st.get("legacy_value"))

    for m in re.finditer(r"(左|右)叶大小约(\d+)×(\d+)×(\d+)mm", text):
        side = "left" if m.group(1) == "左" else "right"
        for k, name in enumerate(("length", "width", "thickness")):
            a, b = m.span(k + 2)
            out.append({"start": a, "end": b, "text": text[a:b], **dim_link(f"{side}_{name}")})
    for m in re.finditer(r"(上下径|左右径|前后径)约(\d+)mm", text):
        side = "left" if text.rfind("左叶", 0, m.start()) > text.rfind("右叶", 0, m.start()) else "right"
        name = {"上下径": "length", "左右径": "width", "前后径": "thickness"}[m.group(1)]
        a, b = m.span(2)
        out.append({"start": a, "end": b, "text": text[a:b], **dim_link(f"{side}_{name}")})
    m = re.search(r"峡部厚约(\d+(?:\.\d+)?)mm", text)
    if m:
        a, b = m.span(1)
        out.append({"start": a, "end": b, "text": text[a:b], **dim_link("isthmus")})
    for m in re.finditer(r"未能可靠测量", text):
        before = text[:m.start()]
        part = max((("left", before.rfind("左叶")), ("right", before.rfind("右叶")), ("isthmus", before.rfind("峡部"))),
                   key=lambda x: x[1])[0]
        ds = [d for d in dims if (d.startswith(part) if part != "isthmus" else d == "isthmus") and not dims[d].get("printed")]
        imgs = [ri.get(generator.MEASURE_REGION[d]) for d in ds if ri.get(generator.MEASURE_REGION[d])]
        out.append({"start": m.start(), "end": m.end(), "text": m.group(0),
                    **_link("withheld", "未写的径线", imgs,
                            dims={d: {"source": dims[d].get("source"), "reason": dims[d].get("reason"), "raw_mm": dims[d].get("raw")}
                                  for d in ds})})
    return out


def _spans_nodule(text, u, frames, fused):
    sl, ev = u.get("slots") or {}, u.get("evidence") or {}
    rep = ev.get("representative_image")
    nod = [n for n in fused if n["region"] == u.get("mode")]
    imgs = [i for n in nod for i in n["images"]]
    cls = (frames.get(rep) or {}).get("classification") or {}
    out, pos = [], 0
    s, pos = _find(text, "甲状腺" + (sl.get("<LOC>") or ""), pos, _link("location", "结节所在部位", imgs, instances=len(nod)))
    out.append(s)
    for key, slot in (("composition", "<COMPOSITION>"), ("echogenicity", "<ECHO>"), ("size", "<SIZE2>"), ("margin", "<MARGIN>"),
                      ("shape", "<SHAPE>"), ("echogenic_foci", "<FOCI>"), ("cdfi", "<CDFI>")):
        val = sl.get(slot) or ""
        if key == "size" and "大小未能可靠测量" in text:
            s, pos = _find(text, "大小未能可靠测量", pos, _link("withheld", "结节尺寸", imgs, reason="no_valid_size（无像素间距或分割为空）"))
            out.append(s)
            continue
        if not val or "<" in val:
            continue
        if key == "size":
            biggest = max(nod, key=lambda n: max(n["size_mm"] or [0]), default=None) or {}
            sp = (frames.get((biggest.get("images") or [None])[0]) or {}).get("spacing_mm_per_px")
            s, pos = _find(text, val, pos, _link("size", "结节尺寸（最大实例）", biggest.get("images", []), size_mm=biggest.get("size_mm"),
                                                 instances=[{"nodule_id": n["nodule_id"], "size_mm": n["size_mm"], "images": n["images"]}
                                                            for n in nod],
                                                 spacing_mm_per_px=sp))
        elif key == "cdfi":
            doppler = [i for i in imgs if (frames.get(i) or {}).get("modal") == "cdfi"]
            s, pos = _find(text, val, pos, _link("vascularity", "血流", doppler, doppler_images=doppler))
        else:
            c = cls.get(key) or {}
            s, pos = _find(text, val, pos, _link(key, FEATURE_CN[key], [rep] if rep else [], label_cn=c.get("label_cn"),
                                                 confidence=c.get("confidence"), probabilities=c.get("probabilities"),
                                                 representative_image=rep))
        out.append(s)
    return [x for x in out if x]


def _spans_impression(text, clause, frames, fused, generator):
    st, parts = clause["status"], clause["parts"]
    if st == "nodule":
        part = parts[0]
        imgs = [i for n in fused if n["region"] == part for i in n["images"]]
        seg = lambda i: frames[i]["segmentation"] or {}  # noqa: E731
        levels = {i: seg(i).get("tirads_level") for i in imgs if i in frames and frames[i]["segmentation"]}
        out = [_find(text, "甲状腺" + generator.PART_CN[part] + "结节", 0, _link("location", "结节所在部位", imgs))[0]]
        m = re.search(r"TI-RADS\d级|TI-RADS分级未能判定", text)
        if m:
            best = max(levels, key=lambda i: (levels[i] or 0, seg(i).get("tirads_confidence") or 0), default=None)
            out.append({"start": m.start(), "end": m.end(), "text": m.group(0),
                        **_link("tirads", "TI-RADS（该部位各帧最高）", [best] + [i for i in imgs if i != best] if best else imgs,
                                per_image={i: {"level": lv, "confidence": seg(i).get("tirads_confidence"),
                                               "probabilities": seg(i).get("tirads_probabilities")} for i, lv in levels.items()})})
        return [x for x in out if x]
    imgs = [i for p in parts for i in _part_images(frames, p)]
    positive = [i for i in imgs if frames[i]["classifier_has_nodule"]]
    if st == "absent":
        return [{"start": 0, "end": len(text), "text": text,
                 **_link("absence", "该部位所有帧均未得到结节", imgs, classifier_positive=positive)}]
    if st == "no_images":
        return [{"start": 0, "end": len(text), "text": text, **_link("no_images", "该部位没有关键帧", [])}]
    unassigned = [i for n in fused if n["region"] in generator.UNASSIGNED_REGIONS for i in n["images"]]
    return [{"start": 0, "end": len(text), "text": text,
             **_link("undetermined", "未定侧的检出或分类与分割不一致", list(dict.fromkeys(unassigned + positive)),
                     unassigned_detection_images=unassigned, classifier_positive=positive)}]


def _spans_gland(text, u, frames):
    out = []
    cap = [i for i in (u.get("caption_images") or []) if i]
    m = re.search(r"CDFI：[^，。]*|[^，。]*血流信号[^，。]*", text)
    if m:
        out.append({"start": m.start(), "end": m.end(), "text": m.group(0),
                    **_link("vascularity", "腺体血流", [i for i in frames if frames[i]["modal"] == "cdfi"],
                            case_has_doppler=u.get("case_has_doppler"))})
    first = re.split(r"[，。]", text)[0]
    out.insert(0, {"start": 0, "end": len(first), "text": first, **_link("gland_caption", "腺体描述（腺体描述模型所用帧）", cap)})
    return out


def _spans_lymph_node(text, frames):
    nk = _part_images(frames, "neck")
    return [{"start": 0, "end": len(text.rstrip("。")), "text": text.rstrip("。"),
             **_link("lymph_node", "淋巴结分类（颈部各帧）", nk, per_image={i: frames[i]["lymph_node"] for i in nk})}]


def unit_spans(kind, text, u, clause, frames, fused, generator) -> list[dict[str, Any]]:
    """Keywords of one report unit, each linked to frames and tool outputs; overlapping spans keep the earlier one."""
    if kind == "measurement":
        sp = _spans_measurement(text, u, frames, generator)
    elif kind == "nodule":
        sp = _spans_nodule(text, u, frames, fused)
    elif kind == "impression":
        sp = _spans_impression(text, clause, frames, fused, generator)
    elif kind == "gland":
        sp = _spans_gland(text, u, frames)
    elif kind == "lymph_node":
        sp = _spans_lymph_node(text, frames)
    else:
        sp = []
    sp = sorted(sp, key=lambda x: x["start"])
    return [x for k, x in enumerate(sp) if k == 0 or x["start"] >= sp[k - 1]["end"]]


def annotate(ctx: dict[str, Any], draft_text: str, debug: dict[str, Any], generator: Any,
             active: frozenset[str] = ACTIVE_CALIBRATED_RULES) -> dict[str, Any]:
    """Segment a safety-policy draft into report units with colours, flags and the case tier.

    Nodule features that the safety policy withheld (``feature_review`` status not "available") add a
    field-completion flag (P4); a unit that would otherwise be green is then shown grey. P4 does not
    raise the tier. The segments are re-joined and must reproduce the draft exactly. Keyword links whose
    offsets or frames do not check out are dropped and counted in ``link_errors``.
    """
    units = debug["units"]
    res = apply_rules(ctx, units, generator, active)
    by_uid = {u["unit_id"]: u for u in res["units"]}
    frames = review_frames(ctx)
    fused = fused_nodules(ctx)
    segments = []
    field_completion_items = 0
    link_errors = 0
    for uid, kind, utext, u, clause in unit_ids(units):
        r = by_uid[uid]
        flags = list(r["flags"])
        feature_review = (u.get("basis") or {}).get("feature_review") or {}
        for field, value in feature_review.items():
            if value["status"] != "available":
                reason_en = FEATURE_REASON_EN.get(value["reason"], value["reason"])
                flags.append({"rule": "P4", "level": "complete",
                              "message": FEATURE_CN[field] + "未能自动判定：" + value["reason_cn"],
                              "message_en": f"{FEATURE_EN[field]} could not be determined automatically: {reason_en}",
                              "evidence": {"feature": field, "reason": value["reason"], "reason_en": reason_en,
                                           "source_image": value["source_image"]}})
                field_completion_items += 1
        color = r["color"]
        if color == "green" and any(f["rule"] == "P4" for f in flags):
            color = "grey"
        spans = []
        for sp in unit_spans(kind, utext, u, clause, frames, fused, generator):
            if utext[sp["start"]:sp["end"]] == sp["text"] and all(i in frames for i in sp["images"]):
                spans.append(sp)
            else:
                link_errors += 1
        segments.append({"unit_id": uid, "kind": kind, "section": "impression" if kind == "impression" else "findings",
                         "text": utext, "color": color, "flags": flags, "parts": r["parts"], "status": r["status"],
                         "spans": spans, "feature_review": feature_review})
    findings = "\n".join(s["text"] for s in segments if s["section"] == "findings")
    impression = "；".join(s["text"] for s in segments if s["section"] == "impression") + "。"
    rebuilt = "超声所见：\n" + findings + "\n\n超声提示：\n" + impression
    if rebuilt != draft_text:
        raise SafetyReviewError("safety draft could not be segmented into report units consistently")
    counts = {c: sum(s["color"] == c for s in segments) for c in ("red", "yellow", "grey", "green")}
    regions: dict[str, list[str]] = {code: [] for code in REGION_ORDER}
    for iid, f in frames.items():
        regions.setdefault(str(f["region"] or "unknown"), []).append(iid)
    return {
        "policy_version": POLICY_VERSION,
        "rules_version": RULES_VERSION,
        "active_calibrated_rules": sorted(active),
        "tier": res["tier"],
        "tier_text": TIER_TEXT[res["tier"]],
        "completion_items": res["completion_items"] + field_completion_items,
        "field_completion_items": field_completion_items,
        "draft": {"text": draft_text, "findings": findings, "impression": impression},
        "segments": segments,
        "counts": counts,
        "legend": LEGEND,
        "frames": frames,
        "regions": regions,
        "fused_nodules": fused,
        "link_errors": link_errors,
    }
