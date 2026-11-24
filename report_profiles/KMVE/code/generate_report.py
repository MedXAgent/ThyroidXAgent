#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据结构化诊断证据和 KMVE 模板库生成超声报告（修订版，与 SMU-HMC 生成器做法相同）。

做法：
1. 从结构化诊断证据中取工具结果：融合后的结节（按叶分组、按大小排序），代表图像的结节特征分类，
   是否有 CDFI 图像，腺体描述（大小、实质回声、实质血流），颈部淋巴结检出；
2. 结节句：按结构（单个 / 多个 / 双叶，是否有钙化子句）选训练集中最常见的槽位模板，用工具结果填槽。
   映射规则与 SMU-HMC 生成器相同：边界光滑→清晰，否则欠清晰；形态由边界推出；有 CDFI 图像→可探及血流信号。
   工具不提供的叶内位置等子句不写；尺寸按 KMVE 报告的遮蔽写法写作 _2DS_；
3. 腺体句：按（样式、大小、实质回声、实质血流）选训练集中最常见、且写出血流的 KMVE 写法；
4. 淋巴结句：工具检出淋巴结时写“双侧颈部可见淋巴结”，否则写训练集中最常见的正常句；
5. 拼装为 KMVE 格式的超声所见。

使用方法：
python generate_report.py \
    --tool_json 173753.json \
    --template_bank ../banks/template_bank.json
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_template_bank import gland_echo_class, gland_flow_class, size_class


# ============================================================
# 工具事实
# ============================================================
REGION_CN = {"left": "左叶", "right": "右叶", "mid": "峡部", "bilateral": "双叶"}


def facts_from_context(ctx):
    cls = {cr.get("image_id", ""): cr.get("classifications", {}) for cr in (ctx.get("classification_results") or []) if cr.get("success")}
    infos = ctx.get("image_infos") or {}
    groups = defaultdict(list)
    for n in ((ctx.get("fusion_result") or {}).get("fused_nodules") or []):
        if n.get("region") in REGION_CN:                     # 颈部（neck）的结节不作为甲状腺结节描述
            size = n.get("size") or {}
            groups[n["region"]].append({"w": float(size.get("horizontal_mm") or 0), "h": float(size.get("vertical_mm") or 0), "images": n.get("images_map") or {}})
    regions = {}
    for r, items in groups.items():
        items.sort(key=lambda x: max(x["w"], x["h"]), reverse=True)
        rep = next(iter(items[0]["images"]), "")
        c = cls.get(rep, {}) or {}
        g = lambda k: ((c.get(k) or {}).get("class_name_cn") or "")
        imgs = {i for it in items for i in it["images"]}
        regions[r] = {"n": len(items), "largest": (items[0]["w"], items[0]["h"]), "composition": g("composition"), "echogenicity": g("echogenicity"), "margin": g("margin"),
                      "foci": g("echogenic_foci"), "shape": g("shape"), "cdfi_image": any((infos.get(i) or {}).get("modal") == "cdfi" for i in imgs)}
    cap = ((ctx.get("gland_caption") or {}).get("caption") or "").strip()
    ln = any(it.get("success") and it.get("has_lymph_node") is True for it in (ctx.get("nkl_results") or []))
    return {"regions": regions, "gland": {"size": size_class(cap), "echo": gland_echo_class(cap), "flow": gland_flow_class(cap), "caption_present": bool(cap)}, "ln_detected": ln}


def kmve_echo(comp, echo):
    if "混合" in comp:
        return "囊实混合回声"
    if "囊" in comp or echo == "无回声":
        return "无回声"
    return echo or "低回声"


def slot_values(reg):
    """工具类别 → KMVE写法（SMU-HMC生成器的映射规则：边界光滑→清晰，否则欠清晰；形态由边界推出；有CDFI图像→可探及血流信号）。"""
    smooth = "光滑" in reg["margin"] or not reg["margin"]
    foci = {"点状强回声": "内可见点状强回声", "粗大钙化": "内可见强回声钙化"}.get(reg["foci"], "")
    return {"<ECHO>": kmve_echo(reg["composition"], reg["echogenicity"]), "<MARGIN>": "清晰" if smooth else "欠清晰",
            "<FORM>": "规整" if smooth else "欠规整", "<FOCI>": foci,
            "<FLOW>": "CDFI示可探及血流信号" if reg["cdfi_image"] else "CDFI示未探及血流信号"}


# ============================================================
# 模板选择与填槽
# ============================================================
def pick_nodule_template(bank, layout, has_foci):
    """按结构选训练集中最常见的模板：单个/多个/双叶，是否有钙化子句；必须有边界、形态、血流子句。"""
    for tpl, n in bank["nodule_templates"].items():
        if "<FLOW>" not in tpl or "边界<MARGIN>" not in tpl or "形态<FORM>" not in tpl or ("<FOCI>" in tpl) != has_foci:
            continue
        sides = tpl.count("大者约_2DS_")
        if layout == "bilateral":
            if sides == 2 and "左叶大者约_2DS_" in tpl and "右叶大者约_2DS_" in tpl:
                return tpl
        elif sides == 0 and "大小约_2DS_" in tpl and tpl.count("<FOCI>") <= 1:
            if layout == "single" and tpl.startswith("<LOC>可见<COUNT><ECHO>结节"):
                return tpl
            if layout == "multi" and tpl.startswith("<LOC>可见<COUNT><ECHO>结节"):
                return tpl
    return None


def pick_nodule_template_relaxed(bank, layout, has_foci):
    """完整条件下没有模板时，依次放宽钙化子句、双叶结构，最后取任一有主句和血流子句的模板。
    用完整训练集建的模板库中第一步即命中；返回(模板, 是否放宽)。"""
    for lay, foci in ((layout, has_foci), (layout, not has_foci), ("single" if layout == "bilateral" else layout, has_foci),
                      ("single" if layout == "bilateral" else layout, not has_foci)):
        t = pick_nodule_template(bank, lay, foci)
        if t:
            return t, (lay, foci) != (layout, has_foci)
    t = next((t for t in bank["nodule_templates"] if t.startswith("<LOC>可见") and "<FLOW>" in t), None)
    return t, True


def fmt_size(wh):
    w, h = wh
    return f"{w:.1f}×{h:.1f}mm" if w > 0 and h > 0 else "_2DS_"


def fill(tpl, loc, count, vals, sizes=None):
    """sizes为None时尺寸保持_2DS_（KMVE报告遮蔽尺寸）；否则为{"main": (w, h), "左叶": (w, h), "右叶": (w, h)}。"""
    s = tpl.replace("<LOC>", loc).replace("<COUNT>", "一" if count == "single" else "多个")
    if sizes:
        for side in ("左叶", "右叶"):
            if side in sizes:
                s = s.replace(f"{side}大者约_2DS_", f"{side}大者约{fmt_size(sizes[side])}")
        if "main" in sizes:
            s = s.replace("_2DS_", fmt_size(sizes["main"]))
    for k, v in vals.items():
        s = s.replace(k, v)
    s = re.sub(r"，，+", "，", s).strip("，")
    return s


def most_common(d):
    return next(iter(d)) if d else None


def pick_gland(bank, style, size, echo, flow):
    """按(样式, 大小, 回声, 血流)选；该组没有写法时，依次放宽大小、血流，最后放宽为同回声的任一写法。返回(文本, 是否放宽)。"""
    G = bank["gland"]
    if style == "rest":
        keys = [f"rest|None|{echo}|{flow}", f"rest|None|{echo}|normal"] + [k for k in G if k.startswith(f"rest|None|{echo}|")] + ["rest|None|homogeneous|normal"]
    else:
        keys = [f"full|{size}|{echo}|{flow}", f"full|normal|{echo}|{flow}", f"full|normal|{echo}|normal"] + \
               [k for k in G if k.startswith("full|") and k.split("|")[2] == echo] + ["full|normal|homogeneous|normal"]
    for i, k in enumerate(keys):
        t = most_common_gland(G.get(k) or {})
        if t:
            return t, i > (1 if style == "rest" else 2)
    return None, True


def most_common_gland(d):
    """同一组事实下优先选写出血流（含CDFI）的写法：工具提供了实质血流，模板就应写出（与SMU-HMC腺体句一致）。"""
    if not d:
        return None
    return next((t for t in d if "CDFI" in t), next(iter(d)))


def generate(facts, bank, sizes=False):
    """sizes=False：尺寸写_2DS_（KMVE格式）；True：填入工具测得的尺寸（模板交换实验中用于其他数据集）。"""
    regs = facts["regions"]
    g = facts["gland"]
    debug = {"defaults": []}
    parts = []
    if regs:
        opener = most_common(bank["openers"].get(g["size"]) or {}) or most_common(bank["openers"]["normal"])
        sents = []
        if "left" in regs and "right" in regs:
            big = max(("left", "right"), key=lambda r: regs[r]["n"])
            tpl, relaxed = pick_nodule_template_relaxed(bank, "bilateral", any(regs[r]["foci"] in ("点状强回声", "粗大钙化") for r in ("left", "right")))
            vals = slot_values(regs[big]); vals["<FLOW>"] = slot_values({**regs[big], "cdfi_image": regs["left"]["cdfi_image"] or regs["right"]["cdfi_image"]})["<FLOW>"]
            sz = {"左叶": regs["left"]["largest"], "右叶": regs["right"]["largest"], "main": regs[big]["largest"]} if sizes else None
            if tpl:
                sents.append(fill(tpl, "双叶", "multi", vals, sz))
            debug["nodule"] = [("bilateral", tpl)]
            if relaxed:
                debug["defaults"].append("nodule_template_relaxed")
            rest = [r for r in ("mid", "bilateral") if r in regs]
        else:
            rest = [r for r in ("left", "right", "mid", "bilateral") if r in regs]
            debug["nodule"] = []
        for r in rest:
            reg = regs[r]
            layout = "single" if reg["n"] == 1 else "multi"
            vals = slot_values(reg)
            tpl, relaxed = pick_nodule_template_relaxed(bank, layout, bool(vals["<FOCI>"]))
            if tpl:
                sents.append(fill(tpl, REGION_CN[r], layout, vals, {"main": reg["largest"]} if sizes else None))
            debug["nodule"].append((r, tpl))
            if relaxed:
                debug["defaults"].append("nodule_template_relaxed")
        parts.append(opener + "，" + "，".join(sents))
        style, size = "rest", None
    else:
        style, size = "full", g["size"]
    echo = g["echo"] or "homogeneous"
    if g["echo"] is None:
        debug["defaults"].append("gland_echo_not_in_caption")
    text, relaxed = pick_gland(bank, style, size, echo, g["flow"])
    if text:
        parts.append(text)
    if relaxed:
        debug["defaults"].append("gland_template_relaxed")
    debug["gland_key"] = f"{style}|{size}|{echo}|{g['flow']}"
    parts.append("双侧颈部可见淋巴结" if facts["ln_detected"] else most_common(bank["ln"]))
    return "。".join(p.strip("。") for p in parts) + "。", debug


def build_report_kmve(
    tool: dict,
    template_bank: dict,
    fill_sizes: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """
    从结构化诊断证据和 KMVE 模板库生成报告

    Args:
        tool: 结构化诊断证据 JSON
        template_bank: KMVE 模板库 JSON（build_template_bank.py 输出）
        fill_sizes: 为 True 时填入工具测得的结节尺寸（默认按 KMVE 报告遮蔽为 _2DS_）

    Returns:
        (report_text, debug_info)
    """
    facts = facts_from_context(tool)
    report, debug = generate(facts, template_bank, sizes=fill_sizes)
    debug["facts"] = facts
    return report, debug


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="KMVE 报告生成")
    ap.add_argument("--tool_json", required=True, help="工具调用上下文 JSON")
    ap.add_argument("--template_bank", required=True, help="KMVE template_bank.json")
    ap.add_argument("--fill_sizes", action="store_true", help="填入工具测得的结节尺寸（默认遮蔽为 _2DS_）")
    ap.add_argument("--out", default="", help="输出文件 (可选)")
    args = ap.parse_args()

    with open(args.tool_json, "r", encoding="utf-8") as f:
        tool = json.load(f)

    with open(args.template_bank, "r", encoding="utf-8") as f:
        bank = json.load(f)

    report, debug = build_report_kmve(tool, bank, fill_sizes=args.fill_sizes)

    gt = tool.get("finding", "") or tool.get("gt_report", "")

    print("=" * 60)
    print("GT Finding:")
    print(gt)
    print("-" * 60)
    print("Generated Report:")
    print(report)
    print("-" * 60)
    print("Debug info:")
    print(json.dumps(debug, ensure_ascii=False, indent=2))
    print("=" * 60)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
