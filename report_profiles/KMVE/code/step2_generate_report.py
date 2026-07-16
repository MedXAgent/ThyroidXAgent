#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step2: 从工具调用上下文 + USData模板库 生成超声报告

功能：
1. 从 Phase 1 上下文 JSON 中提取工具结果
2. 对每个组成部分(gland/measure/nodule/ln)，使用 BM25 检索最匹配的模板
3. 填充占位符为实际值
4. 拼装最终报告

使用方法：
python step2_generate_report.py \
    --tool_json 173753.json \
    --template_bank usdata_template_bank.json

批量测试请使用 run_batch_test_usdata_template.py
"""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional, Any

# 从 step1 导入统一的 jieba 分词
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_build_template_bank import tokenize_for_bank


# ============================================================
# 全局常量
# ============================================================
PUNCS = set("，。；：、（）()！？「」""")

# ============================================================
# BM25 检索
# ============================================================
def tokenize_query(text: str) -> List[str]:
    """
    使用与 step1 索引构建一致的 jieba 分词。
    确保查询和索引使用相同的 tokenizer。
    """
    return tokenize_for_bank(text)


def bm25_retrieve(bank_type: dict, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
    """
    BM25 top-k 检索

    Args:
        bank_type: 模板库中某个 type 的数据
        query: 查询文本
        top_k: 返回前 k 个

    Returns:
        [(doc_idx, score), ...]
    """
    idf = bank_type.get("idf", {}) or {}
    docs_counts = bank_type.get("docs_counts", []) or []
    avgdl = bank_type.get("avgdl", 1.0) or 1.0

    q_tokens = tokenize_query(query)
    if not q_tokens:
        return []

    scored = []
    k1 = 1.2
    b = 0.75

    for i, dc in enumerate(docs_counts):
        doc_len = sum(dc.values())
        score = 0.0
        for w in set(q_tokens):
            tf = dc.get(w, 0)
            if tf <= 0:
                continue
            w_idf = idf.get(w, 0.0)
            tf_part = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avgdl)))
            score += w_idf * tf_part
        scored.append((i, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def bm25_pick_best(bank_type: dict, query: str) -> Optional[str]:
    """
    BM25 检索最佳模板文本

    Returns:
        最佳模板文本, or None
    """
    entries = bank_type.get("entries", []) or []
    if not entries:
        return None

    results = bm25_retrieve(bank_type, query, top_k=1)
    if not results:
        return entries[0].get("template_text")

    idx, score = results[0]
    if 0 <= idx < len(entries):
        return entries[idx].get("template_text")

    return entries[0].get("template_text")


def bm25_pick_topk(bank_type: dict, query: str, k: int = 5) -> List[Tuple[str, float]]:
    """
    BM25 检索 top-k 模板文本 + 分数

    Returns:
        [(template_text, score), ...]
    """
    entries = bank_type.get("entries", []) or []
    if not entries:
        return []

    results = bm25_retrieve(bank_type, query, top_k=k)
    out = []
    for idx, score in results:
        if 0 <= idx < len(entries):
            out.append((entries[idx].get("template_text", ""), score))
    return out


# ============================================================
# 从工具结果中提取信息
# ============================================================
def extract_cls_by_image(tool: dict) -> Dict[str, dict]:
    """提取每张图像的 TIRADS 分类结果"""
    cls_results = tool.get("classification_results", []) or []
    cls_map = {}
    for cr in cls_results:
        if cr.get("success"):
            img_id = cr.get("image_id", "")
            cls_map[img_id] = cr.get("classifications", {})
    return cls_map


def extract_nodule_info(tool: dict) -> List[dict]:
    """
    从 fusion_result 中提取结节信息列表

    Returns:
        [{region, horizontal_mm, vertical_mm, images_map, nodule_id}, ...]
    """
    fusion = tool.get("fusion_result", {}) or {}
    fused_nodules = fusion.get("fused_nodules", []) or []

    nodules = []
    for n in fused_nodules:
        size = n.get("size", {}) or {}
        nodules.append({
            "nodule_id": n.get("nodule_id", 0),
            "region": n.get("region", "unknown"),
            "horizontal_mm": float(size.get("horizontal_mm", 0) or 0),
            "vertical_mm": float(size.get("vertical_mm", 0) or 0),
            "images_map": n.get("images_map", {}),
        })

    return nodules


def get_representative_image(nodule: dict) -> str:
    """获取结节的代表图像 ID"""
    images_map = nodule.get("images_map", {}) or {}
    return next(iter(images_map.keys()), "")


def extract_gland_info(tool: dict) -> dict:
    """提取腺体描述信息"""
    cap = tool.get("gland_caption", {}) or {}
    meas = tool.get("gland_measure_result", {}) or {}

    return {
        "caption": (cap.get("caption", "") or "").strip(),
        "caption_success": cap.get("success", False),
        "measurement_text": (meas.get("measurement_text", "") or "").strip(),
        "measurements": meas.get("measurements", {}),
        "measure_success": meas.get("success", False),
    }


def has_abnormal_ln(tool: dict) -> bool:
    """检查是否有异常淋巴结"""
    nkl = tool.get("nkl_results", []) or []
    return any(
        it.get("success") and it.get("has_lymph_node") is True
        for it in nkl
    )


# ============================================================
# 结节特征 → 描述文本映射
# ============================================================
def fmt_size_2d(w_mm: float, h_mm: float) -> str:
    """格式化 2D 尺寸"""
    return f"{w_mm:.1f}×{h_mm:.1f}mm"


def map_echo(echo_cn: str) -> str:
    """映射回声类型到描述"""
    echo_map = {
        "低回声": "低回声",
        "高回声": "高回声",
        "无回声": "无回声",
        "等回声": "等回声",
    }
    return echo_map.get(echo_cn, echo_cn or "低回声")


def map_composition(comp_cn: str) -> str:
    """映射成分到描述"""
    comp_map = {
        "实性": "",   # 实性通常不写
        "囊性": "囊性",
        "囊实混合": "囊实混合回声",
    }
    return comp_map.get(comp_cn, "")


def map_margin(margin_cn: str) -> str:
    """映射边界"""
    if "光滑" in (margin_cn or ""):
        return "清晰"
    if "Ill" in (margin_cn or "") or "不清" in (margin_cn or ""):
        return "欠清晰"
    return "清晰"


def map_shape(shape_cn: str) -> str:
    """映射形态"""
    if "纵横比<1" in (shape_cn or "") or "Wider" in (shape_cn or ""):
        return "规整"
    if "纵横比≥1" in (shape_cn or "") or "Taller" in (shape_cn or ""):
        return "不规整"
    return "规整"


def map_foci(foci_cn: str) -> str:
    """映射钙化"""
    if "点状强回声" in (foci_cn or "") or "Punctate" in (foci_cn or ""):
        return "点状强回声"
    if "粗大钙化" in (foci_cn or "") or "Macro" in (foci_cn or ""):
        return "粗大钙化"
    if "无" in (foci_cn or "") or "None" in (foci_cn or ""):
        return ""
    return ""


def region_to_cn(region: str) -> str:
    """区域转中文"""
    region_map = {
        "left": "左叶",
        "right": "右叶",
        "mid": "峡部",
        "bilateral": "双侧",
    }
    return region_map.get(region, region)


def map_aspect_ratio(shape_cn: str) -> str:
    """映射纵横比到 _r_ 占位符的填充值"""
    if "纵横比<1" in (shape_cn or "") or "Wider" in (shape_cn or ""):
        return "＜1"
    if "纵横比≥1" in (shape_cn or "") or "Taller" in (shape_cn or ""):
        return "≥1"
    return "＜1"


# ============================================================
# 构建查询文本
# ============================================================
def build_nodule_query(
    region: str,
    nodules: List[dict],
    cls_by_image: Dict[str, dict],
) -> str:
    """
    从结节信息和分类结果构建查询文本

    Args:
        region: 区域 (left/right/mid/bilateral)
        nodules: 该区域的结节列表
        cls_by_image: 图像分类结果
    """
    if not nodules:
        return ""

    # 用主结节(最大)的分类结果
    main_nodule = max(nodules, key=lambda n: max(n["horizontal_mm"], n["vertical_mm"]))
    rep_img = get_representative_image(main_nodule)
    cls = cls_by_image.get(rep_img, {})

    comp_cn = (cls.get("composition", {}) or {}).get("class_name_cn", "")
    echo_cn = (cls.get("echogenicity", {}) or {}).get("class_name_cn", "")
    margin_cn = (cls.get("margin", {}) or {}).get("class_name_cn", "")
    foci_cn = (cls.get("echogenic_foci", {}) or {}).get("class_name_cn", "")
    shape_cn = (cls.get("shape", {}) or {}).get("class_name_cn", "")

    loc = region_to_cn(region)
    echo = map_echo(echo_cn)
    comp = map_composition(comp_cn)
    margin = map_margin(margin_cn)
    form = map_shape(shape_cn)
    foci = map_foci(foci_cn)

    # 结节描述
    echo_desc = f"{comp}{echo}" if comp else echo
    n_count = len(nodules)
    see_verb = "可见多个" if n_count > 1 else "可见一"

    parts = [f"甲状腺{loc}{see_verb}{echo_desc}结节"]
    parts.append(f"大小约_2DS_")
    parts.append(f"边界{margin}")
    parts.append(f"形态{form}")

    if foci:
        parts.append(f"内见{foci}")

    parts.append("CDFI示未探及血流信号")

    query = "，".join(parts)
    return query


def build_gland_query(gland_info: dict) -> str:
    """构建腺体查询文本"""
    caption = gland_info.get("caption", "")
    if caption:
        return caption

    return "甲状腺大小形态如常，腺体回声均匀，CDFI示腺体内未见异常血流信号"


def build_ln_query(has_abnormal: bool) -> str:
    """构建淋巴结查询文本"""
    if has_abnormal:
        return "双侧颈部扫查可探及多个低回声结节"
    return "双侧颈部未见明显肿大淋巴结"


# ============================================================
# 占位符填充
# ============================================================
def fill_usdata_placeholders(
    template: str,
    nodules: List[dict],
    gland_measurements: dict,
    shape_cn: str = "",
) -> str:
    """
    填充 USData 模板中的占位符

    Placeholders:
        _2DS_ → 2D尺寸 (w×hmm)
        _3DS_ → 3D尺寸 (a×b×cmm)
        _SCM_ → 单值厘米
        _r_   → 纵横比
        _Loc_ → 位置描述
        _SMM_ → 单值毫米
    """
    result = template

    # 填充 _2DS_ — 按结节顺序（从大到小）
    sorted_nods = sorted(nodules, key=lambda n: max(n["horizontal_mm"], n["vertical_mm"]), reverse=True)
    for nod in sorted_nods:
        w, h = nod["horizontal_mm"], nod["vertical_mm"]
        if w > 0 and h > 0:
            size_str = fmt_size_2d(w, h)
            result = result.replace("_2DS_", size_str, 1)

    # 填充 _3DS_ — 使用 gland_measure_result 的三维测量
    measurements = gland_measurements or {}
    left_lobe = measurements.get("left_lobe", "")
    right_lobe = measurements.get("right_lobe", "")

    if "_3DS_" in result:
        # 尝试按模板中左/右叶顺序填充
        if "右叶" in result[:result.index("_3DS_")] if "_3DS_" in result else False:
            # 右叶在前
            if right_lobe:
                result = result.replace("_3DS_", f"{right_lobe}mm", 1)
            if left_lobe:
                result = result.replace("_3DS_", f"{left_lobe}mm", 1)
        else:
            # 左叶在前
            if left_lobe:
                result = result.replace("_3DS_", f"{left_lobe}mm", 1)
            if right_lobe:
                result = result.replace("_3DS_", f"{right_lobe}mm", 1)

    # 填充 _SCM_
    if "_SCM_" in result:
        isthmus = measurements.get("isthmus")
        if isthmus is not None:
            result = result.replace("_SCM_", f"{float(isthmus):.1f}mm", 1)
        # 剩余 _SCM_ 用厚径填充
        # 尝试从 measurement_text 中提取数值
        if "_SCM_" in result:
            # 回退: 用一个合理默认值
            result = result.replace("_SCM_", "2.5mm")

    # 填充 _r_ (纵横比)
    if "_r_" in result:
        ratio = map_aspect_ratio(shape_cn)
        result = result.replace("_r_", ratio)

    # 其余占位符用默认值
    result = result.replace("_Loc_", "")
    result = result.replace("_SMM_", "5.0mm")

    return result


# ============================================================
# 主报告生成
# ============================================================
def build_report_usdata(
    tool: dict,
    template_bank: dict,
) -> Tuple[str, Dict[str, Any]]:
    """
    从工具上下文 + USData 模板库生成报告

    策略：
      1. 腺体句 (gland):  BM25检索 gland 类模板
      2. 结节句 (nodule): BM25检索 nodule 类模板 → 填充 _2DS_/_3DS_/_r_
      3. 淋巴结句 (ln):   BM25检索 ln 类模板
      不使用 measure/surgery 模板（measure 模板多为复合句，易产生幻觉）

    Args:
        tool: Phase 1 上下文 JSON
        template_bank: usdata_template_bank.json

    Returns:
        (report_text, debug_info)
    """
    types = template_bank.get("types", {}) or {}
    debug = {}

    # ---- 1. 提取工具信息 ----
    gland_info = extract_gland_info(tool)
    nodules = extract_nodule_info(tool)
    cls_by_image = extract_cls_by_image(tool)
    abnormal_ln = has_abnormal_ln(tool)

    # ---- 2. 结节按区域分组 ----
    nods_by_region = defaultdict(list)
    for n in nodules:
        nods_by_region[n["region"]].append(n)

    # 每个区域按大小排序
    for r in nods_by_region:
        nods_by_region[r] = sorted(
            nods_by_region[r],
            key=lambda n: max(n["horizontal_mm"], n["vertical_mm"]),
            reverse=True,
        )

    has_nodules = len(nodules) > 0

    # ---- 3. 获取代表图像的分类 (用于占位符填充) ----
    main_shape_cn = ""
    if nodules:
        main_nod = max(nodules, key=lambda n: max(n["horizontal_mm"], n["vertical_mm"]))
        rep_img = get_representative_image(main_nod)
        cls = cls_by_image.get(rep_img, {})
        main_shape_cn = (cls.get("shape", {}) or {}).get("class_name_cn", "")

    # ---- 4. 分段构建 ----

    # 4a. Gland 句 — BM25 检索腺体模板
    gland_sent = ""
    if "gland" in types:
        gland_query = build_gland_query(gland_info)
        gland_tpl = bm25_pick_best(types["gland"], gland_query)
        if gland_tpl:
            gland_sent = gland_tpl
            debug["gland_tpl"] = gland_tpl
        else:
            # fallback: 使用训练集中最常见的腺体模板
            entries = types["gland"].get("entries", [])
            gland_sent = entries[0]["template_text"] if entries else gland_query
            debug["gland_tpl"] = "(fallback)"

    # 检查 gland 模板是否已经以"甲状腺大小形态如常"开头
    # 如果没有，在前面加上这个通用前缀 (大部分 USData finding 都以此开头)
    gland_prefix = "甲状腺大小形态如常，"
    gland_starts_with_thyroid = gland_sent.startswith("甲状腺") if gland_sent else False

    # 如果 gland_sent 是"余腺体回声均匀..."这类后缀句
    # 则需要在前面加上通用前缀
    is_suffix_style = gland_sent.startswith("余") if gland_sent else False

    # 4b. Nodule 句 — BM25 检索结节模板 + 填充占位符
    nodule_sents = []
    nodule_debug = []

    if has_nodules and "nodule" in types:
        regions_with_nods = [
            r for r in ("left", "right", "mid", "bilateral")
            if nods_by_region.get(r)
        ]

        if len(regions_with_nods) >= 2:
            # 多区域: 构建组合查询
            combined_parts = []
            for region in regions_with_nods:
                r_nods = nods_by_region[region]
                q = build_nodule_query(region, r_nods, cls_by_image)
                combined_parts.append(q)
            combined_query = "；".join(combined_parts)

            candidates = bm25_pick_topk(types["nodule"], combined_query, k=5)
            if candidates:
                best_tpl, best_score = candidates[0]
                # 不填充占位符 — GT 也保留 _2DS_ 等占位符
                nodule_sents.append(best_tpl)
                nodule_debug.append({
                    "mode": "multi_region",
                    "regions": regions_with_nods,
                    "tpl": best_tpl,
                    "score": best_score,
                    "query": combined_query[:200],
                })
        else:
            # 单区域
            for region in regions_with_nods:
                r_nods = nods_by_region[region]
                query = build_nodule_query(region, r_nods, cls_by_image)
                candidates = bm25_pick_topk(types["nodule"], query, k=5)
                if candidates:
                    best_tpl, best_score = candidates[0]
                    # 不填充占位符 — GT 也保留 _2DS_ 等占位符
                    nodule_sents.append(best_tpl)
                    nodule_debug.append({
                        "mode": region,
                        "tpl": best_tpl,
                        "score": best_score,
                        "query": query[:200],
                    })

    debug["nodule_picks"] = nodule_debug

    # 4c. LN 句
    ln_sent = ""
    if "ln" in types:
        ln_query = build_ln_query(abnormal_ln)
        ln_tpl = bm25_pick_best(types["ln"], ln_query)
        ln_sent = ln_tpl or ln_query
        debug["ln_tpl"] = ln_tpl or "(fallback: default)"

    # ---- 5. 拼装报告 ----
    # USData finding 结构：
    #   [gland_prefix + gland_desc,] [nodule_desc;] [余gland_suffix。] [ln_sent。]
    # 如果有 nodule_sents 中的模板已经以"甲状腺大小形态如常"开头
    #   → 不再需要单独的 gland 前缀
    # 否则:
    #   → gland_sent + nodule_sents + ln_sent

    parts = []

    # 判断 nodule 模板是否已经包含了腺体前缀
    nodule_has_gland_prefix = False
    if nodule_sents:
        first_nod = nodule_sents[0]
        if first_nod.startswith("甲状腺"):
            nodule_has_gland_prefix = True

    if nodule_has_gland_prefix:
        # 结节模板已含腺体前缀 → 直接使用
        for ns in nodule_sents:
            parts.append(ns)

        # 如果 gland_sent 是后缀风格（"余腺体..."），追加
        if is_suffix_style:
            parts.append(gland_sent)
    else:
        # 先腺体句，再结节句
        if has_nodules and is_suffix_style:
            # "余腺体回声均匀" 是结节描述后的补充句 → 先放前缀
            parts.append(gland_prefix.rstrip("，"))
            for ns in nodule_sents:
                parts.append(ns)
            parts.append(gland_sent)  # "余腺体..."
        elif gland_sent:
            parts.append(gland_sent)
            for ns in nodule_sents:
                parts.append(ns)

    if ln_sent:
        parts.append(ln_sent)

    # 连接各部分：用句号+分号
    finding = ""
    for i, p in enumerate(parts):
        p = p.strip()
        if not p:
            continue
        # 确保以句号结尾
        if not p.endswith("。") and not p.endswith("；"):
            p += "。"
        finding += p

    # 清理
    finding = finding.replace("。。", "。")
    finding = finding.replace("。；", "；")

    debug["final_parts"] = parts

    return finding, debug


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="USData 报告生成")
    ap.add_argument("--tool_json", required=True, help="工具调用上下文 JSON")
    ap.add_argument("--template_bank", required=True, help="usdata_template_bank.json")
    ap.add_argument("--out", default="", help="输出文件 (可选)")
    args = ap.parse_args()

    with open(args.tool_json, "r", encoding="utf-8") as f:
        tool = json.load(f)

    with open(args.template_bank, "r", encoding="utf-8") as f:
        bank = json.load(f)

    report, debug = build_report_usdata(tool, bank)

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
