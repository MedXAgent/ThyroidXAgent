#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据结构化诊断证据检索并生成甲状腺超声报告。

该生成器组合腺体描述模板、结节描述模板和超声提示子句模板，并在子句检索无法生成
有效提示时回退到整块超声提示模板。

命令行用法：

python generate_report.py \
    --tool_json /path/to/tool_result.json \
    --template_bank template_bank_v5.json \
    --nodule_bank nodule_template_bank_v6.json \
    --impression_bank impression_template_bank.json \
    --out report.txt
"""

# ---------------------------------------------------------------------------
# 安全模式（policy="safety"，R1.6；规则冻结于2026-10-29，逐特征准入为2026-11-02）
# 默认policy="legacy"：输出与此前发布版逐字相同（复现论文报告）。安全审阅的逐句标记见thyrgagent/safety_review.py。
# policy="safety"只改写入报告的事实，不改模板检索（检索查询仍用legacy槽位值）：
#   1. 血流：结节图像中无彩色多普勒图像时，不再写“其内未见血流信号”；整个病例无多普勒图像时，腺体句删去血流分句。
#   2. 测量：随机填充的径线不写；被截断的径线写截断前的原始值；原始值超出合理范围（P0.5–P99.5）的不写。
#   3. 结节：同一区域多个实例未能跨图像合并时，只写最大实例的尺寸（数目由复审台提示核实）。
#   4. 出处：debug["units"]记录每个报告单元所用的图像、工具字段与判断依据（两种policy都输出）。
# 第2轮（2026-10-29）：
#   5. 结节句：删去没有工具输出支持的分句（形态<FORM>恒为“规则”、内部回声<INTERNAL>由成分推断、包膜<CAPSULE>无工具）；
#      工具检出强回声/钙化而模板没有<FOCI>时补写“内见…”；没有可用尺寸时写“大小未能可靠测量”。
#   6. 腺体句：模板中“某部位未见明确光团/异常回声”与本病例在该部位检出的结节矛盾时，删去该部位；
#      有未定侧的检出（区域为bilateral/unknown）时不写任何“未见光团”类阴性结论。
#   7. 超声提示：不用其他患者报告中的提示子句（其中的字面TI-RADS等级、诊断与建议措辞与本病例工具输出无关），
#      改为按部位写“甲状腺X叶结节，符合TI-RADSn级”（n为该部位工具最高等级），诊断性意见留给医生。
# 第3轮（2026-10-29）：
#   8. 测量：测量图像没有spacing预测、用缺省比例尺0.15 mm/px得到的径线不写（约为预测比例尺的2倍）。
#   9. 阴性结论（提示中的“未见局灶性病变”、腺体句的“未见明确光团”）只对状态为absent的部位写：
#      该部位有图像、图像分类没有提示结节、且没有未定侧的检出；没有图像的写“未获得图像，未能评估”，
#      分类提示结节而未得到结节或有未定侧检出的写“有无结节未能自动判定，需人工核查”。
# 第4轮（2026-10-29）：
#  10. 淋巴结：没有颈部图像（淋巴结分类没有成功结果）时不写“未见异常肿大淋巴结”，写“颈部未获得图像，淋巴结未能评估”。
# 第5轮（2026-11-02）：逐特征核对来源与标签，缺失不默认；保留原始工具结果。
# SHAPE正类的历史中文标签为>=1，训练边界尚未核实，本版对该字段弃权，不回退为<1。
# ---------------------------------------------------------------------------
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

PUNCS = set(list("，。；：、（）()"))

SIZE3_RE = re.compile(r"\d+(\.\d+)?×\d+(\.\d+)?×\d+(\.\d+)?mm")
SIZE2_RE = re.compile(r"\d+(\.\d+)?×\d+(\.\d+)?mm")
TIRADS_RE = re.compile(r"(TI[--–—]?RADS)\s*[--–—]?\s*(\d)")
PLACEHOLDER_RE = re.compile(r"<[A-Z_0-9]+>")

# 用于匹配单独的数字mm格式
NUM_MM_RE = re.compile(r"(\d+(\.\d+)?)mm")

def detok_tokenized(tokenized: str) -> str:
    return (tokenized or "").replace(" ", "")

def delex_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\n", "")
    s = SIZE3_RE.sub("<SIZE3>", s)
    s = SIZE2_RE.sub("<SIZE2>", s)
    s = re.sub(r"(?<!<SIZE2>)(?<!<SIZE3>)\d+(\.\d+)?mm", "<NUM>mm", s)
    s = TIRADS_RE.sub(r"\1 <T>", s)
    return s

# 全局变量：jieba 是否已初始化
_JIEBA_INITIALIZED = False

def _init_jieba():
    """初始化 jieba 并加载自定义词典（只执行一次）"""
    global _JIEBA_INITIALIZED
    if _JIEBA_INITIALIZED:
        return

    try:
        import jieba
        # 加载自定义词典
        dict_path = Path(__file__).resolve().parents[1] / "assets" / "key_technical_words.txt"
        if dict_path.exists():
            jieba.load_userdict(str(dict_path))
        _JIEBA_INITIALIZED = True
    except ImportError:
        pass

def tokenize_for_bank(text: str) -> List[str]:
    """
    统一分词函数，与默认模板库的构建格式一致

    流程：
    1. delex_text - 去词化处理（SIZE3, SIZE2, TI-RADS 等）
    2. 用正则提取占位符 <...>，保持其完整性
    3. 对非占位符片段用 jieba 分词
    4. 过滤标点/空白

    Args:
        text: 自然语言文本

    Returns:
        分词后的 token 列表
    """
    if not text:
        return []

    # 1. 去词化处理
    text = delex_text(text)

    # 2. 用正则提取占位符，保持其完整性
    # 模式：<...> 形式的占位符
    placeholder_pattern = re.compile(r'(<[A-Z_0-9]+>)')

    # 分割文本，保留占位符
    parts = placeholder_pattern.split(text)

    # 3. 分词
    _init_jieba()

    tokens = []
    try:
        import jieba
        for part in parts:
            if not part:
                continue
            if placeholder_pattern.match(part):
                # 是占位符，直接保留
                tokens.append(part)
            else:
                # 非占位符，用 jieba 分词
                tokens.extend(list(jieba.cut(part)))
    except ImportError:
        # 如果没有 jieba，使用简单的字符级分词作为后备
        for part in parts:
            if not part:
                continue
            if placeholder_pattern.match(part):
                tokens.append(part)
            else:
                tokens.extend(list(part))

    # 4. 过滤空白和标点
    tokens = [t.strip() for t in tokens if t.strip() and t.strip() not in PUNCS]

    return tokens

def simple_query_tokens(s: str) -> List[str]:
    """子句级分词：按标点切分，与当前结节模板库索引一致。"""
    for p in "，。；：、（）()":
        s = s.replace(p, f" {p} ")
    return [x for x in s.strip().split() if x and (x not in PUNCS)]



def _doc_counter_from_docs_counts_item(dc: Any) -> Counter:
    """兼容模板库中 token 列表和 token 计数字典两种索引格式。"""
    if isinstance(dc, dict):
        return Counter(dc)
    if isinstance(dc, list):
        return Counter(dc)
    return Counter()

def bm25_pick(bank_type: dict, query: str) -> str:
    """
    兼容当前模板库的 BM25 索引结构：
      - entries: [{template_text...}]
      - idf: {token: idf}
      - docs_counts: [ dict(token->count) | list(tokens) ]
    """
    entries = bank_type.get("entries", []) or []
    idf = bank_type.get("idf", {}) or {}
    docs_counts = bank_type.get("docs_counts", []) or []

    q_tokens = tokenize_for_bank(query)
    if not q_tokens:
        return entries[0]["template_text"] if entries else ""

    best_i = 0
    best_score = -1e18
    for i, dc in enumerate(docs_counts):
        doc_counter = _doc_counter_from_docs_counts_item(dc)
        score = 0.0
        for w in set(q_tokens):
            tf = doc_counter.get(w, 0)
            if tf <= 0:
                continue
            score += idf.get(w, 0.0) * (tf / (tf + 1.2))
        if score > best_score:
            best_score = score
            best_i = i

    return entries[best_i]["template_text"] if entries else ""


def bm25_pick_impression(impression_bank: dict, query: str) -> Tuple[str, float]:
    """
    从 impression_template_bank 中检索最匹配的超声提示

    Args:
        impression_bank: impression_template_bank.json 的内容
        query: 超声发现文本（用于检索）

    Returns:
        (impression_text, score) - 匹配的超声提示和分数
    """
    entries = impression_bank.get("entries", []) or []
    idf = impression_bank.get("idf", {}) or {}
    docs_counts = impression_bank.get("docs_counts", []) or []
    doc2impression = impression_bank.get("doc2impression", []) or []

    if not entries or not docs_counts:
        return "", 0.0

    # 使用统一分词函数
    q_tokens = tokenize_for_bank(query)
    if not q_tokens:
        return "", 0.0  # 没有 token 时不返回 entries[0]，返回空

    best_doc_idx = 0
    best_score = -1e18
    for i, dc in enumerate(docs_counts):
        doc_counter = _doc_counter_from_docs_counts_item(dc)
        score = 0.0
        for w in set(q_tokens):
            tf = doc_counter.get(w, 0)
            if tf <= 0:
                continue
            score += idf.get(w, 0.0) * (tf / (tf + 1.2))
        if score > best_score:
            best_score = score
            best_doc_idx = i

    # 通过 doc2impression 映射找到对应的 impression
    if best_doc_idx < len(doc2impression):
        imp_idx = doc2impression[best_doc_idx]
        if imp_idx < len(entries):
            return entries[imp_idx].get("impression_text", ""), best_score

    return entries[0].get("impression_text", ""), best_score


def extract_nodule_location(nodule_sent: str) -> Optional[str]:
    """
    从结节描述句中提取位置

    Returns: 'left', 'right', 'mid', 'bilateral', or None
    """
    # Check for bilateral first
    if "双侧" in nodule_sent or "两侧" in nodule_sent:
        return "bilateral"

    # Check for specific locations
    has_left = any(x in nodule_sent for x in ["左叶", "左侧", "左叶下", "左叶上", "左叶内", "左叶中"])
    has_right = any(x in nodule_sent for x in ["右叶", "右侧", "右叶下", "右叶上", "右叶内", "右叶中"])
    has_mid = "峡部" in nodule_sent

    # If both left and right mentioned, treat as bilateral
    if has_left and has_right:
        return "bilateral"

    if has_left:
        return "left"
    if has_right:
        return "right"
    if has_mid:
        return "mid"

    return None


def impression_clause_compat_score(query: str, clause_text: str) -> float:
    """
    计算 query 与 impression clause 的事实一致性分数

    Args:
        query: 结节描述 query（含回声/成分信息）
        clause_text: impression 子句文本

    Returns:
        兼容性分数（负分表示惩罚）
    """
    s = 0.0

    # 从 query 中提取回声/成分特征
    query_is_cystic = any(x in query for x in ["无回声", "囊性", "囊实性", "液性"])
    query_is_solid = any(x in query for x in ["实性", "实质性"]) or \
                     (any(x in query for x in ["低回声", "高回声", "等回声"]) and not query_is_cystic)
    query_has_calc = any(x in query for x in ["钙化", "强回声", "点状强回声"])

    # 从 clause 中提取回声/成分特征
    clause_is_cystic = any(x in clause_text for x in ["无回声", "囊性", "囊肿", "囊实"])
    clause_is_solid = any(x in clause_text for x in ["实性", "实质性", "低回声"]) and not clause_is_cystic
    clause_has_calc = any(x in clause_text for x in ["钙化", "伴钙化"])

    # 惩罚：回声类型不一致
    if query_is_cystic and clause_is_solid:
        s -= 10.0  # 严重惩罚：query 是囊性，但 clause 描述实性
    if query_is_solid and clause_is_cystic:
        s -= 10.0  # 严重惩罚：query 是实性，但 clause 描述囊性

    # 奖励：回声类型一致
    if query_is_cystic and clause_is_cystic:
        s += 2.0
    if query_is_solid and clause_is_solid:
        s += 2.0

    # 惩罚：钙化不一致
    if not query_has_calc and clause_has_calc:
        s -= 5.0  # query 无钙化，但 clause 提到钙化
    if query_has_calc and clause_has_calc:
        s += 1.0  # 钙化一致，奖励

    return s


def bm25_pick_impression_clauses(
    impression_clause_bank: dict,
    nodule_sentences: List[str],
    top_k: int = 3
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    从 impression_clause_bank 中为每个结节句检索匹配的 impression 子句

    Args:
        impression_clause_bank: impression_clause_bank.json 的内容
        nodule_sentences: 生成的结节描述句列表
        top_k: 每个结节句检索的候选数量

    Returns:
        (unique_clauses, debug_info) - 去重后的子句列表和调试信息
    """
    entries = impression_clause_bank.get("entries", []) or []
    idf = impression_clause_bank.get("idf", {}) or {}
    docs_counts = impression_clause_bank.get("docs_counts", []) or []
    doc2clause = impression_clause_bank.get("doc2clause", []) or []

    if not entries or not docs_counts or not nodule_sentences:
        return [], []

    # Build template_id -> entry mapping
    tid_to_entry = {e["template_id"]: e for e in entries}

    debug_info = []
    retrieved_clauses = []  # List of (clause_text, location, score)

    for nodule_sent in nodule_sentences:
        nodule_loc = extract_nodule_location(nodule_sent)
        q_tokens = tokenize_for_bank(nodule_sent)

        if not q_tokens:
            debug_info.append({
                "nodule_sent": nodule_sent[:50] + "..." if len(nodule_sent) > 50 else nodule_sent,
                "nodule_loc": nodule_loc,
                "clause": "(no tokens after tokenization)",
                "clause_loc": "",
                "score": 0.0
            })
            continue

        # Score all documents
        doc_scores = []
        for i, dc in enumerate(docs_counts):
            doc_counter = _doc_counter_from_docs_counts_item(dc)
            score = 0.0
            for w in set(q_tokens):
                tf = doc_counter.get(w, 0)
                if tf <= 0:
                    continue
                score += idf.get(w, 0.0) * (tf / (tf + 1.2))
            doc_scores.append((i, score))

        # Get top-k documents
        doc_scores.sort(key=lambda x: -x[1])
        top_docs = doc_scores[:top_k * 5]  # Get more candidates to find matching location

        # Get unique clauses from top docs and rerank with compat_score
        seen_tids = set()
        matched = False
        skip_reasons = []  # Track why candidates were skipped
        candidates = []  # (clause_text, clause_loc, bm25_score, compat_score, total_score)

        for doc_idx, bm25_score in top_docs:
            if doc_idx >= len(doc2clause):
                continue
            tid = doc2clause[doc_idx]
            if tid in seen_tids:
                continue
            seen_tids.add(tid)

            entry = tid_to_entry.get(tid)
            if not entry:
                continue

            clause_text = entry.get("clause_text", "")
            clause_loc = entry.get("location", "")

            # Location filtering: strict matching
            # 单侧结节（left/right/mid）只匹配相同位置的 clause
            # 双侧结节可匹配双侧 clause 或同时匹配左右的 clause
            if nodule_loc and clause_loc:
                if nodule_loc == clause_loc:
                    pass  # exact match
                elif nodule_loc == "bilateral" and clause_loc in ("left", "right", "mid", "bilateral"):
                    pass  # bilateral nodule can match any clause
                else:
                    skip_reasons.append(f"loc_mismatch:{nodule_loc}vs{clause_loc}")
                    continue  # location mismatch, skip (单侧结节不匹配双侧clause)

            # 计算事实一致性分数
            compat_score = impression_clause_compat_score(nodule_sent, clause_text)
            total_score = bm25_score + compat_score
            candidates.append((clause_text, clause_loc, bm25_score, compat_score, total_score))

        # 按总分（BM25 + compat）排序，选择最佳候选
        if candidates:
            candidates.sort(key=lambda x: -x[4])  # Sort by total_score descending
            best = candidates[0]
            clause_text, clause_loc, bm25_score, compat_score, total_score = best

            retrieved_clauses.append((clause_text, clause_loc, total_score))
            debug_info.append({
                "nodule_sent": nodule_sent[:50] + "..." if len(nodule_sent) > 50 else nodule_sent,
                "nodule_loc": nodule_loc,
                "clause": clause_text,
                "clause_loc": clause_loc,
                "score": total_score,
                "bm25": bm25_score,
                "compat": compat_score
            })
            matched = True

        # If no match, record debug info anyway
        if not matched:
            best_score = doc_scores[0][1] if doc_scores else 0.0
            skip_summary = ",".join(skip_reasons[:3]) if skip_reasons else "no_candidates"
            debug_info.append({
                "nodule_sent": nodule_sent[:50] + "..." if len(nodule_sent) > 50 else nodule_sent,
                "nodule_loc": nodule_loc,
                "clause": f"(no match: {skip_summary})",
                "clause_loc": "",
                "score": best_score
            })

    # Deduplicate clauses
    seen_clauses = set()
    unique_clauses = []
    for clause_text, clause_loc, score in retrieved_clauses:
        if clause_text not in seen_clauses:
            seen_clauses.add(clause_text)
            unique_clauses.append(clause_text)

    return unique_clauses, debug_info


# --------------------------
# slots mapping (facts -> slots)
# --------------------------

def fmt_size2(w_mm: float, h_mm: float) -> str:
    return f"{w_mm:.1f}×{h_mm:.1f}mm"

def map_margin(margin_cn: str) -> str:
    if not margin_cn:
        return "清"
    if "光滑" in margin_cn:
        return "清"
    return "欠清"

def map_form(margin_cn: str) -> str:
    if margin_cn and ("欠清" in margin_cn or "不清" in margin_cn):
        return "欠规则"
    return "规则"

def map_shape(shape_cn: str) -> str:
    if not shape_cn:
        return ""
    if "<1" in shape_cn:
        return "＜1"
    if ">1" in shape_cn:
        return "＞1"
    return ""

def map_foci(foci_cn: str) -> str:
    if not foci_cn or foci_cn == "无":
        return ""
    if "点状" in foci_cn:
        return "点状强回声"
    if "粗大" in foci_cn or "钙化" in foci_cn:
        return "粗大钙化"
    return "强回声"

def decide_cdfi(images_map: Dict[str, List], image_infos: Dict[str, dict]) -> str:
    """
    根据结节实例对应的图像中是否包含CDFI模态的图像来决定血流信号描述。
    """
    if not images_map or not image_infos:
        return "其内未见血流信号"

    for img_id in images_map.keys():
        img_info = image_infos.get(img_id, {})
        if img_info.get("modal") == "cdfi":
            return "其内可见血流信号"

    return "其内未见血流信号"

SAFETY_NO_DOPPLER_CASE = "未行彩色多普勒检查"
SAFETY_NO_DOPPLER_NODULE = "未获得该结节的彩色多普勒图像"
FLOW_CLAUSE_RE = re.compile(r"血流|CDFI|彩色多普勒")
LOBE_DIMS = ("length", "width", "thickness")
DIM_CN = {"length": "上下径", "width": "左右径", "thickness": "前后径"}
ALL_DIMS = [f"{s}_{d}" for s in ("left", "right") for d in LOBE_DIMS] + ["isthmus"]


def case_has_doppler(image_infos: Dict[str, dict]) -> bool:
    return any((v or {}).get("modal") == "cdfi" for v in (image_infos or {}).values())


def doppler_images_of(images_map: Dict[str, List], image_infos: Dict[str, dict]) -> List[str]:
    return [i for i in (images_map or {}) if (image_infos.get(i, {}) or {}).get("modal") == "cdfi"]


def safety_cdfi_text(images_map: Dict[str, List], image_infos: Dict[str, dict], has_doppler_case: bool) -> str:
    """安全模式的结节血流描述：有该结节的多普勒图像时与legacy相同；否则不作“未见血流”的阴性结论。"""
    if doppler_images_of(images_map, image_infos):
        return "其内可见血流信号"
    return SAFETY_NO_DOPPLER_NODULE if has_doppler_case else SAFETY_NO_DOPPLER_CASE


def instances_unmerged(items: List[Tuple[float, float, str, Dict[str, List]]]) -> bool:
    """同一区域≥2个结节实例、每个实例只来自一张图像、来自≥2张不同图像：可能是同一结节在不同图像上的重复计数（I-37）。"""
    if len(items) < 2:
        return False
    imgs = [list((it[3] if len(it) >= 4 else {}).keys()) for it in items]
    return all(len(x) == 1 for x in imgs) and len({x[0] for x in imgs}) >= 2


def first_size(items) -> str:
    for it in items:
        if it[0] > 0 and it[1] > 0:
            return fmt_size2(it[0], it[1])
    return "<SIZE2>"


def safety_override_slots(slots: Dict[str, str], items_by_region: Dict[str, list], image_infos: Dict[str, dict],
                          has_doppler_case: bool, bilateral: bool) -> Tuple[Dict[str, str], Dict[str, Any]]:
    s = dict(slots)
    combined = {}
    for items in items_by_region.values():
        for it in items:
            combined.update(it[3] if len(it) >= 4 else {})
    s["<CDFI>"] = safety_cdfi_text(combined, image_infos, has_doppler_case)
    uncertain = {r: instances_unmerged(items) for r, items in items_by_region.items()}
    if bilateral:
        for side, key in (("left", "<SIZES_L>"), ("right", "<SIZES_R>")):
            if uncertain.get(side):
                s[key] = first_size(items_by_region.get(side) or [])
        s["<SIZES>"] = f"{s['<SIZES_L>']}、{s['<SIZES_R>']}"
    elif any(uncertain.values()):
        s["<SIZES>"] = s.get("<SIZE2>", "<SIZE2>")
    return s, {"count_uncertain": uncertain, "doppler_images": doppler_images_of(combined, image_infos)}


UNSUPPORTED_NODULE_SEGMENTS = ("形态<FORM>", "内部回声<INTERNAL>", "包膜<CAPSULE>")
SIZE_SLOTS = ("<SIZE2>", "<SIZES>", "<SIZES_L>", "<SIZES_R>")
SIZE_UNAVAILABLE = "未能可靠测量"
FEATURE_CLASSES = {
    "composition": {"Cystic": "囊性", "Mixed cystic and solid": "混合性", "Solid": "实性"},
    "echogenicity": {"Anechoic": "无回声", "Hyperechoic": "高回声", "Hypoechoic": "低回声", "Isoechoic": "等回声"},
    "echogenic_foci": {"Macrocalcifications": "粗大钙化", "None": "无", "Punctate echogenic foci": "点状强回声"},
    "margin": {"Ill-defined": "边界模糊", "Smooth": "边界光滑"},
    "shape": {"Taller-than-wide": "纵横比≥1", "Wider-than-tall": "纵横比<1"},
}
FEATURE_SLOTS = {"composition": "<COMPOSITION>", "echogenicity": "<ECHO>", "echogenic_foci": "<FOCI>",
                 "margin": "<MARGIN>", "shape": "<SHAPE>"}
FEATURE_CN = {"composition": "成分", "echogenicity": "回声类别", "echogenic_foci": "强回声灶",
              "margin": "边缘", "shape": "纵横比"}
FEATURE_REASON_CN = {
    "source_image_missing": "无法对应到本病例的结节来源图像",
    "classification_missing": "没有该图像的特征分类结果",
    "classification_failed": "特征分类调用失败",
    "classification_conflict": "同一来源图像有不一致的分类记录",
    "feature_missing": "没有该项特征结果",
    "feature_failed": "该项特征分类失败",
    "unknown_label": "该项分类为未知或标签未登记",
    "label_conflict": "中英文类别标签不一致",
    "shape_boundary_unverified": "工具原标签为纵横比≥1，标签边界尚未核实，未自动写入",
}


def review_nodule_features(tool: dict, representative: str) -> Dict[str, dict]:
    records = [r for r in (tool.get("classification_results") or []) if r.get("image_id") == representative]
    source_reason = None
    if not representative or representative not in (tool.get("image_infos") or {}):
        source_reason = "source_image_missing"
    elif not records:
        source_reason = "classification_missing"
    elif len({json.dumps(r.get("classifications"), sort_keys=True, ensure_ascii=False) for r in records}) > 1:
        source_reason = "classification_conflict"
    elif not all(r.get("success") and not r.get("error") for r in records):
        source_reason = "classification_failed"
    classifications = (records[-1].get("classifications") or {}) if records else {}
    reviewed = {}
    for feature, labels in FEATURE_CLASSES.items():
        raw = classifications.get(feature) or {}
        raw = raw if isinstance(raw, dict) else {}
        en, cn = raw.get("class_name"), raw.get("class_name_cn")
        reason = source_reason
        if not reason:
            if not raw:
                reason = "feature_missing"
            elif raw.get("error") or raw.get("success") is False:
                reason = "feature_failed"
            elif en not in labels:
                if en in (None, "") and cn in labels.values():
                    en = next(k for k, v in labels.items() if v == cn)
                else:
                    reason = "unknown_label"
            if not reason and cn not in (None, "", labels[en]):
                reason = "label_conflict"
            if not reason and feature == "shape" and en == "Taller-than-wide":
                reason = "shape_boundary_unverified"
        value = ""
        if not reason:
            value = labels[en]
            if feature == "margin":
                value = {"Smooth": "光滑", "Ill-defined": "模糊"}[en]
            elif feature == "shape":
                value = "＜1"
            elif feature == "echogenic_foci" and en == "None":
                value = ""
        reviewed[feature] = {"status": "unavailable" if reason else "available", "source_image": representative,
                             "class_name": en, "display_value": value, "raw": raw,
                             "reason": reason, "reason_cn": FEATURE_REASON_CN.get(reason, "")}
    return reviewed


def feature_safe_template(tpl: str, slots: dict, reviewed: dict) -> Tuple[str, dict]:
    """Keep retrieval unchanged; render only supported feature clauses in the selected template."""
    slots = dict(slots)
    for key, token in FEATURE_SLOTS.items():
        slots[token] = reviewed[key]["display_value"]
    slots["<FORM>"] = slots["<INTERNAL>"] = slots["<CAPSULE>"] = ""
    parts = (tpl or "").rstrip("。").split("，")
    out, head = [], False
    for part in parts:
        if any(x in part for x in ("<FORM>", "<INTERNAL>", "<CAPSULE>", "形态", "包膜", "内部回声")):
            continue
        if "<ECHO>" in part or "<COMPOSITION>" in part:
            # The old banks can omit composition, or leave a bare "见" when echo is unavailable.
            if not head:
                if "<ECHO>" in part and "<COMPOSITION>" not in part:
                    part = part.replace("<ECHO>", "<COMPOSITION><ECHO>")
                if not slots["<ECHO>"] and "结节" not in part:
                    part += "结节"
                out.append(part)
                head = True
            continue
        if any(x in part for x in ("<MARGIN>", "<SHAPE>", "<FOCI>", "边界", "边缘", "纵横比", "钙化", "强回声")):
            continue
        out.append(part)
    if not head:
        out.insert(0, "甲状腺<LOC>见<COMPOSITION><ECHO>" + ("" if slots["<ECHO>"] else "结节"))
    feature_parts = []
    for token, prefix in (("<MARGIN>", "边界"), ("<SHAPE>", "纵横比"), ("<FOCI>", "内见")):
        if slots[token]:
            feature_parts.append(prefix + token)
    i = next((i for i, part in enumerate(out) if "<CDFI>" in part), len(out))
    out[i:i] = feature_parts
    return "，".join(p for p in out if p) + "。", slots


LOC_CN = {"left": "左叶", "right": "右叶", "mid": "峡部"}
UNASSIGNED_REGIONS = ("bilateral", "unknown")
_REG = r"(?:(?:双侧|左侧|右侧)叶?|双叶|两叶|左叶|右叶|峡部)"
NEG_LESION_RE = re.compile(rf"^(?P<pre>甲状腺)?(?P<regs>{_REG}(?:(?:及|、|和){_REG})*)?"
                           r"(?P<rest>(?:内|实质内)?均?未(?:探及|见|显示)(?:明确|明显)?(?:实质性)?(?:光团|占位|结节|局灶性?病变|异常回声|液性暗区).*)$")


REGION_CODE_PART = {"LL": "left", "ML": "left", "LR": "right", "MR": "right", "M": "isthmus"}   # ThyroidNoduleFusion：M切面为双侧/峡部
PART_CN = {"left": "左叶", "right": "右叶", "isthmus": "峡部"}
MEASURE_REGION = {"left_length": "LL", "left_width": "ML", "left_thickness": "ML", "right_length": "LR",
                  "right_width": "MR", "right_thickness": "MR", "isthmus": "M"}   # gland_measure各径线所用切面
DEFAULT_SCALE_MM_PER_PX = 0.15


def region_status(tool: dict) -> Dict[str, str]:
    """各部位（left、right、isthmus）的状态：nodule（有写入报告的结节）、absent（可写阴性结论）、no_images、
    conflict（图像分类提示有结节而未得到融合结节）、undetermined（M切面有未定侧的检出）。"""
    infos = tool.get("image_infos", {}) or {}
    nods = group_fused_nodules(tool)
    n_unassigned = sum(len(nods.get(r, [])) for r in UNASSIGNED_REGIONS)
    out = {}
    for part in ("left", "right", "isthmus"):
        imgs = [v or {} for v in infos.values() if REGION_CODE_PART.get((v or {}).get("region")) == part]
        if part != "isthmus" and nods.get(part):
            out[part] = "nodule"
        elif n_unassigned:
            out[part] = "undetermined"
        elif not imgs:
            out[part] = "no_images"
        elif any(v.get("has_nodule") for v in imgs):
            out[part] = "conflict"
        else:
            out[part] = "absent"
    return out


def regions_of(phrase: str) -> List[str]:
    out = []
    for w in re.findall(_REG, phrase or ""):
        for r in (("left", "right") if w[:2] in ("双侧", "双叶", "两叶") else ("left",) if w.startswith("左") else ("right",) if w.startswith("右") else ("mid",)):
            if r not in out:
                out.append(r)
    return out


def safety_nodule_template(tpl: str, slots: Dict[str, str]) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    """安全模式的结节句模板：删去无工具支持的分句，补写工具检出的强回声/钙化，尺寸不可用时如实写明。"""
    s = dict(slots)
    segs = (tpl or "").rstrip("。").split("，")
    dropped = [x for x in segs if x in UNSUPPORTED_NODULE_SEGMENTS]
    segs = [x for x in segs if x not in UNSUPPORTED_NODULE_SEGMENTS]
    foci_added = bool(s.get("<FOCI>")) and "<FOCI>" not in tpl
    if foci_added:
        i = next((k for k, x in enumerate(segs) if x.startswith("CDFI")), len(segs))
        segs.insert(i, "内见<FOCI>")
    t = "，".join(segs) + "。"
    size_unavailable = []
    for k in SIZE_SLOTS:
        if k in t and "<SIZE2>" in (s.get(k) or "<SIZE2>"):
            valid = [p for p in (s.get(k) or "").split("、") if p and "<" not in p]
            if valid:
                s[k] = "、".join(valid)
            else:
                t = t.replace("大小约" + k, "大小" + SIZE_UNAVAILABLE).replace(k, SIZE_UNAVAILABLE)
                size_unavailable.append(k)
    return t, s, {"dropped_unsupported_segments": dropped, "foci_added": foci_added, "size_unavailable": size_unavailable}


def safety_gland_negatives(sent: str, status: Dict[str, str]) -> Tuple[str, List[Dict[str, str]]]:
    """腺体句中的“未见光团”类阴性分句只保留状态为absent的部位；不指明部位的阴性分句要求三个部位都是absent。"""
    ok = lambda r: status.get("isthmus" if r == "mid" else r) == "absent"
    if all(ok(r) for r in ("left", "right", "mid")):
        return sent, []
    kept, changes = [], []
    for part in re.split(r"[，,；;]", (sent or "").rstrip("。")):
        m = NEG_LESION_RE.match(part)
        if not m:
            kept.append(part)
            continue
        mentioned = regions_of(m.group("regs")) if m.group("regs") else []
        remaining = [r for r in mentioned if ok(r)]
        if mentioned and remaining == mentioned:
            kept.append(part)
            continue
        if remaining:
            new = (m.group("pre") or "") + "及".join(LOC_CN[r] for r in remaining) + m.group("rest")
            kept.append(new)
            changes.append({"from": part, "to": new})
        else:
            changes.append({"from": part, "to": ""})
    return "，".join(p for p in kept if p) + "。", changes


SAFETY_LN_NO_IMAGES = "颈部未获得图像，淋巴结未能评估。"
IMPRESSION_STATUS_TEXT = {"absent": "未见局灶性病变", "no_images": "未获得图像，未能评估", "conflict": "有无结节未能自动判定，需人工核查",
                          "undetermined": "有无结节未能自动判定，需人工核查"}


def safety_impression(tool: dict) -> Tuple[str, Dict[str, Any]]:
    """安全模式的超声提示：按部位写结节与该部位工具最高TI-RADS等级；没有结节的部位按region_status写阴性结论或未能评估；
    不写诊断与处理建议。"""
    nods = group_fused_nodules(tool)
    tir = extract_tirads_by_region(tool)
    status = region_status(tool)
    clauses = []
    for r in ("left", "right"):
        if status[r] == "nodule":
            loc = "甲状腺" + PART_CN[r]
            clauses.append({"parts": [r], "status": "nodule", "tirads": tir.get(r),
                            "text": f"{loc}结节，符合TI-RADS{tir[r]}级" if r in tir else f"{loc}结节，TI-RADS分级未能判定"})
    if not clauses and all(v == "absent" for v in status.values()):
        clauses.append({"parts": ["left", "right", "isthmus"], "status": "absent", "tirads": None, "text": "甲状腺未见局灶性病变"})
    else:
        for st in ("absent", "no_images", "conflict", "undetermined"):
            parts = [r for r in ("left", "right", "isthmus") if status[r] == st]
            if parts:
                clauses.append({"parts": parts, "status": st, "tirads": None,
                                "text": "甲状腺" + "及".join(PART_CN[r] for r in parts) + IMPRESSION_STATUS_TEXT[st]})
    # conflict与undetermined文字相同，合并为一句
    merged = []
    for c in clauses:
        if merged and c["status"] == "undetermined" and merged[-1]["status"] == "conflict":
            merged[-1] = {**merged[-1], "parts": merged[-1]["parts"] + c["parts"], "status": "conflict+undetermined",
                          "text": "甲状腺" + "及".join(PART_CN[r] for r in merged[-1]["parts"] + c["parts"]) + IMPRESSION_STATUS_TEXT["conflict"]}
        else:
            merged.append(c)
    return "；".join(c["text"] for c in merged) + "。", {"clauses": merged, "region_status": status,
                                                        "unassigned_detections": sum(len(nods.get(r, [])) for r in UNASSIGNED_REGIONS)}


def parse_measure_status(meas: dict) -> Dict[str, Dict[str, Any]]:
    """每条径线的来源：measured（实测）、clipped（被截断，记原始值）、filled（缺切面时随机填充）、missing。"""
    m = meas.get("measurements", {}) or {}
    vals = {}
    for side, key in (("left", "left_lobe"), ("right", "right_lobe")):
        parts = [p for p in re.split(r"[×xX*]", str(m.get(key, "") or "")) if p.strip()]
        for name, p in zip(LOBE_DIMS, parts):
            try:
                vals[f"{side}_{name}"] = float(p)
            except ValueError:
                pass
    if m.get("isthmus") is not None:
        vals["isthmus"] = float(m["isthmus"])
    filled = set(meas.get("filled_dims", []) or [])
    clipped = {}
    for c in (meas.get("clipped_dims", []) or []):
        mm = re.match(r"\s*(\w+)\s*:\s*([\d.]+)\s*→\s*([\d.]+)", str(c))
        if mm:
            clipped[mm.group(1)] = (float(mm.group(2)), float(mm.group(3)))
    out = {}
    for d in ALL_DIMS:
        if d in filled:
            out[d] = {"source": "filled", "legacy_value": vals.get(d)}
        elif d in clipped:
            out[d] = {"source": "clipped", "raw": clipped[d][0], "legacy_value": clipped[d][1]}
        elif d in vals:
            out[d] = {"source": "measured", "raw": vals[d], "legacy_value": vals[d]}
        else:
            out[d] = {"source": "missing"}
    return out


def fmt_dim(d: str, v: float) -> str:
    if d == "isthmus":
        return f"{v:.1f}"
    return str(int(math.floor(v + 0.5)))


def safety_measurement(meas: dict, measure_tpl: str, plausible: Dict[str, List[float]], spacing_ids=None) -> Tuple[str, Dict[str, Any]]:
    """安全模式的测量句：实测值照写；被截断的写原始值；原始值超出合理范围、随机填充或用缺省比例尺的不写，并写明未能可靠测量。"""
    status = parse_measure_status(meas)
    region_images = meas.get("region_images", {}) or {}
    for d, st in status.items():
        kind = "isthmus" if d == "isthmus" else d.split("_", 1)[1]
        lo, hi = plausible[kind]
        img = region_images.get(MEASURE_REGION[d])
        st["image"] = img
        st["scale"] = "predicted" if (spacing_ids is not None and img in spacing_ids) else "default_0.15"
        if st["source"] in ("measured", "clipped") and st["scale"] != "predicted":
            st["printed"], st["reason"] = False, "default_scale_withheld"
        elif st["source"] in ("measured", "clipped"):
            st["printed"] = lo <= st["raw"] <= hi
            st["reason"] = "within_plausible_range" if st["printed"] else "outside_plausible_range"
            if st["source"] == "clipped" and st["printed"]:
                st["reason"] = "clipped_raw_value_restored"
        else:
            st["printed"], st["reason"] = False, ("missing_view_filled_value_withheld" if st["source"] == "filled" else "not_measured")
        st["text"] = fmt_dim(d, st["raw"]) if st["printed"] else None
    printable = all(status[d]["printed"] for d in ALL_DIMS)
    if not any(st["source"] != "missing" for st in status.values()):
        return "", {"dims": status, "mode": "no_measurement"}
    if printable and measure_tpl:
        left_mm = "×".join(status[f"left_{n}"]["text"] for n in LOBE_DIMS) + "mm"
        right_mm = "×".join(status[f"right_{n}"]["text"] for n in LOBE_DIMS) + "mm"
        s = measure_tpl
        if ("右叶大小" in s and "左叶大小" in s and s.find("右叶大小") < s.find("左叶大小")):
            s = s.replace("<SIZE3>", right_mm, 1).replace("<SIZE3>", left_mm, 1)
        else:
            s = s.replace("<SIZE3>", left_mm, 1).replace("<SIZE3>", right_mm, 1)
        s = s.replace("<NUM>", status["isthmus"]["text"])
        return s, {"dims": status, "mode": "template"}
    parts = []
    for side, label in (("left", "甲状腺左叶"), ("right", "甲状腺右叶")):
        ds = [f"{side}_{n}" for n in LOBE_DIMS]
        ok = [d for d in ds if status[d]["printed"]]
        if len(ok) == 3:
            parts.append(f"{label}大小约" + "×".join(status[d]["text"] for d in ds) + "mm")
        elif ok:
            bad = [d for d in ds if d not in ok]
            parts.append(label + "、".join(f"{DIM_CN[d.split('_', 1)[1]]}约{status[d]['text']}mm" for d in ok)
                         + "，" + "、".join(DIM_CN[d.split('_', 1)[1]] for d in bad) + "未能可靠测量")
        else:
            parts.append(f"{label}大小未能可靠测量")
    parts.append(f"峡部厚约{status['isthmus']['text']}mm" if status["isthmus"]["printed"] else "峡部厚度未能可靠测量")
    return "，".join(parts) + "。", {"dims": status, "mode": "partial"}


def strip_flow_clauses(sent: str) -> str:
    """整个病例无多普勒图像时，腺体句删去血流分句，改写为未行彩色多普勒检查。"""
    body = (sent or "").rstrip("。")
    kept = [p for p in re.split(r"[，,；;]", body) if p and not FLOW_CLAUSE_RE.search(p)]
    return "，".join(kept + ["CDFI：" + SAFETY_NO_DOPPLER_CASE]) + "。"


def nodule_evidence(items_by_region: Dict[str, list], rep_img: str, cls_by_image: Dict[str, dict], tool: dict) -> Dict[str, Any]:
    seg = {it.get("image_id"): it for it in (tool.get("segment_results", []) or []) if it.get("success")}
    inst = []
    for region, items in items_by_region.items():
        for it in items:
            imgs = list((it[3] if len(it) >= 4 else {}).keys())
            inst.append({"region": region, "w_mm": round(it[0], 2), "h_mm": round(it[1], 2), "size_text": fmt_size2(it[0], it[1]) if it[0] > 0 and it[1] > 0 else None,
                         "image_ids": imgs,
                         "segment": [{k: seg[i].get(k) for k in ("image_id", "probability_malignant", "tirads_level", "tirads_confidence", "tirads_probabilities", "nodule_area_pixels")} for i in imgs if i in seg]})
    return {"representative_image": rep_img, "classification": cls_by_image.get(rep_img, {}) or {}, "instances": inst}


def safe_internal(composition_cn: str, echo_cn: str) -> str:
    c = composition_cn or ""
    e = echo_cn or ""
    if ("混合" in c) or ("液实" in c):
        return "欠均匀"
    if ("无回声" in e) or ("囊" in c):
        return "均匀"
    return "尚均匀"

def region_to_loc(region: str) -> str:
    if region == "left":
        return "左叶"
    if region == "right":
        return "右叶"
    if region == "mid":
        return "峡部"
    return "叶"

def normalize_nodule_sentence_prefix(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return s
    if s.startswith(("左叶", "右叶", "峡部", "左侧叶", "右侧叶")) and (not s.startswith("甲状腺")):
        return "甲状腺" + s
    return s

def fill_template(tpl: str, slots: Dict[str, str]) -> str:
    out = tpl or ""
    for k, v in slots.items():
        out = out.replace(k, v)

    # remove remaining placeholders
    out = PLACEHOLDER_RE.sub("", out)

    # cleanup punctuation artifacts
    out = out.replace("，，", "，").replace("，。", "。").replace("。。", "。")
    out = out.replace("：，", "：").replace("大小约，", "大小约")
    out = re.sub(r"位于[，、]\s*", "位于", out)
    out = out.replace("位于。", "。")
    out = out.strip("，;； ")

    if out and (not out.endswith("。")):
        out += "。"
    return out

# --------------------------
# Extract tool facts
# --------------------------

def extract_cls_by_image(tool: dict) -> Dict[str, dict]:
    out = {}
    for it in (tool.get("classification_results", []) or []):
        if not it.get("success"):
            continue
        img = it.get("image_id")
        out[img] = it.get("classifications", {}) or {}
    return out

def extract_tirads_by_image(tool: dict) -> Dict[str, int]:
    out = {}
    for it in (tool.get("segment_results", []) or []):
        if not it.get("success"):
            continue
        img = it.get("image_id")
        t = it.get("tirads_level", None)
        if isinstance(t, int):
            out[img] = t
    return out


def extract_tirads_by_region(tool: dict) -> Dict[str, int]:
    """
    获取每个区域（left/right/mid）的最大 TI-RADS 等级

    Returns:
        Dict mapping region ('left', 'right', 'mid') -> max TI-RADS level
    """
    tirads_by_image = extract_tirads_by_image(tool)
    nods_by_region = group_fused_nodules(tool)

    region_max = {}
    for region, nodules in nods_by_region.items():
        max_t = 0
        for w, h, src_img, images_map in nodules:
            for img_id in images_map.keys():
                t = tirads_by_image.get(img_id, 0)
                if t > max_t:
                    max_t = t
        if max_t > 0:
            region_max[region] = max_t

    return region_max


def fill_impression_tirads(imp_text: str, nodule_dbg: Dict[str, Any], tool: dict) -> str:
    """
    填充 impression 中的 <T> 占位符为实际 TI-RADS 等级

    每个 <T> 根据其前面最近出现的区域关键字（左叶/右叶/峡部）来决定
    应填充哪个区域的 TI-RADS 值，而非使用全局最大值。

    Args:
        imp_text: 超声提示文本（可能包含 <T>）
        nodule_dbg: 结节调试信息，包含 'picked' 列表
        tool: 原始工具调用结果

    Returns:
        填充后的超声提示文本
    """
    if "<T>" not in imp_text:
        return imp_text

    # 获取每个区域的 TI-RADS
    tirads_by_region = extract_tirads_by_region(tool)

    # 计算全局 fallback：所有区域最大 TI-RADS
    fallback_tirads = max(tirads_by_region.values()) if tirads_by_region else 3

    # 逐个 <T> 占位符替换，根据前文区域关键字决定对应 TI-RADS
    result_parts = []
    remaining = imp_text
    while "<T>" in remaining:
        idx = remaining.index("<T>")
        prefix = remaining[:idx]       # <T> 前面的文本
        after  = remaining[idx + 3:]   # <T> 后面的文本

        # 在 prefix 中查找最近的区域关键字
        region = _find_nearest_region_in_text(prefix)

        if region and region in tirads_by_region:
            tirads_val = tirads_by_region[region]
        else:
            tirads_val = fallback_tirads

        result_parts.append(prefix)
        result_parts.append(str(tirads_val))
        remaining = after

    result_parts.append(remaining)
    return "".join(result_parts)


def _find_nearest_region_in_text(text: str) -> Optional[str]:
    """
    在文本中查找最后（最近）出现的区域关键字，返回对应的区域标识。

    Returns: 'left', 'right', 'mid', or None
    """
    # 区域关键字 -> 区域标识，按长度降序避免子串匹配问题
    keywords = [
        ("左侧叶", "left"), ("右侧叶", "right"),
        ("左叶", "left"), ("右叶", "right"),
        ("左侧", "left"), ("右侧", "right"),
        ("峡部", "mid"),
    ]

    best_pos = -1
    best_region = None
    for kw, region in keywords:
        pos = text.rfind(kw)
        if pos > best_pos:
            best_pos = pos
            best_region = region

    return best_region

def group_fused_nodules(tool: dict) -> Dict[str, List[Tuple[float, float, str, Dict[str, List]]]]:
    """
    Returns: Dict mapping region -> list of (w_mm, h_mm, representative_img_id, images_map)
    """
    fusion = tool.get("fusion_result", {}) or {}
    fused = fusion.get("fused_nodules", []) or []
    nods = defaultdict(list)
    for n in fused:
        region = n.get("region", "unknown")
        size = n.get("size", {}) or {}
        w = float(size.get("horizontal_mm", 0.0) or 0.0)
        h = float(size.get("vertical_mm", 0.0) or 0.0)
        images_map = n.get("images_map", {}) or {}
        src_img = next(iter(images_map.keys()), "")
        nods[region].append((w, h, src_img, images_map))
    for r in list(nods.keys()):
        nods[r] = sorted(nods[r], key=lambda x: max(x[0], x[1]), reverse=True)
    return nods

# --------------------------
# Nodule retrieval: BM25(topk doc) + rerank + fill
# --------------------------

def bm25_topk_docs(bank_type: Dict[str, Any], query: str, k: int = 7,
                   tokenizer=None) -> List[Tuple[int, float]]:
    """
    BM25 top-k retrieval.

    Args:
        tokenizer: 可选的自定义分词函数。默认使用 tokenize_for_bank。
                   对结节模板库应传入 simple_query_tokens 以匹配其子句索引。
    """
    idf = bank_type.get("idf", {}) or {}
    docs_counts = bank_type.get("docs_counts", []) or []
    tok_fn = tokenizer or tokenize_for_bank
    q_tokens = tok_fn(query)
    if not q_tokens:
        return []

    scored = []
    for i, dc in enumerate(docs_counts):
        doc_counter = _doc_counter_from_docs_counts_item(dc)
        score = 0.0
        for w in set(q_tokens):
            tf = doc_counter.get(w, 0)
            if tf <= 0:
                continue
            score += idf.get(w, 0.0) * (tf / (tf + 1.2))
        scored.append((i, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]

def docidx_to_template_id(nodule_bank_type, doc_idx: int):
    """
    结节模板库：
      - doc2template: list[str]  (长度=docs_counts长度)
      - index_docs: list[str]    (不提供 doc_id/template_id)
    """
    doc2tpl = nodule_bank_type.get("doc2template")
    if isinstance(doc2tpl, list):
        if 0 <= doc_idx < len(doc2tpl):
            return doc2tpl[doc_idx]
        return None

    if isinstance(doc2tpl, dict):
        # 兼容旧版 dict 映射
        if str(doc_idx) in doc2tpl:
            return doc2tpl[str(doc_idx)]
        if doc_idx in doc2tpl:
            return doc2tpl[doc_idx]
        return None

    return None

def template_id_to_text(nodule_bank_type: Dict[str, Any], template_id: str) -> Optional[str]:
    for e in (nodule_bank_type.get("entries", []) or []):
        if e.get("template_id") == template_id:
            return e.get("template_text")
    return None

def extract_placeholders(tpl: str) -> List[str]:
    return list(sorted(set(PLACEHOLDER_RE.findall(tpl or ""))))

def slot_compat_score(tpl_text: str, facts: Dict[str, Any], slots: Dict[str, str] = None) -> float:
    """
    计算模板与当前结节特征的兼容性分数

    Args:
        tpl_text: 模板文本
        facts: 结节事实（is_bilateral, total_nodules, has_foci）
        slots: 当前结节的 slot 值（用于回声类型匹配）
    """
    s = 0.0
    t = tpl_text or ""
    ph = extract_placeholders(t)
    slots = slots or {}

    is_bi = facts.get("is_bilateral", False)
    total_n = facts.get("total_nodules", 0)
    has_foci = facts.get("has_foci", False)

    if ("双侧" in t) or ("<SIZES_L>" in t) or ("<SIZES_R>" in t):
        if not is_bi:
            s -= 2.0
    else:
        if is_bi:
            s -= 0.2

    if ("多个" in t) or ("多发" in t):
        if total_n <= 1:
            s -= 0.6
    else:
        if total_n >= 3:
            s -= 0.2

    if "<FOCI>" in ph and (not has_foci):
        s -= 0.8

    # ---- 新增：回声类型匹配惩罚 ----
    expected_echo = slots.get("<ECHO>", "")
    expected_comp = slots.get("<COMPOSITION>", "")

    # 模板中包含固定回声描述（非占位符）时进行匹配检查
    # 无回声/囊性结节 vs 实性/实质性光团模板
    tpl_is_cystic = ("无回声" in t) or ("囊性" in t) or ("囊肿" in t)
    tpl_is_solid = ("实质性" in t) or ("实性" in t) or ("低回声" in t and "无回声" not in t)

    pred_is_cystic = ("无回声" in expected_echo) or ("囊性" in expected_comp)
    pred_is_solid = ("实性" in expected_comp) or ("实质性" in expected_comp) or \
                    (expected_echo in ("低回声", "高回声", "等回声") and not pred_is_cystic)

    # 严格惩罚：预测囊性但模板是实性
    if pred_is_cystic and tpl_is_solid and not tpl_is_cystic:
        s -= 5.0

    # 严格惩罚：预测实性但模板是囊性
    if pred_is_solid and tpl_is_cystic and not tpl_is_solid:
        s -= 5.0

    # 奖励：模板使用占位符 <ECHO>（更通用）
    if "<ECHO>" in ph:
        s += 0.5

    return s


def build_query_text_for_region(slots: Dict[str, str], n_multi: bool) -> str:
    loc = slots.get("<LOC>", "左叶")
    comp = slots.get("<COMPOSITION>", "")
    echo = slots.get("<ECHO>", "低回声")
    margin = slots.get("<MARGIN>", "清")
    form = slots.get("<FORM>", "规则")
    internal = slots.get("<INTERNAL>", "欠均匀")
    shape = slots.get("<SHAPE>", "＜1")
    foci = slots.get("<FOCI>", "")
    cdfi = slots.get("<CDFI>", "其内未见血流信号")

    multi = "见多个" if n_multi else "见"
    size_piece = "大小约<SIZE2>等" if n_multi else "大小约<SIZE2>"
    txt = f"甲状腺{loc}{multi}{comp}{echo}，{size_piece}，边界{margin}，形态{form}，内部回声{internal}，纵横比{shape}，"

    if foci:
        txt += f"内见{foci}，"
    txt += f"CDFI：{cdfi}。"
    return txt

def build_query_text_bilateral(slots: Dict[str, str]) -> str:
    comp = slots.get("<COMPOSITION>", "")
    echo = slots.get("<ECHO>", "低回声")
    margin = slots.get("<MARGIN>", "清")
    cdfi = slots.get("<CDFI>", "其内未见血流信号")
    return f"双侧甲状腺见{comp}{echo}，左叶大小约<SIZE2>，右叶大小约<SIZE2>，边界{margin}，CDFI：{cdfi}。"

def build_region_slots(
    region: str,
    items: List[Tuple[float, float, str, Dict[str, List]]],
    cls_by_image: Dict[str, dict],
    image_infos: Dict[str, dict],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    loc = region_to_loc(region)
    rep_img = items[0][2] if items else ""
    cls = cls_by_image.get(rep_img, {}) or {}

    composition_cn = (cls.get("composition", {}) or {}).get("class_name_cn", "") or ""
    echo_cn = (cls.get("echogenicity", {}) or {}).get("class_name_cn", "") or ""
    foci_cn = (cls.get("echogenic_foci", {}) or {}).get("class_name_cn", "") or ""
    margin_cn = (cls.get("margin", {}) or {}).get("class_name_cn", "") or ""
    shape_cn = (cls.get("shape", {}) or {}).get("class_name_cn", "") or ""

    margin = map_margin(margin_cn)
    form = map_form(margin_cn)
    shape = map_shape(shape_cn) or "＜1"
    foci = map_foci(foci_cn)

    # 合并该区域所有结节的images_map来决定CDFI
    combined_images_map = {}
    for item in items:
        if len(item) >= 4:
            for img_id, nodule_indices in item[3].items():
                combined_images_map[img_id] = nodule_indices
    cdfi = decide_cdfi(combined_images_map, image_infos)

    internal = safe_internal(composition_cn, echo_cn)

    sizes = []
    for item in items:
        w, h = item[0], item[1]
        if w > 0 and h > 0:
            sizes.append(fmt_size2(w, h))
    if not sizes:
        sizes = ["<SIZE2>"]

    sizes_text = "、".join(sizes)
    primary_size = sizes[0]

    slots = {
        "<LOC>": loc,
        "<COMPOSITION>": composition_cn,
        "<ECHO>": echo_cn or "低回声",
        "<SIZE2>": primary_size,
        "<SIZES>": sizes_text,
        "<MARGIN>": margin,
        "<FORM>": form,
        "<INTERNAL>": internal,
        "<FOCI>": foci,
        "<SHAPE>": shape,
        "<CDFI>": cdfi,
    }
    facts_r = {
        "region": region,
        "has_foci": bool(foci),
        "total_nodules": len(items),
    }
    return slots, facts_r


def build_bilateral_slots(
    nods_by_region: Dict[str, List[Tuple[float, float, str, Dict[str, List]]]],
    cls_by_image: Dict[str, dict],
    image_infos: Dict[str, dict],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    left_items = nods_by_region.get("left", []) or []
    right_items = nods_by_region.get("right", []) or []
    mid_items = nods_by_region.get("mid", []) or []

    def sizes_of(items):
        ss = []
        for item in items:
            w, h = item[0], item[1]
            if w > 0 and h > 0:
                ss.append(fmt_size2(w, h))
        return "、".join(ss) if ss else "<SIZE2>"

    sizes_l = sizes_of(left_items)
    sizes_r = sizes_of(right_items)

    all_items = []
    for r in ("left", "right", "mid"):
        for it in (nods_by_region.get(r, []) or []):
            all_items.append((r, it[0], it[1], it[2], it[3] if len(it) >= 4 else {}))
    all_items.sort(key=lambda x: max(x[1], x[2]), reverse=True)

    rep_region = all_items[0][0] if all_items else "left"
    rep_img = all_items[0][3] if all_items else ""
    rep_loc = region_to_loc(rep_region)

    cls = cls_by_image.get(rep_img, {}) or {}
    composition_cn = (cls.get("composition", {}) or {}).get("class_name_cn", "") or ""
    echo_cn = (cls.get("echogenicity", {}) or {}).get("class_name_cn", "") or ""
    foci_cn = (cls.get("echogenic_foci", {}) or {}).get("class_name_cn", "") or ""
    margin_cn = (cls.get("margin", {}) or {}).get("class_name_cn", "") or ""
    shape_cn = (cls.get("shape", {}) or {}).get("class_name_cn", "") or ""

    margin = map_margin(margin_cn)
    form = map_form(margin_cn)
    shape = map_shape(shape_cn) or "＜1"
    foci = map_foci(foci_cn)

    # 合并所有结节的images_map来决定CDFI
    combined_images_map = {}
    for item in all_items:
        if len(item) >= 5:
            for img_id, nodule_indices in item[4].items():
                combined_images_map[img_id] = nodule_indices
    cdfi = decide_cdfi(combined_images_map, image_infos)

    internal = safe_internal(composition_cn, echo_cn)

    slots = {
        "<LOC>": rep_loc,
        "<COMPOSITION>": composition_cn,
        "<ECHO>": echo_cn or "低回声",
        "<SIZES_L>": sizes_l,
        "<SIZES_R>": sizes_r,
        "<SIZES>": f"{sizes_l}、{sizes_r}",
        "<MARGIN>": margin,
        "<FORM>": form,
        "<INTERNAL>": internal,
        "<FOCI>": foci,
        "<SHAPE>": shape,
        "<CDFI>": cdfi,
    }
    facts = {
        "is_bilateral": True,
        "total_nodules": len(left_items) + len(right_items) + len(mid_items),
        "has_foci": bool(foci),
    }
    return slots, facts

def pick_best_nodule_template(
    nodule_bank_type: Dict[str, Any],
    query: str,
    facts: Dict[str, Any],
    slots: Dict[str, str] = None,
    topk_docs: int = 7,
) -> Optional[str]:
    """
    从 nodule_bank 中选择最佳模板

    使用 simple_query_tokens 进行子句级分词，与结节模板库索引一致。
    这种粗粒度分词让 BM25 做结构性匹配而非内容匹配。

    Args:
        nodule_bank_type: nodule_bank 的 seen_nodule 类型数据
        query: 构建的 query 文本
        facts: 结节事实信息
        slots: 当前结节的 slot 值（用于回声类型匹配）
        topk_docs: BM25 top-k 数量
    """
    entries = nodule_bank_type.get("entries", []) or []
    if not entries:
        return None

    slots = slots or {}

    # 使用 simple_query_tokens 匹配结节模板库的子句级索引
    top_docs = bm25_topk_docs(nodule_bank_type, delex_text(query), k=topk_docs,
                              tokenizer=simple_query_tokens)
    if not top_docs:
        return entries[0].get("template_text")

    best_per_tpl: Dict[str, float] = {}
    for doc_idx, bm25_score in top_docs:
        tpl_id = docidx_to_template_id(nodule_bank_type, doc_idx)
        if not tpl_id:
            continue
        prev = best_per_tpl.get(tpl_id)
        if (prev is None) or (bm25_score > prev):
            best_per_tpl[tpl_id] = bm25_score

    # 关键：如果映射完全失败，直接回退最频模板
    if not best_per_tpl:
        return entries[0].get("template_text")

    best_tpl = None
    best_score = -1e18
    for tpl_id, bm25_score in best_per_tpl.items():
        tpl_text = template_id_to_text(nodule_bank_type, tpl_id)
        if not tpl_text:
            continue
        score = bm25_score + slot_compat_score(tpl_text, facts, slots)
        if score > best_score:
            best_score = score
            best_tpl = tpl_text

    return best_tpl or entries[0].get("template_text")


def build_nodule_block(tool: dict, nodule_bank: dict, policy: str = "legacy") -> Tuple[str, Dict[str, Any]]:
    """
    return: (nodule_block_text, debug_info)
    policy="safety"：模板检索不变（查询用legacy槽位），只改写入的血流与尺寸槽位；debug中记录每句的出处。
    """
    nods_by_region = group_fused_nodules(tool)
    if not nods_by_region:
        return "", {"picked": []}

    cls_by_image = extract_cls_by_image(tool)
    image_infos = tool.get("image_infos", {}) or {}

    left_items = nods_by_region.get("left", []) or []
    right_items = nods_by_region.get("right", []) or []
    mid_items = nods_by_region.get("mid", []) or []
    total_n = len(left_items) + len(right_items) + len(mid_items)
    is_bi = bool(left_items) and bool(right_items)

    bank_type = (nodule_bank.get("types", {}) or {}).get("seen_nodule", {}) or {}
    if not bank_type:
        return "", {"picked": []}
    has_dop = case_has_doppler(image_infos)

    def fill_slots(slots, items_by_region, bilateral):
        if policy == "safety":
            return safety_override_slots(slots, items_by_region, image_infos, has_dop, bilateral)
        combined = {}
        for items in items_by_region.values():
            for it in items:
                combined.update(it[3] if len(it) >= 4 else {})
        return slots, {"count_uncertain": {r: instances_unmerged(items) for r, items in items_by_region.items()},
                       "doppler_images": doppler_images_of(combined, image_infos)}

    def render(tpl, slots, items_by_region, bilateral, representative):
        filled, basis = fill_slots(slots, items_by_region, bilateral)
        if policy == "safety":
            reviewed = review_nodule_features(tool, representative)
            for key, token in FEATURE_SLOTS.items():
                filled[token] = reviewed[key]["display_value"]
            tpl, filled, notes = safety_nodule_template(tpl, filled)
            basis.update(notes)
            tpl, filled = feature_safe_template(tpl, filled, reviewed)
            basis["feature_review"] = reviewed
        return fill_template(tpl, filled), filled, basis

    picked_debug = []
    sents: List[str] = []

    # 1) bilateral try
    if is_bi:
        bi_slots, bi_facts = build_bilateral_slots(nods_by_region, cls_by_image, image_infos)
        bi_query = build_query_text_bilateral(bi_slots)
        bi_tpl = pick_best_nodule_template(bank_type, bi_query, bi_facts, slots=bi_slots, topk_docs=9)

        if bi_tpl and (("双侧" in bi_tpl) or ("<SIZES_L>" in bi_tpl) or ("<SIZES_R>" in bi_tpl)):
            by_region = {"left": left_items, "right": right_items}
            rep_all = sorted([(r, it) for r, its in by_region.items() for it in its], key=lambda x: max(x[1][0], x[1][1]), reverse=True)
            representative = rep_all[0][1][2] if rep_all else ""
            sent, filled, basis = render(bi_tpl, bi_slots, by_region, True, representative)
            sent = normalize_nodule_sentence_prefix(detok_tokenized(sent))
            sents.append(sent)
            rep_all = sorted([(r, it) for r, its in by_region.items() for it in its], key=lambda x: max(x[1][0], x[1][1]), reverse=True)
            picked_debug.append({"mode": "bilateral", "tpl": bi_tpl, "query": bi_query, "sentence": sent, "slots": filled, "basis": basis,
                                 "evidence": nodule_evidence(by_region, rep_all[0][1][2] if rep_all else "", cls_by_image, tool)})

            # mid optional extra sentence
            if mid_items:
                slots_mid, _ = build_region_slots("mid", mid_items, cls_by_image, image_infos)
                q_mid = build_query_text_for_region(slots_mid, n_multi=(len(mid_items) > 1))
                facts_mid = {"is_bilateral": False, "total_nodules": len(mid_items), "has_foci": bool(slots_mid.get("<FOCI>", ""))}
                tpl_mid = pick_best_nodule_template(bank_type, q_mid, facts_mid, slots=slots_mid, topk_docs=7)
                if tpl_mid:
                    sm, filled_mid, basis_mid = render(tpl_mid, slots_mid, {"mid": mid_items}, False, mid_items[0][2])
                    sm = normalize_nodule_sentence_prefix(detok_tokenized(sm))
                    sents.append(sm)
                    picked_debug.append({"mode": "mid", "tpl": tpl_mid, "query": q_mid, "sentence": sm, "slots": filled_mid, "basis": basis_mid,
                                         "evidence": nodule_evidence({"mid": mid_items}, mid_items[0][2], cls_by_image, tool)})

            return "\n".join([x for x in sents if x]), {"picked": picked_debug}

    # 2) per-region
    for region in ("left", "right", "mid"):
        items = nods_by_region.get(region, []) or []
        if not items:
            continue
        slots, facts_r = build_region_slots(region, items, cls_by_image, image_infos)
        query = build_query_text_for_region(slots, n_multi=(len(items) > 1))
        facts = {
            "is_bilateral": False,
            "total_nodules": total_n,
            "has_foci": bool(slots.get("<FOCI>", "")),
        }
        facts.update(facts_r)

        tpl = pick_best_nodule_template(bank_type, query, facts, slots=slots, topk_docs=9)
        if not tpl:
            continue
        sent, filled, basis = render(tpl, slots, {region: items}, False, items[0][2])
        sent = normalize_nodule_sentence_prefix(detok_tokenized(sent))
        sents.append(sent)
        picked_debug.append({"mode": region, "tpl": tpl, "query": query, "sentence": sent, "slots": filled, "basis": basis,
                             "evidence": nodule_evidence({region: items}, items[0][2], cls_by_image, tool)})

    return "\n".join([x for x in sents if x]), {"picked": picked_debug}

# --------------------------
# Impression generation: template retrieval with rule-based fallback
# --------------------------

def build_imp_rule_based(tool: dict, tirads_by_image: Dict[str, int]) -> str:
    """规则生成超声提示（作为后备方案）"""
    region_max = {}
    fusion = tool.get("fusion_result", {}) or {}
    fused = fusion.get("fused_nodules", []) or []
    for n in fused:
        region = n.get("region", "unknown")
        images_map = n.get("images_map", {}) or {}
        tvals = []
        for img in images_map.keys():
            if img in tirads_by_image:
                tvals.append(tirads_by_image[img])
        if not tvals:
            continue
        region_max[region] = max(region_max.get(region, 0), max(tvals))

    if not region_max:
        return "甲状腺未见局灶性病变。"

    parts = []
    for region in ("left", "right", "mid"):
        if region not in region_max:
            continue
        t = region_max[region]
        loc = "甲状腺左叶" if region == "left" else ("甲状腺右叶" if region == "right" else "甲状腺峡部")
        parts.append(f"{loc}结节，符合TI-RADS {t}级；")

    if ("left" in region_max) and ("right" not in region_max):
        parts.append("甲状腺右叶及峡部未见局灶性病变。")
    elif ("right" in region_max) and ("left" not in region_max):
        parts.append("甲状腺左叶及峡部未见局灶性病变。")
    else:
        if parts and parts[-1].endswith("；"):
            parts[-1] = parts[-1][:-1] + "。"

    text = "".join(parts)
    if not text.endswith("。"):
        text = text.rstrip("；") + "。"
    return text


def build_imp_template_based(findings_text: str, impression_bank: dict) -> Tuple[str, float, bool]:
    """
    模板检索生成超声提示

    Args:
        findings_text: 超声发现文本
        impression_bank: impression_template_bank.json 内容

    Returns:
        (impression_text, score, success) - 超声提示、匹配分数和是否成功使用模板
    """
    if not impression_bank or not impression_bank.get("entries"):
        return "", 0.0, False

    if not impression_bank.get("docs_counts"):
        return "", 0.0, False

    imp_text, score = bm25_pick_impression(impression_bank, findings_text)

    if not imp_text:
        return "", score, False

    return imp_text, score, True

# --------------------------
# Build report
# --------------------------

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_report(
    tool: dict,
    template_bank: dict,
    nodule_bank: dict,
    impression_bank: Optional[dict] = None,
    impression_clause_bank: Optional[dict] = None,
    use_template_imp: bool = True,
    policy: str = "legacy",
    plausible: Optional[Dict[str, List[float]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """policy="legacy"与发布版逐字相同；policy="safety"见文件开头的说明（plausible为各径线的合理范围，安全模式必需）。"""
    if policy not in ("legacy", "safety"):
        raise ValueError("policy must be 'legacy' or 'safety'")
    if policy == "safety" and not plausible:
        raise ValueError("safety policy needs plausible measurement ranges")
    types = template_bank.get("types", {}) or {}
    image_infos_all = tool.get("image_infos", {}) or {}
    has_dop_case = case_has_doppler(image_infos_all)

    # measure
    meas = tool.get("gland_measure_result", {}) or {}
    meas_txt = (meas.get("measurement_text", "") or "").strip()
    measure_sent = ""
    measure_tpl = ""
    if meas_txt and ("seen_measure" in types):
        measure_tpl = bm25_pick(types["seen_measure"], delex_text(meas_txt))

    m = meas.get("measurements", {}) or {}
    left = (m.get("left_lobe", "") or "")
    right = (m.get("right_lobe", "") or "")
    isth = m.get("isthmus", None)

    if measure_tpl and left and right and isth is not None:
        left_mm = f"{left}mm"
        right_mm = f"{right}mm"
        isth_mm = f"{float(isth):.1f}"
        s = measure_tpl
        # replace two <SIZE3> in correct order
        if ("右叶大小" in s and "左叶大小" in s and s.find("右叶大小") < s.find("左叶大小")):
            s = s.replace("<SIZE3>", right_mm, 1).replace("<SIZE3>", left_mm, 1)
        else:
            s = s.replace("<SIZE3>", left_mm, 1).replace("<SIZE3>", right_mm, 1)
        s = s.replace("<NUM>", isth_mm)
        measure_sent = s
    else:
        measure_sent = meas_txt

    measure_info = {"dims": parse_measure_status(meas), "mode": "legacy"}
    if policy == "safety":
        measure_sent, measure_info = safety_measurement(meas, measure_tpl, plausible,
                                                        {x.get("image_id") for x in (tool.get("spacing_results", []) or []) if x.get("success")})

    measure_sent = detok_tokenized(measure_sent)
    if measure_sent and not measure_sent.endswith("。"):
        measure_sent += "。"

    # gland
    cap = tool.get("gland_caption", {}) or {}
    gland_caption = (cap.get("caption", "") or "").strip()
    gland_sent = ""
    gland_tpl = ""
    if gland_caption and ("seen_gland" in types):
        gland_tpl = bm25_pick(types["seen_gland"], delex_text(gland_caption))
        gland_sent = gland_tpl or gland_caption
    else:
        gland_sent = gland_caption

    gland_sent = detok_tokenized(gland_sent)
    if gland_sent and not gland_sent.endswith("。"):
        gland_sent += "。"
    gland_flow_replaced = False
    gland_neg_changes: List[Dict[str, str]] = []
    if policy == "safety" and gland_sent:
        gland_sent, gland_neg_changes = safety_gland_negatives(gland_sent, region_status(tool))
    if policy == "safety" and gland_sent and not has_dop_case and FLOW_CLAUSE_RE.search(gland_sent):
        gland_sent = strip_flow_clauses(gland_sent)
        gland_flow_replaced = True

    # nodule
    nodule_block, nodule_dbg = build_nodule_block(tool, nodule_bank, policy=policy)

    # ln
    nkl = tool.get("nkl_results", []) or []
    has_ln = any((it.get("success") and it.get("has_lymph_node") is True) for it in nkl)

    ln_tpl = ""  # 确保 ln_tpl 始终被初始化
    if has_ln:
        # 存在异常淋巴结时，直接使用固定文本
        ln_sent = "双侧颈动脉周围探及异常肿大淋巴结。"
        ln_tpl = ln_sent
    else:
        # 无异常淋巴结时，用 BM25 检索模板
        ln_query = "双侧颈动脉周围未见异常肿大淋巴结。"
        if "seen_ln" in types:
            ln_tpl = bm25_pick(types["seen_ln"], ln_query)
        ln_sent = detok_tokenized(ln_tpl or ln_query)
        if ln_sent and not ln_sent.endswith("。"):
            ln_sent += "。"
    ln_status = "positive" if has_ln else ("negative" if any(it.get("success") for it in nkl) else "no_images")
    if policy == "safety" and ln_status == "no_images":
        ln_sent, ln_tpl = SAFETY_LN_NO_IMAGES, ""

    # 构建超声发现部分
    findings_lines = []
    if measure_sent:
        findings_lines.append(measure_sent)
    if gland_sent:
        findings_lines.append(gland_sent)
    if nodule_block:
        findings_lines.extend([x for x in nodule_block.split("\n") if x.strip()])
    findings_lines.append(ln_sent)

    findings_text = "\n".join(findings_lines)

    # 超声提示
    imp_text = ""
    imp_tpl = ""
    imp_source = "rule"
    imp_score = 0.0
    imp_query_tokens = []
    imp_clause_debug = []

    # 提取结节检索时使用的 delex query（与 clause bank 索引格式一致）
    nodule_queries = []
    picked = nodule_dbg.get("picked", []) or []
    for p in picked:
        q = p.get("query", "")
        if q:
            nodule_queries.append(q)

    # 优先使用 impression_clause_bank（基于子句的检索）
    if use_template_imp and impression_clause_bank and nodule_queries:
        clauses, imp_clause_debug = bm25_pick_impression_clauses(
            impression_clause_bank, nodule_queries, top_k=3
        )
        if clauses:
            imp_text = "".join(clauses)
            imp_tpl = ";".join(clauses)
            imp_source = "clause_bank"
            imp_score = len(clauses)  # 使用子句数量作为 score

    # 回退到原有的 impression_bank（整块检索）
    if not imp_text and use_template_imp and impression_bank and nodule_block:
        nodule_query = nodule_block
        imp_query_tokens = tokenize_for_bank(nodule_query)
        if imp_query_tokens:
            imp_text, imp_score, success = build_imp_template_based(nodule_query, impression_bank)
            if success:
                imp_tpl = imp_text
                imp_source = "template"

    if not imp_text:
        # 回退到规则生成（无结节时返回"甲状腺未见局灶性病变。"）
        tirads_by_image = extract_tirads_by_image(tool)
        imp_text = detok_tokenized(build_imp_rule_based(tool, tirads_by_image))
        imp_source = "rule"

    # 后处理：填充 <T> 占位符为实际 TI-RADS 等级
    imp_text = fill_impression_tirads(imp_text, nodule_dbg, tool)
    imp_info: Dict[str, Any] = {}
    if policy == "safety":
        imp_text, imp_info = safety_impression(tool)
        imp_source, imp_tpl = "evidence_rule", ""

    # assemble
    lines = ["超声所见："]
    lines.extend(findings_lines)
    lines.append("")
    lines.append("超声提示：")
    lines.append(imp_text)

    debug = {
        "measure_tpl": measure_tpl,
        "gland_tpl": gland_tpl,
        "ln_tpl": ln_tpl,
        "imp_tpl": imp_tpl,
        "imp_source": imp_source,
        "imp_score": imp_score,
        "imp_query_tokens": imp_query_tokens,
        "imp_clause_debug": imp_clause_debug,
        "nodule_pick": nodule_dbg.get("picked", []),
    }
    # 出处：每个报告单元对应的工具输出（两种policy都输出；只是记录，不影响文字）
    units = []
    if measure_sent:
        units.append({"unit": "measurement", "text": measure_sent, "template": measure_tpl, "measurement": measure_info,
                      "region_images": meas.get("region_images", {}) or {}})
    if gland_sent:
        units.append({"unit": "gland", "text": gland_sent, "template": gland_tpl, "caption": gland_caption,
                      "caption_images": [x.get("image_id") for x in (cap.get("selected_images", []) or [])],
                      "case_has_doppler": has_dop_case, "flow_clause_replaced": gland_flow_replaced, "negative_clause_changes": gland_neg_changes})
    for pk in nodule_dbg.get("picked", []) or []:
        units.append({"unit": "nodule", "mode": pk.get("mode"), "text": pk.get("sentence"), "template": pk.get("tpl"),
                      "slots": pk.get("slots"), "basis": pk.get("basis"), "evidence": pk.get("evidence")})
    units.append({"unit": "lymph_node", "text": ln_sent, "template": ln_tpl, "status": ln_status,
                  "nkl": [{"image": Path(str(it.get("image_path", ""))).name, "has_lymph_node": it.get("has_lymph_node"),
                           "confidence": it.get("confidence"), "probabilities": it.get("probabilities")} for it in nkl]})
    units.append({"unit": "impression", "text": imp_text, "source": imp_source, "template": imp_tpl,
                  "tirads_by_region": extract_tirads_by_region(tool), **imp_info})
    debug["units"] = units
    debug["policy"] = policy
    return "\n".join(lines).strip(), debug


def render_used_templates(debug: Dict[str, Any]) -> str:
    lines = []
    lines.append("===TEMPLATES_USED (UNFILLED) ===")

    mt = (debug.get("measure_tpl") or "").strip()
    gt = (debug.get("gland_tpl") or "").strip()
    lt = (debug.get("ln_tpl") or "").strip()
    it = (debug.get("imp_tpl") or "").strip()
    imp_source = debug.get("imp_source", "rule")

    if mt:
        lines.append("[seen_measure]")
        lines.append(mt)
    if gt:
        lines.append("[seen_gland]")
        lines.append(gt)
    if lt:
        lines.append("[seen_ln]")
        lines.append(lt)

    imp_score = debug.get("imp_score", 0.0)
    imp_query_tokens = debug.get("imp_query_tokens", [])
    imp_clause_debug = debug.get("imp_clause_debug", [])

    lines.append(f"[impression] source={imp_source} score={imp_score:.4f}")

    # 展示 clause_bank 检索的调试信息（无论最终是否使用 clause_bank）
    if imp_clause_debug:
        lines.append("  --- clause retrieval details ---")
        for i, item in enumerate(imp_clause_debug, 1):
            nodule_sent = item.get("nodule_sent", "")
            nodule_loc = item.get("nodule_loc", "unknown")
            clause = item.get("clause", "")
            clause_loc = item.get("clause_loc", "")
            score = item.get("score", 0.0)
            bm25 = item.get("bm25", 0.0)
            compat = item.get("compat", 0.0)
            lines.append(f"  [{i}] nodule_loc={nodule_loc}")
            lines.append(f"      query: {nodule_sent}")
            if clause_loc:
                if bm25 > 0 or compat != 0:
                    lines.append(f"      clause_loc={clause_loc}, bm25={bm25:.2f}, compat={compat:.1f}, total={score:.2f}")
                else:
                    lines.append(f"      clause_loc={clause_loc}, score={score:.3f}")
            else:
                lines.append(f"      score={score:.3f}")
            lines.append(f"      matched: {clause}")
    elif imp_query_tokens:
        lines.append(f"  query_tokens: {' / '.join(imp_query_tokens[:20])}{'...' if len(imp_query_tokens) > 20 else ''}")

    if it:
        lines.append(it)
    else:
        lines.append("(rule-based)")



    picks = debug.get("nodule_pick", []) or []
    if picks:
        lines.append("[seen_nodule]")
        for i, item in enumerate(picks, 1):
            mode = item.get("mode", "")
            tpl = (item.get("tpl") or "").strip()
            q = (item.get("query") or "").strip()
            lines.append(f"- #{i} mode={mode}")
            if tpl:
                lines.append(f"  tpl: {tpl}")
            if q:
                lines.append(f"  query: {q}")

    return "\n".join(lines).strip()



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool_json", required=True, help="single tool result json / context json")
    ap.add_argument("--template_bank", required=True, help="template_bank_v5.json")
    ap.add_argument("--nodule_bank", required=True, help="nodule_template_bank_v6.json")
    ap.add_argument("--impression_bank", default="", help="impression_template_bank.json (optional, legacy whole-block retrieval)")
    ap.add_argument("--impression_clause_bank", default="", help="impression_clause_bank.json (optional, clause-level retrieval)")
    ap.add_argument("--out", default="", help="optional output txt")
    ap.add_argument("--dump_templates", action="store_true", help="append unfilled templates used to output (for debugging)")
    ap.add_argument("--templates_out", default="", help="optional: write template debug to a separate file")
    ap.add_argument("--no_template_imp", action="store_true", help="disable template-based impression, use rule-based only")
    args = ap.parse_args()

    tool = load_json(args.tool_json)
    template_bank = load_json(args.template_bank)
    nodule_bank = load_json(args.nodule_bank)

    impression_bank = None
    if args.impression_bank:
        impression_bank = load_json(args.impression_bank)

    impression_clause_bank = None
    if args.impression_clause_bank:
        impression_clause_bank = load_json(args.impression_clause_bank)

    report, debug = build_report(
        tool,
        template_bank,
        nodule_bank,
        impression_bank,
        impression_clause_bank,
        use_template_imp=(not args.no_template_imp)
    )

    tpl_debug = render_used_templates(debug) if args.dump_templates else ""

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
            if tpl_debug and (not args.templates_out):
                f.write("\n\n" + tpl_debug + "\n")
        print(f"[report-generator] wrote: {args.out}")

        if tpl_debug and args.templates_out:
            with open(args.templates_out, "w", encoding="utf-8") as f:
                f.write(tpl_debug + "\n")
            print(f"[report-generator] wrote templates: {args.templates_out}")
    else:
        print(report)
        if tpl_debug:
            print("\n" + tpl_debug)

if __name__ == "__main__":
    main()
