#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step1: 从 USData 训练集构建模板库

功能：
1. 加载 new_Thyroid2.json 的 train split
2. 将每条 finding 按句子拆分（按 。；）
3. 将每个句子分类为 gland / nodule / ln / measure / surgery / other
4. 计算各类模板的频率统计
5. 构建 BM25 索引
6. 输出 usdata_template_bank.json

使用方法：
python step1_build_template_bank.py \
    --input ../USData/new_Thyroid2.json \
    --output usdata_template_bank.json \
    --split train
"""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple


# ============================================================
# 句子拆分
# ============================================================
SENT_END_RE = re.compile(r'[。；]')

def split_sentences(finding: str) -> List[str]:
    """按 。 和 ；ン拆分 finding 为句子列表"""
    parts = SENT_END_RE.split(finding)
    sents = []
    for p in parts:
        p = p.strip()
        if p:
            sents.append(p)
    return sents


# ============================================================
# 句子分类
# ============================================================
# USData 占位符
PLACEHOLDER_2DS = "_2DS_"
PLACEHOLDER_3DS = "_3DS_"
PLACEHOLDER_SCM = "_SCM_"
PLACEHOLDER_SMM = "_SMM_"
PLACEHOLDER_R   = "_r_"
PLACEHOLDER_LOC = "_Loc_"

SIZE_PLACEHOLDERS = {PLACEHOLDER_2DS, PLACEHOLDER_3DS, PLACEHOLDER_SMM}
MEASURE_PLACEHOLDER = PLACEHOLDER_SCM

# USData 占位符正则 (用于 tokenizer 保持占位符完整)
USDATA_PLACEHOLDER_RE = re.compile(r'(_(?:2DS|3DS|SCM|SMM|r|Loc|LocR)_)')

# 线索词
NODULE_CUES = {"结节", "低回声", "高回声", "无回声", "等回声", "混合回声",
               "囊实混合", "囊性", "实性", "光团", "强回声"}
NODULE_ACTION_CUES = {"见", "探及", "可见", "发现"}
GLAND_CUES = {"甲状腺", "腺体", "腺实质", "形态", "回声", "CDFI", "包膜", "实质"}
LN_CUES = {"淋巴结", "颈部"}
SURGERY_CUES = {"切除术后", "术后", "全切", "部分切除"}

# 否定词
NEG_TOKENS = {"未见", "未探及", "未发现", "未见明确"}


def classify_sentence(sent: str) -> str:
    """
    将 USData 句子分类为:
      - measure: 含腺叶厚径/大小+ _SCM_ 占位符
      - surgery: 术后描述
      - nodule: 含结节描述 + 尺寸占位符
      - ln: 含淋巴结描述
      - gland: 甲状腺腺体描述（无结节/无淋巴结线索）
      - other: 其他
    """
    # 1) measure: 含 _SCM_ 且有厚径/大小
    if MEASURE_PLACEHOLDER in sent:
        if any(kw in sent for kw in ("厚径", "厚约", "大小约", "大小")):
            return "measure"

    # 2) surgery: 术后相关
    if any(kw in sent for kw in SURGERY_CUES):
        return "surgery"

    # 3) nodule: 含尺寸占位符 + 结节线索, 或有明确的可见+回声描述
    has_size_ph = any(ph in sent for ph in SIZE_PLACEHOLDERS)

    if has_size_ph:
        # 有尺寸占位符 → 基本都是结节/病变描述
        return "nodule"

    # 无尺寸占位符但有明确结节描述
    if "结节" in sent:
        # 排除否定短语 "未见...结节"
        has_neg = any(neg in sent for neg in NEG_TOKENS)
        if not has_neg:
            return "nodule"

    # 有回声描述+可见动词 → 也属于结节相关
    has_echo = any(cue in sent for cue in ("低回声", "高回声", "无回声", "等回声", "混合回声", "囊实混合", "强回声"))
    has_see = any(cue in sent for cue in ("可见", "见", "探及"))
    if has_echo and has_see:
        has_neg = any(neg in sent for neg in NEG_TOKENS)
        if not has_neg:
            return "nodule"

    # 4) ln: 淋巴结描述
    if any(cue in sent for cue in LN_CUES):
        if "淋巴结" in sent:
            return "ln"

    # 5) gland: 甲状腺/腺体描述
    if any(cue in sent for cue in GLAND_CUES):
        return "gland"

    # 6) other
    return "other"


# ============================================================
# BM25 索引构建
# ============================================================
PUNCS = set("，。；：、（）()！？「」""")

# USData 占位符正则 (用于 tokenizer 保持占位符完整)
USDATA_PLACEHOLDER_RE = re.compile(r'(_(?:2DS|3DS|SCM|SMM|r|Loc|LocR)_)')


def tokenize_for_bank(text: str) -> List[str]:
    """
    分词函数：按标点切分，保留占位符 _XXX_ 完整。

    使用朴素的标点分词（而非 jieba），因为子句级 token
    在 BM25 中能够提供更精确的匹配：
    - "边界清晰" 作为一个完整 token，IDF 高
    - 精确匹配比部分词匹配更适合模板检索

    用于构建 BM25 索引和检索查询。
    """
    if not text:
        return []
    # 把标点两侧加空格
    for p in "，。；：、（）()！？":
        text = text.replace(p, f" {p} ")
    # 用空格切分
    tokens = [t.strip() for t in text.split() if t.strip()]
    # 过滤纯标点
    tokens = [t for t in tokens if t not in PUNCS]
    return tokens


def build_bm25_index(templates: List[dict]) -> dict:
    """
    为模板列表构建 BM25 索引 (使用 jieba 分词)

    Args:
        templates: [{"template": "...", "count": 123}, ...]

    Returns:
        {"entries": ..., "idf": ..., "docs_counts": ..., "avgdl": ...}
    """
    if not templates:
        return {"entries": [], "idf": {}, "docs_counts": [], "avgdl": 0.0}

    docs_counts = []
    df = Counter()
    total_len = 0

    for tpl in templates:
        tokens = tokenize_for_bank(tpl["template"])
        doc_counter = Counter(tokens)
        docs_counts.append(dict(doc_counter))
        total_len += sum(doc_counter.values())
        for token in set(tokens):
            df[token] += 1

    N = len(templates)
    avgdl = total_len / N if N else 0.0

    idf = {}
    for token, doc_freq in df.items():
        idf[token] = math.log(1 + (N - doc_freq + 0.5) / (doc_freq + 0.5))

    entries = []
    for tpl in templates:
        entries.append({
            "template_text": tpl["template"],
            "count": tpl["count"],
        })

    return {
        "entries": entries,
        "idf": idf,
        "docs_counts": docs_counts,
        "avgdl": avgdl,
    }


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="USData 模板库构建")
    ap.add_argument("--input", required=True, help="new_Thyroid2.json 路径")
    ap.add_argument("--output", default="usdata_template_bank.json", help="输出的模板库 JSON")
    ap.add_argument("--split", default="train", help="使用哪个数据集划分 (默认: train)")
    ap.add_argument("--min_count", type=int, default=1, help="模板最小出现次数")
    ap.add_argument("--topn", type=int, default=0, help="每类最多保留 top-N 模板 (0=全部)")
    args = ap.parse_args()

    # 加载数据
    print(f"加载数据: {args.input}")
    with open(args.input, "r", encoding="utf-8-sig") as f:
        all_data = json.load(f)

    if isinstance(all_data, dict) and args.split in all_data:
        data_list = all_data[args.split]
    elif isinstance(all_data, list):
        data_list = [item for item in all_data if item.get("split") == args.split]
    else:
        print(f"错误: 无法找到 split='{args.split}'")
        return

    print(f"Split='{args.split}': {len(data_list)} 条记录")

    # 拆分句子 → 分类 → 计数
    tpl_counters = defaultdict(Counter)  # type -> Counter(template_text -> count)
    sent_type_counts = Counter()
    total_sentences = 0

    for item in data_list:
        finding = item.get("finding", "").strip()
        if not finding:
            continue

        sentences = split_sentences(finding)
        for sent in sentences:
            stype = classify_sentence(sent)
            sent_type_counts[stype] += 1
            tpl_counters[stype][sent] += 1
            total_sentences += 1

    print(f"\n总句子数: {total_sentences}")
    print("句子类型分布:")
    for stype, cnt in sorted(sent_type_counts.items(), key=lambda x: -x[1]):
        unique = len(tpl_counters[stype])
        print(f"  {stype:12s}: {cnt:5d} 句 ({unique:4d} 个不同模板)")

    # 构建模板库
    bank = {"types": {}}

    for stype, counter in tpl_counters.items():
        # 按频率排序
        sorted_templates = counter.most_common()

        # 过滤低频模板
        if args.min_count > 1:
            sorted_templates = [(t, c) for t, c in sorted_templates if c >= args.min_count]

        # 限制数量
        if args.topn > 0:
            sorted_templates = sorted_templates[:args.topn]

        templates = [{"template": t, "count": c} for t, c in sorted_templates]

        # 构建 BM25 索引
        index_data = build_bm25_index(templates)

        bank["types"][stype] = index_data

        print(f"\n[{stype}] 保留 {len(templates)} 个模板")
        # 展示 top-5
        for i, tpl in enumerate(templates[:5]):
            print(f"  #{i+1} (×{tpl['count']}): {tpl['template'][:80]}...")

    # 保存
    print(f"\n保存模板库: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)

    print("完成!")


if __name__ == "__main__":
    main()
