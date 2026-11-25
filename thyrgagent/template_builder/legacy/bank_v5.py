#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step1: 从 template_bank_v4.json 过滤生成 template_bank_v5.json

功能：
1. 只保留 seen_measure, seen_gland, seen_ln
2. 移除 seen_nodule, seen_other, imp 等其他类型
3. 按指定索引过滤 seen_gland 和 seen_measure
4. 重新计算 BM25 索引

使用方法：
python step1_create_template_bank_v5.py \
    --input ../pipline3/template_bank_v4.json \
    --output template_bank_v5.json
"""

import argparse
import json
import math
from collections import Counter
from typing import Dict, List, Set

PUNCS = set(list("，。；：、（）()"))


def tokenize_template(tokenized_tpl: str) -> List[str]:
    """将已分词的模板拆成 token 列表"""
    return [t for t in tokenized_tpl.split() if t]


def compute_bm25_index(templates: List[dict]) -> dict:
    """
    为模板列表计算 BM25 索引
    
    Args:
        templates: [{"template_tokenized": "...", "template_text": "...", "count": 123}, ...]
    
    Returns:
        {"entries": ..., "idf": ..., "docs_counts": ...}
    """
    if not templates:
        return {"entries": [], "idf": {}, "docs_counts": []}
    
    entries = templates
    docs_counts = []
    df = Counter()  # 文档频率
    
    for tpl in templates:
        tokens = tokenize_template(tpl.get("template_tokenized", ""))
        # 过滤标点
        tokens_filtered = [t for t in tokens if t not in PUNCS]
        doc_counter = Counter(tokens_filtered)
        docs_counts.append(dict(doc_counter))
        for token in set(tokens_filtered):
            df[token] += 1
    
    # 计算 IDF
    N = len(templates)
    idf = {}
    for token, doc_freq in df.items():
        idf[token] = math.log((N - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
    
    return {
        "entries": entries,
        "idf": idf,
        "docs_counts": docs_counts
    }


def filter_by_indices(entries: List[dict], blacklist_indices: Set[int], max_index: int = None) -> List[dict]:
    """
    根据黑名单索引过滤模板
    
    Args:
        entries: 原始模板列表
        blacklist_indices: 要移除的索引集合
        max_index: 如果指定，移除所有 >= max_index 的模板
    
    Returns:
        过滤后的模板列表
    """
    filtered = []
    for i, entry in enumerate(entries):
        if i in blacklist_indices:
            continue
        if max_index is not None and i >= max_index:
            continue
        filtered.append(entry)
    return filtered


def filter_by_min_count(entries: List[dict], min_count: int) -> List[dict]:
    """
    根据最小出现次数过滤模板
    
    Args:
        entries: 原始模板列表
        min_count: 最小出现次数
    
    Returns:
        过滤后的模板列表
    """
    return [e for e in entries if e.get("count", 0) >= min_count]


def filter_incomplete_placeholders(entries: List[dict]) -> List[dict]:
    """
    过滤掉占位符不完整的模板
    
    例如 "峡部厚约mm" 应该是 "峡部厚约<NUM>mm" 或 "峡部厚<NUM>mm"
    
    Args:
        entries: 原始模板列表
    
    Returns:
        过滤后的模板列表
    """
    import re
    
    # 检测模式：数值应该被占位符替代的情况
    # 如果有 "约mm" 或 "厚mm" 等模式（没有数字也没有占位符），则认为不完整
    incomplete_patterns = [
        re.compile(r"约\s*mm"),          # "约mm" 或 "约 mm"
        re.compile(r"厚\s*mm"),          # "厚mm"
        re.compile(r"大小\s*mm"),        # "大小mm"
        re.compile(r"×\s*mm"),           # "×mm"（尺寸不完整）
    ]
    
    filtered = []
    for entry in entries:
        text = entry.get("template_text", "")
        is_incomplete = False
        for pattern in incomplete_patterns:
            if pattern.search(text):
                is_incomplete = True
                break
        if not is_incomplete:
            filtered.append(entry)
    
    return filtered


# template_builder: curation settings lifted from main() so that a corpus config can set them (SMU-HMC values unchanged).
# 定义要保留的类型
KEEP_TYPES = {"seen_measure", "seen_gland", "seen_ln"}

# 定义黑名单索引
SEEN_GLAND_BLACKLIST = {
    4, 12, 25, 27, 29, 35, 41, 55, 71, 94, 105, 119, 133, 147, 182, 
    191, 194, 204, 209, 212, 216, 240, 242, 252, 274, 282, 290, 296, 
    313, 322, 323, 327, 328, 342, 344, 359, 362, 368, 372, 373, 393, 397
}
SEEN_GLAND_MAX_INDEX = 400  # 400号及之后全部移除

SEEN_MEASURE_BLACKLIST = {8, 9, 10, 12, 14, 19, 23, 24, 27, 29, 30, 31, 34, 36, 38}
SEEN_MEASURE_MAX_INDEX = 40  # 40号及之后全部移除

# seen_ln 最小出现次数
SEEN_LN_MIN_COUNT = 20
# Exclusions by template text (template_text), applied after the index rules; empty for SMU-HMC.
EXCLUDE_TEXTS = {"seen_gland": set(), "seen_measure": set(), "seen_ln": set()}


def main():
    parser = argparse.ArgumentParser(description="从 template_bank_v4 过滤生成 template_bank_v5")
    parser.add_argument("--input", required=True, help="输入的 template_bank_v4.json")
    parser.add_argument("--output", default="template_bank_v5.json", help="输出的 template_bank_v5.json")
    args = parser.parse_args()
    
    # 加载输入
    print(f"加载: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        bank = json.load(f)
    
    new_bank = {"types": {}}
    
    types = bank.get("types", {})
    for type_name, type_data in types.items():
        if type_name not in KEEP_TYPES:
            print(f"  跳过类型: {type_name}")
            continue
        
        entries = type_data.get("entries", [])
        original_count = len(entries)
        
        # 应用过滤
        if type_name == "seen_gland":
            filtered_entries = filter_by_indices(entries, SEEN_GLAND_BLACKLIST, SEEN_GLAND_MAX_INDEX)
        elif type_name == "seen_measure":
            # 1. 先按索引过滤
            filtered_entries = filter_by_indices(entries, SEEN_MEASURE_BLACKLIST, SEEN_MEASURE_MAX_INDEX)
            # 2. 再过滤占位符不完整的模板
            before_placeholder_filter = len(filtered_entries)
            filtered_entries = filter_incomplete_placeholders(filtered_entries)
            print(f"    seen_measure: 占位符过滤 {before_placeholder_filter} -> {len(filtered_entries)}")
        elif type_name == "seen_ln":
            # 只保留 count >= 20 的模板
            filtered_entries = filter_by_min_count(entries, SEEN_LN_MIN_COUNT)
        else:
            filtered_entries = entries
        excluded = EXCLUDE_TEXTS.get(type_name) or set()
        if excluded:
            filtered_entries = [e for e in filtered_entries if e.get("template_text") not in excluded]
        
        # 重新计算 BM25 索引
        new_type_data = compute_bm25_index(filtered_entries)
        new_bank["types"][type_name] = new_type_data
        
        print(f"  {type_name}: {original_count} -> {len(filtered_entries)} 条模板")
    
    # 保存输出
    print(f"\n保存: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(new_bank, f, ensure_ascii=False, indent=2)
    
    print("完成!")


if __name__ == "__main__":
    main()
