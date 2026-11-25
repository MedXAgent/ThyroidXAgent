#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step2: 构建超声提示（impression）模板库

功能：
1. 从 step4_delex_v2.jsonl 读取报告数据
2. 只使用结节描述句（seen_nodule）作为索引文档
3. 对应的超声提示为模板
4. 相同超声提示的做去重/映射（类似结节模板）
5. 构建 BM25 索引

输出结构：
{
    "entries": [
        {
            "impression_tokenized": "甲状腺 结节 ， 符合 TI-RADS 3 级 。",
            "impression_text": "甲状腺结节，符合TI-RADS 3级。",
            "count": 123
        }
    ],
    "idf": {...},
    "docs_counts": [...],
    "doc2impression": [0, 1, 0, 2, ...]  // 每个原始文档对应的impression索引
    "docs_findings": [...]  // 每个原始文档的nodule_tokenized
}

使用方法：
python step2_build_impression_bank.py \
    --input /path/to/step4_delex_v2.jsonl \
    --output impression_template_bank.json
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set

PUNCS = set(list("，。；：、（）()"))

# 用于分类句子类型的常量（从 step5_template_stats_v4.py 复制）
SIZE_ANY_RE = re.compile(r"<SIZE2>|<SIZE3>")

NEG_TOKENS = {"未见", "未探及", "未发现", "未探到"}
POS_SEE_TOKENS = {"见", "探及", "探到", "探及到"}

LN_TOKENS = {"淋巴结", "颈动脉", "颈部", "颈静脉", "颈总动脉"}

ECHO_CUES = {
    "低回声","高回声","无回声","等回声","混合回声",
    "囊性","囊实性","实性",
    "强回声","钙化","粗大","微钙化",
    "结节","光团"
}

NODULE_STRUCT = {"边界","形态","内部","CDFI","血流","包膜","周边","其内","内见","暗区内"}
GLAND_CUES = {"甲状腺","腺","腺体","形态","包膜","实质","回声","CDFI","血流"}
NEG_OBJECT = {"光团","暗区","液性","聚集","局灶","病变","占位性","结节"}


def tpl_str(tokens: List[str]) -> str:
    """将 token 列表转为空格分隔的字符串"""
    return " ".join(tokens).strip()


def detok(tokenized: str) -> str:
    """去词化：移除空格"""
    return tokenized.replace(" ", "")


def tokenize_for_retrieval(text: str) -> List[str]:
    """将文本分词用于检索"""
    tokens = text.strip().split()
    return [t for t in tokens if t and t not in PUNCS]


def has_any_token(tokens_set: Set[str], vocab: Set[str]) -> bool:
    return len(tokens_set & vocab) > 0


def has_pos_see(tokens: List[str]) -> bool:
    """检测是否有正面的"见"词"""
    for t in tokens:
        if t in POS_SEE_TOKENS:
            return True
        if t.endswith("见") and (not t.startswith("未")):
            return True
    return False


def has_neg(tokens_set: Set[str]) -> bool:
    return has_any_token(tokens_set, NEG_TOKENS)


def any_token_contains(tokens: List[str], substr: str) -> bool:
    return any(substr in t for t in tokens)


def classify_seen(tokens: List[str]) -> str:
    """
    分类句子类型（从 step5_template_stats_v4.py 复制）
    """
    ts = set(tokens)
    raw = "".join(tokens)
    has_size = bool(SIZE_ANY_RE.search(raw))

    # 1) LN first
    if (has_any_token(ts, LN_TOKENS) and ("淋巴结" in ts or "颈动脉" in ts or "颈部" in ts)):
        return "seen_ln"

    # 2) Measure: must mention BOTH lobes, have SIZE3, and contain isthmus info
    if ("左叶" in ts and "右叶" in ts and "<SIZE3>" in raw and any_token_contains(tokens, "峡部") and ("大小" in raw)):
        return "seen_measure"

    # 3) Negative findings about lesions -> gland
    if has_neg(ts) and (len(ts & NEG_OBJECT) > 0):
        return "seen_gland"

    # 4) Nodule positive: has pos-see and no neg, and echo cue or (size+struct)
    if has_pos_see(tokens) and (not has_neg(ts)):
        if (len(ts & ECHO_CUES) > 0) or (has_size and (len(ts & NODULE_STRUCT) > 0)):
            return "seen_nodule"

    # 5) Nodule even without explicit see: size + echo + struct
    if has_size and (len(ts & ECHO_CUES) > 0) and (len(ts & NODULE_STRUCT) > 0):
        return "seen_nodule"

    # 6) Gland description
    if len(ts & GLAND_CUES) > 0:
        return "seen_gland"

    return "seen_other"


def extract_nodule_sentences(seen_delex: List[List[str]]) -> List[str]:
    """
    从 seen_delex 中提取所有结节描述句
    
    Args:
        seen_delex: 去词化后的句子列表，每个句子是一个 token 列表
    
    Returns:
        结节描述句的列表（tokenized 字符串）
    """
    nodule_sents = []
    for sent_tokens in seen_delex:
        if not sent_tokens:
            continue
        sent_type = classify_seen(sent_tokens)
        if sent_type == "seen_nodule":
            nodule_sents.append(tpl_str(sent_tokens))
    return nodule_sents


def compute_bm25_index(docs: List[str]) -> Tuple[Dict[str, float], List[Dict[str, int]]]:
    """
    计算 BM25 索引
    
    Args:
        docs: 文档列表（空格分隔的 tokenized 文本）
    
    Returns:
        (idf, docs_counts)
    """
    docs_counts = []
    df = Counter()
    
    for doc in docs:
        tokens = tokenize_for_retrieval(doc)
        doc_counter = Counter(tokens)
        docs_counts.append(dict(doc_counter))
        for token in set(tokens):
            df[token] += 1
    
    N = len(docs)
    idf = {}
    for token, doc_freq in df.items():
        idf[token] = math.log((N - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
    
    return idf, docs_counts


def main():
    parser = argparse.ArgumentParser(description="构建超声提示模板库（基于结节描述句）")
    parser.add_argument("--input", required=True, help="输入的 step4_delex_v2.jsonl")
    parser.add_argument("--output", default="impression_template_bank.json", help="输出的模板库")
    parser.add_argument("--min_count", type=int, default=1, help="模板最少出现次数")
    parser.add_argument("--limit", type=int, default=0, help="限制读取的病例数（0=不限制）")
    args = parser.parse_args()
    
    print(f"读取: {args.input}")
    
    # 收集所有 (nodule_sents, impression) 对
    pairs = []
    n = 0
    n_with_nodule = 0
    
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if args.limit and n >= args.limit:
                break
            
            obj = json.loads(line)
            case_id = obj.get("case_id", "")
            if not case_id:
                continue
            
            seen_delex = obj.get("seen_delex", [])
            imp_delex = obj.get("imp_delex", [])
            
            if not seen_delex or not imp_delex:
                continue
            
            n += 1
            
            # 提取结节描述句
            nodule_sents = extract_nodule_sentences(seen_delex)
            
            if not nodule_sents:
                continue  # 没有结节描述的病例跳过
            
            n_with_nodule += 1
            
            # 将所有结节句子拼接成一个文档
            nodule_tokenized = " ".join(nodule_sents)
            impression_tokenized = " ".join(tpl_str(sent) for sent in imp_delex if sent)
            
            if not nodule_tokenized.strip() or not impression_tokenized.strip():
                continue
            
            pairs.append((nodule_tokenized, impression_tokenized))
    
    print(f"读取了 {n} 个有效病例")
    print(f"其中 {n_with_nodule} 个病例包含结节描述")
    
    # 统计 impression 模板出现次数（去重）
    impression_counter = Counter()
    for _, imp in pairs:
        impression_counter[imp] += 1
    
    print(f"唯一的 impression 模板数: {len(impression_counter)}")
    
    # 过滤低频模板
    if args.min_count > 1:
        impression_counter = Counter({k: v for k, v in impression_counter.items() if v >= args.min_count})
        print(f"过滤后 (count >= {args.min_count}): {len(impression_counter)} 个模板")
    
    # 按出现次数排序，创建 impression_id 映射
    sorted_impressions = impression_counter.most_common()
    impression_to_id = {imp: idx for idx, (imp, _) in enumerate(sorted_impressions)}
    
    # 构建 entries
    entries = []
    for imp_tokenized, count in sorted_impressions:
        entries.append({
            "impression_tokenized": imp_tokenized,
            "impression_text": detok(imp_tokenized),
            "count": count
        })
    
    # 构建 findings 文档列表和 doc2impression 映射
    docs_findings = []
    doc2impression = []
    
    for nodule_tokenized, impression_tokenized in pairs:
        if impression_tokenized not in impression_to_id:
            continue  # 被低频过滤掉了
        
        docs_findings.append(nodule_tokenized)
        doc2impression.append(impression_to_id[impression_tokenized])
    
    print(f"有效文档数: {len(docs_findings)}")
    
    # 计算 BM25 索引（基于结节描述句）
    idf, docs_counts = compute_bm25_index(docs_findings)
    
    # 输出
    bank = {
        "index_type": "nodule_sentences",  # 标记索引类型
        "entries": entries,
        "idf": idf,
        "docs_counts": docs_counts,
        "doc2impression": doc2impression,
        "docs_findings": docs_findings
    }
    
    print(f"\n保存: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    
    # 打印统计
    print(f"\n=== 统计 ===")
    print(f"唯一 impression 模板数: {len(entries)}")
    print(f"文档数（结节描述）: {len(docs_findings)}")
    print(f"IDF 词汇量: {len(idf)}")
    
    # 打印 Top 10 impression
    print(f"\nTop 10 impression 模板:")
    for i, entry in enumerate(entries[:10]):
        print(f"  [{i}] count={entry['count']:5d}  {entry['impression_text'][:60]}...")
    
    # 打印 Top 5 结节描述文档
    print(f"\nTop 5 结节描述文档示例:")
    for i in range(min(5, len(docs_findings))):
        print(f"  [{i}] {detok(docs_findings[i][:80])}...")
    
    print("\n完成!")


if __name__ == "__main__":
    main()
