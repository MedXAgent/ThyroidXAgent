#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step2: Build impression clause bank for location-based retrieval.

Input: step4_delex_v2.jsonl
Output: impression_clause_bank.json

Core idea:
  - Extract nodule sentences from seen_delex (contains <SIZE2>)
  - Extract impression clauses from imp_delex
  - Pair them by location (left/right/mid/bilateral)
  - Build BM25 index with nodule sentences as documents
  - Each document maps to its corresponding impression clause

Usage:
  python step2_build_impression_clause_bank.py \
    --inp step4_delex_v2.jsonl \
    --out_bank impression_clause_bank.json \
    --min_count 2 \
    --topn 5000
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Any, Optional

PUNCS = set(list("，。；：、（）()！？"))
SIZE2_RE = re.compile(r"\d+(\.\d+)?×\d+(\.\d+)?mm")
TIRADS_RE = re.compile(r"(TI[--–—]?RADS)\s*[--–—]?\s*(\d)")
PLACEHOLDER_RE = re.compile(r"<[A-Z_0-9]+>")

# 全局变量：jieba 是否已初始化
_JIEBA_INITIALIZED = False
USERDICT_PATH = None  # template_builder: jieba user dictionary, set by the pipeline

# ----------------------------
# Basic utilities
# ----------------------------

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def detok_tokens(tokens: List[str]) -> str:
    return "".join(tokens)

def simple_query_tokens(s: str) -> List[str]:
    for p in "，。；：、（）()":
        s = s.replace(p, f" {p} ")
    return [x for x in s.strip().split() if x and (x not in PUNCS)]


def delex_text(s: str) -> str:
    """去词化处理，将具体数值替换为占位符"""
    s = SIZE2_RE.sub("<SIZE2>", s)
    s = TIRADS_RE.sub(r"TI-RADS<T>级", s)
    return s

def _init_jieba():
    """初始化 jieba 并加载自定义词典（只执行一次）"""
    global _JIEBA_INITIALIZED
    if _JIEBA_INITIALIZED:
        return
    
    try:
        import jieba
        # 加载自定义词典
        dict_path = USERDICT_PATH  # template_builder: set by the pipeline (originally a path on the source server)
        import os
        if dict_path and os.path.exists(dict_path):
            jieba.load_userdict(dict_path)
        _JIEBA_INITIALIZED = True
    except ImportError:
        pass

def tokenize_for_bank(text: str) -> List[str]:
    """
    统一分词函数，与 step8 保持一致
    
    流程：
    1. delex_text - 去词化处理（SIZE2, TI-RADS 等）
    2. 用正则提取占位符 <...>，保持其完整性
    3. 对非占位符片段用 jieba 分词
    4. 过滤标点/空白
    """
    if not text:
        return []
    
    # 1. 去词化处理
    text = delex_text(text)
    
    # 2. 用正则提取占位符，保持其完整性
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


def ensure_sentence_end(s: str) -> str:
    """确保句子以句号结尾"""
    s = s.strip()
    if not s:
        return s
    if s[-1] not in "。；":
        s += "。"
    if s.endswith("；"):
        s = s[:-1] + "。"
    return s


# ----------------------------
# Location extraction
# ----------------------------

def extract_location(tokens: List[str]) -> Optional[str]:
    """
    Extract thyroid location from token list.
    Returns: 'left', 'right', 'mid', 'bilateral', or None
    """
    text = detok_tokens(tokens)
    
    # Check for bilateral first
    if "双侧" in text or "两侧" in text:
        return "bilateral"
    
    # Check for specific locations
    has_left = any(x in text for x in ["左叶", "左侧", "左叶下", "左叶上", "左叶内", "左叶中"])
    has_right = any(x in text for x in ["右叶", "右侧", "右叶下", "右叶上", "右叶内", "右叶中"])
    has_mid = "峡部" in text
    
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

# ----------------------------
# Sentence classification
# ----------------------------

def is_nodule_sentence(tokens: List[str]) -> bool:
    """
    Heuristic: nodule sentence usually contains <SIZE2>.
    Exclude lymph nodes and measurement sentences.
    """
    text = detok_tokens(tokens)
    
    if "<SIZE2>" not in text:
        return False
    
    # Exclude lymph node sentences
    if any(x in text for x in ["淋巴结", "颈动脉", "颈部", "颈静脉", "颈总动脉"]):
        return False
    
    # Should mention seeing/detecting something
    if not any(x in text for x in ["见", "探及", "可见", "内见", "另见", "可探及"]):
        return False
    
    return True

def is_impression_nodule_clause(tokens: List[str]) -> bool:
    """
    Check if impression clause is about nodule (not lymph node or diffuse disease only).
    """
    text = detok_tokens(tokens)
    
    # Exclude lymph node clauses
    if any(x in text for x in ["淋巴结", "颈部Ⅱ", "颈部Ⅲ", "颈部Ⅳ", "颈部Ⅴ", "颈部Ⅵ"]):
        return False
    
    # Should be about nodule/lesion
    nodule_cues = ["结节", "回声", "囊肿", "占位", "符合TI-RADS", "符合TI", "TI-RADS", "<T>"]
    if any(cue in text for cue in nodule_cues):
        return True
    
    # Check for "未见局灶性病变" pattern
    if "未见局灶" in text or "未见明显异常" in text:
        return True
    
    return False

# ----------------------------
# Template parameterization
# ----------------------------

# Echo phrases for template normalization
ECHO_PHRASES = [
    "混合性回声", "混合回声", "略低回声", "中低回声", "中等回声", "中高回声",
    "无回声", "低回声", "等回声", "高回声", "略强回声", "强回声"
]

COMPOSITION_WORDS = ["囊实性", "液实性", "囊性", "液性", "实性"]

def normalize_impression_clause(tokens: List[str]) -> str:
    """
    Normalize impression clause to a template form.
    """
    s = detok_tokens(tokens)
    s = ensure_sentence_end(s)
    
    # Normalize location to placeholder
    s = re.sub(r"(甲状腺)(左叶下极|左叶上极|左叶中部|左叶|左侧叶|左侧)", r"\1<LOC>", s)
    s = re.sub(r"(甲状腺)(右叶下极|右叶上极|右叶中部|右叶|右侧叶|右侧)", r"\1<LOC>", s)
    s = re.sub(r"(甲状腺)(峡部)", r"\1<LOC>", s)
    
    # TI-RADS level already has <T> placeholder in some cases
    # Normalize explicit levels to <T>
    s = re.sub(r"TI-RADS\s*(\d+[a-z]?)\s*级", r"TI-RADS<T>级", s)
    s = re.sub(r"TI\s*-\s*RADS\s*(\d+[a-z]?)\s*级", r"TI-RADS<T>级", s)
    
    # Clean up
    s = s.replace("，，", "，").replace("。。", "。")
    
    return s

# ----------------------------
# BM25 index building
# ----------------------------

def build_idf(docs_tokens: List[List[str]]) -> Dict[str, float]:
    """
    Compute BM25-style IDF.
    """
    N = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            df[w] += 1
    idf = {}
    for w, d in df.items():
        idf[w] = math.log(1.0 + (N - d + 0.5) / (d + 0.5))
    return idf

# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True, help="step4_delex_v2.jsonl")
    ap.add_argument("--out_bank", required=True, help="impression_clause_bank.json")
    ap.add_argument("--min_count", type=int, default=2)
    ap.add_argument("--topn", type=int, default=5000)
    ap.add_argument("--max_docs_per_clause", type=int, default=30)
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    cases = len(rows)
    print(f"[Step2] Loaded {cases} cases")

    # Collect nodule-impression pairs by location
    pairs = []  # List of (nodule_sent, imp_clause, location)
    
    for r in rows:
        seen = r.get("seen_delex", []) or []
        imp = r.get("imp_delex", []) or []
        
        # Extract nodule sentences with location
        nodule_sents = []
        for toks in seen:
            if is_nodule_sentence(toks):
                loc = extract_location(toks)
                if loc:
                    nodule_sents.append((detok_tokens(toks), loc))
        
        # Extract impression clauses with location
        imp_clauses = []
        for toks in imp:
            if is_impression_nodule_clause(toks):
                loc = extract_location(toks)
                if loc:
                    imp_clauses.append((detok_tokens(toks), loc))
        
        # Pair by location
        for nodule_sent, nodule_loc in nodule_sents:
            for imp_clause, imp_loc in imp_clauses:
                # Match if same specific location, or if impression is bilateral
                if nodule_loc == imp_loc:
                    pairs.append((nodule_sent, imp_clause, nodule_loc))
                elif imp_loc == "bilateral" and nodule_loc in ("left", "right"):
                    pairs.append((nodule_sent, imp_clause, nodule_loc))
                elif nodule_loc == "bilateral" and imp_loc in ("left", "right", "bilateral"):
                    pairs.append((nodule_sent, imp_clause, nodule_loc))

    print(f"[Step2] Collected {len(pairs)} nodule-impression pairs")

    # Build clause templates and count
    clause_counter = Counter()
    clause_to_docs = defaultdict(list)  # clause_template -> [nodule_sent, ...]
    clause_to_location = {}  # clause_template -> most common location
    clause_location_counter = defaultdict(Counter)  # clause_template -> location counter

    for nodule_sent, imp_clause, loc in pairs:
        # Normalize the impression clause
        clause_tpl = ensure_sentence_end(imp_clause)
        
        clause_counter[clause_tpl] += 1
        clause_to_docs[clause_tpl].append(nodule_sent)
        clause_location_counter[clause_tpl][loc] += 1

    # Determine primary location for each clause
    for clause_tpl, loc_counter in clause_location_counter.items():
        clause_to_location[clause_tpl] = loc_counter.most_common(1)[0][0]

    print(f"[Step2] Found {len(clause_counter)} unique impression clause templates")

    # Filter by min_count and topn
    kept = [(tpl, cnt) for tpl, cnt in clause_counter.items() if cnt >= args.min_count]
    kept.sort(key=lambda x: (-x[1], x[0]))
    if args.topn and len(kept) > args.topn:
        kept = kept[:args.topn]

    kept_total = sum(cnt for _, cnt in kept)
    print(f"[Step2] Kept {len(kept)} clause templates (total pairs: {kept_total})")

    # Assign template IDs and build entries
    entries = []
    tpl2id = {}
    for rank, (tpl, cnt) in enumerate(kept, 1):
        template_id = f"IMP{rank:06d}"
        tpl2id[tpl] = template_id
        entries.append({
            "rank": rank,
            "template_id": template_id,
            "count": cnt,
            "clause_text": tpl,
            "location": clause_to_location.get(tpl, "unknown"),
        })

    # Build BM25 index
    index_docs = []
    docs_counts = []
    doc2clause = []

    for tpl, _ in kept:
        tid = tpl2id[tpl]
        docs = clause_to_docs.get(tpl, [])
        # Keep up to max_docs_per_clause
        docs = docs[:args.max_docs_per_clause]
        
        for doc_text in docs:
            toks = tokenize_for_bank(doc_text)
            if toks:
                index_docs.append(" ".join(toks))
                docs_counts.append(toks)
                doc2clause.append(tid)

    idf = build_idf(docs_counts)

    bank = {
        "version": "impression_clause_bank_v1",
        "entries": entries,
        "index_docs": index_docs,
        "docs_counts": docs_counts,
        "doc2clause": doc2clause,
        "idf": idf,
    }

    with open(args.out_bank, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)

    print(f"[Step2] Wrote {args.out_bank}")
    print(f"[Step2] entries={len(entries)}, index_docs={len(index_docs)}")

if __name__ == "__main__":
    main()
