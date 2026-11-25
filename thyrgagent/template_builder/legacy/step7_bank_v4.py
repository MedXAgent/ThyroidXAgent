#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

PUNCS = set(list("，。；：、（）()"))

def detok(tokenized_tpl: str) -> str:
    # tokenized: "甲状腺 左叶 大小 : <SIZE3> ， ..."
    # detok: "甲状腺左叶大小:<SIZE3>，..."
    return tokenized_tpl.replace(" ", "")

def load_templates_v4_all(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out = {}
    for t, info in obj.items():
        out[t] = info.get("top_templates", [])
    return out

def tokenize_template(tokenized_tpl: str) -> List[str]:
    # already space-separated tokens
    toks = [x for x in tokenized_tpl.strip().split() if x]
    return toks

def build_bm25_index(templates: List[dict]) -> dict:
    """
    templates: [{"template": "...", "count": 123, ...}, ...]
    Returns BM25 index info.
    """
    docs_tokens = []
    docs_counts = []
    df = Counter()
    total_len = 0

    for it in templates:
        tpl = it["template"]
        toks = tokenize_template(tpl)
        # optional: drop pure punctuation tokens (keeps BLEU style? here only for retrieval)
        toks_for_retrieval = [w for w in toks if w not in PUNCS]
        c = Counter(toks_for_retrieval)
        docs_tokens.append(toks_for_retrieval)
        docs_counts.append(c)
        total_len += sum(c.values())
        for w in c.keys():
            df[w] += 1

    N = len(docs_tokens)
    avgdl = (total_len / N) if N else 0.0
    idf = {}
    for w, dfi in df.items():
        # BM25+ style idf
        idf[w] = math.log(1 + (N - dfi + 0.5) / (dfi + 0.5))

    return {
        "N": N,
        "avgdl": avgdl,
        "idf": idf,
        "docs_tokens": docs_tokens,
        "docs_counts": docs_counts,
    }

def bm25_score(query_tokens: List[str], doc_count: Counter, doc_len: int, idf: Dict[str, float],
               k1: float = 1.2, b: float = 0.75) -> float:
    score = 0.0
    q = [w for w in query_tokens if w not in PUNCS]
    qfreq = Counter(q)
    for w, qf in qfreq.items():
        if w not in doc_count:
            continue
        tf = doc_count[w]
        w_idf = idf.get(w, 0.0)
        denom = tf + k1 * (1 - b + b * (doc_len / 1e-9 if False else 1.0))
        # replace doc_len normalization properly:
        # We'll pass normalized length outside to avoid confusion
        score += w_idf * (tf * (k1 + 1)) / (tf + k1)
    return score

def tokenize_query_like_training(text: str) -> List[str]:
    """
    简化版 query tokenization：直接按常见符号切分 + 保留英文字母串 + 保留占位符
    不依赖 jieba，避免环境差异。检索只要大致相似就够。
    """
    # 把常见标点两侧加空格
    for p in "，。；：、（）()":
        text = text.replace(p, f" {p} ")
    # 统一空白
    parts = [x for x in text.strip().split() if x]
    return parts

# template_builder: filter cue lists lifted from main() so that a corpus config can extend them (values unchanged)
NODULE_BAD_CUES = ["蜂窝状", "网格", "条索状", "体积增大", "弥漫", "血供分布紊乱"]
GLAND_NODULE_ECHO_CUES = ["低回声", "高回声", "无回声", "等回声", "混合回声", "混合性回声", 
                                "囊性", "囊实性", "实性", "囊肿"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates_json", required=True, help="templates_v4_all.json")
    ap.add_argument("--out_bank", default="template_bank_v4.json")
    ap.add_argument("--max_per_type", type=int, default=0,
                    help="0 means keep all templates in each type; else keep top-K by count")
    ap.add_argument("--filter_nodule", action="store_true",
                    help="filter seen_nodule templates to remove diffuse-gland style sentences")
    ap.add_argument("--filter_gland", action="store_true",
                    help="filter seen_gland templates to remove nodule-description style sentences")
    args = ap.parse_args()

    tpls_by_type = load_templates_v4_all(args.templates_json)

    bank = {"types": {}}

    for t, lst in tpls_by_type.items():
        # sort by count desc
        lst_sorted = sorted(lst, key=lambda x: x["count"], reverse=True)
        if args.max_per_type and len(lst_sorted) > args.max_per_type:
            lst_sorted = lst_sorted[:args.max_per_type]

        # optional: clean nodule templates (remove diffuse-thyroid descriptions)
        if args.filter_nodule and t == "seen_nodule":
            bad_cues = NODULE_BAD_CUES
            filtered = []
            for it in lst_sorted:
                s = it["template"]
                if any(cue in s for cue in bad_cues):
                    continue
                # keep ones with typical nodule structure
                if "<SIZE2>" not in s and "<SIZE3>" not in s:
                    continue
                if ("叶见" not in s and "峡部" not in s and "探及" not in s and "见" not in s):
                    continue
                filtered.append(it)
            lst_sorted = filtered

        # ==================== [2026-02-02 新增] 清理 seen_gland 中的结节描述模板 ====================
        # seen_gland 应该只包含描述腺体整体状态的模板（如形态、包膜、实质回声）
        # 需要过滤掉那些实际上是描述结节/囊肿的模板
        if args.filter_gland and t == "seen_gland":
            # 结节描述的特征词
            nodule_echo_cues = GLAND_NODULE_ECHO_CUES
            # 结节描述的结构特征：通常包含"见"+"大小约"+"边界"
            def is_nodule_description(s):
                has_size = "<SIZE2>" in s or "<SIZE3>" in s
                # 检测"X叶见"或"峡部见"模式（描述结节位置）
                has_loc_see = ("叶见" in s or "峡部见" in s)
                # 检测回声词 + 大小
                has_echo_with_size = has_size and any(cue in s for cue in nodule_echo_cues)
                # 检测边界清/欠清（结节特征）
                has_boundary = "边界" in s
                
                # 规则1: 有"X叶见" + 有回声词 + 有大小 → 结节描述
                if has_loc_see and has_echo_with_size:
                    return True
                # 规则2: 有回声词 + 有大小 + 有边界 → 结节描述
                if has_echo_with_size and has_boundary:
                    return True
                # 规则3: 有"大小约<SIZE" + 有边界 → 结节描述
                if has_size and ("大小约" in s or "大小 约" in s) and has_boundary:
                    return True
                return False
            
            filtered = []
            removed_count = 0
            for it in lst_sorted:
                s = it["template"]
                if is_nodule_description(s):
                    removed_count += 1
                    continue
                filtered.append(it)
            lst_sorted = filtered
            if removed_count > 0:
                print(f"[Step7] seen_gland: removed {removed_count} nodule-description templates")
        # ==================== [新增结束] ====================

        # prepare templates entries
        entries = []
        for it in lst_sorted:
            tpl_tok = it["template"]
            entries.append({
                "template_tokenized": tpl_tok,
                "template_text": detok(tpl_tok),
                "count": it["count"],
            })

        idx = build_bm25_index([{"template": e["template_tokenized"], "count": e["count"]} for e in entries])

        bank["types"][t] = {
            "entries": entries,
            "idf": idx["idf"],
            "avgdl": idx["avgdl"],
            # store token counts for runtime scoring
            "docs_counts": [
                dict(Counter(tokenize_template(e["template_tokenized"]))) for e in entries
            ]
        }

        print(f"[Step7] {t}: kept {len(entries)} templates")

    with open(args.out_bank, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)

    print(f"[Step7] wrote: {args.out_bank}")

if __name__ == "__main__":
    main()
