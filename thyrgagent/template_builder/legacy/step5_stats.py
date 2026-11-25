#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step5 v4: Fix 2 issues:
1) measure sentences often have fused token like '峡部厚' so detect any token containing '峡部'
2) nodule sentences often have fused token like '右叶见/左叶见/峡部见', so detect tokens ending with '见' but not starting with '未'

Input: step4_delex_v2.jsonl
Outputs: templates_v4.json, meta_v4.json

Run:
python step5_template_stats_v4.py \
  --inp step4_delex_v2.jsonl \
  --out_templates templates_v4.json \
  --out_meta meta_v4.json \
  --topn 50
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from typing import List, Dict

SIZE_ANY_RE = re.compile(r"<SIZE2>|<SIZE3>")

NEG_TOKENS = {"未见", "未探及", "未发现", "未探到"}
# explicit positive tokens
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
    return " ".join(tokens).strip()

def compute_k90(counter: Counter) -> int:
    total = sum(counter.values())
    if total == 0:
        return 0
    cum = 0
    for k, (_, c) in enumerate(counter.most_common(), 1):
        cum += c
        if cum / total >= 0.90:
            return k
    return len(counter)

def any_token_contains(tokens: List[str], substr: str) -> bool:
    return any(substr in t for t in tokens)

def has_any_token(tokens_set: set, vocab: set) -> bool:
    return len(tokens_set & vocab) > 0

def has_pos_see(tokens: List[str]) -> bool:
    """
    token-level positive 'see' detection:
    - token equals in POS_SEE_TOKENS
    - OR token endswith('见') such as '右叶见','左叶见','峡部见'
    Exclude tokens starting with '未' (avoid '未见' substring trap)
    """
    for t in tokens:
        if t in POS_SEE_TOKENS:
            return True
        if t.endswith("见") and (not t.startswith("未")):
            # e.g. 右叶见 / 左叶见 / 峡部见
            return True
    return False

def has_neg(tokens_set: set) -> bool:
    return has_any_token(tokens_set, NEG_TOKENS)

def classify_seen(tokens: List[str]) -> str:
    ts = set(tokens)
    raw = "".join(tokens)
    has_size = bool(SIZE_ANY_RE.search(raw))

    # 1) LN first
    if (has_any_token(ts, LN_TOKENS) and ("淋巴结" in ts or "颈动脉" in ts or "颈部" in ts)):
        return "seen_ln"

    # 2) Measure: must mention BOTH lobes, have SIZE3, and contain isthmus info (token containing '峡部')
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

def classify_imp(tokens: List[str]) -> str:
    return "imp"

def nodule_meta_stats(tokens: List[str]) -> Dict[str, int]:
    raw = "".join(tokens)
    size_count = len(SIZE_ANY_RE.findall(raw))
    has_etc = ("等" in tokens)
    has_cdfi = ("CDFI" in tokens)
    has_internal = ("内部" in tokens and "回声" in tokens) or ("内部回声" in raw)
    return {
        "size_count": size_count,
        "has_etc": int(has_etc),
        "has_cdfi": int(has_cdfi),
        "has_internal": int(has_internal),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out_templates", default="templates_v4.json")
    ap.add_argument("--out_meta", default="meta_v4.json")
    ap.add_argument("--topn", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tpl_counters = defaultdict(Counter)
    sent_type_counts = Counter()
    nodule_meta = Counter()

    n = 0
    with open(args.inp, "r", encoding="utf-8") as f_in:
        for line in f_in:
            if args.limit and n >= args.limit:
                break
            obj = json.loads(line)
            case_id = obj.get("case_id", "")
            if not case_id:
                continue

            seen = obj.get("seen_delex", [])
            imp = obj.get("imp_delex", [])

            for sent in seen:
                stype = classify_seen(sent)
                sent_type_counts[stype] += 1
                tpl_counters[stype][tpl_str(sent)] += 1

                if stype == "seen_nodule":
                    m = nodule_meta_stats(sent)
                    nodule_meta[f"size_count={m['size_count']}"] += 1
                    nodule_meta[f"has_etc={bool(m['has_etc'])}"] += 1
                    nodule_meta[f"has_cdfi={bool(m['has_cdfi'])}"] += 1
                    nodule_meta[f"has_internal={bool(m['has_internal'])}"] += 1

            for sent in imp:
                stype = classify_imp(sent)
                sent_type_counts[stype] += 1
                tpl_counters[stype][tpl_str(sent)] += 1

            n += 1

    templates_report = {}
    for stype, ctr in tpl_counters.items():
        total = sum(ctr.values())
        k90 = compute_k90(ctr)
        top_list = []
        cum = 0
        for rank, (tpl, c) in enumerate(ctr.most_common(args.topn), 1):
            cum += c
            top_list.append({
                "rank": rank,
                "count": c,
                "ratio": (c / total) if total else 0.0,
                "cum_ratio": (cum / total) if total else 0.0,
                "template": tpl
            })
        templates_report[stype] = {
            "total_sentences": total,
            "unique_templates": len(ctr),
            "k90": k90,
            "top_templates": top_list
        }

    meta_report = {
        "sentence_type_counts": dict(sent_type_counts),
        "nodule_meta_distributions": dict(nodule_meta)
    }

    with open(args.out_templates, "w", encoding="utf-8") as f:
        json.dump(templates_report, f, ensure_ascii=False, indent=2)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta_report, f, ensure_ascii=False, indent=2)

    print(f"[Step5 v4] cases={n}")
    print("[Step5 v4] sentence_type_counts:", dict(sent_type_counts))
    print(f"[Step5 v4] wrote: {args.out_templates}, {args.out_meta}")

if __name__ == "__main__":
    main()
