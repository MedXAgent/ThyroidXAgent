#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 3: Split sections into sentences (token-level).
Input: step2_sections.jsonl
Output: step3_sentences.jsonl

Run:
python step3_split_sentences.py --inp step2_sections.jsonl --out step3_sentences.jsonl
"""

import argparse
import json
from typing import List

SENT_END_TOKENS = {"。", "；", ";"}

def is_sentence_end_token(tk: str) -> bool:
    if tk in SENT_END_TOKENS:
        return True
    return ("。" in tk) or ("；" in tk)

def split_sentences(tokens: List[str]) -> List[List[str]]:
    sents = []
    cur = []
    for tk in tokens:
        cur.append(tk)
        if is_sentence_end_token(tk):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return [s for s in sents if any(x.strip() for x in s)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", default="step3_sentences.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    n = 0
    with open(args.inp, "r", encoding="utf-8") as f_in, open(args.out, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if args.limit and n >= args.limit:
                break
            obj = json.loads(line)
            case_id = obj.get("case_id", "")
            seen = obj.get("seen_tokens", [])
            imp  = obj.get("imp_tokens", [])
            if not case_id:
                continue
            f_out.write(json.dumps({
                "case_id": case_id,
                "seen_sents": split_sentences(seen),
                "imp_sents": split_sentences(imp)
            }, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Step3] wrote {n} rows -> {args.out}")

if __name__ == "__main__":
    main()
