#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2: Split tokens into "seen" and "impression" sections.
Input: step1_tokens.jsonl
Output: JSONL with {"case_id":..., "seen_tokens":[...], "imp_tokens":[...]}

Run:
python step2_split_sections.py --inp step1_tokens.jsonl --out step2_sections.jsonl
"""

import argparse
import json
from typing import List, Tuple, Optional


def find_anchor(tokens: List[str], anchor: List[str]) -> int:
    if not anchor or len(tokens) < len(anchor):
        return -1
    L = len(anchor)
    for i in range(len(tokens) - L + 1):
        if tokens[i:i+L] == anchor:
            return i
    return -1


def find_anchor_fuzzy(tokens: List[str], variants: List[List[str]], single_token_variants: Optional[List[str]] = None) -> int:
    for a in variants:
        idx = find_anchor(tokens, a)
        if idx != -1:
            return idx
    if single_token_variants:
        for i, t in enumerate(tokens):
            if t in single_token_variants:
                return i
    return -1


def strip_header(tokens: List[str], kind: str) -> List[str]:
    if not tokens:
        return tokens
    seq = ["超声", "发现"] if kind == "seen" else ["超声", "提示"]

    if len(tokens) >= 2 and tokens[0:2] == seq:
        j = 2
        if j < len(tokens) and tokens[j] in {"：", ":"}:
            j += 1
        return tokens[j:]

    if tokens[0] in {"超声发现", "超声提示", "超声发现：", "超声提示："}:
        j = 1
        if j < len(tokens) and tokens[j] in {"：", ":"}:
            j += 1
        return tokens[j:]

    return tokens


def split_sections(tokens: List[str]) -> Tuple[List[str], List[str]]:
    idx_seen = find_anchor_fuzzy(tokens, variants=[["超声", "发现"]], single_token_variants=["超声发现", "超声发现："])
    idx_imp  = find_anchor_fuzzy(tokens, variants=[["超声", "提示"]], single_token_variants=["超声提示", "超声提示："])

    if idx_seen != -1 and idx_imp != -1 and idx_imp > idx_seen:
        seen = tokens[idx_seen:idx_imp]
        imp  = tokens[idx_imp:]
    elif idx_seen != -1:
        seen, imp = tokens[idx_seen:], []
    elif idx_imp != -1:
        seen, imp = [], tokens[idx_imp:]
    else:
        seen, imp = tokens, []

    return strip_header(seen, "seen"), strip_header(imp, "imp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", default="step2_sections.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    n = 0
    with open(args.inp, "r", encoding="utf-8") as f_in, open(args.out, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if args.limit and n >= args.limit:
                break
            obj = json.loads(line)
            case_id = obj.get("case_id", "")
            tokens = obj.get("tokens", [])
            if not case_id or not tokens:
                continue
            seen, imp = split_sections(tokens)
            f_out.write(json.dumps({"case_id": case_id, "seen_tokens": seen, "imp_tokens": imp}, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Step2] wrote {n} rows -> {args.out}")


if __name__ == "__main__":
    main()
