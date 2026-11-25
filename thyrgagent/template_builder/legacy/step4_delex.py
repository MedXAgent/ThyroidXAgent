#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step4 v2: Delex tokens with robust size detection (including fused tokens).
Input: step3_sentences.jsonl
Output: step4_delex_v2.jsonl

Run:
python step4_delex_v2.py --inp step3_sentences.jsonl --out step4_delex_v2.jsonl
"""

import argparse
import json
import re
from typing import List

NUM_RE = re.compile(r"^\d+(\.\d+)?$")
NUMMM_RE = re.compile(r"^\d+(\.\d+)?mm$")
FUSED_SIZE3 = re.compile(r"^\d+(\.\d+)?×\d+(\.\d+)?×\d+(\.\d+)?mm$")
FUSED_SIZE2 = re.compile(r"^\d+(\.\d+)?×\d+(\.\d+)?mm$")

def is_num(t: str) -> bool:
    return bool(NUM_RE.match(t))

def is_nummm(t: str) -> bool:
    return bool(NUMMM_RE.match(t))

def delex_tokens(toks: List[str]) -> List[str]:
    out = []
    i = 0
    while i < len(toks):
        tk = toks[i]

        if FUSED_SIZE3.match(tk):
            out.append("<SIZE3>"); i += 1; continue
        if FUSED_SIZE2.match(tk):
            out.append("<SIZE2>"); i += 1; continue

        # TI-RADS
        if tk == "TI-RADS":
            if i + 2 < len(toks) and is_num(toks[i+1]) and toks[i+2] == "级":
                out.extend(["TI-RADS", "<T>", "级"]); i += 3; continue
        if tk == "TI":
            if i + 4 < len(toks) and toks[i+1] == "-" and toks[i+2] == "RADS" and is_num(toks[i+3]) and toks[i+4] == "级":
                out.extend(["TI-RADS", "<T>", "级"]); i += 5; continue

        # SIZE3: num × num × num(mm or nummm)
        if is_num(tk) and i + 4 < len(toks) and toks[i+1] == "×" and is_num(toks[i+2]) and toks[i+3] == "×":
            if is_nummm(toks[i+4]):
                out.append("<SIZE3>"); i += 5; continue
            if i + 5 < len(toks) and is_num(toks[i+4]) and toks[i+5] == "mm":
                out.append("<SIZE3>"); i += 6; continue

        # SIZE2: num × num(mm or nummm)
        if is_num(tk) and i + 2 < len(toks) and toks[i+1] == "×":
            if is_nummm(toks[i+2]):
                out.append("<SIZE2>"); i += 3; continue
            if i + 3 < len(toks) and is_num(toks[i+2]) and toks[i+3] == "mm":
                out.append("<SIZE2>"); i += 4; continue

        # num mm
        if is_nummm(tk):
            out.append("<NUM>mm"); i += 1; continue
        if is_num(tk) and i + 1 < len(toks) and toks[i+1] == "mm":
            out.append("<NUM>mm"); i += 2; continue

        out.append(tk); i += 1

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", default="step4_delex.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    n = 0
    with open(args.inp, "r", encoding="utf-8") as f_in, open(args.out, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if args.limit and n >= args.limit:
                break
            obj = json.loads(line)
            case_id = obj.get("case_id", "")
            if not case_id:
                continue
            seen = obj.get("seen_sents", [])
            imp  = obj.get("imp_sents", [])
            f_out.write(json.dumps({
                "case_id": case_id,
                "seen_delex": [delex_tokens(s) for s in seen],
                "imp_delex":  [delex_tokens(s) for s in imp]
            }, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Step4] wrote {n} rows -> {args.out}")

if __name__ == "__main__":
    main()
