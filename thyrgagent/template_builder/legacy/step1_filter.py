#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step1 v2: Filter tokenized reports by completeness score and exclude test set via test_set_single.json.

Inputs:
  - train_tokenized_reports.csv (case_id, tokenized_report, ...)
  - report_completeness_summary.csv (Batch,CaseID,CompletenessScore,...)
  - test_set_single.json (list of {"id": "BatchXX_YYYYMMDD_Pxxx", ...})

Output:
  - JSONL: {"case_id": "...", "tokens": [...]}

Run:
python step1_filter_by_completeness_v2.py \
  --token_csv /path/to/Ultrasound-Report-Generation/ExtractToken/train_tokenized_reports.csv \
  --comp_csv /path/to/ReportData_ROI/report_completeness_summary.csv \
  --test_json /path/to/ReportData_ROI/test_set_single.json \
  --verify_root /path/to/ReportData_ROI \
  --min_score 0.9 \
  --out step1_tokens_filtered.jsonl
"""

import argparse
import csv
import json
import os
from typing import Set, List, Optional


def normalize_tokenized_report(tokenized: str) -> List[str]:
    if tokenized is None:
        return []
    tokenized = tokenized.strip()
    if not tokenized:
        return []
    tokenized = " ".join(tokenized.split())
    return tokenized.split(" ")


def load_test_ids(test_json_path: str) -> Set[str]:
    """
    test_set_single.json format:
    [
      {"type":"single","id":"Batch14_20250611_P331","rel_path":"Batch14/20250611_P331","score":1.0},
      ...
    ]
    """
    with open(test_json_path, "r", encoding="utf-8") as f:
        arr = json.load(f)
    ids = set()
    for x in arr:
        cid = (x.get("id") or "").strip()
        if cid:
            ids.add(cid)
    return ids


def load_high_quality_cases(comp_csv: str,
                            min_score: float,
                            require_has_thyroid_size: bool = False,
                            verify_root: Optional[str] = None) -> Set[str]:
    """
    Returns set of case_id in format Batch_CaseID (e.g., Batch5_20250218_P1163)
    Only includes rows with CompletenessScore >= min_score.
    If verify_root is set, also requires directory exists: verify_root/Batch/CaseID
    """
    keep: Set[str] = set()
    with open(comp_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        needed = {"Batch", "CaseID", "CompletenessScore"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Completeness CSV missing columns: {needed}, got={reader.fieldnames}")

        for row in reader:
            batch = (row.get("Batch") or "").strip()
            cid = (row.get("CaseID") or "").strip()
            if not batch or not cid:
                continue

            try:
                score = float(row.get("CompletenessScore", "nan"))
            except ValueError:
                continue
            if score < min_score:
                continue

            if require_has_thyroid_size:
                hts = (row.get("HasThyroidSize") or "").strip().lower()
                if hts not in {"true", "1", "yes"}:
                    continue

            full_case_id = f"{batch}_{cid}"

            if verify_root:
                real_dir = os.path.join(verify_root, batch, cid)
                if not os.path.isdir(real_dir):
                    continue

            keep.add(full_case_id)

    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token_csv", required=True)
    ap.add_argument("--comp_csv", required=True)
    ap.add_argument("--test_json", required=True, help="test_set_single.json path")
    ap.add_argument("--verify_root", default="", help="ReportData_ROI root; verify root/Batch/CaseID exists")
    ap.add_argument("--min_score", type=float, default=0.9)
    ap.add_argument("--require_has_thyroid_size", action="store_true")
    ap.add_argument("--out", default="step1_tokens_filtered.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    verify_root = args.verify_root.strip() or None

    test_ids = load_test_ids(args.test_json)
    print(f"[Step1 v2] Loaded test ids: {len(test_ids)}")

    good_cases = load_high_quality_cases(
        comp_csv=args.comp_csv,
        min_score=args.min_score,
        require_has_thyroid_size=args.require_has_thyroid_size,
        verify_root=verify_root
    )
    print(f"[Step1 v2] High-quality cases (score>={args.min_score}): {len(good_cases)}")

    total_rows = 0
    kept = 0
    excluded_test = 0
    excluded_not_in_good = 0

    with open(args.token_csv, "r", encoding="utf-8-sig", newline="") as f_in, open(args.out, "w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        needed = {"case_id", "tokenized_report"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Token CSV missing columns: {needed}, got={reader.fieldnames}")

        for row in reader:
            if args.limit and total_rows >= args.limit:
                break
            total_rows += 1

            case_id = (row.get("case_id") or "").strip()
            if not case_id:
                continue

            if case_id in test_ids:
                excluded_test += 1
                continue

            if case_id not in good_cases:
                excluded_not_in_good += 1
                continue

            tokens = normalize_tokenized_report(row.get("tokenized_report", ""))
            if not tokens:
                continue

            f_out.write(json.dumps({"case_id": case_id, "tokens": tokens}, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[Step1 v2] token_csv rows read: {total_rows}")
    print(f"[Step1 v2] kept: {kept}")
    print(f"[Step1 v2] excluded_test: {excluded_test}")
    print(f"[Step1 v2] excluded_not_in_good: {excluded_not_in_good}")
    print(f"[Step1 v2] output: {args.out}")


if __name__ == "__main__":
    main()
