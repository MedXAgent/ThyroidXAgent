"""Validate the fixed CSV/TSV/Overleaf table authority."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments.common.config import load_reproduction_config
from experiments.common.io import read_csv


EXPECTED_GROUPS = {
    "InHouse-1": 10,
    "KMVE": 9,
    "Center353-159": 10,
    "Center353-150": 10,
}

NLG_COLUMNS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]
CLINICAL_COLUMNS = ["FDR↓", "Feat Acc", "F1 Score", "Complete", "Consist", "ThyClin"]


def _normalize_model(name: str) -> str:
    return "ThyroidXAgent" if name == "ThyroidXAgent-clean" else name


def _read_presentation_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = list(csv.reader(handle, delimiter="\t"))
    rows: list[dict[str, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line or line[0] != "NLG metrics":
            index += 1
            continue
        dataset = lines[index + 1][0]
        index += 3
        while index < len(lines) and lines[index] and lines[index][0].strip():
            line = lines[index] + [""] * max(0, 17 - len(lines[index]))
            row = {
                "dataset": dataset,
                "model": _normalize_model(line[0]),
                "n": line[1],
            }
            row.update(dict(zip(NLG_COLUMNS, line[2:8])))
            if _normalize_model(line[9]) != row["model"] or line[10] != row["n"]:
                raise ValueError(f"TSV NLG/clinical row mismatch: {line}")
            row.update(dict(zip(CLINICAL_COLUMNS, line[11:17])))
            rows.append(row)
            index += 1
    return rows


def verify_tables(config_path: Path | None = None) -> list[str]:
    config = load_reproduction_config(config_path)
    root = config.public_path("tables/authority")
    csv_rows = read_csv(root / "final_results.csv")
    tsv_rows = _read_presentation_tsv(root / "final_results.tsv")
    errors: list[str] = []
    if csv_rows != tsv_rows:
        errors.append("CSV and TSV authority files contain different rows")
    groups: dict[str, int] = {}
    for row in csv_rows:
        groups[row["dataset"]] = groups.get(row["dataset"], 0) + 1
    if groups != EXPECTED_GROUPS:
        errors.append(f"unexpected dataset groups: {groups}")
    qwen_150 = [
        row
        for row in csv_rows
        if row["dataset"] == "Center353-150" and row["model"] == "Qwen3.5 Plus"
    ]
    if len(qwen_150) != 1 or qwen_150[0]["BLEU-1"] != "0.4964±0.0182":
        errors.append("ZJH-TS Qwen row is not the selected rerun02 authority")
    tex = (root / "overleaf_tables.tex").read_text(encoding="utf-8")
    for label in ("SMU-HMC Testset", "KMVE Testset", "ZJH-TS Testset"):
        if label not in tex:
            errors.append(f"Overleaf authority is missing {label}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    errors = verify_tables(args.config)
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 1
    print("[OK] final CSV, TSV, selected Qwen row, and Overleaf tables are consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
