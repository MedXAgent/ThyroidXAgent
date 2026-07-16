"""Validate the final zero-shot model matrix and implementation entries."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_COUNTS = {"SMU-HMC": 8, "KMVE": 7, "ZJH-TS": 8}
POE_MODELS = {
    "GPT-4o",
    "GPT-5",
    "Gemini 2.5 Pro",
    "Qwen3.5 Plus",
    "Claude Sonnet 4.6",
}


def validate_matrix(path: Path | None = None) -> list[str]:
    source = path or ROOT / "MODEL_MATRIX.csv"
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    errors: list[str] = []
    counts = Counter(row["dataset"] for row in rows)
    if dict(counts) != EXPECTED_COUNTS:
        errors.append(f"unexpected dataset counts: {dict(counts)}")
    for dataset in EXPECTED_COUNTS:
        models = {row["model"] for row in rows if row["dataset"] == dataset}
        missing_poe = POE_MODELS - models
        if missing_poe:
            errors.append(f"{dataset} is missing Poe models: {sorted(missing_poe)}")
    if any(row["model"].startswith("Qwen") and row["implementation"] == "Local" for row in rows):
        errors.append("local Qwen must not appear in the final comparison matrix")
    kmve_rows = [row for row in rows if row["dataset"] == "KMVE" and row["model"] == "KMVE"]
    if kmve_rows:
        errors.append("KMVE must not be evaluated against itself")
    for row in rows:
        entry = ROOT / row["entry"]
        if not entry.is_file():
            errors.append(f"missing entry for {row['dataset']}/{row['model']}: {row['entry']}")
    return errors


def main() -> int:
    errors = validate_matrix()
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 1
    print("[OK] final zero-shot matrix: SMU-HMC=8, KMVE=7, ZJH-TS=8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
