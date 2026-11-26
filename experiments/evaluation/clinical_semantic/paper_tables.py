"""Reproduce the clinical semantic metrics of Supplementary Tables S15 and S16 from the paper's structured reports.

Input: the clinical part of the paper data package (``manifest.json``, ``structured/``). For each table row it lists,
case by case, the structured reference report and the structured generated report (extracted by GPT-4o-mini with the
prompt in prompt.py, as in ``evaluate-clinical``). Every pair is scored with ``ReportEvaluator`` (default settings);
the six metrics are means over the cases, ignoring missing values, and the 95% interval resamples the cases with
replacement (10,000 times, seed 42) and reports half the width of the 2.5th-97.5th percentile interval, as in
``bootstrap-clinical``. The original analysis drew the resamples of several result files one after another from one
generator: for each row the manifest lists the sizes of the files drawn before it (``draws_before``), and the cases are
stored in the order in which they were resampled, so every row gets its original resamples. With ``--expected`` (the
published values, ``paper_tables_expected.csv`` next to this file) every cell is compared at four decimals and the
command fails on a difference. No API calls.

    python -m experiments.cli paper-clinical-tables --package /path/to/paper_data/clinical --output-dir OUT \\
        --expected experiments/evaluation/clinical_semantic/paper_tables_expected.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.common.bootstrap import DEFAULT_SAMPLES, DEFAULT_SEED
from experiments.evaluation.clinical_semantic.bootstrap import METRICS
from experiments.evaluation.clinical_semantic.evaluator import ReportEvaluator

EXPECTED = Path(__file__).with_name("paper_tables_expected.csv")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resample_indices(n: int, samples: int, seed: int, draws_before: Sequence[int] = ()) -> np.ndarray:
    """Resampled case indices (samples x n); the generator first draws for files of the sizes in ``draws_before``."""
    rng = np.random.default_rng(seed)
    for size in draws_before:
        rng.integers(0, size, size=(samples, size))
    return rng.integers(0, n, size=(samples, n))


def mean_and_interval(values: np.ndarray, indices: np.ndarray) -> tuple[float, float, float] | None:
    """Mean ignoring missing values and the 2.5th/97.5th percentiles of the resampled means (None if all missing)."""
    if np.isnan(values).all():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # resamples without any non-missing case
        low, high = np.nanpercentile(np.nanmean(values[indices], axis=1), [2.5, 97.5])
    return float(np.nanmean(values)), float(low), float(high)


def reproduce(package: Path, *, samples: int = DEFAULT_SAMPLES,
              seed: int = DEFAULT_SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    evaluator = ReportEvaluator()
    rows: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []
    for entry in manifest["rows"]:
        path = package / entry["file"]
        if entry.get("sha256") and _sha256(path) != entry["sha256"]:
            raise RuntimeError(f"{entry['file']}: sha256 differs from the manifest")
        items = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("n") and len(items) != entry["n"]:
            raise RuntimeError(f"{entry['file']}: {len(items)} cases, the manifest lists {entry['n']}")
        scores = [asdict(evaluator.evaluate(item["reference"], item["generated"])) for item in items]
        indices = resample_indices(len(items), samples, seed, entry.get("draws_before") or [])
        label = {"table": entry["table"], "dataset": entry["dataset"], "row": entry["row"]}
        for item, score in zip(items, scores):
            per_case.append({**label, "report_id": item["report_id"],
                             **{column: "" if score[column] is None else score[column] for column in METRICS.values()}})
        for name, column in METRICS.items():
            values = np.asarray([np.nan if s[column] is None else float(s[column]) for s in scores], dtype=float)
            result = mean_and_interval(values, indices)
            if result is None:
                cell = {"value": "N/A", "half_width": "", "ci_low": "", "ci_high": ""}
            else:
                mean, low, high = result
                cell = {"value": f"{mean:.4f}", "half_width": f"{(high - low) / 2:.4f}",
                        "ci_low": f"{low:.6f}", "ci_high": f"{high:.6f}"}
            rows.append({**label, "metric": name, "n": len(items), "n_non_missing": int(np.count_nonzero(~np.isnan(values))),
                         **cell})
        print(f"{entry['table']} {entry['dataset']} {entry['row']}: n={len(items)}", flush=True)
    return rows, per_case


def compare(rows: list[dict[str, Any]], expected_path: Path) -> tuple[int, list[dict[str, str]]]:
    with expected_path.open("r", encoding="utf-8", newline="") as handle:
        expected = {(r["table"], r["dataset"], r["row"], r["metric"]): r for r in csv.DictReader(handle)}
    found = {(r["table"], r["dataset"], r["row"], r["metric"]): r for r in rows}
    differences = []
    for key, exp in expected.items():
        got = found.get(key)
        if got is None or (got["value"], got["half_width"]) != (exp["value"], exp["half_width"]):
            differences.append({"cell": "/".join(key), "expected": f"{exp['value']}±{exp['half_width']}",
                                "reproduced": f"{got['value']}±{got['half_width']}" if got else "missing"})
    return len(expected), differences


def write_tables(rows: list[dict[str, Any]], path: Path) -> None:
    lines = []
    for table in sorted({r["table"] for r in rows}):
        lines += [f"## {table}", "", "| Dataset | Row | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        keys = list(dict.fromkeys((r["dataset"], r["row"]) for r in rows if r["table"] == table))
        for dataset, name in keys:
            cells = {r["metric"]: r["value"] if r["value"] == "N/A" else f"{r['value']}±{r['half_width']}" for r in rows
                     if (r["table"], r["dataset"], r["row"]) == (table, dataset, name)}
            lines.append(f"| {dataset} | {name} | " + " | ".join(cells[m] for m in METRICS) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True, help="the clinical/ directory of the paper data package")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, default=None, help=f"published values to compare with (e.g. {EXPECTED.name})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows, per_case = reproduce(args.package.resolve(), samples=args.bootstrap_samples, seed=args.seed)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "rows.csv", rows)
    _write_csv(out / "per_case_scores.csv", per_case)
    write_tables(rows, out / "tables.md")
    if args.expected:
        n_expected, differences = compare(rows, args.expected.resolve())
        (out / "comparison.json").write_text(json.dumps({"cells_compared": n_expected, "differences": differences},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"compared {n_expected} cells with {args.expected.name}: {len(differences)} differ")
        return 1 if differences else 0
    print(f"wrote {len(rows)} cells to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
