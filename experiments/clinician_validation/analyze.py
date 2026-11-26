"""Reproduce the clinician-validation table of ThyClinScore (see ``experiments/clinician_validation/__init__.py``).

Ratings file (CSV, one row per report and clinician): ``item_id``, ``rater`` and the five dimensions
``clinical_accuracy``, ``factual_consistency``, ``completeness``, ``readability``, ``clinical_usability``
(integers 1-5, or ``NA``).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from experiments.evaluation.clinical_semantic.evaluator import ReportEvaluator

DIMENSIONS = ["clinical_accuracy", "factual_consistency", "completeness", "readability", "clinical_usability"]
ROWS = {"clinical_accuracy": "Clinical accuracy", "factual_consistency": "Factual consistency", "completeness": "Completeness",
        "readability": "Readability", "clinical_usability": "Clinical usability", "five_dimension_mean": "Mean of five dimensions"}
PARAMETERS = {"default": (0.3, 0.5), "calibrated": (0.4, 0.7)}   # (lambda, eta) = ReportEvaluator(fusion_alpha, gate_min)
DATASETS = ["SMU-HMC", "KMVE", "ZJH-TS"]
EXPECTED = Path(__file__).with_name("paper_table_expected.csv")


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman's rho on the pairs where both values are finite, batched on the last axis."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    valid = np.isfinite(x) & np.isfinite(y)
    rx = rankdata(np.where(valid, x, np.nan), axis=-1, nan_policy="omit")
    ry = rankdata(np.where(valid, y, np.nan), axis=-1, nan_policy="omit")
    n = valid.sum(axis=-1)
    center = (n + 1) / 2
    rx, ry = rx - center[..., None], ry - center[..., None]
    num = np.nansum(rx * ry, axis=-1)
    den = np.sqrt(np.nansum(rx * rx, axis=-1) * np.nansum(ry * ry, axis=-1))
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=(n >= 2) & (den > 0))


def icc_2_1(values: np.ndarray) -> np.ndarray:
    """ICC(2,1), two-way absolute agreement, on the rows rated by both raters; batched on the last two axes (n x 2)."""
    a = np.asarray(values, float)
    valid = np.isfinite(a).all(axis=-1)
    a = np.where(valid[..., None], a, np.nan)
    n = valid.sum(axis=-1)
    k = 2
    means = np.where(valid, np.nansum(a, axis=-1) / k, np.nan)
    grand = np.nansum(a, axis=(-2, -1)) / np.maximum(n * k, 1)
    columns = np.nansum(a, axis=-2) / np.maximum(n[..., None], 1)
    msr = k * np.nansum((means - grand[..., None]) ** 2, axis=-1) / np.maximum(n - 1, 1)
    msc = n * np.sum((columns - grand[..., None]) ** 2, axis=-1) / (k - 1)
    residual = a - means[..., None] - columns[..., None, :] + grand[..., None, None]
    mse = np.nansum(residual ** 2, axis=(-2, -1)) / np.maximum((n - 1) * (k - 1), 1)
    den = msr + (k - 1) * mse + k * (msc - mse) / np.maximum(n, 1)
    return np.divide(msr - mse, den, out=np.full_like(den, np.nan, dtype=float), where=(n > 1) & (np.abs(den) > 1e-15))


def case_resamples(items: list[dict[str, Any]], samples: int, seed: int) -> np.ndarray:
    """Report indices of each resample (samples x reports): cases resampled within each stratum, the reports of a case
    kept together."""
    cases: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        cases[item["group_key"]].append(index)
    rng, blocks = np.random.default_rng(seed), []
    for stratum in sorted({item["stratum"] for item in items}):
        groups = [g for g in sorted(cases) if items[cases[g][0]]["stratum"] == stratum]
        rows = np.array([cases[g] for g in groups])
        if rows.ndim != 2:
            raise ValueError("every case must have the same number of reports")
        blocks.append(rows[rng.integers(0, len(groups), (samples, len(groups)))].reshape(samples, -1))
    return np.concatenate(blocks, axis=1)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    valid = np.asarray(values, float)
    valid = valid[np.isfinite(valid)]
    low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return float(low), float(high)


def read_ratings(path: Path, items: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    """Ratings as reports x dimensions x raters (NaN for NA)."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    raters = sorted({row["rater"] for row in rows})
    if len(raters) != 2:
        raise ValueError(f"expected two raters, found {raters}")
    table = {(row["item_id"], row["rater"]): row for row in rows}
    ratings = np.full((len(items), len(DIMENSIONS), 2), np.nan)
    for i, item in enumerate(items):
        for k, rater in enumerate(raters):
            row = table[(item["item_id"], rater)]
            for j, dimension in enumerate(DIMENSIONS):
                value = row[dimension].strip()
                ratings[i, j, k] = np.nan if value.upper() == "NA" else float(value)
    return ratings, raters


def targets(ratings: np.ndarray) -> dict[str, np.ndarray]:
    """Mean of the available ratings of each dimension and the mean of the five dimension means."""
    counts = np.isfinite(ratings).sum(axis=-1)
    means = np.divide(np.nansum(ratings, axis=-1), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    return {**{d: means[:, j] for j, d in enumerate(DIMENSIONS)}, "five_dimension_mean": means.mean(axis=1)}


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def reproduce(pairs_path: Path, ratings_path: Path, *, samples: int = 10_000, seed: int = 42) -> list[dict[str, Any]]:
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    evaluators = {name: ReportEvaluator(fusion_alpha=a, gate_min=b) for name, (a, b) in PARAMETERS.items()}
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        items = sorted((p for p in pairs if p["dataset"] == dataset), key=lambda p: p["item_id"])
        ratings, _ = read_ratings(ratings_path, items)
        resamples = case_resamples(items, samples, seed)
        ys = targets(ratings)
        for name, evaluator in evaluators.items():
            x = np.asarray([asdict(evaluator.evaluate(p["reference"], p["generated"]))["final_score"] for p in items], float)
            for target, y in ys.items():
                low, high = percentile_interval(spearman(x[resamples], y[resamples]))
                rows.append({"statistic": name, "row": ROWS[target], "dataset": dataset, "n_reports": int((np.isfinite(x) & np.isfinite(y)).sum()),
                             "value": _fmt(float(spearman(x, y))), "ci_low": _fmt(low), "ci_high": _fmt(high)})
        for j, dimension in enumerate(DIMENSIONS):
            values = ratings[:, j, :]
            low, high = percentile_interval(icc_2_1(values[resamples]))
            rows.append({"statistic": "icc_2_1", "row": ROWS[dimension], "dataset": dataset,
                         "n_reports": int(np.isfinite(values).all(axis=1).sum()),
                         "value": _fmt(float(icc_2_1(values))), "ci_low": _fmt(low), "ci_high": _fmt(high)})
        print(f"{dataset}: {len(items)} reports", flush=True)
    return rows


def compare(rows: list[dict[str, Any]], expected_path: Path) -> tuple[int, list[dict[str, str]]]:
    with expected_path.open("r", encoding="utf-8", newline="") as handle:
        expected = {(r["statistic"], r["row"], r["dataset"]): r for r in csv.DictReader(handle)}
    found = {(r["statistic"], r["row"], r["dataset"]): r for r in rows}
    differences = []
    for key, exp in expected.items():
        got = found.get(key)
        cells = ("value", "ci_low", "ci_high")
        if got is None or any(got[c] != exp[c] for c in cells):
            differences.append({"cell": "/".join(key), "expected": " ".join(exp[c] for c in cells),
                                "reproduced": " ".join(got[c] for c in cells) if got else "missing"})
    return len(expected), differences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structured-pairs", type=Path, required=True, help="clinician_validation/structured_pairs.json")
    parser.add_argument("--ratings", type=Path, required=True, help="the clinician ratings (available on request)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, default=None, help=f"published values to compare with (e.g. {EXPECTED.name})")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = reproduce(args.structured_pairs.resolve(), args.ratings.resolve(), samples=args.bootstrap_samples, seed=args.seed)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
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
