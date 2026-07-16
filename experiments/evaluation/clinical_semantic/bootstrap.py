"""Case-level bootstrap confidence intervals for ThyClin metrics."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common.bootstrap import DEFAULT_SAMPLES, DEFAULT_SEED, format_number, format_pm
from experiments.common.config import load_selected_ids
from experiments.common.io import read_csv, write_csv, write_json


METRICS = {
    "FDR_down": "lesion_hallucination_rate",
    "Feat_Acc": "lesion_feature_accuracy",
    "F1_Score": "lesion_detection_f1",
    "Complete": "completeness_pd",
    "Consist": "overall_score",
    "ThyClin": "final_score",
}


def summarize_metric_file(
    input_path: Path,
    *,
    dataset: str,
    model: str,
    seed: int = DEFAULT_SEED,
    bootstrap_samples: int = DEFAULT_SAMPLES,
    selected_ids: Path | None = None,
    job_index: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = read_csv(input_path)
    include = load_selected_ids(selected_ids)
    if include is not None:
        rows = [row for row in rows if (row.get("report_id") or row.get("case_id")) in include]
    if not rows:
        raise RuntimeError(f"no metric rows in {input_path}")

    rng = np.random.default_rng(seed)
    if job_index < 0:
        raise ValueError("job_index must be non-negative")
    for _ in range(job_index):
        rng.integers(0, len(rows), size=(bootstrap_samples, len(rows)))
    sample_indices = rng.integers(0, len(rows), size=(bootstrap_samples, len(rows)))
    summary: dict[str, Any] = {
        "dataset": dataset,
        "model": model,
        "n": len(rows),
        "metric_file": str(input_path),
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_job_index": job_index,
    }
    long_rows: list[dict[str, Any]] = []
    for display_name, source_column in METRICS.items():
        values = np.asarray(
            [float(row[source_column]) if row.get(source_column, "").strip() else math.nan for row in rows],
            dtype=float,
        )
        non_missing = int(np.count_nonzero(~np.isnan(values)))
        if non_missing:
            with np.errstate(all="ignore"):
                bootstrap = np.nanmean(values[sample_indices], axis=1)
            low, high = np.nanpercentile(bootstrap, [2.5, 97.5])
            mean = float(np.nanmean(values))
            half = (float(high) - float(low)) / 2.0
        else:
            mean = low = high = half = math.nan
        summary[display_name] = format_pm(mean, half)
        summary[f"{display_name}_mean"] = format_number(mean)
        summary[f"{display_name}_ci_low"] = format_number(float(low))
        summary[f"{display_name}_ci_high"] = format_number(float(high))
        summary[f"{display_name}_ci_half"] = format_number(half)
        long_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n_cases": len(rows),
                "n_non_missing": non_missing,
                "metric": display_name,
                "source_column": source_column,
                "mean": format_number(mean),
                "ci_low": format_number(float(low)),
                "ci_high": format_number(float(high)),
                "ci_half": format_number(half),
                "mean_pm_ci_half": format_pm(mean, half),
                "seed": seed,
                "bootstrap_samples": bootstrap_samples,
            }
        )
    return summary, long_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selected-ids", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--job-index",
        type=int,
        default=0,
        help="Advance the shared seed-42 RNG by this many cohort jobs before sampling.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary, rows = summarize_metric_file(
        args.input.resolve(),
        dataset=args.dataset,
        model=args.model,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        selected_ids=args.selected_ids.resolve() if args.selected_ids else None,
        job_index=args.job_index,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "bootstrap_95ci_wide.csv", [summary], list(summary))
    write_csv(
        output_dir / "bootstrap_95ci_long.csv",
        rows,
        [
            "dataset",
            "model",
            "n_cases",
            "n_non_missing",
            "metric",
            "source_column",
            "mean",
            "ci_low",
            "ci_high",
            "ci_half",
            "mean_pm_ci_half",
            "seed",
            "bootstrap_samples",
        ],
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
