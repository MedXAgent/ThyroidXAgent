"""Bootstrap archived NLG per-case scores without rerunning pycocoevalcap."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common.bootstrap import DEFAULT_SAMPLES, DEFAULT_SEED, format_number, format_pm
from experiments.common.config import load_selected_ids
from experiments.common.io import read_csv, write_csv, write_json
from experiments.evaluation.nlg.evaluator import METRICS


AUTHORITY_COLUMNS = {
    "BLEU_1": "BLEU-1",
    "BLEU_2": "BLEU-2",
    "BLEU_3": "BLEU-3",
    "BLEU_4": "BLEU-4",
    "METEOR": "METEOR",
    "ROUGE_L": "ROUGE-L",
}


def _authority_means(path: Path | None, dataset: str, model: str) -> dict[str, float]:
    if path is None:
        return {}
    matches = [
        row
        for row in read_csv(path)
        if row.get("dataset") == dataset and row.get("model") == model
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one authority row for {dataset}/{model}, found {len(matches)}")
    row = matches[0]
    means: dict[str, float] = {}
    for metric, column in AUTHORITY_COLUMNS.items():
        value = row.get(column, "").split("±", 1)[0].strip()
        if value and value != "N/A":
            means[metric] = float(value)
    return means


def bootstrap_scores(
    input_path: Path,
    *,
    dataset: str,
    model: str,
    selected_ids: Path | None = None,
    authority: Path | None = None,
    authority_dataset: str | None = None,
    authority_model: str | None = None,
    seed: int = DEFAULT_SEED,
    bootstrap_samples: int = DEFAULT_SAMPLES,
    job_index: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = read_csv(input_path)
    include = load_selected_ids(selected_ids)
    if include is not None:
        rows = [row for row in rows if (row.get("report_id") or row.get("case_id")) in include]
    if not rows:
        raise RuntimeError(f"no per-case NLG rows in {input_path}")
    if job_index < 0:
        raise ValueError("job_index must be non-negative")

    centers = _authority_means(
        authority,
        authority_dataset or dataset,
        authority_model or model,
    )
    rng = np.random.default_rng(seed)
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
        "center_source": str(authority or "per-case mean"),
    }
    long_rows: list[dict[str, Any]] = []
    for metric in METRICS:
        values = np.asarray(
            [float(row[metric]) if row.get(metric, "").strip() else math.nan for row in rows],
            dtype=float,
        )
        with np.errstate(all="ignore"):
            bootstrap = np.nanmean(values[sample_indices], axis=1)
        low, high = np.nanpercentile(bootstrap, [2.5, 97.5])
        mean = centers.get(metric, float(np.nanmean(values)))
        half = (float(high) - float(low)) / 2.0
        summary[metric] = format_pm(mean, half)
        summary[f"{metric}_mean"] = format_number(mean)
        summary[f"{metric}_ci_low"] = format_number(float(low))
        summary[f"{metric}_ci_high"] = format_number(float(high))
        summary[f"{metric}_ci_half"] = format_number(half)
        long_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n": len(rows),
                "metric": metric,
                "mean": format_number(mean),
                "ci_low": format_number(float(low)),
                "ci_high": format_number(float(high)),
                "ci_half": format_number(half),
                "mean_pm_ci_half": format_pm(mean, half),
                "seed": seed,
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_job_index": job_index,
            }
        )
    return summary, long_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--selected-ids", type=Path, default=None)
    parser.add_argument("--authority", type=Path, default=None)
    parser.add_argument("--authority-dataset", default=None)
    parser.add_argument("--authority-model", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--job-index", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary, rows = bootstrap_scores(
        args.input.resolve(),
        dataset=args.dataset,
        model=args.model,
        selected_ids=args.selected_ids.resolve() if args.selected_ids else None,
        authority=args.authority.resolve() if args.authority else None,
        authority_dataset=args.authority_dataset,
        authority_model=args.authority_model,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        job_index=args.job_index,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "bootstrap_95ci_wide.csv", [summary], list(summary))
    write_csv(output_dir / "bootstrap_95ci_long.csv", rows, list(rows[0]))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
