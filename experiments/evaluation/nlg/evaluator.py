"""Finalized Chinese NLG evaluation used by the release experiments.

BLEU and METEOR are corpus scores; the 95% interval resamples the reports and recomputes the corpus scores in every
resample (corpus.py; Supplementary Tables S14, S16 and S17). For SMU-HMC the paper scores every method against the same
pre-tokenized reference reports (``--reference-csv``); KMVE and ZJH-TS use the reference stored with each result.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common.bootstrap import (
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    format_number,
    format_pm,
)
from experiments.common.config import ReproductionConfig, load_reproduction_config, load_selected_ids
from experiments.common.io import (
    ground_truth_of,
    load_json_items,
    normalize_text,
    prediction_of,
    report_id_of,
    write_csv,
    write_json,
)
from experiments.evaluation.nlg import corpus


METRICS = corpus.METRICS
_USERDICTS_LOADED: set[str] = set()


def load_tokenizer(config: ReproductionConfig):
    import jieba

    words = config.project_root / "report_profiles" / "default" / "assets" / "key_technical_words.txt"
    # Load the dictionary once per process: every load adds the word frequencies again, which changes the
    # segmentation of later files when several files are scored in one process.
    if words.is_file() and str(words) not in _USERDICTS_LOADED:
        jieba.load_userdict(str(words))
        _USERDICTS_LOADED.add(str(words))
    return jieba


def load_reference_csv(path: Path) -> dict[str, str]:
    """Pre-tokenized reference reports (columns ``case_id`` and ``ground_truth_tokenized``)."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["case_id"]: row["ground_truth_tokenized"] for row in csv.DictReader(handle)}


def build_pairs(
    config: ReproductionConfig,
    input_path: Path,
    *,
    dataset: str,
    reference: dict[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """(report_id, reference tokens, prediction tokens), sorted by report ID. With ``reference`` (pre-tokenized
    references by case ID) the reference is not tokenized again and the last prediction of a case is used."""
    jieba = load_tokenizer(config)
    if reference is not None:
        predictions: dict[str, str] = {}
        for item in load_json_items(input_path):
            if item.get("success") is False:
                continue
            report_id = report_id_of(item)
            prediction = normalize_text(prediction_of(item))
            if report_id in reference and prediction:
                predictions[report_id] = prediction
        pairs = [(report_id, normalize_text(reference[report_id]), " ".join(jieba.lcut(prediction)))
                 for report_id, prediction in predictions.items()]
        pairs.sort(key=lambda row: row[0])
        return pairs
    pairs: list[tuple[str, str, str]] = []
    for item in load_json_items(input_path):
        if item.get("success") is False:
            continue
        report_id = report_id_of(item)
        prediction = normalize_text(prediction_of(item))
        ground_truth = normalize_text(ground_truth_of(item))
        if not report_id or not ground_truth or not prediction:
            continue
        gt_tokens = " ".join(jieba.lcut(ground_truth))
        pred_tokens = " ".join(jieba.lcut(prediction))
        pairs.append((report_id, gt_tokens, pred_tokens))
    pairs.sort(key=lambda row: row[0])
    return pairs


def _scorers() -> list[tuple[Any, str | list[str]]]:
    try:
        from pycocoevalcap.bleu.bleu import Bleu
    except ImportError as exc:
        raise RuntimeError(
            "pycocoevalcap is required for fresh NLG scoring; install "
            "experiments/requirements-core.txt or use bootstrap-nlg on existing per-case scores"
        ) from exc

    try:
        from pycocoevalcap.meteor.meteor import Meteor
    except Exception:
        from pycocoevalcap.meteor import Meteor
    try:
        from pycocoevalcap.rouge.rouge import Rouge
    except Exception:
        from pycocoevalcap.rouge import Rouge
    return [
        (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
    ]


def _meteor():
    try:
        from pycocoevalcap.meteor.meteor import Meteor
    except Exception:
        from pycocoevalcap.meteor import Meteor
    return Meteor()


def compute_scores(pairs: list[tuple[str, str, str]]) -> dict[str, dict[str, Any]]:
    ground_truths = {index: [gt] for index, (_, gt, _) in enumerate(pairs)}
    predictions = {index: [prediction] for index, (_, _, prediction) in enumerate(pairs)}
    results: dict[str, dict[str, Any]] = {}
    for scorer, names in _scorers():
        try:
            try:
                score, per_case = scorer.compute_score(ground_truths, predictions, verbose=0)
            except TypeError:
                score, per_case = scorer.compute_score(ground_truths, predictions)
        except Exception as exc:
            metrics = names if isinstance(names, list) else [names]
            print(f"[WARN] scorer {metrics} failed: {type(exc).__name__}: {exc}")
            for metric in metrics:
                results[metric] = {
                    "mean": math.nan,
                    "scores": np.full(len(pairs), np.nan, dtype=float),
                }
            continue
        if isinstance(names, list):
            for index, metric in enumerate(names):
                results[metric] = {
                    "mean": float(score[index]),
                    "scores": np.asarray(per_case[index], dtype=float),
                }
        else:
            results[names] = {
                "mean": float(score),
                "scores": np.asarray(per_case, dtype=float),
            }
    return results


def evaluate_result_file(
    config: ReproductionConfig,
    input_path: Path,
    *,
    dataset: str,
    model: str,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    bootstrap_samples: int = DEFAULT_SAMPLES,
    center_policy: str = "corpus",
    job_index: int = 0,
    selected_ids: Path | None = None,
    allow_missing_selected: bool = False,
    reference_csv: Path | None = None,
) -> dict[str, Any]:
    reference = load_reference_csv(reference_csv) if reference_csv else None
    pairs = build_pairs(config, input_path, dataset=dataset, reference=reference)
    include = load_selected_ids(selected_ids)
    if include is not None:
        available = {report_id for report_id, _, _ in pairs}
        missing = sorted(include - available)
        if missing and not allow_missing_selected:
            raise RuntimeError(
                f"{dataset}: {len(missing)} selected report IDs are missing; first={missing[:5]}"
            )
        pairs = [row for row in pairs if row[0] in include]
    if not pairs:
        raise RuntimeError(f"no valid ground-truth/prediction pairs in {input_path}")
    scores = compute_scores(pairs)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_case_rows: list[dict[str, Any]] = []
    for index, (report_id, _, _) in enumerate(pairs):
        row: dict[str, Any] = {"dataset": dataset, "model": model, "report_id": report_id}
        for metric in METRICS:
            row[metric] = f"{float(scores[metric]['scores'][index]):.8f}"
        per_case_rows.append(row)
    per_case_path = output_dir / "per_case_scores.csv"
    write_csv(per_case_path, per_case_rows, ["dataset", "model", "report_id", *METRICS])

    if center_policy not in {"corpus", "per_case"}:
        raise ValueError("center_policy must be 'corpus' or 'per_case'")
    if job_index < 0:
        raise ValueError("job_index must be non-negative")
    if center_policy == "corpus":  # corpus scores, recomputed in every resample (the paper's method)
        stats = corpus.report_statistics(pairs, scores, _meteor())
        counts = corpus.resample_counts(len(pairs), bootstrap_samples, seed, skip=job_index)
        corpus_low, corpus_high = corpus.interval(stats, counts)
    else:  # mean of per-case scores and its bootstrap
        rng = np.random.default_rng(seed)
        for _ in range(job_index):
            rng.integers(0, len(pairs), size=(bootstrap_samples, len(pairs)))
        sample_indices = rng.integers(0, len(pairs), size=(bootstrap_samples, len(pairs)))
    summary: dict[str, Any] = {
        "dataset": dataset,
        "model": model,
        "n": len(pairs),
        "input": str(input_path),
        "ground_truth_policy": "reference_csv" if reference is not None else "embedded",
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "center_policy": center_policy,
        "interval_method": ("corpus scores recomputed in every resample" if center_policy == "corpus"
                            else "mean of per-case scores"),
        "bootstrap_job_index": job_index,
        "per_case_scores": str(per_case_path),
    }
    long_rows: list[dict[str, Any]] = []
    for j, metric in enumerate(METRICS):
        if center_policy == "corpus":
            mean, low, high = float(stats["point"][j]), float(corpus_low[j]), float(corpus_high[j])
        else:
            values = np.asarray(scores[metric]["scores"], dtype=float)
            mean = float(np.mean(values))
            low, high = np.percentile(np.mean(values[sample_indices], axis=1), [2.5, 97.5])
        half = (float(high) - float(low)) / 2.0
        summary[metric] = format_pm(mean, half)
        summary[f"{metric}_mean"] = format_number(mean)
        summary[f"{metric}_ci_low"] = format_number(low)
        summary[f"{metric}_ci_high"] = format_number(high)
        summary[f"{metric}_ci_half"] = format_number(half)
        long_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n": len(pairs),
                "metric": metric,
                "mean": format_number(mean),
                "ci_low": format_number(low),
                "ci_high": format_number(high),
                "ci_half": format_number(half),
                "mean_pm_ci_half": format_pm(mean, half),
                "seed": seed,
                "bootstrap_samples": bootstrap_samples,
                "center_policy": center_policy,
                "bootstrap_job_index": job_index,
            }
        )
    write_json(output_dir / "summary.json", summary)
    write_csv(
        output_dir / "bootstrap_95ci_long.csv",
        long_rows,
        [
            "dataset",
            "model",
            "n",
            "metric",
            "mean",
            "ci_low",
            "ci_high",
            "ci_half",
            "mean_pm_ci_half",
            "seed",
            "bootstrap_samples",
            "center_policy",
            "bootstrap_job_index",
        ],
    )
    write_csv(output_dir / "bootstrap_95ci_wide.csv", [summary], list(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--center-policy",
        choices=["corpus", "per_case"],
        default="corpus",
        help="corpus: corpus BLEU/METEOR recomputed in every resample (the paper's method); "
        "per_case: mean of per-case scores and its bootstrap.",
    )
    parser.add_argument(
        "--job-index",
        type=int,
        default=0,
        help="Advance the shared seed RNG by this many cohort jobs before sampling.",
    )
    parser.add_argument("--selected-ids", type=Path, default=None)
    parser.add_argument("--allow-missing-selected", action="store_true")
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=None,
        help="pre-tokenized reference reports (case_id, ground_truth_tokenized); the paper uses one for SMU-HMC",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate_result_file(
        load_reproduction_config(args.config),
        args.input.resolve(),
        dataset=args.dataset,
        model=args.model,
        output_dir=args.output_dir.resolve(),
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        center_policy=args.center_policy,
        job_index=args.job_index,
        selected_ids=args.selected_ids.resolve() if args.selected_ids else None,
        allow_missing_selected=args.allow_missing_selected,
        reference_csv=args.reference_csv.resolve() if args.reference_csv else None,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
