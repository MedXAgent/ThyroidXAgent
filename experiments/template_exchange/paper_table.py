"""Reproduce the template-exchange table of the paper (Supplementary Table S19) from the paper data package.

Inputs (``--paper-data``, the package root): ``nlg/`` and ``clinical/`` (the original ThyroidXAgent reports and their
structured reports, Supplementary Tables S14 and S15) and ``template_exchange/`` (the reports generated after exchanging
the templates, and their structured reports).

- Original templates: the ThyroidXAgent cells of S14 (lexical metrics) and S15 (ThyClinScore).
- Exchanged templates: the lexical metrics as in S14 (corpus BLEU and METEOR, mean ROUGE-L) and the mean ThyClinScore;
  the 95% interval resamples the reports with the resamples of S14 (10,000 times, seed 42, one set per test set).
- Change: exchanged minus original, computed in the same resamples (paired).

With ``--expected`` (``paper_table_expected.csv`` next to this file) every cell is compared at four decimals and the
command fails on a difference. No API calls; Java is required for METEOR.

    python -m experiments.cli paper-template-exchange --paper-data /path/to/paper_data --output-dir OUT \\
        --expected experiments/template_exchange/paper_table_expected.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common.bootstrap import DEFAULT_SAMPLES, DEFAULT_SEED
from experiments.common.config import load_reproduction_config
from experiments.evaluation.clinical_semantic.evaluator import ReportEvaluator
from experiments.evaluation.clinical_semantic.paper_tables import mean_and_interval, resample_indices
from experiments.evaluation.nlg import corpus
from experiments.evaluation.nlg.evaluator import _meteor, build_pairs, compute_scores, load_reference_csv

EXPECTED = Path(__file__).with_name("paper_table_expected.csv")
COLUMNS = [*corpus.METRICS, "ThyClinScore"]


def _read(path: Path, sha256: str | None = None) -> Any:
    if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise RuntimeError(f"{path}: sha256 differs from the manifest")
    return json.loads(path.read_text(encoding="utf-8"))


def _final_scores(evaluator: ReportEvaluator, items: list[dict[str, Any]]) -> dict[str, float]:
    return {item["report_id"]: float(asdict(evaluator.evaluate(item["reference"], item["generated"]))["final_score"])
            for item in items}


def _cell(value: float, low: float, high: float) -> dict[str, str]:
    return {"value": f"{round(float(value), 4):.4f}", "half_width": f"{round(float(high - low) / 2, 4):.4f}"}


def reproduce(paper_data: Path, *, config_path: Path | None = None, samples: int = DEFAULT_SAMPLES,
              seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    config = load_reproduction_config(config_path)
    nlg = _read(paper_data / "nlg" / "manifest.json")
    references = {name: load_reference_csv(paper_data / "nlg" / spec["file"]) for name, spec in nlg["references"].items()}
    manifest = _read(paper_data / "template_exchange" / "manifest.json")
    meteor, evaluator = _meteor(), ReportEvaluator()
    rows: list[dict[str, Any]] = []
    for entry in manifest["rows"]:
        dataset = entry["dataset"]
        reference = references.get(dataset) if entry.get("reference", "embedded") != "embedded" else None
        original = build_pairs(config, paper_data / entry["original_reports"], dataset=dataset, reference=reference)
        exchanged = build_pairs(config, paper_data / "template_exchange" / entry["reports"], dataset=dataset, reference=reference)
        ids = [report_id for report_id, _, _ in original]
        if [report_id for report_id, _, _ in exchanged] != ids:
            raise RuntimeError(f"{dataset}: the exchanged reports cover other cases than the original reports")
        stats = [corpus.report_statistics(pairs, compute_scores(pairs), meteor) for pairs in (original, exchanged)]
        original_items = _read(paper_data / entry["original_structured"])
        thyclin_original = _final_scores(evaluator, original_items)
        thyclin_exchanged = _final_scores(evaluator, _read(paper_data / "template_exchange" / entry["structured"],
                                                            entry.get("structured_sha256")))
        thyclin = [np.asarray([scores[report_id] for report_id in ids]) for scores in (thyclin_original, thyclin_exchanged)]
        counts = corpus.resample_counts(len(ids), samples, seed)       # the resamples of Supplementary Table S14
        resampled = [np.column_stack([corpus.resampled(s, counts), (counts @ t) / counts.sum(1)]) for s, t in zip(stats, thyclin)]
        points = [np.asarray(list(s["point"]) + [t.mean()]) for s, t in zip(stats, thyclin)]
        low_o, high_o = np.percentile(resampled[0], [2.5, 97.5], axis=0)
        low_x, high_x = np.percentile(resampled[1], [2.5, 97.5], axis=0)
        low_d, high_d = np.percentile(resampled[1] - resampled[0], [2.5, 97.5], axis=0)
        # ThyClinScore of the original reports as in S15: the cases in the order of S15 and its resamples
        s15_values = np.asarray([thyclin_original[item["report_id"]] for item in original_items])
        mean15, low15, high15 = mean_and_interval(s15_values, resample_indices(len(s15_values), samples, seed,
                                                                               entry.get("original_draws_before") or []))
        lines = {
            "Original templates": [_cell(points[0][j], low_o[j], high_o[j]) for j in range(len(corpus.METRICS))]
            + [{"value": f"{mean15:.4f}", "half_width": f"{(high15 - low15) / 2:.4f}"}],
            entry["row"]: [_cell(points[1][j], low_x[j], high_x[j]) for j in range(len(COLUMNS))],
            "Change": [_cell(points[1][j] - points[0][j], low_d[j], high_d[j]) for j in range(len(COLUMNS))],
        }
        for name, cells in lines.items():
            for column, cell in zip(COLUMNS, cells):
                rows.append({"dataset": dataset, "row": name, "metric": column, "n": len(ids), **cell})
        print(f"{dataset}: n={len(ids)}", flush=True)
    return rows


def compare(rows: list[dict[str, Any]], expected_path: Path) -> tuple[int, list[dict[str, str]]]:
    with expected_path.open("r", encoding="utf-8", newline="") as handle:
        expected = {(r["dataset"], r["row"], r["metric"]): r for r in csv.DictReader(handle)}
    found = {(r["dataset"], r["row"], r["metric"]): r for r in rows}
    differences = []
    for key, exp in expected.items():
        got = found.get(key)
        if got is None or (got["value"], got["half_width"]) != (exp["value"], exp["half_width"]):
            differences.append({"cell": "/".join(key), "expected": f"{exp['value']}±{exp['half_width']}",
                                "reproduced": f"{got['value']}±{got['half_width']}" if got else "missing"})
    return len(expected), differences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper-data", type=Path, required=True, help="the root of the paper data package")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--expected", type=Path, default=None, help=f"published values to compare with (e.g. {EXPECTED.name})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = reproduce(args.paper_data.resolve(), config_path=args.config, samples=args.bootstrap_samples, seed=args.seed)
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
