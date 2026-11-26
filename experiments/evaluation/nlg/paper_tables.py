"""Reproduce the lexical metrics of Supplementary Tables S14, S16 and S17 from the paper's reports.

Input: the NLG part of the paper data package (``manifest.json``, ``reports/``, ``references/``). Each row lists the
report file that was scored for one table row. Every row is scored as in ``evaluate-nlg`` (pairing, tokenization,
pycocoevalcap); BLEU and METEOR are corpus scores and the intervals recompute them in every resample, with the same
resamples for all rows of a dataset (corpus.py). With ``--expected`` (the published values,
``paper_tables_expected.csv`` next to this file) every cell is compared at four decimals and the command fails on a
difference.

    python -m experiments.cli paper-nlg-tables --package /path/to/paper_data/nlg --output-dir OUT \\
        --expected experiments/evaluation/nlg/paper_tables_expected.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from experiments.common.bootstrap import DEFAULT_SAMPLES, DEFAULT_SEED
from experiments.common.config import load_reproduction_config
from experiments.evaluation.nlg import corpus
from experiments.evaluation.nlg.evaluator import METRICS, _meteor, build_pairs, compute_scores, load_reference_csv

EXPECTED = Path(__file__).with_name("paper_tables_expected.csv")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduce(package: Path, *, config_path: Path | None = None, samples: int = DEFAULT_SAMPLES,
              seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    config = load_reproduction_config(config_path)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    references = {name: load_reference_csv(package / spec["file"]) for name, spec in (manifest.get("references") or {}).items()}
    meteor = _meteor()
    counts: dict[str, Any] = {}
    order: dict[str, list[str]] = {}
    rows: list[dict[str, Any]] = []
    for entry in manifest["rows"]:
        path = package / entry["file"]
        if entry.get("sha256") and _sha256(path) != entry["sha256"]:
            raise RuntimeError(f"{entry['file']}: sha256 differs from the manifest")
        dataset = entry["dataset"]
        reference = references.get(dataset) if entry.get("reference", "embedded") != "embedded" else None
        pairs = build_pairs(config, path, dataset=dataset, reference=reference)
        if entry.get("n_pairs") and len(pairs) != entry["n_pairs"]:
            raise RuntimeError(f"{entry['file']}: {len(pairs)} pairs, the manifest lists {entry['n_pairs']}")
        ids = [report_id for report_id, _, _ in pairs]
        if order.setdefault(dataset, ids) != ids:
            raise RuntimeError(f"{entry['file']}: the reports differ from the other {dataset} rows (paired resampling)")
        stats = corpus.report_statistics(pairs, compute_scores(pairs), meteor)
        if dataset not in counts:
            counts[dataset] = corpus.resample_counts(len(pairs), samples, seed)
        low, high = corpus.interval(stats, counts[dataset])
        for j, metric in enumerate(METRICS):
            rows.append({"table": entry["table"], "dataset": dataset, "row": entry["row"], "metric": metric, "n": len(pairs),
                         "value": f"{round(float(stats['point'][j]), 4):.4f}",
                         "half_width": f"{round(float(high[j] - low[j]) / 2, 4):.4f}",
                         "ci_low": f"{float(low[j]):.6f}", "ci_high": f"{float(high[j]):.6f}"})
        print(f"{entry['table']} {dataset} {entry['row']}: n={len(pairs)}", flush=True)
    return rows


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
            cells = {r["metric"]: f"{r['value']}±{r['half_width']}" for r in rows
                     if (r["table"], r["dataset"], r["row"]) == (table, dataset, name)}
            lines.append(f"| {dataset} | {name} | " + " | ".join(cells[m] for m in METRICS) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True, help="the nlg/ directory of the paper data package")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--expected", type=Path, default=None, help=f"published values to compare with (e.g. {EXPECTED.name})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_SAMPLES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = reproduce(args.package.resolve(), config_path=args.config, samples=args.bootstrap_samples, seed=args.seed)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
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
