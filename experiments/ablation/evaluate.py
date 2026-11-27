"""Evaluate generated ablation reports with the NLG evaluation policy."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.ablation.generate import ABLATION_CONFIGS
from experiments.common.config import load_reproduction_config
from experiments.common.io import write_csv, write_json
from experiments.evaluation.nlg.evaluator import METRICS, evaluate_result_file


def evaluate_ablation(
    *,
    config_path: Path | None,
    input_root: Path | None,
    output_root: Path | None,
    datasets: list[str],
    configs: list[str],
    bootstrap_samples: int,
    smu_hmc_reference_csv: Path | None = None,
) -> list[dict[str, Any]]:
    reproduction = load_reproduction_config(config_path)
    source_root = input_root or reproduction.output_path("ablation")
    target_root = output_root or source_root / "evaluation_nlg"
    summaries: list[dict[str, Any]] = []

    for dataset_name in datasets:
        spec = reproduction.dataset(dataset_name)
        for config_name in configs:
            input_path = source_root / spec.key / f"generated_reports_{config_name}.json"
            if not input_path.is_file():
                raise FileNotFoundError(input_path)
            summary = evaluate_result_file(
                reproduction,
                input_path,
                dataset=spec.label,
                model=config_name,
                output_dir=target_root / spec.key / config_name,
                bootstrap_samples=bootstrap_samples,
                reference_csv=smu_hmc_reference_csv if spec.label == "SMU-HMC" else None,
            )
            summary["dataset_key"] = spec.key
            summary["config"] = config_name
            summary["enabled_tools"] = "+".join(sorted(ABLATION_CONFIGS[config_name]))
            summaries.append(summary)

    fields = ["dataset", "dataset_key", "config", "enabled_tools", "n", *METRICS]
    write_csv(target_root / "ablation_nlg_summary.csv", summaries, fields)
    write_json(target_root / "ablation_nlg_summary.json", summaries)
    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["smu_hmc", "kmve", "zjh_ts"],
    )
    parser.add_argument("--configs", nargs="+", default=list(ABLATION_CONFIGS))
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--smu-hmc-reference-csv", type=Path, default=None,
                        help="pre-tokenized SMU-HMC reference reports used in the paper (see evaluate-nlg --reference-csv)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = evaluate_ablation(
        config_path=args.config,
        input_root=args.input_root.resolve() if args.input_root else None,
        output_root=args.output_root.resolve() if args.output_root else None,
        datasets=args.dataset,
        configs=args.configs,
        bootstrap_samples=args.bootstrap_samples,
        smu_hmc_reference_csv=args.smu_hmc_reference_csv.resolve() if args.smu_hmc_reference_csv else None,
    )
    print(f"evaluated {len(rows)} dataset/config runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
