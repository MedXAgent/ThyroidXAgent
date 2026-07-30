"""Generate reports for the finalized cumulative tool-ablation settings."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.common.config import load_reproduction_config, load_selected_ids
from experiments.common.io import ground_truth_of, read_json, report_id_of, write_json
from experiments.report_generation.from_phase1 import list_contexts
from thyrgagent.report_profiles import ReportProfileRegistry


ABLATION_CONFIGS: dict[str, set[str]] = {
    "config1_seg": {"seg"},
    "config2_seg_cls": {"seg", "cls"},
    "config3_seg_cls_cap": {"seg", "cls", "cap"},
    "config4_full": {"seg", "cls", "cap", "mea"},
}

MASK_DEFAULTS: dict[str, tuple[str, Any]] = {
    "seg": ("segment_results", []),
    "cls": ("classification_results", []),
    "cap": ("gland_caption", {"success": False, "caption": ""}),
    "mea": (
        "gland_measure_result",
        {"success": False, "measurement_text": "", "measurements": {}},
    ),
}

ALWAYS_ON = ("fusion_result", "nkl_results", "spacing_results", "image_infos")


def mask_context(context: dict[str, Any], enabled_tools: set[str]) -> dict[str, Any]:
    masked = copy.deepcopy(context)
    for tool_key, (field, default) in MASK_DEFAULTS.items():
        if tool_key not in enabled_tools:
            masked[field] = copy.deepcopy(default)
    return masked


def run_ablation(
    *,
    config_path: Path | None,
    datasets: list[str],
    configs: list[str],
    output_root: Path | None,
    phase1_root: Path | None,
    max_cases: int | None,
) -> list[dict[str, Any]]:
    reproduction = load_reproduction_config(config_path)
    registry = ReportProfileRegistry()
    root = output_root or reproduction.output_path("ablation")
    summary: list[dict[str, Any]] = []

    for dataset_name in datasets:
        spec = reproduction.dataset(dataset_name)
        context_paths = (
            _generated_contexts(reproduction, phase1_root, spec.key, max_cases=max_cases)
            if phase1_root is not None
            else list_contexts(reproduction, spec.key, max_cases=max_cases)
        )
        if max_cases is None and len(context_paths) != spec.expected_count:
            raise RuntimeError(
                f"{spec.label}: expected {spec.expected_count} contexts, found {len(context_paths)}"
            )
        for config_name in configs:
            if config_name not in ABLATION_CONFIGS:
                raise ValueError(f"unknown ablation config: {config_name}")
            enabled = ABLATION_CONFIGS[config_name]
            rows: list[dict[str, Any]] = []
            success = 0
            for index, context_path in enumerate(context_paths, 1):
                raw = read_json(context_path)
                if not isinstance(raw, dict):
                    raise ValueError(f"context must be an object: {context_path}")
                report_id = report_id_of(raw, context_path.stem)
                try:
                    report, debug = registry.generate(mask_context(raw, enabled), spec.report_profile)
                    row = {
                        "dataset": spec.label,
                        "dataset_key": spec.key,
                        "case_id": report_id,
                        "report_id": report_id,
                        "config": config_name,
                        "enabled_tools": sorted(enabled),
                        "always_on_tools": list(ALWAYS_ON),
                        "report_template_profile": spec.report_profile,
                        "ground_truth": ground_truth_of(raw),
                        "generated_report": report,
                        "success": True,
                        "imp_source": debug.get("imp_source", "") if isinstance(debug, dict) else "",
                        "report_generation_debug": debug,
                    }
                    success += 1
                except Exception as exc:
                    row = {
                        "dataset": spec.label,
                        "dataset_key": spec.key,
                        "case_id": report_id,
                        "report_id": report_id,
                        "config": config_name,
                        "enabled_tools": sorted(enabled),
                        "always_on_tools": list(ALWAYS_ON),
                        "report_template_profile": spec.report_profile,
                        "ground_truth": ground_truth_of(raw),
                        "generated_report": "",
                        "success": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                if index % 100 == 0 or index == len(context_paths):
                    print(
                        f"[{spec.label} {config_name}] {index}/{len(context_paths)} success={success}",
                        flush=True,
                    )

            out_dir = root / spec.key
            batch_path = out_dir / f"batch_results_{config_name}.json"
            generated_path = out_dir / f"generated_reports_{config_name}.json"
            write_json(
                batch_path,
                {
                    "schema_version": 1,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "dataset": spec.label,
                    "dataset_key": spec.key,
                    "config": config_name,
                    "enabled_tools": sorted(enabled),
                    "always_on_tools": list(ALWAYS_ON),
                    "report_template_profile": spec.report_profile,
                    "total_cases": len(rows),
                    "successful_cases": success,
                    "failed_cases": len(rows) - success,
                    "results": rows,
                },
            )
            write_json(
                generated_path,
                [
                    {
                        key: row.get(key)
                        for key in (
                            "dataset",
                            "dataset_key",
                            "case_id",
                            "report_id",
                            "config",
                            "ground_truth",
                            "generated_report",
                            "success",
                        )
                    }
                    for row in rows
                ],
            )
            summary.append(
                {
                    "dataset": spec.label,
                    "dataset_key": spec.key,
                    "config": config_name,
                    "enabled_tools": sorted(enabled),
                    "total": len(rows),
                    "successful": success,
                    "generated_path": str(generated_path),
                }
            )
    write_json(root / "ablation_generation_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["inhouse", "kmve", "center353", "zjh_ts"],
    )
    parser.add_argument("--configs", nargs="+", default=list(ABLATION_CONFIGS))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--phase1-root",
        type=Path,
        default=None,
        help="Report-generation result root containing <dataset>/phase1_contexts.",
    )
    parser.add_argument("--max-cases", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_ablation(
        config_path=args.config,
        datasets=args.dataset,
        configs=args.configs,
        output_root=args.output_root.resolve() if args.output_root else None,
        phase1_root=args.phase1_root.resolve() if args.phase1_root else None,
        max_cases=args.max_cases,
    )
    print(f"completed {len(summary)} dataset/config runs")
    return 0


def _generated_contexts(
    reproduction,
    phase1_root: Path,
    dataset: str,
    *,
    max_cases: int | None,
) -> list[Path]:
    directory_name = "center353" if dataset == "zjh_ts" else dataset
    context_dir = phase1_root / directory_name / "phase1_contexts"
    if not context_dir.is_dir():
        raise FileNotFoundError(f"Phase 1 context directory not found: {context_dir}")
    paths = sorted(context_dir.glob("*.json"), key=lambda item: item.stem)
    selected_ids = load_selected_ids(reproduction.selected_ids_path(dataset))
    if selected_ids is not None:
        paths = [path for path in paths if path.stem in selected_ids]
    if max_cases is not None:
        paths = paths[:max_cases]
    return paths


if __name__ == "__main__":
    raise SystemExit(main())
