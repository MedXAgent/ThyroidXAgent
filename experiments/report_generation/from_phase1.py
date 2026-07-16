"""Generate finalized reports directly from frozen Phase 1 contexts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from experiments.common.config import (
    ReproductionConfig,
    load_reproduction_config,
    load_selected_ids,
)
from experiments.common.io import ground_truth_of, read_json, report_id_of, write_json
from thyrgagent.report_profiles import ReportProfileRegistry


def list_contexts(
    config: ReproductionConfig,
    dataset: str,
    *,
    max_cases: int | None = None,
) -> list[Path]:
    spec = config.dataset(dataset)
    context_dir = config.phase1_dir(spec.key)
    if not context_dir.is_dir():
        raise FileNotFoundError(f"Phase 1 context directory not found: {context_dir}")
    selected_ids = load_selected_ids(config.selected_ids_path(spec.key))
    paths = sorted(context_dir.glob("*.json"), key=lambda item: item.stem)
    if selected_ids is not None:
        available = {path.stem for path in paths}
        missing = sorted(selected_ids - available)
        if missing:
            raise RuntimeError(
                f"{spec.label}: {len(missing)} selected report IDs are missing; first={missing[:5]}"
            )
        paths = [path for path in paths if path.stem in selected_ids]
    if max_cases is not None:
        paths = paths[:max_cases]
    return paths


def generate_from_phase1(
    config: ReproductionConfig,
    datasets: Iterable[str],
    *,
    output_root: Path | None = None,
    max_cases: int | None = None,
    allow_count_mismatch: bool = False,
) -> list[dict[str, Any]]:
    registry = ReportProfileRegistry()
    root = output_root or config.output_path("report_generation/from_phase1")
    summary: list[dict[str, Any]] = []

    for dataset_name in datasets:
        spec = config.dataset(dataset_name)
        context_paths = list_contexts(config, spec.key, max_cases=max_cases)
        if max_cases is None and not allow_count_mismatch and len(context_paths) != spec.expected_count:
            raise RuntimeError(
                f"{spec.label}: expected {spec.expected_count} Phase 1 contexts, found {len(context_paths)}"
            )

        rows: list[dict[str, Any]] = []
        success = 0
        for index, context_path in enumerate(context_paths, 1):
            context = read_json(context_path)
            if not isinstance(context, dict):
                raise ValueError(f"Phase 1 context must be a JSON object: {context_path}")
            report_id = report_id_of(context, context_path.stem)
            try:
                report, debug = registry.generate(context, spec.report_profile)
                row = {
                    "dataset": spec.label,
                    "dataset_key": spec.key,
                    "case_id": report_id,
                    "report_id": report_id,
                    "report_template_profile": spec.report_profile,
                    "ground_truth": ground_truth_of(context),
                    "generated_report": report,
                    "success": True,
                    "imp_source": debug.get("imp_source", "") if isinstance(debug, dict) else "",
                    "report_generation_debug": debug,
                    "phase1_context": str(context_path),
                }
                success += 1
            except Exception as exc:
                row = {
                    "dataset": spec.label,
                    "dataset_key": spec.key,
                    "case_id": report_id,
                    "report_id": report_id,
                    "report_template_profile": spec.report_profile,
                    "ground_truth": ground_truth_of(context),
                    "generated_report": "",
                    "success": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "phase1_context": str(context_path),
                }
            rows.append(row)
            if index % 100 == 0 or index == len(context_paths):
                print(f"[{spec.label}] {index}/{len(context_paths)} success={success}", flush=True)

        dataset_dir = root / spec.key
        batch_path = dataset_dir / f"batch_results_{spec.key}.json"
        generated_path = dataset_dir / f"generated_reports_{spec.key}.json"
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": spec.label,
            "dataset_key": spec.key,
            "expected_cases": spec.expected_count,
            "total_cases": len(context_paths),
            "successful_cases": success,
            "failed_cases": len(context_paths) - success,
            "report_template_profile": spec.report_profile,
            "phase1_contexts_dir": str(config.phase1_dir(spec.key)),
            "selected_ids": str(config.selected_ids_path(spec.key) or ""),
            "results": rows,
        }
        write_json(batch_path, payload)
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
                "profile": spec.report_profile,
                "total": len(context_paths),
                "successful": success,
                "batch_path": str(batch_path),
                "generated_path": str(generated_path),
            }
        )

    write_json(root / "generation_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["inhouse", "kmve", "center353"],
        help="inhouse, kmve, center353, zjh_ts",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--allow-count-mismatch", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_reproduction_config(args.config)
    summary = generate_from_phase1(
        config,
        args.dataset,
        output_root=args.output_root.resolve() if args.output_root else None,
        max_cases=args.max_cases,
        allow_count_mismatch=args.allow_count_mismatch,
    )
    for row in summary:
        print(
            f"{row['dataset']}: {row['successful']}/{row['total']} "
            f"profile={row['profile']} -> {row['generated_path']}"
        )
    return 0 if all(row["successful"] == row["total"] for row in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
