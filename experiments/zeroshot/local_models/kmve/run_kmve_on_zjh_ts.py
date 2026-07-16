from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from .common import build_transform, generate_report, load_runtime, select_and_preprocess_images, setup_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the KMVE model on Center353/ZJH-TS.")
    parser.add_argument("--kmve-code-root", default=os.environ.get("KMVE_CODE_ROOT", ""))
    parser.add_argument("--model-path", default=os.environ.get("KMVE_MODEL_PATH", ""))
    parser.add_argument("--technical-words", required=True)
    parser.add_argument(
        "--annotation",
        required=True,
        help="Checkpoint-matched tokenizer annotation, typically new_thyroid_kmve.json (not new_Thyroid2.json).",
    )
    parser.add_argument("--manifest", required=True, help="Rebased Center353 manifest with raw_image_paths.")
    parser.add_argument("--report-ids", default="", help="Optional fixed 150-report ID list for ZJH-TS.")
    parser.add_argument("--output", default="generated_reports_kmve_zjh_ts.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=9233)
    parser.add_argument("--images-per-case", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=None, help="Optional smoke-test case limit.")
    return parser.parse_args()


def load_selected_ids(path_text: str) -> set[str] | None:
    if not path_text:
        return None
    return {
        line.strip()
        for line in Path(path_text).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }


def load_manifest(path: Path, selected_ids: set[str] | None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if selected_ids is None:
        return rows
    rows = [row for row in rows if row.get("report_id", "") in selected_ids]
    found = {row.get("report_id", "") for row in rows}
    missing = selected_ids - found
    if missing:
        raise ValueError(f"Manifest is missing {len(missing)} selected report IDs.")
    return rows


def main() -> None:
    args = parse_args()
    if not args.kmve_code_root or not args.model_path:
        raise ValueError("Set --kmve-code-root and --model-path, or KMVE_CODE_ROOT/KMVE_MODEL_PATH.")

    setup_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_runtime(
        kmve_code_root=Path(args.kmve_code_root),
        model_path=Path(args.model_path),
        technical_words=Path(args.technical_words),
        annotation=Path(args.annotation),
        device=device,
    )
    transform = build_transform()
    rows = load_manifest(Path(args.manifest), load_selected_ids(args.report_ids))
    if args.max_cases is not None:
        rows = rows[: args.max_cases]

    results = []
    for source in tqdm(rows, desc="KMVE on ZJH-TS"):
        report_id = source.get("report_id", "")
        ground_truth = source.get("ground_truth", "") or source.get("findings", "")
        paths = [Path(part.strip()) for part in source.get("raw_image_paths", "").split(";") if part.strip()]
        images, selected = select_and_preprocess_images(
            paths,
            images_per_case=args.images_per_case,
            transform=transform,
        )
        row = {
            "report_id": report_id,
            "case_id": report_id,
            "ground_truth": ground_truth,
            "selected_images": selected,
        }
        if images is None:
            results.append({**row, "generated_report": "", "success": False, "error": "No usable images"})
            continue
        try:
            generated = generate_report(model=model, tokenizer=tokenizer, images=images, device=device)
            results.append({**row, "generated_report": generated, "success": True})
        except Exception as exc:
            results.append({**row, "generated_report": "", "success": False, "error": str(exc)})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} reports to {output}")


if __name__ == "__main__":
    main()
