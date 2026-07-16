from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from .common import build_transform, generate_report, load_runtime, select_and_preprocess_images, setup_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the KMVE model on the SMU-HMC test set.")
    parser.add_argument("--kmve-code-root", default=os.environ.get("KMVE_CODE_ROOT", ""))
    parser.add_argument("--model-path", default=os.environ.get("KMVE_MODEL_PATH", ""))
    parser.add_argument("--technical-words", required=True)
    parser.add_argument(
        "--annotation",
        required=True,
        help="Checkpoint-matched tokenizer annotation, typically new_thyroid_kmve.json (not new_Thyroid2.json).",
    )
    parser.add_argument("--test-set", required=True, help="SMU-HMC test_set_single.json.")
    parser.add_argument("--image-root", required=True, help="Root of the SMU-HMC ROI cases.")
    parser.add_argument("--output", default="generated_reports_kmve_smu_hmc.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=9233)
    parser.add_argument("--images-per-case", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=None, help="Optional smoke-test case limit.")
    return parser.parse_args()


def find_case_images(image_root: Path, rel_path: str) -> list[Path]:
    for directory_name in ("Images", "images"):
        directory = image_root / rel_path / directory_name
        if directory.is_dir():
            return sorted(
                path
                for path in directory.iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            )
    return []


def load_ground_truth(image_root: Path, rel_path: str) -> str:
    path = image_root / rel_path / "report.json"
    if not path.exists():
        return ""
    with path.open("r", encoding="utf-8-sig") as handle:
        return str(json.load(handle).get("findings", ""))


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
    with Path(args.test_set).open("r", encoding="utf-8-sig") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list):
        raise ValueError("SMU-HMC test set must be a JSON list.")
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    image_root = Path(args.image_root)
    results = []
    for case in tqdm(cases, desc="KMVE on SMU-HMC"):
        report_id = str(case.get("id", ""))
        rel_path = str(case.get("rel_path", ""))
        ground_truth = load_ground_truth(image_root, rel_path)
        images, selected = select_and_preprocess_images(
            find_case_images(image_root, rel_path),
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
