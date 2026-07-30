"""
MedGemma zero-shot report generation for ZJH-TS.

This wrapper reuses the prompt/model loading/generation functions from
run_zeroshot_medgemma_smu_hmc.py, but reads ZJH-TS's manifest and uses raw_image_paths
instead of ROI images.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image
from tqdm import tqdm

from .run_zeroshot_medgemma_smu_hmc import generate_report, load_medgemma


DEFAULT_LOCAL_RAW_ROOT = os.environ.get("THYRG_ZJH_TS_LOCAL_ROOT")


def split_paths(raw: str) -> List[str]:
    return [part.strip() for part in raw.split(";") if part.strip()]


def remap_path(path_text: str, local_raw_root: Optional[str], server_raw_root: Optional[str]) -> Path:
    if local_raw_root and server_raw_root and path_text.startswith(local_raw_root):
        suffix = path_text[len(local_raw_root):].lstrip("\\/")
        suffix_parts = [part for part in suffix.replace("\\", "/").split("/") if part]
        return Path(server_raw_root, *suffix_parts)
    return Path(path_text)


def load_image_paths(
    raw_image_paths: str,
    local_raw_root: Optional[str],
    server_raw_root: Optional[str],
) -> List[Path]:
    return [
        remap_path(path_text, local_raw_root, server_raw_root)
        for path_text in split_paths(raw_image_paths)
    ]


def select_images(image_paths: List[Path], num_images: int) -> List[Image.Image]:
    existing = [path for path in image_paths if path.exists()]
    if not existing:
        return []

    selected = random.sample(existing, min(num_images, len(existing)))
    images: List[Image.Image] = []
    for image_path in selected:
        try:
            images.append(Image.open(image_path).convert("RGB"))
        except Exception as exc:
            print(f"  Failed to load image {image_path}: {exc}")
    return images


def load_cases(
    manifest: Path,
    local_raw_root: Optional[str],
    server_raw_root: Optional[str],
    max_cases: Optional[int],
) -> List[dict]:
    cases = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_paths = load_image_paths(
                row.get("raw_image_paths", ""),
                local_raw_root=local_raw_root,
                server_raw_root=server_raw_root,
            )
            cases.append(
                {
                    "id": row["report_id"],
                    "report_id": row["report_id"],
                    "ground_truth": row.get("ground_truth", ""),
                    "image_paths": image_paths,
                    "rel_path": f"{row.get('case_id', '')}/Report_{row.get('report_no', '')}",
                }
            )
            if max_cases is not None and len(cases) >= max_cases:
                break
    return cases


def load_existing(output_path: Path) -> tuple[list, set]:
    if not output_path.exists():
        return [], set()
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
        processed = {str(item.get("report_id", "")) for item in data}
        print(f"Loaded existing results: {len(data)}")
        return data, processed
    except Exception as exc:
        print(f"Could not load existing output {output_path}: {exc}")
        return [], set()


def main() -> None:
    parser = argparse.ArgumentParser(description="MedGemma zero-shot generation for ZJH-TS")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-raw-root", type=str, default=DEFAULT_LOCAL_RAW_ROOT)
    parser.add_argument("--server-raw-root", type=str, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--no-quantization", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    cases = load_cases(
        manifest=args.manifest,
        local_raw_root=args.local_raw_root,
        server_raw_root=args.server_raw_root,
        max_cases=args.max_cases,
    )
    print(f"Manifest: {args.manifest}")
    print(f"Cases: {len(cases)}")
    print(f"Images per case: {args.num_images}")
    if args.server_raw_root:
        print(f"Path mapping: {args.local_raw_root} -> {args.server_raw_root}")

    pipe, model_type = load_medgemma(
        args.model_path,
        use_quantization=not args.no_quantization,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results, processed_ids = load_existing(args.output)
    skipped = 0
    start_time = datetime.now()

    for idx, case in enumerate(tqdm(cases, desc="Generating reports"), 1):
        report_id = case["report_id"]
        if report_id in processed_ids:
            continue

        try:
            images = select_images(case["image_paths"], args.num_images)
            if not images:
                print(f"  [SKIP] no usable raw images: {report_id}")
                skipped += 1
                continue

            generated_report = generate_report(
                pipe,
                model_type,
                images,
                max_new_tokens=args.max_new_tokens,
            )

            results.append(
                {
                    "id": case["id"],
                    "report_id": report_id,
                    "generated_report": generated_report,
                    "ground_truth": case["ground_truth"],
                    "model": "medgemma-zeroshot",
                    "rel_path": case["rel_path"],
                }
            )
            processed_ids.add(report_id)

            if len(results) % 5 == 0:
                args.output.write_text(
                    json.dumps(results, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            if idx <= 3 or idx % 10 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"\n[{idx}/{len(cases)}] {report_id}")
                print(f"  generated length: {len(generated_report)}")
                print(f"  elapsed: {elapsed / 60:.1f} min")

        except Exception as exc:
            print(f"\n[ERROR] {report_id}: {exc}")
            traceback.print_exc()
            results.append(
                {
                    "id": case["id"],
                    "report_id": report_id,
                    "generated_report": f"[ERROR] {exc}",
                    "ground_truth": case["ground_truth"],
                    "model": "medgemma-zeroshot",
                    "rel_path": case["rel_path"],
                }
            )
            processed_ids.add(report_id)

    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    successful = sum(1 for item in results if not str(item.get("generated_report", "")).startswith("[ERROR]"))
    non_empty = sum(1 for item in results if str(item.get("generated_report", "")).strip())
    total_time = (datetime.now() - start_time).total_seconds()
    print("\nDone")
    print(f"  successful: {successful}/{len(results)}")
    print(f"  non-empty: {non_empty}/{len(results)}")
    print(f"  skipped: {skipped}")
    print(f"  total time: {total_time / 60:.1f} min")
    print(f"  output: {args.output}")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
