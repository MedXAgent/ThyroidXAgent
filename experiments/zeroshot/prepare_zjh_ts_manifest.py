"""Prepare the public ZJH-TS manifest with local image paths."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resolve_image_path(raw: str, image_root: Path) -> str:
    normalized = raw.strip().replace("\\", "/")
    if not normalized:
        return ""
    path = Path(normalized)
    return str(path if path.is_absolute() else image_root / path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"no rows found: {args.input}")
    for row in rows:
        row["report_id"] = str(row.get("report_id") or "").strip()
        paths = [part for part in row.get("raw_image_paths", "").split(";") if part.strip()]
        if paths:
            row["raw_image_paths"] = ";".join(resolve_image_path(path, args.image_root) for path in paths)
        elif row.get("data_dir"):
            case_dir = args.image_root / Path(row["data_dir"].replace("\\", "/"))
            image_dir = case_dir / "Images"
            if not image_dir.is_dir():
                image_dir = case_dir
            images = sorted(
                path
                for path in image_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_SUFFIXES
                and "mask" not in path.name.lower()
                and "roi_" not in path.name.lower()
            ) if image_dir.is_dir() else []
            row["raw_image_paths"] = ";".join(str(path) for path in images)
            row["raw_report_dir"] = str(case_dir)
            row["ground_truth"] = _public_ground_truth(row)
            case_id, report_no = _public_case_parts(row["data_dir"])
            row["case_id"] = row.get("case_id") or case_id
            row["report_no"] = row.get("report_no") or report_no
        else:
            row["raw_image_paths"] = ""
        if row.get("raw_report_dir") and not row.get("data_dir"):
            row["raw_report_dir"] = resolve_image_path(row["raw_report_dir"], args.image_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = list(rows[0])
        for name in ("raw_image_paths", "raw_report_dir", "ground_truth", "case_id", "report_no"):
            if name not in fieldnames:
                fieldnames.append(name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"prepared={len(rows)} output={args.output}")
    return 0


def _public_ground_truth(row: dict[str, str]) -> str:
    findings = str(row.get("findings") or "").strip()
    impression = str(row.get("impression") or "").strip()
    parts = []
    if findings:
        parts.append(f"超声所见：{findings}")
    if impression:
        parts.append(f"超声提示：{impression}")
    return "\n".join(parts)


def _public_case_parts(data_dir: str) -> tuple[str, str]:
    parts = [part for part in data_dir.replace("\\", "/").split("/") if part]
    case_id = next((part for part in parts if part.lower().startswith("case_")), "")
    report = next((part for part in parts if part.lower().startswith("report_")), "")
    report_no = report[len("Report_") :] if report.lower().startswith("report_") else ""
    return case_id, report_no


if __name__ == "__main__":
    raise SystemExit(main())
