"""Rebase Center353 manifest image paths after moving the raw image tree."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


MARKER = "[353]ReportData"


def rebase_path(raw: str, image_root: Path) -> str:
    normalized = raw.strip().replace("\\", "/")
    if not normalized:
        return ""
    marker = f"/{MARKER}/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
    elif normalized.startswith(f"{MARKER}/"):
        relative = normalized[len(MARKER) + 1 :]
    else:
        relative = Path(normalized).name
    return str(image_root / Path(relative))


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
        paths = [part for part in row.get("raw_image_paths", "").split(";") if part.strip()]
        row["raw_image_paths"] = ";".join(rebase_path(path, args.image_root) for path in paths)
        if row.get("raw_report_dir"):
            row["raw_report_dir"] = rebase_path(row["raw_report_dir"], args.image_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"rebased={len(rows)} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
