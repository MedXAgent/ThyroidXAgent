"""Dataset adapters matching the historical TAge report-generation cohorts."""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_CENTER353_LOCAL_ROOT = os.getenv("THYRG_CENTER353_LOCAL_ROOT") or None


def canonical_center353_report_id(value: str) -> str:
    """Normalize public ZJH-TS IDs to the historical experiment identifier."""

    report_id = str(value or "").strip()
    if report_id.lower().startswith("case_"):
        return f"Center353_{report_id}"
    return report_id


@dataclass(frozen=True)
class ExperimentCase:
    case_id: str
    report_id: str
    image_paths: tuple[str, ...]
    ground_truth: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def read_json(path: str | Path) -> Any:
    source = Path(path)
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            with source.open("r", encoding=encoding) as handle:
                return json.load(handle)
        except UnicodeError as exc:
            last_error = exc
    if last_error is not None:
        raise RuntimeError(f"failed to decode JSON file: {source}: {last_error}") from last_error
    raise RuntimeError(f"failed to read JSON file: {source}")


def load_inhouse_cases(test_set: str | Path, data_root: str | Path) -> list[ExperimentCase]:
    """Load the cohort used by the historical run_batch_test_new.py script."""

    items = read_json(test_set)
    if not isinstance(items, list):
        raise ValueError("InHouse test set must be a JSON list")

    root = Path(data_root)
    cases: list[ExperimentCase] = []
    for item in items:
        rel_path = str(item.get("rel_path") or "").strip()
        if not rel_path:
            continue
        case_dir = root / rel_path
        if not case_dir.is_dir():
            _warn(f"missing InHouse case directory: {case_dir}")
            continue

        ground_truth = ""
        report_path = case_dir / "report.json"
        if report_path.is_file():
            report = read_json(report_path)
            findings = str(report.get("findings") or "")
            hints = str(report.get("hints") or "")
            ground_truth = f"超声所见：{findings}\n超声提示：{hints}"

        image_dir = case_dir / "Images"
        if not image_dir.is_dir():
            image_dir = case_dir
        image_paths = _list_images(image_dir)
        if not image_paths:
            _warn(f"no usable images for InHouse case: {case_dir}")
            continue

        case_id = rel_path.replace("\\", "_").replace("/", "_")
        cases.append(
            ExperimentCase(
                case_id=case_id,
                report_id=case_id,
                image_paths=tuple(str(path) for path in image_paths),
                ground_truth=ground_truth,
                metadata={"rel_path": rel_path, "case_dir": str(case_dir)},
            )
        )
    return cases


def load_usdata_cases(
    test_set: str | Path,
    data_root: str | Path,
    *,
    split: str = "test",
    label_filter: Iterable[int] | None = None,
) -> list[ExperimentCase]:
    """Load the USData/KMVE cohort used by run_batch_test_usdata.py."""

    raw = read_json(test_set)
    if isinstance(raw, dict):
        if isinstance(raw.get(split), list):
            items = raw[split]
        else:
            items = [
                item
                for values in raw.values()
                if isinstance(values, list)
                for item in values
                if item.get("split") == split
            ]
    elif isinstance(raw, list):
        items = [item for item in raw if item.get("split") == split]
    else:
        raise ValueError("USData test set must be a JSON object or list")

    labels = set(label_filter) if label_filter is not None else None
    root = Path(data_root)
    image_root = root / "Thyroid_report"
    if not image_root.is_dir():
        image_root = root

    cases: list[ExperimentCase] = []
    for item in items:
        uid = str(item.get("uid") or "").strip()
        label = item.get("labels")
        if not uid or (labels is not None and label not in labels):
            continue

        raw_images = item.get("image_path") or []
        if isinstance(raw_images, str):
            raw_images = [raw_images]
        image_paths = []
        for filename in raw_images:
            primary = image_root / str(filename)
            fallback = root / str(filename)
            selected = primary if primary.is_file() else fallback
            if selected.is_file():
                image_paths.append(selected)
        if not image_paths:
            _warn(f"no usable images for USData uid={uid}")
            continue

        finding = str(item.get("finding") or "")
        ground_truth = f"超声所见：{finding}" if finding else ""
        cases.append(
            ExperimentCase(
                case_id=uid,
                report_id=uid,
                image_paths=tuple(str(path) for path in sorted(image_paths)),
                ground_truth=ground_truth,
                metadata={"uid": item.get("uid"), "finding": finding, "label": label, "split": split},
            )
        )
    return cases


def load_center353_cases(
    manifest: str | Path,
    *,
    local_raw_root: str | None = DEFAULT_CENTER353_LOCAL_ROOT,
    server_raw_root: str | None = None,
) -> list[ExperimentCase]:
    """Load historical Center353 manifests or the public ZJH-TS manifest."""

    cases: list[ExperimentCase] = []
    manifest_path = Path(manifest)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            report_id = canonical_center353_report_id(row.get("report_id") or "")
            if not report_id:
                continue
            image_paths = _center353_image_paths(
                row,
                manifest_path=manifest_path,
                local_raw_root=local_raw_root,
                server_raw_root=server_raw_root,
            )
            if not image_paths:
                _warn(f"no usable images for Center353 report_id={report_id}")
                continue

            rel_path = str(row.get("data_dir") or "").strip() or (
                f"{row.get('case_id', '')}/Report_{row.get('report_no', '')}"
            )
            ground_truth = _center353_ground_truth(row)
            case_id, report_no = _center353_case_parts(row, rel_path)
            cases.append(
                ExperimentCase(
                    case_id=report_id,
                    report_id=report_id,
                    image_paths=tuple(str(path) for path in image_paths),
                    ground_truth=ground_truth,
                    metadata={
                        "rel_path": rel_path,
                        "case_dir": str(image_paths[0].parent),
                        "manifest_case_id": case_id,
                        "report_no": report_no,
                    },
                )
            )
    return cases


def _list_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and "mask" not in path.name.lower()
        and "roi_" not in path.name.lower()
    )


def _split_semicolon_paths(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _center353_image_paths(
    row: dict[str, str],
    *,
    manifest_path: Path,
    local_raw_root: str | None,
    server_raw_root: str | None,
) -> list[Path]:
    raw_paths = _split_semicolon_paths(row.get("raw_image_paths") or "")
    if raw_paths:
        paths = [
            _remap_center353_path(value, local_raw_root, server_raw_root)
            for value in raw_paths
        ]
        return [path for path in paths if path.is_file()]

    data_dir = str(row.get("data_dir") or "").strip()
    if not data_dir:
        return []
    root = Path(server_raw_root or local_raw_root or manifest_path.parent)
    case_dir = root / Path(data_dir.replace("\\", "/"))
    image_dir = case_dir / "Images"
    if not image_dir.is_dir():
        image_dir = case_dir
    return _list_images(image_dir) if image_dir.is_dir() else []


def _center353_ground_truth(row: dict[str, str]) -> str:
    ground_truth = str(row.get("ground_truth") or "").strip()
    if ground_truth:
        return ground_truth
    findings = str(row.get("findings") or "").strip()
    impression = str(row.get("impression") or "").strip()
    parts = []
    if findings:
        parts.append(f"超声所见：{findings}")
    if impression:
        parts.append(f"超声提示：{impression}")
    return "\n".join(parts)


def _center353_case_parts(row: dict[str, str], rel_path: str) -> tuple[str, str]:
    case_id = str(row.get("case_id") or "").strip()
    report_no = str(row.get("report_no") or "").strip()
    normalized = rel_path.replace("\\", "/")
    if not case_id:
        match = re.search(r"(?:^|/)(Case_[^/]+)(?:/|$)", normalized, flags=re.IGNORECASE)
        case_id = match.group(1) if match else ""
    if not report_no:
        match = re.search(r"(?:^|/)Report_([^/]+)(?:/|$)", normalized, flags=re.IGNORECASE)
        report_no = match.group(1) if match else ""
    return case_id, report_no


def _remap_center353_path(
    path_text: str,
    local_raw_root: str | None,
    server_raw_root: str | None,
) -> Path:
    if local_raw_root and server_raw_root and path_text.startswith(local_raw_root):
        suffix = path_text[len(local_raw_root):].lstrip("\\/")
        return Path(server_raw_root, *[part for part in suffix.replace("\\", "/").split("/") if part])
    return Path(path_text)


def _warn(message: str) -> None:
    print(f"Warning: {message}")
