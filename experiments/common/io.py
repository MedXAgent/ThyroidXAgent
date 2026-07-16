"""Stable JSON, CSV and report-item helpers shared by experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


REPORT_ID_KEYS = ("case_id", "report_id", "id", "uid", "label")
PREDICTION_KEYS = ("generated_report", "prediction", "generated", "report", "output", "pred")
GROUND_TRUTH_KEYS = (
    "ground_truth",
    "gt_report",
    "gt_finding",
    "reference",
    "standard_report",
    "finding",
    "gt",
)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_json_items(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    if isinstance(payload, dict):
        for key in ("results", "data", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    raise ValueError(f"unsupported result JSON shape: {path}")


def first_text(item: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def report_id_of(item: dict[str, Any], fallback: str = "") -> str:
    return first_text(item, REPORT_ID_KEYS) or fallback


def prediction_of(item: dict[str, Any]) -> str:
    return first_text(item, PREDICTION_KEYS)


def ground_truth_of(item: dict[str, Any]) -> str:
    return first_text(item, GROUND_TRUTH_KEYS)


def normalize_text(text: str | None) -> str:
    value = "" if text is None else str(text)
    value = value.replace("\ufeff", "").replace("\u3000", " ").strip()
    return " ".join(value.split())


def canonicalize_report_text(text: str | None) -> str:
    value = "" if text is None else str(text)
    value = value.replace("\ufeff", "").replace("\u3000", " ")
    value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    value = re.sub(r"\s*超声\s*(所见|发现)\s*[:：]\s*", "\n超声所见：\n", value)
    value = re.sub(r"\s*超声\s*提示\s*[:：]\s*", "\n超声提示：\n", value)
    value = re.sub(r"[ \t\f\v]+", " ", value)
    value = re.sub(r"\n\s*", "\n", value)
    value = re.sub(r"\n{2,}", "\n", value)
    return value.strip()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
