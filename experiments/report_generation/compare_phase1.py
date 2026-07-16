"""Compare path-independent Phase 1 outputs from two experiment runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CORE_KEYS = {
    "image_infos",
    "segment_results",
    "spacing_results",
    "classification_results",
    "gland_caption",
    "gland_measure_result",
    "fusion_result",
    "nodule_detected_images",
    "nkl_results",
}


def build_phase1_signature(context: dict[str, Any]) -> dict[str, Any]:
    """Normalize one context while excluding paths and release-only metadata."""

    return {
        "core_keys": sorted(CORE_KEYS.intersection(context)),
        "image_infos": {
            image_id: {
                "region": info.get("region"),
                "modal": info.get("modal"),
                "has_nodule": info.get("has_nodule"),
            }
            for image_id, info in sorted((context.get("image_infos") or {}).items())
        },
        "segment_results": _indexed_results(
            context.get("segment_results"),
            fields=(
                "success",
                "nodule_detected",
                "nodule_area_pixels",
                "diagnosis_label",
                "diagnosis_confidence",
                "probability_malignant",
                "tirads_level",
                "tirads_confidence",
            ),
        ),
        "spacing_results": _indexed_results(
            context.get("spacing_results"),
            fields=("success", "spacing_x_mm", "spacing_y_mm", "unit"),
        ),
        "classification_results": _classification_results(context.get("classification_results")),
        "gland_caption": {
            "success": (context.get("gland_caption") or {}).get("success"),
            "caption": (context.get("gland_caption") or {}).get("caption"),
            "selected_image_ids": sorted(
                item.get("image_id")
                for item in (context.get("gland_caption") or {}).get("selected_images", [])
                if item.get("image_id")
            ),
        },
        "gland_measure_result": _gland_measure(context.get("gland_measure_result")),
        "fusion_result": _fusion_result(context.get("fusion_result")),
        "nodule_detected_images": sorted(context.get("nodule_detected_images") or []),
        "nkl_results": sorted(
            [
                (
                item.get("has_lymph_node"),
                item.get("prediction"),
                _number(item.get("confidence")),
                )
                for item in (context.get("nkl_results") or [])
            ],
            key=lambda row: tuple(str(value) for value in row),
        ),
    }


def compare_contexts(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    numeric_tolerance: float = 1e-4,
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    _compare_values(
        build_phase1_signature(reference),
        build_phase1_signature(candidate),
        path="$",
        tolerance=numeric_tolerance,
        differences=differences,
    )
    return differences


def compare_directories(
    reference_dir: str | Path,
    candidate_dir: str | Path,
    *,
    max_cases: int | None = None,
    numeric_tolerance: float = 1e-4,
) -> dict[str, Any]:
    reference = _json_files(Path(reference_dir))
    candidate = _json_files(Path(candidate_dir))
    common = sorted(reference.keys() & candidate.keys())
    if max_cases is not None:
        common = common[:max_cases]

    cases = []
    for filename in common:
        differences = compare_contexts(
            _read_json(reference[filename]),
            _read_json(candidate[filename]),
            numeric_tolerance=numeric_tolerance,
        )
        cases.append(
            {
                "case_file": filename,
                "exact_signature_match": not differences,
                "difference_count": len(differences),
                "differences": differences,
            }
        )

    exact = sum(1 for item in cases if item["exact_signature_match"])
    return {
        "reference_dir": str(Path(reference_dir).resolve()),
        "candidate_dir": str(Path(candidate_dir).resolve()),
        "numeric_tolerance": numeric_tolerance,
        "compared_cases": len(cases),
        "exact_signature_matches": exact,
        "differing_cases": len(cases) - exact,
        "missing_from_candidate": sorted(reference.keys() - candidate.keys()),
        "missing_from_reference": sorted(candidate.keys() - reference.keys()),
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare normalized Phase 1 context directories")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--numeric-tolerance", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = compare_directories(
        args.reference_dir,
        args.candidate_dir,
        max_cases=args.max_cases,
        numeric_tolerance=args.numeric_tolerance,
    )
    output = args.output or (args.candidate_dir.parent / "phase1_comparison.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Compared: {payload['compared_cases']}")
    print(f"Exact normalized matches: {payload['exact_signature_matches']}")
    print(f"Differing cases: {payload['differing_cases']}")
    print(f"Output: {output.resolve()}")
    return 0 if payload["differing_cases"] == 0 else 1


def _indexed_results(value: Any, *, fields: tuple[str, ...]) -> dict[str, Any]:
    rows = {}
    for index, item in enumerate(value or []):
        image_id = str(item.get("image_id") or f"row_{index:04d}")
        rows[image_id] = {field: _normalize_value(item.get(field)) for field in fields}
    return dict(sorted(rows.items()))


def _classification_results(value: Any) -> dict[str, Any]:
    rows = {}
    for index, item in enumerate(value or []):
        image_id = str(item.get("image_id") or f"row_{index:04d}")
        classes = item.get("classifications") or {}
        rows[image_id] = {
            "success": item.get("success"),
            "classifications": {
                name: {
                    "class_name": result.get("class_name"),
                    "confidence": _number(result.get("confidence")),
                }
                for name, result in sorted(classes.items())
            },
        }
    return dict(sorted(rows.items()))


def _gland_measure(value: Any) -> dict[str, Any]:
    result = value or {}
    return {
        "success": result.get("success"),
        "measurement_text": result.get("measurement_text"),
        "measurements": _normalize_value(result.get("measurements") or {}),
        "region_images": _normalize_value(result.get("region_images") or {}),
        "measured_dims": sorted(result.get("measured_dims") or []),
        "filled_dims": sorted(result.get("filled_dims") or []),
        "clipped_dims": sorted(result.get("clipped_dims") or []),
    }


def _fusion_result(value: Any) -> dict[str, Any]:
    result = value or {}
    nodules = []
    for item in result.get("fused_nodules") or []:
        size = item.get("size") or {}
        nodules.append(
            {
                "nodule_id": item.get("nodule_id"),
                "region": item.get("region"),
                "horizontal_mm": _number(size.get("horizontal_mm")),
                "vertical_mm": _number(size.get("vertical_mm")),
                "image_ids": sorted((item.get("images_map") or {}).keys()),
            }
        )
    return {
        "success": result.get("success"),
        "total_nodule_instances": result.get("total_nodule_instances"),
        "input_images": result.get("input_images"),
        "fused_nodules": nodules,
    }


def _compare_values(
    reference: Any,
    candidate: Any,
    *,
    path: str,
    tolerance: float,
    differences: list[dict[str, Any]],
) -> None:
    if isinstance(reference, dict) and isinstance(candidate, dict):
        for key in sorted(reference.keys() | candidate.keys()):
            child_path = f"{path}.{key}"
            if key not in reference:
                differences.append({"path": child_path, "reference": "<missing>", "candidate": candidate[key]})
            elif key not in candidate:
                differences.append({"path": child_path, "reference": reference[key], "candidate": "<missing>"})
            else:
                _compare_values(
                    reference[key],
                    candidate[key],
                    path=child_path,
                    tolerance=tolerance,
                    differences=differences,
                )
        return
    if isinstance(reference, list) and isinstance(candidate, list):
        if len(reference) != len(candidate):
            differences.append({"path": path, "reference": reference, "candidate": candidate})
            return
        for index, (left, right) in enumerate(zip(reference, candidate)):
            _compare_values(
                left,
                right,
                path=f"{path}[{index}]",
                tolerance=tolerance,
                differences=differences,
            )
        return
    if _is_number(reference) and _is_number(candidate):
        if abs(float(reference) - float(candidate)) > tolerance:
            differences.append({"path": path, "reference": reference, "candidate": candidate})
        return
    if reference != candidate:
        differences.append({"path": path, "reference": reference, "candidate": candidate})


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize_value(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    return _number(value) if _is_number(value) else value


def _number(value: Any) -> Any:
    return float(value) if _is_number(value) else value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_files(directory: Path) -> dict[str, Path]:
    return {path.name: path for path in directory.glob("*.json") if path.is_file()}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"context must be a JSON object: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
