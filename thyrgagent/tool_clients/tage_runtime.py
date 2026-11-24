"""Thin adapter around the legacy TAge planner/executor/report runtime."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from thyrgagent.report_profiles import ReportProfileRegistry


class TAgeRuntime:
    """Run legacy TAge components behind the reconstructed tool boundary."""

    def __init__(self, config: Any, legacy_root: str | Path | None = None):
        self.config = config
        self.legacy_root = Path(legacy_root) if legacy_root else _default_legacy_root()
        self._modules_loaded = False
        self._preprocessing = None
        self._planner = None
        self._executor = None
        self._report_generator = None
        self._llm_manager = None
        self._image_info_cls = None
        self._execution_plan_cls = None
        self._report_profile_registry = None
        self.last_report_generation_debug: dict[str, Any] | None = None

    def preprocess(self, image_paths: list[str]) -> dict[str, Any]:
        self._ensure_components()
        image_infos = self._preprocessing.process(image_paths, parallel=True)
        self._save_preprocessing_results(image_infos, image_paths)
        return _to_plain(image_infos)

    def create_plan(self, image_infos: dict[str, Any]) -> dict[str, Any]:
        self._ensure_components()
        plan = self._planner.create_plan(self._to_legacy_image_infos(image_infos))
        return _to_plain(plan)

    def execute_plan(
        self,
        plan: dict[str, Any],
        image_infos: dict[str, Any],
        verbose: bool = True,
    ) -> dict[str, Any]:
        self._ensure_components()
        legacy_plan = self._to_legacy_plan(plan)
        legacy_infos = self._to_legacy_image_infos(image_infos)
        context = self._executor.execute(legacy_plan, legacy_infos, verbose=verbose)
        return _to_plain(context)

    def generate_report(
        self,
        context: dict[str, Any],
        profile: str = "default",
    ) -> str:
        if self._report_profile_registry is None:
            self._report_profile_registry = ReportProfileRegistry()
        report, debug = self._report_profile_registry.generate(context, profile)
        self.last_report_generation_debug = debug
        print(f"  [ReportGenerator] Profile generation done (profile={profile})")
        return report

    def analyze_nodules(
        self,
        image_infos: dict[str, Any],
        image_ids: list[str],
    ) -> dict[str, Any]:
        """Run the existing diagnostic models without entering the report workflow."""

        self._ensure_components()
        legacy_infos = self._to_legacy_image_infos(image_infos)
        selected_ids = list(dict.fromkeys(image_id for image_id in image_ids if image_id in legacy_infos))
        if not selected_ids:
            return {
                "success": False,
                "error": "no_matching_nodule_candidates",
                "analyses": [],
                "summary": {"requested_count": len(image_ids), "analyzed_count": 0, "detected_count": 0},
            }

        executor = self._executor
        executor._load_tools()
        executor.context = {
            "image_infos": legacy_infos,
            "segment_results": [],
            "spacing_results": [],
            "classification_results": [],
            "gland_caption": None,
            "gland_measure_result": None,
            "fusion_result": None,
            "nodule_detected_images": [],
            "nkl_results": [],
        }
        segment_payload = executor._execute_tool("nodule_segment_batch", {"image_ids": selected_ids})
        spacing_payload = executor._execute_tool("spacing_predict_batch", {"image_ids": selected_ids})
        detected_ids = list(segment_payload.get("nodule_detected_images") or [])
        classification_payload = (
            executor._execute_tool("tirads_classifier_batch", {"image_ids": detected_ids})
            if detected_ids
            else {"success": True, "results": [], "summary": "No segmented nodule was available for classification"}
        )

        segment_map = _by_image_id(segment_payload.get("results") or [])
        spacing_map = _by_image_id(spacing_payload.get("results") or [])
        classification_map = _by_image_id(classification_payload.get("results") or [])
        analyses = []
        for image_id in selected_ids:
            info = image_infos.get(image_id) or {}
            segment = segment_map.get(image_id) or {}
            spacing = spacing_map.get(image_id) or {}
            classification = classification_map.get(image_id) or {}
            analyses.append(
                {
                    "image_id": image_id,
                    "image_path": info.get("path") or info.get("original_path"),
                    "region": info.get("region"),
                    "modal": info.get("modal"),
                    "nodule_detected": bool(segment.get("nodule_detected")),
                    "nodule_area_pixels": segment.get("nodule_area_pixels"),
                    "mask_path": segment.get("mask_path"),
                    "diagnosis_label": segment.get("diagnosis_label"),
                    "diagnosis_confidence": segment.get("diagnosis_confidence"),
                    "probability_malignant": segment.get("probability_malignant"),
                    "tirads_level": segment.get("tirads_level"),
                    "tirads_confidence": segment.get("tirads_confidence"),
                    "spacing": {
                        "x_mm": spacing.get("spacing_x_mm"),
                        "y_mm": spacing.get("spacing_y_mm"),
                    },
                    "size_mm": _measure_mask(segment.get("mask_path"), spacing),
                    "features": classification.get("classifications") or {},
                    "errors": [
                        item
                        for item in [segment.get("error"), spacing.get("error"), classification.get("error")]
                        if item
                    ],
                }
            )
        detected_count = sum(1 for item in analyses if item["nodule_detected"])
        return {
            "success": bool(analyses) and bool(segment_payload.get("success")),
            "analyses": analyses,
            "summary": {
                "requested_count": len(image_ids),
                "analyzed_count": len(analyses),
                "detected_count": detected_count,
                "classified_count": sum(1 for item in analyses if item["features"]),
            },
        }

    def _ensure_components(self) -> None:
        if self._preprocessing is not None:
            return

        self._configure_llm_env()
        self._load_legacy_modules()

        from preprocessing.pipeline import PreprocessingPipeline
        from agents.planner import PlannerAgent
        from agents.executor import ReactExecutorAgent
        from agents.report_generator import ReportGenerator
        from agents.llm_manager import get_llm_manager
        from config import ExecutionPlan, ImageInfo

        self._image_info_cls = ImageInfo
        self._execution_plan_cls = ExecutionPlan
        self._llm_manager = get_llm_manager(self.config)
        self._preprocessing = PreprocessingPipeline(self.config)
        self._planner = PlannerAgent(self.config, use_llm=True, llm_manager=self._llm_manager)
        self._executor = ReactExecutorAgent(self.config, llm_manager=self._llm_manager)
        self._report_generator = ReportGenerator(
            self.config,
            use_llm=(getattr(self.config, "REPORT_GENERATION_METHOD", "") == "llm"),
            llm_manager=self._llm_manager,
        )

    def _load_legacy_modules(self) -> None:
        if self._modules_loaded:
            return
        if not self.legacy_root.exists():
            raise FileNotFoundError(f"legacy TAge root not found: {self.legacy_root}")
        legacy_root = str(self.legacy_root)
        if legacy_root not in sys.path:
            sys.path.insert(0, legacy_root)
        self._modules_loaded = True

    def _configure_llm_env(self) -> None:
        if os.getenv("TAGE_LLM_BACKEND") or os.getenv("THYROID_LLM_BACKEND"):
            return

        os.environ.setdefault("TAGE_LLM_BACKEND", "openai_compatible")
        os.environ.setdefault("TAGE_LLM_BASE_URL", os.getenv("THYRG_LLM_BASE_URL", "https://api.deepseek.com"))
        os.environ.setdefault("TAGE_LLM_MODEL", os.getenv("THYRG_LLM_MODEL", "deepseek-chat"))
        if api_key := os.getenv("THYRG_LLM_API_KEY"):
            os.environ.setdefault("TAGE_LLM_API_KEY", api_key)

    def _to_legacy_image_infos(self, image_infos: dict[str, Any]) -> dict[str, Any]:
        self._ensure_components()
        converted = {}
        for image_id, info in (image_infos or {}).items():
            if hasattr(info, "to_dict"):
                converted[image_id] = info
                continue
            payload = dict(info or {})
            payload.setdefault("image_id", image_id)
            converted[image_id] = self._image_info_cls.from_dict(payload)
        return converted

    def _to_legacy_plan(self, plan: dict[str, Any]) -> Any:
        self._ensure_components()
        if hasattr(plan, "to_dict"):
            return plan
        return self._execution_plan_cls.from_dict(dict(plan or {}))

    def _save_preprocessing_results(self, image_infos: dict[str, Any], image_paths: list[str]) -> None:
        from preprocessing.pipeline import case_artifact_dir

        output_path = case_artifact_dir(getattr(self.config, "TEMP_DIR", "."), image_paths) / "preprocessing_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self._preprocessing, "save_results"):
            self._preprocessing.save_results(image_infos, str(output_path))


def _default_legacy_root() -> Path:
    override = os.getenv("THYRG_TAGE_LEGACY_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "vendor" / "tage_runtime"


def _to_plain(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _to_plain(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _by_image_id(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("image_id")): item
        for item in results
        if isinstance(item, dict) and item.get("image_id")
    }


def _measure_mask(mask_path: str | None, spacing: dict[str, Any]) -> dict[str, float] | None:
    if not mask_path or not Path(mask_path).is_file():
        return None
    spacing_x = spacing.get("spacing_x_mm")
    spacing_y = spacing.get("spacing_y_mm")
    if not spacing_x or not spacing_y:
        return None
    import cv2

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    points = cv2.findNonZero((mask > 127).astype("uint8"))
    if points is None:
        return None
    _, _, width, height = cv2.boundingRect(points)
    return {
        "width": round(float(width) * float(spacing_x), 2),
        "height": round(float(height) * float(spacing_y), 2),
    }
