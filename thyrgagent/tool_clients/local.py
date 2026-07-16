"""Boundary for wiring current TAge Python tools on the GPU server."""

from __future__ import annotations

from typing import Any, Callable

from .base import ToolClient
from .tage_config import TAgeToolConfig
from .tage_runtime import TAgeRuntime
from thyrgagent.state import ThyRGAgentState
from thyrgagent.video_keyframes import AutoGluonRegionPredictor, VideoKeyframeExtractor


class LocalToolClient(ToolClient):
    """Boundary for server-side wrappers around existing TAge modules."""

    def __init__(
        self,
        config: TAgeToolConfig | None = None,
        runtime_factory: Callable[[TAgeToolConfig], Any] | None = None,
        video_extractor_factory: Callable[[TAgeToolConfig], Any] | None = None,
        validate_paths: bool = True,
    ):
        self.config = config
        self._runtime_factory = runtime_factory or TAgeRuntime
        self._runtime = None
        self._video_extractor_factory = video_extractor_factory or _build_video_extractor
        self._video_extractor = None
        self._validate_paths = validate_paths
        self.last_report_generation_debug = None

    def _get_runtime(self):
        if self.config is None:
            raise RuntimeError("TAge config is required for LocalToolClient")
        if self._validate_paths and hasattr(self.config, "missing_required_paths"):
            missing = self.config.missing_required_paths()
            if missing:
                preview = ", ".join(f"{key}={value}" for key, value in list(missing.items())[:5])
                raise RuntimeError(f"TAge configured paths are missing: {preview}")
        if self._runtime is None:
            self._runtime = self._runtime_factory(self.config)
        return self._runtime

    def preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        runtime = self._get_runtime()
        image_paths = list(state.get("input_images") or [])
        if not image_paths:
            raise ValueError("state.input_images is required for TAge preprocessing")
        return runtime.preprocess(image_paths)

    def extract_video_keyframes(
        self,
        *,
        videos: list[dict[str, Any]],
        output_dir: str,
        sample_step: int,
        confidence_threshold: float,
        max_frames_per_group: int,
    ) -> dict[str, Any]:
        if self.config is None:
            raise RuntimeError("TAge config is required for video keyframe extraction")
        if self._video_extractor is None:
            self._video_extractor = self._video_extractor_factory(self.config)
        return self._video_extractor.extract(
            videos=videos,
            output_dir=output_dir,
            sample_step=sample_step,
            confidence_threshold=confidence_threshold,
            max_frames_per_group=max_frames_per_group,
        )

    def analyze_nodules(
        self,
        *,
        image_infos: dict[str, Any],
        image_ids: list[str],
    ) -> dict[str, Any]:
        return self._get_runtime().analyze_nodules(image_infos, image_ids)

    def plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._get_runtime().create_plan(state.get("image_infos") or {})

    def execute_plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._get_runtime().execute_plan(
            state.get("diagnostic_plan") or {},
            state.get("image_infos") or {},
            verbose=True,
        )

    def generate_report(self, state: ThyRGAgentState) -> str:
        runtime = self._get_runtime()
        report = runtime.generate_report(
            state.get("tool_results") or {},
            profile=str(state.get("report_template_profile") or "default"),
        )
        self.last_report_generation_debug = getattr(runtime, "last_report_generation_debug", None)
        if self.last_report_generation_debug:
            state.setdefault("tool_results", {})["report_generation_debug"] = self.last_report_generation_debug
        return report

    def _individual_tool_unsupported(self):
        raise RuntimeError("LocalToolClient uses the TAge LLM planner/ReAct executor path; call execute_plan instead")

    def gland_caption(self, state: ThyRGAgentState, image_ids: list[str] | None = None) -> dict[str, Any]:
        self._individual_tool_unsupported()

    def nodule_segment(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        self._individual_tool_unsupported()

    def spacing_predict(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        self._individual_tool_unsupported()

    def tirads_classifier(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        self._individual_tool_unsupported()

    def nodule_fusion(self, state: ThyRGAgentState) -> dict[str, Any]:
        self._individual_tool_unsupported()

    def gland_measure(self, state: ThyRGAgentState, image_ids: list[str]) -> dict[str, Any]:
        self._individual_tool_unsupported()

    def nkl_detector(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        self._individual_tool_unsupported()


def _build_video_extractor(config: TAgeToolConfig) -> VideoKeyframeExtractor:
    predictor = AutoGluonRegionPredictor(config.REGION_AUTOGLUON_PATH)
    return VideoKeyframeExtractor(predictor=predictor)
