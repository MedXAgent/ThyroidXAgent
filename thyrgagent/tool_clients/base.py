"""Tool client protocol for GPU/model tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from thyrgagent.state import ThyRGAgentState


class ToolClient(ABC):
    """Abstract boundary for diagnostic tools."""

    @abstractmethod
    def preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        raise NotImplementedError

    def extract_video_keyframes(
        self,
        *,
        videos: list[dict[str, Any]],
        output_dir: str,
        sample_step: int,
        confidence_threshold: float,
        max_frames_per_group: int,
    ) -> dict[str, Any]:
        raise RuntimeError(f"{type(self).__name__} does not support video keyframe extraction")

    def analyze_nodules(
        self,
        *,
        image_infos: dict[str, Any],
        image_ids: list[str],
    ) -> dict[str, Any]:
        """Run focused segmentation and TI-RADS feature tools for selected candidates."""

        raise RuntimeError(f"{type(self).__name__} does not support focused nodule analysis")

    @abstractmethod
    def gland_caption(self, state: ThyRGAgentState, image_ids: list[str] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def nodule_segment(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def spacing_predict(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def tirads_classifier(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def nodule_fusion(self, state: ThyRGAgentState) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def gland_measure(self, state: ThyRGAgentState, image_ids: list[str]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def nkl_detector(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        raise NotImplementedError
