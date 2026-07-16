"""Replay diagnostic tool outputs from JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import ToolClient
from thyrgagent.state import ThyRGAgentState


class ReplayToolClient(ToolClient):
    """Load previously captured tool outputs from a directory."""

    def __init__(self, replay_dir: str | Path):
        self.replay_dir = Path(replay_dir)

    def preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._load("preprocess.json")

    def plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._load("plan.json")

    def execute_plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._load("execute_plan.json")

    def generate_report(self, state: ThyRGAgentState) -> str:
        return self._load("generate_report.json")

    def gland_caption(self, state: ThyRGAgentState, image_ids: list[str] | None = None) -> dict[str, Any]:
        return self._load("gland_caption.json")

    def nodule_segment(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return self._load("nodule_segment.json")

    def spacing_predict(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return self._load("spacing_predict.json")

    def tirads_classifier(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return self._load("tirads_classifier.json")

    def nodule_fusion(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._load("nodule_fusion.json")

    def gland_measure(self, state: ThyRGAgentState, image_ids: list[str]) -> dict[str, Any]:
        return self._load("gland_measure.json")

    def nkl_detector(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return self._load("nkl_detector.json")

    def _load(self, filename: str):
        path = self.replay_dir / filename
        if not path.exists():
            raise FileNotFoundError(str(path))
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
