"""Static Planner/Executor baseline using the vendored TAge medical tools."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from thyrgagent.config import Settings
from thyrgagent.report_profiles import ReportProfileRegistry
from thyrgagent.tool_clients.tage_config import build_tage_tool_config


class StaticControllerToolClient:
    """Replace only LLM planning/ReAct while preserving tools and report profiles."""

    def __init__(self, settings: Settings):
        config = build_tage_tool_config(settings)
        self.config = replace(config, TEMP_DIR=str(Path(settings.artifact_dir) / "tage-static"))
        missing = self.config.missing_required_paths()
        if missing:
            preview = ", ".join(f"{key}={value}" for key, value in list(missing.items())[:5])
            raise RuntimeError(f"TAge configured paths are missing: {preview}")
        self.registry = ReportProfileRegistry()
        self.last_report_generation_debug: dict[str, Any] | None = None
        self._preprocessing = None
        self._planner = None
        self._executor = None
        self._legacy_infos = None
        self._legacy_plan = None

    def preprocess(self, state: dict[str, Any]) -> dict[str, Any]:
        self._ensure_components()
        self._legacy_infos = self._preprocessing.process(list(state.get("input_images") or []), parallel=True)
        return _to_plain(self._legacy_infos)

    def plan(self, state: dict[str, Any]) -> dict[str, Any]:
        self._ensure_components()
        if self._legacy_infos is None:
            raise RuntimeError("static controller must preprocess before planning")
        self._legacy_plan = self._planner.create_plan(self._legacy_infos)
        return _to_plain(self._legacy_plan)

    def execute_plan(self, state: dict[str, Any]) -> dict[str, Any]:
        self._ensure_components()
        if self._legacy_infos is None or self._legacy_plan is None:
            raise RuntimeError("static controller must preprocess and plan before execution")
        return _to_plain(self._executor.execute(self._legacy_plan, self._legacy_infos, verbose=False))

    def generate_report(self, state: dict[str, Any]) -> str:
        report, debug = self.registry.generate(
            state.get("tool_results") or {},
            str(state.get("report_template_profile") or "default"),
        )
        self.last_report_generation_debug = debug
        state.setdefault("tool_results", {})["report_generation_debug"] = debug
        return report

    def _ensure_components(self) -> None:
        if self._preprocessing is not None:
            return
        vendor_root = Path(__file__).resolve().parents[2] / "thyrgagent" / "vendor" / "tage_runtime"
        vendor_text = str(vendor_root)
        if vendor_text not in sys.path:
            sys.path.insert(0, vendor_text)

        from agents.executor import StaticExecutorAgent
        from agents.planner import PlannerAgent
        from preprocessing.pipeline import PreprocessingPipeline

        self._preprocessing = PreprocessingPipeline(self.config)
        self._planner = PlannerAgent(self.config, use_llm=False, llm_manager=None)
        self._executor = StaticExecutorAgent(self.config)


def _to_plain(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _to_plain(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _to_plain(value.tolist())
    if hasattr(value, "item"):
        return _to_plain(value.item())
    return value
