"""HTTP client for a remote ThyRG GPU tool service."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import httpx

from .base import ToolClient
from thyrgagent.state import ThyRGAgentState


class HttpToolClient(ToolClient):
    """Call high-level TAge runtime operations through HTTP."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 600.0,
        post_json: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._post_json = post_json

    def preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._post(
            "/runtime/preprocess",
            {"image_paths": list(state.get("input_images") or [])},
        )["image_infos"]

    def extract_video_keyframes(
        self,
        *,
        videos: list[dict[str, Any]],
        output_dir: str,
        sample_step: int,
        confidence_threshold: float,
        max_frames_per_group: int,
    ) -> dict[str, Any]:
        return self._post(
            "/runtime/video-keyframes",
            {
                "videos": videos,
                "output_dir": output_dir,
                "sample_step": sample_step,
                "confidence_threshold": confidence_threshold,
                "max_frames_per_group": max_frames_per_group,
            },
        )["result"]

    def analyze_nodules(
        self,
        *,
        image_infos: dict[str, Any],
        image_ids: list[str],
    ) -> dict[str, Any]:
        return self._post(
            "/runtime/nodule-analysis",
            {"image_infos": image_infos, "image_ids": image_ids},
        )["result"]

    def plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._post(
            "/runtime/plan",
            {"image_infos": state.get("image_infos") or {}},
        )["diagnostic_plan"]

    def execute_plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        return self._post(
            "/runtime/execute-plan",
            {
                "diagnostic_plan": state.get("diagnostic_plan") or {},
                "image_infos": state.get("image_infos") or {},
            },
        )["tool_results"]

    def generate_report(self, state: ThyRGAgentState) -> str:
        payload = self._post(
            "/runtime/generate-report",
            {
                "tool_results": state.get("tool_results") or {},
                "report_template_profile": state.get("report_template_profile") or "default",
            },
        )
        if payload.get("report_generation_debug"):
            state.setdefault("tool_results", {})["report_generation_debug"] = payload["report_generation_debug"]
        return payload["report"]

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

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        safe_payload = _json_safe(payload)
        if self._post_json is not None:
            return self._post_json(path, safe_payload)
        response = httpx.post(f"{self.base_url}{path}", json=safe_payload, timeout=self.timeout)
        self._raise_for_service_error(response)
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"expected JSON object from {path}")
        return data

    def _raise_for_service_error(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        try:
            data = response.json()
        except ValueError:
            response.raise_for_status()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            error = data["error"]
            code = error.get("code") or f"http_{response.status_code}"
            message = error.get("message") or response.reason_phrase
            request_id = data.get("request_id") or response.headers.get("X-Request-ID")
            suffix = f" (request_id={request_id})" if request_id else ""
            raise RuntimeError(f"{code}: {message}{suffix}")
        response.raise_for_status()

    def _individual_tool_unsupported(self):
        raise RuntimeError("HttpToolClient uses high-level runtime endpoints; call execute_plan instead")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value
