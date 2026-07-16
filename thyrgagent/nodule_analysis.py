"""Focused L2 nodule analysis for the outer conversational agent."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .perception import ImagePerceptionService
from .tool_clients.base import ToolClient


class NoduleAnalysisService:
    """Turn L1 candidates into observable segmentation and TI-RADS features."""

    def __init__(
        self,
        *,
        tools: ToolClient,
        perception: ImagePerceptionService,
        root: str | Path,
    ):
        self.tools = tools
        self.perception = perception
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def analyze(
        self,
        *,
        session_id: str,
        files: list[dict[str, Any]],
        requested_image_ids: list[str] | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        _emit(
            event_sink,
            "nodule_analysis_started",
            "Resolving the requested nodule candidate and preparing focused diagnostic tools.",
            {"requested_image_ids": list(requested_image_ids or [])},
        )
        perception = self.perception.inspect(session_id=session_id, files=files)
        if not perception.get("success"):
            result = _failure("l1_perception_unavailable")
            _emit(event_sink, "nodule_analysis_failed", "L1 image perception was unavailable.", result)
            return result

        image_infos = perception.get("image_infos") or {}
        candidate_ids = [
            image_id
            for image_id, info in image_infos.items()
            if isinstance(info, dict) and info.get("has_nodule") is True
        ]
        target_ids = _resolve_targets(image_infos, candidate_ids, requested_image_ids or [])
        _emit(
            event_sink,
            "nodule_candidates_resolved",
            "Resolved L1 nodule candidates for focused analysis.",
            {
                "candidate_image_ids": candidate_ids,
                "target_image_ids": target_ids,
                "perception_cached": bool(perception.get("cached")),
            },
        )
        if not target_ids:
            result = _failure("no_nodule_candidates")
            result["candidate_image_ids"] = candidate_ids
            _emit(event_sink, "nodule_analysis_failed", "No L1 nodule candidate was available.", result)
            return result

        cache_path = self._cache_path(session_id, str(perception.get("fingerprint") or "unknown"), target_ids)
        with self._lock:
            cached = self._load_cache(cache_path)
            if cached is not None:
                cached["cached"] = True
                _emit(
                    event_sink,
                    "nodule_analysis_cache_hit",
                    "Reused cached focused nodule analysis.",
                    {"target_image_ids": target_ids, "summary": cached.get("summary") or {}},
                )
                _emit(event_sink, "nodule_analysis_completed", "Focused nodule analysis completed from cache.", cached)
                return cached

            _emit(
                event_sink,
                "nodule_tools_started",
                "Running segmentation, spacing estimation, and TI-RADS feature classification.",
                {"target_image_ids": target_ids},
            )
            try:
                tool_result = self.tools.analyze_nodules(image_infos=image_infos, image_ids=target_ids)
            except Exception as exc:
                result = {
                    **_failure("nodule_analysis_failed"),
                    "error_type": type(exc).__name__,
                }
                _emit(event_sink, "nodule_analysis_failed", "Focused diagnostic tools failed.", result)
                return result

            result = {
                **tool_result,
                "cached": False,
                "candidate_image_ids": candidate_ids,
                "target_image_ids": target_ids,
                "created_at": _now(),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(cache_path, result)

        event_type = "nodule_analysis_completed" if result.get("success") else "nodule_analysis_failed"
        summary = "Focused nodule features are ready for review." if result.get("success") else "Focused nodule analysis did not complete."
        _emit(event_sink, event_type, summary, result)
        return result

    def _cache_path(self, session_id: str, fingerprint: str, target_ids: list[str]) -> Path:
        value = (session_id or "").strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("session_id contains unsupported characters")
        target_key = "-".join(target_ids)
        return self.root / value / fingerprint / f"{target_key}.json"

    @staticmethod
    def _load_cache(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) and payload.get("success") else None


def _resolve_targets(
    image_infos: dict[str, Any],
    candidate_ids: list[str],
    requested_ids: list[str],
) -> list[str]:
    if not requested_ids:
        return candidate_ids
    aliases: dict[str, str] = {}
    for image_id, info in image_infos.items():
        aliases[image_id.lower()] = image_id
        match = re.search(r"(\d+)$", image_id)
        if match:
            number = int(match.group(1))
            aliases[f"image_{number}"] = image_id
            aliases[f"image-{number}"] = image_id
        for key in ["path", "original_path", "roi_path"]:
            if info.get(key):
                aliases[Path(str(info[key])).stem.lower()] = image_id
    resolved = []
    for requested in requested_ids:
        normalized = str(requested).strip().lower()
        image_id = aliases.get(normalized)
        if image_id in candidate_ids and image_id not in resolved:
            resolved.append(image_id)
    return resolved or candidate_ids


def _failure(error: str) -> dict[str, Any]:
    return {
        "success": False,
        "cached": False,
        "error": error,
        "analyses": [],
        "summary": {"requested_count": 0, "analyzed_count": 0, "detected_count": 0, "classified_count": 0},
        "target_image_ids": [],
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _emit(
    sink: Callable[[dict[str, Any]], None] | None,
    event_type: str,
    summary: str,
    payload: dict[str, Any],
) -> None:
    if sink:
        sink({"type": event_type, "summary": summary, "payload": payload, "timestamp": _now()})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
