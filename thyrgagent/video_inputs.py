"""Outer-agent service for converting staged videos into report-ready images."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .session_files import SessionFileStore
from .tool_clients.base import ToolClient


class VideoInputService:
    """Extract and stage keyframes without entering the report workflow."""

    def __init__(
        self,
        *,
        tools: ToolClient,
        file_store: SessionFileStore,
        root: str | Path,
        sample_step: int = 30,
        confidence_threshold: float = 0.6,
        max_frames_per_group: int = 2,
    ):
        self.tools = tools
        self.file_store = file_store
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sample_step = sample_step
        self.confidence_threshold = confidence_threshold
        self.max_frames_per_group = max_frames_per_group
        self._lock = threading.Lock()

    def prepare(
        self,
        *,
        session_id: str,
        files: list[dict[str, Any]],
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        videos = [
            item
            for item in files
            if item.get("media_type") == "video"
            and item.get("video_valid") is True
            and item.get("stored_path")
        ]
        images = [item for item in files if item.get("image_valid") is True and item.get("stored_path")]
        if not videos:
            result = _failure("no_valid_staged_videos")
            _emit(event_sink, "video_processing_failed", "No valid staged video was available.", result)
            return result

        fingerprint = self._fingerprint(videos)
        work_dir = self._work_dir(session_id, fingerprint)
        cache_path = work_dir / "extraction.json"
        _emit(
            event_sink,
            "video_processing_started",
            "Analyzing uploaded ultrasound video and selecting region-diverse keyframes.",
            {
                "fingerprint": fingerprint,
                "video_count": len(videos),
                "videos": [_public_file(item) for item in videos],
                "parameters": self.parameters,
            },
        )

        try:
            with self._lock:
                extraction = self._load_cache(cache_path)
                cache_hit = extraction is not None
                if extraction is None:
                    extraction = self.tools.extract_video_keyframes(
                        videos=[
                            {
                                "file_id": item.get("file_id"),
                                "name": item.get("name"),
                                "path": item.get("stored_path"),
                            }
                            for item in videos
                        ],
                        output_dir=str(work_dir / "frames"),
                        **self.parameters,
                    )
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    _write_json(cache_path, extraction)
            if cache_hit:
                _emit(
                    event_sink,
                    "video_processing_cache_hit",
                    "Reused cached video keyframe selection.",
                    {"fingerprint": fingerprint, "summary": extraction.get("summary") or {}},
                )
            result = self._stage_result(
                session_id=session_id,
                videos=videos,
                existing_images=images,
                extraction=extraction,
                fingerprint=fingerprint,
                cached=cache_hit,
            )
        except Exception as exc:
            result = {
                **_failure("video_processing_failed"),
                "error_type": type(exc).__name__,
            }
            _emit(event_sink, "video_processing_failed", "Video keyframe extraction failed.", result)
            return result

        event_type = "video_processing_completed" if result["success"] else "video_processing_failed"
        summary = "Video keyframes are ready as report inputs." if result["success"] else "No report-ready keyframe was selected."
        _emit(event_sink, event_type, summary, result)
        return result

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "sample_step": self.sample_step,
            "confidence_threshold": self.confidence_threshold,
            "max_frames_per_group": self.max_frames_per_group,
        }

    def _stage_result(
        self,
        *,
        session_id: str,
        videos: list[dict[str, Any]],
        existing_images: list[dict[str, Any]],
        extraction: dict[str, Any],
        fingerprint: str,
        cached: bool,
    ) -> dict[str, Any]:
        selected_frames = list(extraction.get("selected_frames") or [])
        readable = [item for item in selected_frames if Path(str(item.get("path") or "")).is_file()]
        if not readable:
            return {
                **_failure("no_keyframes_selected"),
                "cached": cached,
                "fingerprint": fingerprint,
                "videos": [_public_file(item) for item in videos],
                "summary": extraction.get("summary") or {},
            }
        staged = self.file_store.stage_files(
            session_id,
            [
                (
                    str(item.get("name") or Path(str(item["path"])).name),
                    Path(str(item["path"])).read_bytes(),
                    "image/jpeg",
                )
                for item in readable
            ],
        )
        enriched_frames = [
            {**frame, "staged_file": staged[index]}
            for index, frame in enumerate(readable)
        ]
        report_inputs = _deduplicate_files([*existing_images, *staged])
        summary = {
            **(extraction.get("summary") or {}),
            "selected_frame_count": len(staged),
            "report_input_count": len(report_inputs),
        }
        return {
            "success": True,
            "cached": cached,
            "fingerprint": fingerprint,
            "videos": [_public_file(item) for item in videos],
            "summary": summary,
            "selected_frames": enriched_frames,
            "derived_files": staged,
            "report_input_files": report_inputs,
            "created_at": _now(),
        }

    def _fingerprint(self, videos: list[dict[str, Any]]) -> str:
        tokens = sorted(str(item.get("sha256") or item.get("file_id")) for item in videos)
        payload = {"videos": tokens, "parameters": self.parameters}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _work_dir(self, session_id: str, fingerprint: str) -> Path:
        value = (session_id or "").strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("session_id contains unsupported characters")
        return self.root / value / fingerprint

    @staticmethod
    def _load_cache(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        frames = payload.get("selected_frames") or []
        if frames and all(Path(str(item.get("path") or "")).is_file() for item in frames):
            return payload
        return None


def _failure(error: str) -> dict[str, Any]:
    return {
        "success": False,
        "cached": False,
        "error": error,
        "summary": {"video_count": 0, "selected_frame_count": 0, "report_input_count": 0},
        "selected_frames": [],
        "derived_files": [],
        "report_input_files": [],
    }


def _deduplicate_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for item in files:
        key = str(item.get("file_id") or item.get("sha256") or item.get("stored_path"))
        unique[key] = item
    return list(unique.values())


def _public_file(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if key != "stored_path"}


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
