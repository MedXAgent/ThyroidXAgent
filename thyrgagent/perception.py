"""Cached L1 ultrasound perception over the existing preprocess tool contract."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .state import new_state
from .tool_clients.base import ToolClient
from .regions import region_definitions_for


class ImagePerceptionService:
    """Run only preprocessing and publish observable, reusable image priors."""

    def __init__(self, *, tools: ToolClient, root: str | Path):
        self.tools = tools
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def inspect(
        self,
        *,
        session_id: str,
        files: list[dict[str, Any]],
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        valid_files = [
            item
            for item in files
            if item.get("image_valid") is True and item.get("stored_path")
        ]
        if not valid_files:
            result = {
                "success": False,
                "cached": False,
                "error": "no_valid_staged_images",
                "summary": {"image_count": 0, "regions": [], "nodule_candidate_count": 0},
                "image_infos": {},
            }
            _emit(
                event_sink,
                "perception_completed",
                "L1 image perception could not run because no valid staged images were available.",
                result,
            )
            return result

        fingerprint = _fingerprint(valid_files)
        cache_path = self._cache_path(session_id, fingerprint)
        with self._lock:
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached["cached"] = True
                _emit(
                    event_sink,
                    "perception_cache_hit",
                    "Reused cached L1 image perception results.",
                    {"fingerprint": fingerprint, "summary": cached.get("summary") or {}},
                )
                _emit(
                    event_sink,
                    "perception_completed",
                    "L1 image perception completed from cache.",
                    cached,
                )
                return cached

        _emit(
            event_sink,
            "perception_started",
            "Running existing ultrasound preprocessing for L1 perception.",
            {
                "fingerprint": fingerprint,
                "image_count": len(valid_files),
                "file_ids": [item.get("file_id") for item in valid_files],
            },
        )
        state = new_state(session_id=session_id, case_id=f"perception-{fingerprint[:12]}")
        state["input_images"] = [str(item["stored_path"]) for item in valid_files]
        try:
            image_infos = self.tools.preprocess(state)
        except Exception as exc:
            result = {
                "success": False,
                "cached": False,
                "error": "perception_failed",
                "error_type": type(exc).__name__,
                "summary": {"image_count": 0, "regions": [], "nodule_candidate_count": 0},
                "image_infos": {},
            }
            _emit(
                event_sink,
                "perception_failed",
                "L1 image perception failed before producing observable results.",
                result,
            )
            return result
        summary = _summarize_image_infos(image_infos)
        result = {
            "success": True,
            "cached": False,
            "fingerprint": fingerprint,
            "input_files": [
                {"file_id": item.get("file_id"), "name": item.get("name")}
                for item in valid_files
            ],
            "summary": summary,
            "region_definitions": region_definitions_for(summary.get("regions") or []),
            "image_infos": image_infos,
            "created_at": _now(),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = cache_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(cache_path)
        _emit(
            event_sink,
            "perception_completed",
            "L1 image perception completed.",
            result,
        )
        return result

    def _cache_path(self, session_id: str, fingerprint: str) -> Path:
        value = (session_id or "").strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("session_id contains unsupported characters")
        return self.root / value / f"{fingerprint}.json"


def _fingerprint(files: list[dict[str, Any]]) -> str:
    tokens = sorted(str(item.get("sha256") or item.get("file_id") or item.get("stored_path")) for item in files)
    return hashlib.sha256("\n".join(tokens).encode("utf-8")).hexdigest()


def _summarize_image_infos(image_infos: dict[str, Any]) -> dict[str, Any]:
    regions = sorted({str(info.get("region")) for info in image_infos.values() if info.get("region")})
    nodule_count = sum(1 for info in image_infos.values() if info.get("has_nodule") is True)
    cdfi_count = sum(
        1
        for info in image_infos.values()
        if info.get("is_cdfi") is True or str(info.get("modal") or "").lower() == "cdfi"
    )
    return {
        "image_count": len(image_infos),
        "regions": regions,
        "region_definitions": region_definitions_for(regions),
        "nodule_candidate_count": nodule_count,
        "cdfi_image_count": cdfi_count,
    }


def _emit(
    sink: Callable[[dict[str, Any]], None] | None,
    event_type: str,
    summary: str,
    payload: dict[str, Any],
) -> None:
    if sink is None:
        return
    sink({"type": event_type, "summary": summary, "payload": payload, "timestamp": _now()})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
