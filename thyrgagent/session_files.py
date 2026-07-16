"""Persistent session-scoped file staging and lightweight image inspection."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, UnidentifiedImageError

from .video_keyframes import VIDEO_SUFFIXES


class SessionFileStore:
    """Stage uploads once and expose deterministic L0 image metadata."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def stage_files(
        self,
        session_id: str,
        files: list[tuple[str, bytes, str]],
    ) -> list[dict[str, Any]]:
        if not files:
            raise ValueError("at least one file is required")
        with self._lock:
            manifest = self._load_manifest(session_id)
            by_hash = {str(item.get("sha256")): item for item in manifest["files"]}
            staged: list[dict[str, Any]] = []
            for filename, content, content_type in files:
                digest = hashlib.sha256(content).hexdigest()
                upload_name = _safe_filename(filename)
                existing = by_hash.get(digest)
                if existing:
                    staged.append({**existing, "deduplicated": True, "upload_name": upload_name})
                    continue
                display_name = _unique_filename(upload_name, manifest["files"])
                record = self._stage_one(
                    session_id=session_id,
                    filename=display_name,
                    original_name=upload_name,
                    content=content,
                    content_type=content_type,
                    digest=digest,
                )
                manifest["files"].append(record)
                by_hash[digest] = record
                staged.append({**record, "deduplicated": False})
            manifest["updated_at"] = _now()
            self._write_manifest(session_id, manifest)
            return staged

    def list_files(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._load_manifest(session_id)["files"])

    def resolve_files(self, session_id: str, file_ids: list[str]) -> list[dict[str, Any]]:
        wanted = set(file_ids)
        return [item for item in self.list_files(session_id) if item.get("file_id") in wanted]

    def _stage_one(
        self,
        *,
        session_id: str,
        filename: str,
        original_name: str,
        content: bytes,
        content_type: str,
        digest: str,
    ) -> dict[str, Any]:
        safe_name = _safe_filename(filename)
        file_id = f"file-{digest[:16]}"
        original_dir = self._session_dir(session_id) / "originals"
        original_dir.mkdir(parents=True, exist_ok=True)
        target = original_dir / f"{file_id}-{safe_name}"
        target.write_bytes(content)
        media_meta = _inspect_media(target, content_type)
        record = {
            "file_id": file_id,
            "name": safe_name,
            "stored_path": str(target),
            "sha256": digest,
            "size": len(content),
            "content_type": content_type or "application/octet-stream",
            "created_at": _now(),
            **media_meta,
        }
        if safe_name != original_name:
            record["original_name"] = original_name
        return record

    def _load_manifest(self, session_id: str) -> dict[str, Any]:
        path = self._manifest_path(session_id)
        if not path.exists():
            return {"session_id": session_id, "files": [], "updated_at": None}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
            raise ValueError(f"invalid session file manifest: {path}")
        _normalize_manifest_filenames(payload["files"])
        _upgrade_manifest_media(payload["files"])
        return payload

    def _write_manifest(self, session_id: str, payload: dict[str, Any]) -> None:
        path = self._manifest_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(path)

    def _manifest_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "manifest.json"

    def _session_dir(self, session_id: str) -> Path:
        value = (session_id or "").strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("session_id contains unsupported characters")
        return self.root / value


def _inspect_media(path: Path, content_type: str) -> dict[str, Any]:
    if str(content_type or "").startswith("video/") or path.suffix.lower() in VIDEO_SUFFIXES:
        return _inspect_video(path)
    return _inspect_image(path)


def _inspect_image(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            return {
                "media_type": "image",
                "image_valid": True,
                "width": width,
                "height": height,
                "mode": image.mode,
                "format": image.format,
                "aspect_ratio": round(width / height, 4) if height else None,
                "warnings": [],
            }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "media_type": "image",
            "image_valid": False,
            "width": None,
            "height": None,
            "mode": None,
            "format": None,
            "aspect_ratio": None,
            "warnings": [f"image inspection failed: {type(exc).__name__}"],
        }


def _inspect_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return {
                "media_type": "video",
                "video_valid": False,
                "image_valid": None,
                "width": None,
                "height": None,
                "format": path.suffix.lstrip(".").upper() or None,
                "fps": None,
                "frame_count": None,
                "duration_seconds": None,
                "warnings": ["video inspection failed: VideoCapture could not open the file"],
            }
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {
            "media_type": "video",
            "video_valid": True,
            "image_valid": None,
            "width": width or None,
            "height": height or None,
            "mode": None,
            "format": path.suffix.lstrip(".").upper() or None,
            "aspect_ratio": round(width / height, 4) if height else None,
            "fps": round(fps, 3) if fps > 0 else None,
            "frame_count": frame_count or None,
            "duration_seconds": round(frame_count / fps, 3) if fps > 0 and frame_count > 0 else None,
            "warnings": [],
        }
    finally:
        capture.release()


def _safe_filename(filename: str) -> str:
    name = Path(filename or "upload").name.strip()
    safe = "".join(char if char.isalnum() or char in {".", "_", "-"} else "_" for char in name)
    return safe or "upload"


def _unique_filename(filename: str, existing_files: list[dict[str, Any]]) -> str:
    existing = {str(item.get("name") or "").casefold() for item in existing_files}
    if filename.casefold() not in existing:
        return filename
    path = Path(filename)
    stem = path.stem or "upload"
    suffix = path.suffix
    counter = 2
    while True:
        candidate = f"{stem}-{counter}{suffix}"
        if candidate.casefold() not in existing:
            return candidate
        counter += 1


def _normalize_manifest_filenames(files: list[dict[str, Any]]) -> None:
    normalized: list[dict[str, Any]] = []
    for item in files:
        current_name = _safe_filename(str(item.get("name") or "upload"))
        unique_name = _unique_filename(current_name, normalized)
        if unique_name != current_name:
            item.setdefault("original_name", current_name)
            item["name"] = unique_name
        else:
            item["name"] = current_name
        normalized.append(item)


def _upgrade_manifest_media(files: list[dict[str, Any]]) -> None:
    for item in files:
        path = Path(str(item.get("stored_path") or ""))
        content_type = str(item.get("content_type") or "")
        is_video = content_type.startswith("video/") or path.suffix.lower() in VIDEO_SUFFIXES
        if is_video and item.get("media_type") != "video" and path.is_file():
            item.update(_inspect_video(path))
        elif not is_video and not item.get("media_type"):
            item["media_type"] = "image"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
