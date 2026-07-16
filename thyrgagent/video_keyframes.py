"""Region-aware ultrasound video keyframe extraction."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

REGION_GROUPS = {
    "LL": "Left_Lobe_Lateral",
    "ML": "Left_Lobe_Transverse",
    "LR": "Right_Lobe_Lateral",
    "MR": "Right_Lobe_Transverse",
    "M": "Bilateral_Or_Isthmus_Transverse",
    "IS": "Isthmus",
    "NK": "Neck_Group",
    "NKL": "Neck_Group",
}


class RegionPredictor(Protocol):
    def predict_batch(self, image_paths: list[str]) -> list[dict[str, Any]]:
        """Return code, confidence, and optional probabilities for each image."""


class AutoGluonRegionPredictor:
    """Lazy-compatible adapter around the migrated AutoGluon region model."""

    def __init__(self, model_path: str | Path):
        from autogluon.multimodal import MultiModalPredictor

        path = Path(model_path).expanduser()
        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"AutoGluon region model directory not found: {path}")
        self.predictor = MultiModalPredictor.load(str(path))

    def predict_batch(self, image_paths: list[str]) -> list[dict[str, Any]]:
        import numpy as np
        import pandas as pd

        if not image_paths:
            return []
        data = pd.DataFrame({"image": image_paths})
        probabilities = self.predictor.predict_proba(data, realtime=True)
        class_labels = [str(item) for item in getattr(self.predictor, "class_labels", [])]
        results: list[dict[str, Any]] = []
        for index, _ in enumerate(image_paths):
            if isinstance(probabilities, pd.DataFrame):
                row = probabilities.iloc[index]
                probs = {str(label): float(row[label]) for label in row.index}
            else:
                row = np.asarray(probabilities)[index]
                probs = {label: float(row[pos]) for pos, label in enumerate(class_labels)}
            code = max(probs, key=probs.get)
            results.append(
                {
                    "code": code,
                    "confidence": float(probs.get(code, 0.0)),
                    "probabilities": probs,
                }
            )
        return results


class VideoKeyframeExtractor:
    """Sample videos, classify regions, and retain diverse high-score frames."""

    def __init__(
        self,
        *,
        predictor: RegionPredictor,
        capture_factory: Callable[[str], Any] = cv2.VideoCapture,
    ):
        self.predictor = predictor
        self.capture_factory = capture_factory

    def extract(
        self,
        *,
        videos: list[dict[str, Any]],
        output_dir: str | Path,
        sample_step: int = 30,
        confidence_threshold: float = 0.6,
        max_frames_per_group: int = 2,
    ) -> dict[str, Any]:
        if sample_step < 1:
            raise ValueError("sample_step must be >= 1")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if max_frames_per_group < 1:
            raise ValueError("max_frames_per_group must be >= 1")

        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        video_results = [
            self._extract_one(
                video=video,
                output_dir=root / f"video-{index:03d}",
                sample_step=sample_step,
                confidence_threshold=confidence_threshold,
                max_frames_per_group=max_frames_per_group,
            )
            for index, video in enumerate(videos)
        ]
        selected_frames = [
            frame
            for video_result in video_results
            for frame in video_result.get("selected_frames") or []
        ]
        regions = sorted({str(item["region_code"]) for item in selected_frames})
        return {
            "success": bool(selected_frames),
            "videos": video_results,
            "selected_frames": selected_frames,
            "summary": {
                "video_count": len(videos),
                "processed_video_count": sum(1 for item in video_results if item.get("opened")),
                "sampled_frame_count": sum(int(item.get("sampled_frame_count") or 0) for item in video_results),
                "selected_frame_count": len(selected_frames),
                "regions": regions,
            },
        }

    def _extract_one(
        self,
        *,
        video: dict[str, Any],
        output_dir: Path,
        sample_step: int,
        confidence_threshold: float,
        max_frames_per_group: int,
    ) -> dict[str, Any]:
        video_path = str(video.get("path") or "")
        source_name = Path(str(video.get("name") or Path(video_path).name)).name
        capture = self.capture_factory(video_path)
        if not capture.isOpened():
            capture.release()
            return {
                "file_id": video.get("file_id"),
                "source_name": source_name,
                "opened": False,
                "error": "video_open_failed",
                "selected_frames": [],
            }

        output_dir.mkdir(parents=True, exist_ok=True)
        samples_dir = output_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        sampled: list[dict[str, Any]] = []
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % sample_step == 0:
                    sample_path = samples_dir / f"frame-{frame_index:08d}.jpg"
                    if cv2.imwrite(str(sample_path), frame):
                        sampled.append({"frame_index": frame_index, "path": str(sample_path)})
                frame_index += 1
        finally:
            capture.release()

        predictions = self.predictor.predict_batch([item["path"] for item in sampled])
        buckets = {group: [] for group in dict.fromkeys(REGION_GROUPS.values())}
        for sample, prediction in zip(sampled, predictions):
            code = str(prediction.get("code") or "")
            confidence = float(prediction.get("confidence") or 0.0)
            group = REGION_GROUPS.get(code)
            if group and confidence >= confidence_threshold:
                buckets[group].append(
                    {
                        **sample,
                        "region_code": code,
                        "region_group": group,
                        "confidence": confidence,
                    }
                )

        selected_frames: list[dict[str, Any]] = []
        source_stem = Path(source_name).stem
        for group, candidates in buckets.items():
            selected = select_keyframes(
                candidates,
                total_frames=max(total_frames, frame_index),
                fps=fps,
                max_frames=max_frames_per_group,
            )
            for rank, item in enumerate(selected, start=1):
                name = (
                    f"{source_stem}_{group}_{item['region_code']}"
                    f"_{rank}_frame{item['frame_index']}.jpg"
                )
                target = output_dir / name
                shutil.copy2(item["path"], target)
                selected_frames.append(
                    {
                        "source_file_id": video.get("file_id"),
                        "source_name": source_name,
                        "path": str(target),
                        "name": name,
                        "frame_index": item["frame_index"],
                        "timestamp_seconds": round(item["frame_index"] / fps, 3) if fps > 0 else None,
                        "region_code": item["region_code"],
                        "region_group": group,
                        "confidence": round(float(item["confidence"]), 6),
                    }
                )
        shutil.rmtree(samples_dir, ignore_errors=True)
        return {
            "file_id": video.get("file_id"),
            "source_name": source_name,
            "opened": True,
            "total_frames": max(total_frames, frame_index),
            "fps": round(fps, 3),
            "sampled_frame_count": len(sampled),
            "selected_frames": selected_frames,
        }


def select_keyframes(
    candidates: list[dict[str, Any]],
    *,
    total_frames: int,
    fps: float,
    max_frames: int,
) -> list[dict[str, Any]]:
    """Greedily combine confidence with distance from already selected frames."""

    if not candidates or max_frames < 1:
        return []
    ranked = sorted(candidates, key=lambda item: float(item["confidence"]), reverse=True)
    selected = [ranked[0]]
    selected_indices = {int(ranked[0]["frame_index"])}
    min_gap = max(1, int((fps if fps > 0 else 30.0) * 1.0))
    while len(selected) < max_frames:
        best_score = -1.0
        best: dict[str, Any] | None = None
        for candidate in ranked[1:]:
            index = int(candidate["frame_index"])
            if index in selected_indices:
                continue
            distances = [abs(index - int(item["frame_index"])) for item in selected]
            if any(distance <= min_gap for distance in distances):
                continue
            distance_score = min(distances) / max(total_frames, 1)
            score = float(candidate["confidence"]) * (1.0 + 3.0 * distance_score)
            if score > best_score:
                best_score = score
                best = candidate
        if best is None:
            break
        selected.append(best)
        selected_indices.add(int(best["frame_index"]))
    return sorted(selected, key=lambda item: int(item["frame_index"]))
