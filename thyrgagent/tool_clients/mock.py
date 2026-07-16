"""Deterministic mock diagnostic tools for local development."""

from __future__ import annotations

from typing import Any
from pathlib import Path

from PIL import Image

from .base import ToolClient
from thyrgagent.state import ThyRGAgentState


class MockToolClient(ToolClient):
    """Return stable, small outputs without loading model weights."""

    def preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        images = state.get("input_images") or ["/mock/case/image_000.png", "/mock/case/image_001.png"]
        regions = ["LL", "MR", "NK"]
        infos: dict[str, Any] = {}
        for index, path in enumerate(images):
            image_id = f"image_{index:03d}"
            infos[image_id] = {
                "image_id": image_id,
                "path": path,
                "original_path": path,
                "region": regions[index % len(regions)],
                "modal": "original",
                "has_nodule": index == 0,
            }
        return infos

    def extract_video_keyframes(
        self,
        *,
        videos: list[dict[str, Any]],
        output_dir: str,
        sample_step: int,
        confidence_threshold: float,
        max_frames_per_group: int,
    ) -> dict[str, Any]:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        selected = []
        for video_index, video in enumerate(videos):
            source_name = str(video.get("name") or f"video-{video_index + 1}.mp4")
            for rank, region in enumerate(["LL", "MR"][:max_frames_per_group], start=1):
                name = f"{Path(source_name).stem}_{region}_{rank}_frame{rank * sample_step}.jpg"
                path = root / name
                Image.new("RGB", (160, 120), color=(36 + rank * 20, 46, 58)).save(path, format="JPEG")
                selected.append(
                    {
                        "source_file_id": video.get("file_id"),
                        "source_name": source_name,
                        "path": str(path),
                        "name": name,
                        "frame_index": rank * sample_step,
                        "timestamp_seconds": float(rank),
                        "region_code": region,
                        "region_group": "Left_Lobe_Lat" if region == "LL" else "Right_Lobe_Med",
                        "confidence": 0.9 - rank * 0.02,
                    }
                )
        return {
            "success": bool(selected),
            "videos": [],
            "selected_frames": selected,
            "summary": {
                "video_count": len(videos),
                "processed_video_count": len(videos),
                "sampled_frame_count": len(selected),
                "selected_frame_count": len(selected),
                "regions": sorted({item["region_code"] for item in selected}),
            },
        }

    def analyze_nodules(
        self,
        *,
        image_infos: dict[str, Any],
        image_ids: list[str],
    ) -> dict[str, Any]:
        analyses = []
        for image_id in image_ids:
            info = image_infos.get(image_id) or {}
            analyses.append(
                {
                    "image_id": image_id,
                    "region": info.get("region"),
                    "modal": info.get("modal"),
                    "nodule_detected": True,
                    "nodule_area_pixels": 1840,
                    "diagnosis_label": "benign",
                    "diagnosis_confidence": 0.91,
                    "probability_malignant": 0.09,
                    "tirads_level": 3,
                    "tirads_confidence": 0.84,
                    "size_mm": {"width": 12.4, "height": 8.1},
                    "features": {
                        "composition": {"class_name": "Mixed", "class_name_cn": "混合性", "confidence": 0.88},
                        "echogenicity": {"class_name": "Isoechoic", "class_name_cn": "等回声", "confidence": 0.82},
                        "echogenic_foci": {"class_name": "None", "class_name_cn": "无强回声灶", "confidence": 0.94},
                        "margin": {"class_name": "Smooth", "class_name_cn": "边缘光滑", "confidence": 0.86},
                        "shape": {"class_name": "Wider-than-tall", "class_name_cn": "横向生长", "confidence": 0.9},
                    },
                }
            )
        return {
            "success": bool(analyses),
            "analyses": analyses,
            "summary": {
                "requested_count": len(image_ids),
                "analyzed_count": len(analyses),
                "detected_count": len(analyses),
                "classified_count": len(analyses),
            },
        }

    def gland_caption(self, state: ThyRGAgentState, image_ids: list[str] | None = None) -> dict[str, Any]:
        return {
            "success": True,
            "caption": "甲状腺形态大小正常，腺实质回声欠均匀。",
            "image_ids": image_ids or list((state.get("image_infos") or {}).keys())[:2],
        }

    def nodule_segment(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "success": True,
                "image_id": image_id,
                "nodule_detected": index == 0,
                "mask_path": f"/mock/masks/{image_id}.png" if index == 0 else None,
                "diagnosis_label": "benign" if index == 0 else "none",
                "tirads": 3 if index == 0 else None,
            }
            for index, image_id in enumerate(image_ids)
        ]

    def spacing_predict(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "success": True,
                "image_id": image_id,
                "horizontal_spacing": 0.12,
                "vertical_spacing": 0.12,
            }
            for image_id in image_ids
        ]

    def tirads_classifier(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "success": True,
                "image_id": image_id,
                "classifications": {
                    "composition": {"class_name": "solid"},
                    "echogenicity": {"class_name": "hypoechoic"},
                    "margin": {"class_name": "smooth"},
                    "shape": {"class_name": "wider_than_tall"},
                    "echogenic_foci": {"class_name": "none"},
                },
            }
            for image_id in image_ids
        ]

    def nodule_fusion(self, state: ThyRGAgentState) -> dict[str, Any]:
        return {
            "success": True,
            "total_nodule_instances": 1,
            "fused_nodules": [
                {
                    "nodule_id": "mock-left-1",
                    "region": "left",
                    "size": {"horizontal_mm": 8.4, "vertical_mm": 5.2},
                    "tirads": 3,
                    "images_map": {"image_000": {"source": "mock"}},
                }
            ],
        }

    def gland_measure(self, state: ThyRGAgentState, image_ids: list[str]) -> dict[str, Any]:
        return {
            "success": True,
            "measurement_text": "甲状腺左叶大小约47×15×17mm，右叶大小约49×16×17mm。",
            "image_ids": image_ids,
        }

    def nkl_detector(self, state: ThyRGAgentState, image_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "success": True,
                "image_id": image_id,
                "has_lymph_node": False,
                "confidence": 0.91,
            }
            for image_id in image_ids
        ]
