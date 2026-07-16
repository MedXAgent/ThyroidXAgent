"""Path mapping for migrated TAge tool weights and helper code."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from thyrgagent.config import Settings


@dataclass(frozen=True)
class TAgeToolConfig:
    """Attribute-style config compatible with the legacy TAge tool wrappers."""

    ROI_TOOL_DIR: str
    ROI_MODEL_CHECKPOINT: str
    REGION_AUTOGLUON_PATH: str
    SEGMENTATION_MODEL_DIR: str
    SEGMENTATION_CHECKPOINT: str
    CDFI_TOOL_DIR: str
    CDFI_PROTOTYPES: str
    SPACING_TOOL_DIR: str
    SPACING_MODEL_CHECKPOINT: str
    TIRADS_CLASSIFIER_BASE_DIR: str
    NODULE_FUSION_DIR: str
    GLAND_CAPTION_MODEL_PATH: str
    GLAND_CAPTION_ANN_PATH: str
    GLAND_CAPTION_TECHNICAL_WORD: str
    NODULE_EXISTS_DIR: str
    NODULE_EXISTS_CHECKPOINT: str
    NKL_DIR: str
    NKL_CHECKPOINT: str
    GLAND_SEG_MODEL_DIR: str
    GLAND_SEG_CHECKPOINT: str
    TEMP_DIR: str
    TEMPLATE_RETRIEVAL_SCRIPT_PATH: str
    TEMPLATE_RETRIEVAL_TEMPLATE_BANK_PATH: str
    TEMPLATE_RETRIEVAL_NODULE_BANK_PATH: str
    TEMPLATE_RETRIEVAL_IMPRESSION_BANK_PATH: str
    TEMPLATE_RETRIEVAL_IMPRESSION_CLAUSE_BANK_PATH: str
    DEVICE: str = "cuda"
    NODULE_FUSION_TOLERANCE: float = 0.10
    NODULE_FUSION_MIN_AREA: int = 50
    NKL_BACKBONE: str = "resnet34"
    NKL_IMG_SIZE: int = 224
    LLM_MODEL_NAME: str = ""
    MAX_NEW_TOKENS: int = 2000
    TEMPERATURE: float = 0.6
    TOP_P: float = 0.6
    REPORT_GENERATION_METHOD: str = "template_retrieval"
    TEMPLATE_RETRIEVAL_USE_TEMPLATE_IMPRESSION: bool = True

    REQUIRED_PATH_KEYS = (
        "ROI_TOOL_DIR",
        "ROI_MODEL_CHECKPOINT",
        "REGION_AUTOGLUON_PATH",
        "SEGMENTATION_MODEL_DIR",
        "SEGMENTATION_CHECKPOINT",
        "SPACING_TOOL_DIR",
        "SPACING_MODEL_CHECKPOINT",
        "TIRADS_CLASSIFIER_BASE_DIR",
        "NODULE_FUSION_DIR",
        "GLAND_CAPTION_MODEL_PATH",
        "GLAND_CAPTION_ANN_PATH",
        "GLAND_CAPTION_TECHNICAL_WORD",
        "NODULE_EXISTS_DIR",
        "NODULE_EXISTS_CHECKPOINT",
        "NKL_DIR",
        "NKL_CHECKPOINT",
        "GLAND_SEG_MODEL_DIR",
        "GLAND_SEG_CHECKPOINT",
        "TEMPLATE_RETRIEVAL_SCRIPT_PATH",
        "TEMPLATE_RETRIEVAL_TEMPLATE_BANK_PATH",
        "TEMPLATE_RETRIEVAL_NODULE_BANK_PATH",
        "TEMPLATE_RETRIEVAL_IMPRESSION_CLAUSE_BANK_PATH",
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def missing_required_paths(self) -> dict[str, str]:
        return {
            key: value
            for key in self.REQUIRED_PATH_KEYS
            if (value := str(getattr(self, key, ""))) and not Path(value).exists()
        }


def build_tage_tool_config(settings: Settings) -> TAgeToolConfig:
    """Build legacy TAge path config from a single migrated model root."""

    config = _build_tage_tool_config_from_model_root(settings)
    json_path = _select_agent_config_json(settings)
    if json_path is None:
        return config
    if not json_path.exists():
        raise FileNotFoundError(f"TAge agent config JSON not found: {json_path}")
    return _load_agent_config_json(json_path, config)


def _build_tage_tool_config_from_model_root(settings: Settings) -> TAgeToolConfig:
    root = settings.model_root or _default_migration_root()
    roi_root = root / "roi"
    region_root = root / "region_classifier"
    segment_root = root / "nodule_segment"
    cdfi_root = root / "cdfi"
    spacing_root = root / "spacing"
    tirads_root = root / "tirads_classifier"
    fusion_root = root / "nodule_fusion"
    gland_caption_root = root / "gland_caption"
    nodule_exists_root = root / "nodule_exists"
    nkl_root = root / "nkl_detector"
    gland_measure_root = root / "gland_measure"
    template_root = root / "template_retrieval"
    artifact_dir = settings.artifact_dir or (settings.data_dir / "artifacts")

    return TAgeToolConfig(
        ROI_TOOL_DIR=str(roi_root),
        ROI_MODEL_CHECKPOINT=str(roi_root / "outputs" / "best_dice_model.pth"),
        REGION_AUTOGLUON_PATH=str(
            region_root / "autogluon_runs" / "[gl0.6981]region_best_quality"
        ),
        SEGMENTATION_MODEL_DIR=str(segment_root),
        SEGMENTATION_CHECKPOINT=str(
            segment_root / "dino_unet_Dilation_train_multitask_dataset4_epoch_50.pth"
        ),
        CDFI_TOOL_DIR=str(cdfi_root),
        CDFI_PROTOTYPES=str(cdfi_root / "output" / "prototypes.json"),
        SPACING_TOOL_DIR=str(spacing_root),
        SPACING_MODEL_CHECKPOINT=str(spacing_root / "output_merged" / "best_model.pth"),
        TIRADS_CLASSIFIER_BASE_DIR=str(tirads_root / "autogluon_runs"),
        NODULE_FUSION_DIR=str(fusion_root),
        GLAND_CAPTION_MODEL_PATH=str(gland_caption_root / "models" / "model_best.pth"),
        GLAND_CAPTION_ANN_PATH=str(gland_caption_root / "gland_caption_kmve.json"),
        GLAND_CAPTION_TECHNICAL_WORD=str(gland_caption_root / "key_technical_words.txt"),
        NODULE_EXISTS_DIR=str(nodule_exists_root),
        NODULE_EXISTS_CHECKPOINT=str(
            nodule_exists_root
            / "NoduleExistenceClassifier"
            / "checkpoints"
            / "resnet50_latest_best.pth"
        ),
        NKL_DIR=str(nkl_root / "thyroid_nkl"),
        NKL_CHECKPOINT=str(nkl_root / "outputs" / "resnet34_20251229_152335" / "best_model.pth"),
        GLAND_SEG_MODEL_DIR=str(gland_measure_root / "GlandSeg" / "preprocess" / "code"),
        GLAND_SEG_CHECKPOINT=str(
            gland_measure_root
            / "GlandSeg"
            / "preprocess"
            / "code"
            / "checkpoints"
            / "gland_seg"
            / "best_model.pth"
        ),
        TEMP_DIR=str(artifact_dir / "tage"),
        TEMPLATE_RETRIEVAL_SCRIPT_PATH=str(template_root / "step8_generate_report_v6.py"),
        TEMPLATE_RETRIEVAL_TEMPLATE_BANK_PATH=str(template_root / "template_bank_v5.json"),
        TEMPLATE_RETRIEVAL_NODULE_BANK_PATH=str(template_root / "nodule_template_bank_v8.json"),
        TEMPLATE_RETRIEVAL_IMPRESSION_BANK_PATH="",
        TEMPLATE_RETRIEVAL_IMPRESSION_CLAUSE_BANK_PATH=str(template_root / "impression_clause_bank.json"),
        DEVICE=settings.device,
    )


def _select_agent_config_json(settings: Settings) -> Path | None:
    if settings.tage_config_json:
        return settings.tage_config_json
    if settings.model_root is None:
        path = _project_root() / "agent_config.json"
        if path.exists():
            return path
    return None


def _load_agent_config_json(path: Path, base_config: TAgeToolConfig) -> TAgeToolConfig:
    with path.open("r", encoding="utf-8-sig") as f:
        loaded = json.load(f)
    values = base_config.to_dict()
    fields = set(TAgeToolConfig.__dataclass_fields__)
    values.update({key: value for key, value in loaded.items() if key in fields})
    return TAgeToolConfig(**values)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_migration_root() -> Path:
    return _project_root() / "model_weights"
