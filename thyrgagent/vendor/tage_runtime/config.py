"""
Configuration of the TAge runtime: tool and model paths (ToolConfig), image information (ImageInfo),
execution plans (ExecutionPlan) and region codes.
"""
import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_MODEL_ROOT = Path(os.getenv("THYRG_MODEL_ROOT", str(_PROJECT_ROOT / "model_weights"))).expanduser()


@dataclass
class ToolConfig:
    """工具路径配置"""
    # ROI 提取工具配置
    ROI_TOOL_DIR: str = str(_MODEL_ROOT / "roi")
    ROI_MODEL_CHECKPOINT: str = str(_MODEL_ROOT / "roi" / "outputs" / "best_dice_model.pth")

    # 区域分类工具配置 (AutoGluon MultiModalPredictor)
    REGION_AUTOGLUON_PATH: str = str(
        _MODEL_ROOT / "region_classifier" / "autogluon_runs" / "[gl0.6981]region_best_quality"
    )

    # 分割+分类多任务模型配置 (ThyroidSegment3)
    SEGMENTATION_MODEL_DIR: str = str(_MODEL_ROOT / "nodule_segment")
    SEGMENTATION_CHECKPOINT: str = str(
        _MODEL_ROOT / "nodule_segment" / "dino_unet_Dilation_train_multitask_dataset4_epoch_50.pth"
    )

    # CDFI工具配置
    CDFI_TOOL_DIR: str = str(_MODEL_ROOT / "cdfi")
    CDFI_PROTOTYPES: str = str(_MODEL_ROOT / "cdfi" / "output" / "prototypes.json")

    # Spacing预测工具配置
    SPACING_TOOL_DIR: str = str(_MODEL_ROOT / "spacing")
    SPACING_MODEL_CHECKPOINT: str = str(_MODEL_ROOT / "spacing" / "output_merged" / "best_model.pth")

    # TIRADS分类器配置 (AutoGluon多模态模型)
    # 包含5个任务: COMPOSITION, ECHOGENICITY, ECHOGENIC_FOCI, MARGIN, SHAPE
    TIRADS_CLASSIFIER_BASE_DIR: str = str(_MODEL_ROOT / "tirads_classifier" / "autogluon_runs")

    # 结节融合工具配置
    NODULE_FUSION_DIR: str = str(_MODEL_ROOT / "nodule_fusion")
    NODULE_FUSION_TOLERANCE: float = 0.10
    NODULE_FUSION_MIN_AREA: int = 50

    # KMVE腺体描述模型配置
    GLAND_CAPTION_MODEL_PATH: str = str(_MODEL_ROOT / "gland_caption" / "models" / "model_best.pth")
    GLAND_CAPTION_ANN_PATH: str = str(_MODEL_ROOT / "gland_caption" / "gland_caption_kmve.json")
    GLAND_CAPTION_TECHNICAL_WORD: str = str(_MODEL_ROOT / "gland_caption" / "key_technical_words.txt")

    # 结节存在性分类配置 (预处理用)
    NODULE_EXISTS_DIR: str = str(_MODEL_ROOT / "nodule_exists")
    NODULE_EXISTS_CHECKPOINT: str = str(
        _MODEL_ROOT
        / "nodule_exists"
        / "NoduleExistenceClassifier"
        / "checkpoints"
        / "resnet50_latest_best.pth"
    )

    # 颈部淋巴结检测配置
    NKL_DIR: str = str(_MODEL_ROOT / "nkl_detector" / "thyroid_nkl")
    NKL_CHECKPOINT: str = str(
        _MODEL_ROOT / "nkl_detector" / "outputs" / "resnet34_20251229_152335" / "best_model.pth"
    )
    NKL_BACKBONE: str = "resnet34"
    NKL_IMG_SIZE: int = 224

    # 腺体分割测量模型配置
    GLAND_SEG_MODEL_DIR: str = str(
        _MODEL_ROOT / "gland_measure" / "GlandSeg" / "preprocess" / "code"
    )
    GLAND_SEG_CHECKPOINT: str = str(
        _MODEL_ROOT
        / "gland_measure"
        / "GlandSeg"
        / "preprocess"
        / "code"
        / "checkpoints"
        / "gland_seg"
        / "best_model.pth"
    )

    # 临时文件目录

    TEMP_DIR: str = "./temp_agent_results"

    # GPT-OSS-20B模型 (官方版本)
    LLM_MODEL_NAME: str = "openai/gpt-oss-20b"

    # Report generation backend: auto | llm | template | template_retrieval
    REPORT_GENERATION_METHOD: str = "auto"
    TEMPLATE_RETRIEVAL_SCRIPT_PATH: str = ""
    TEMPLATE_RETRIEVAL_TEMPLATE_BANK_PATH: str = ""
    TEMPLATE_RETRIEVAL_NODULE_BANK_PATH: str = ""
    TEMPLATE_RETRIEVAL_IMPRESSION_BANK_PATH: str = ""
    TEMPLATE_RETRIEVAL_IMPRESSION_CLAUSE_BANK_PATH: str = ""
    TEMPLATE_RETRIEVAL_USE_TEMPLATE_IMPRESSION: bool = True

    # 生成参数
    MAX_NEW_TOKENS: int = 1500
    TEMPERATURE: float = 0.6
    TOP_P: float = 0.6

    @classmethod
    def from_json(cls, filepath: str) -> 'ToolConfig':
        """从JSON文件加载配置"""
        if not os.path.exists(filepath):
            print(f"配置文件不存在:{filepath}, 使用默认配置")
            return cls()

        with open(filepath, 'r', encoding='utf-8-sig') as f:
            config_dict = json.load(f)

        print(f"配置已从 {filepath} 加载")
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__annotations__})


@dataclass
class ImageInfo:
    """单张图像的结构化信息"""
    image_id: str
    path: str                    # ROI处理后的图像路径
    original_path: str           # 原始图像路径
    region: str                  # 区域代码: LL, LR, ML, MR, M, NK
    modal: str                   # 模态: original, cdfi
    has_nodule: Optional[bool] = None  # 是否包含结节(预留)

    def to_dict(self) -> dict:
        return {
            'image_id': self.image_id,
            'path': self.path,
            'original_path': self.original_path,
            'region': self.region,
            'modal': self.modal,
            'has_nodule': self.has_nodule
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'ImageInfo':
        return cls(**data)

    def __repr__(self):
        return f"ImageInfo({self.image_id}: {self.region}/{self.modal})"


@dataclass
class ExecutionPlan:
    """执行计划"""
    stages: list = field(default_factory=list)

    def add_stage(self, stage_name: str, tasks: list):
        """Add one execution stage."""
        stage_id = len(self.stages) + 1
        self.stages.append({
            'stage_id': stage_id,
            'stage_name': stage_name,
            'tasks': tasks
        })

    def to_dict(self) -> dict:
        return {'stages': self.stages}

    @classmethod
    def from_dict(cls, data: dict) -> 'ExecutionPlan':
        plan = cls()
        plan.stages = data.get('stages', [])
        return plan

    def __repr__(self):
        return f"ExecutionPlan({len(self.stages)} stages)"


# Region metadata mapping
REGION_CONFIG = {
    'LL': {'lobe': 'left', 'view': 'lateral-inferior', 'desc': 'lateral-section-left-lobe'},
    'LR': {'lobe': 'right', 'view': 'lateral-inferior', 'desc': 'lateral-section-right-lobe'},
    'ML': {'lobe': 'left', 'view': 'transverse', 'desc': 'transverse-left-lobe'},
    'MR': {'lobe': 'right', 'view': 'transverse', 'desc': 'transverse-right-lobe'},
    'M': {'lobe': 'bilateral', 'view': 'transverse', 'desc': 'bilateral-glands-or-isthmus-transverse'},
    'NK': {'lobe': 'neck', 'view': 'cervical', 'desc': 'cervical-region'},
}


def get_region_description(code: str) -> str:
    """Get human-readable region description by region code."""
    return REGION_CONFIG.get(code, {}).get('desc', 'unknown-region')


def get_region_lobe(code: str) -> str:
    """Get lobe identifier by region code."""
    return REGION_CONFIG.get(code, {}).get('lobe', 'unknown')
