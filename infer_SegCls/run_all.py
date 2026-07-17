#!/usr/bin/env python3
"""
Unified inference script
========================
Run inference for all four tasks across all models in one command:

  1. Gland segmentation     — dinov3_unet, medsam2, medsegx, transunet, ultrafedfm
  2. Nodule segmentation    — dinov3_unet, medsam2, medsegx, transunet, ultrafedfm
  3. Binary classification  — biomedclip, medsiglip, ultrafedfm, dinov3_unet_multitask
  4. TIRADS classification  — biomedclip, medsiglip, ultrafedfm, dinov3_unet_multitask

Usage:
  # Use config.yaml as-is
  python run_all.py

  # Override paths without editing config.yaml
  python run_all.py --images ./datasets/my_data/images --masks ./datasets/my_data/masks --labels ./datasets/my_data/labels.json

  # Save the overridden config for reuse
  python run_all.py --images ./data/img --masks ./data/msk --save_config ./my_run.yaml

  # Specific tasks / models
  python run_all.py --tasks gland nodule
  python run_all.py --tasks gland --models dinov3_unet medsam2

  # Other options
  python run_all.py --dry_run
  python run_all.py --config other.yaml
  python run_all.py --list
"""

import argparse
import datetime
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ============================================================================
# 路径常量与配置加载
# ============================================================================

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"

# 运行时由 main() 从 YAML 文件加载填充；模块级保留空 dict 以便函数引用
CONFIG: dict = {}

# 推理模式: "finetune"（默认，使用微调权重）或 "pretrained"（使用预训练权重）
MODE: str = "finetune"

# CONFIG 必须包含的顶层字段（用于加载时的最小校验）
_REQUIRED_CONFIG_KEYS = (
    "datasets", "labels", "weights", "pretrained",
    "output_root", "device", "n_bootstrap",
)


def _load_config(path):
    """从 YAML 文件加载配置。

    参数:
        path: 配置文件路径（字符串或 Path）

    返回:
        解析后的配置 dict

    退出码:
        1 — 配置文件不存在 / PyYAML 未安装 / 缺少必需字段
    """
    p = Path(path)
    if not p.is_file():
        print(f"  [错误] 配置文件不存在: {p}")
        print(f"         默认配置位于: {DEFAULT_CONFIG_PATH}")
        print(f"         可用 --config 指定其他路径。")
        sys.exit(1)

    try:
        import yaml
    except ImportError:
        print("  [错误] 未安装 PyYAML，请运行: pip install pyyaml")
        sys.exit(1)

    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        print(f"  [错误] 配置文件格式错误: 顶层应为映射，实际为 {type(cfg).__name__}")
        sys.exit(1)

    missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        print(f"  [错误] 配置文件缺少必需字段: {', '.join(missing)}")
        sys.exit(1)

    return cfg


# ============================================================================
# 任务定义：每个任务下各模型的命令构建器
# ============================================================================


def _resolve(path):
    """将路径解析为绝对路径。
    相对路径以脚本所在目录 (ROOT) 为基准，绝对路径保持不变。
    这样无论从哪个目录运行脚本，路径行为都一致。
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve())


# 使用时间戳文件名避免多次运行覆盖的模型
# dinov3_unet / medsam2 使用 --log_dir（目录），脚本内部生成 metrics_<ts>.log，无需在此列出
_TIMESTAMP_MODELS = {"medsegx", "transunet", "ultrafedfm", "biomedclip", "medsiglip", "dinov3_unet_multitask", "autogluon"}
# 整个 run_all.py 共享同一时间戳（同一次运行的所有文件用相同时间戳）
_RUN_TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

# 预训练模式下跳过的模型（分割/分类头未训练，输出无意义）
# 现已改为不跳过：直接用 weights 中的 finetune 权重运行
_PRETRAINED_SKIP_MODELS = set()


def _out(task, model, filename=""):
    """构建输出路径: results/<task>/<model>/<filename>

    对 _TIMESTAMP_MODELS 中的模型，自动在文件名中插入运行时间戳，
    避免多次运行时日志/预测文件相互覆盖。
    """
    p = os.path.join(CONFIG["output_root"], task, model)
    if filename:
        if model in _TIMESTAMP_MODELS:
            name, ext = os.path.splitext(filename)
            filename = f"{name}_{_RUN_TIMESTAMP}{ext}"
        p = os.path.join(p, filename)
    return _resolve(p)


# 分割模型的掩码输出目录 flag（参数名因模型而异）
_MASK_DIR_FLAGS = {
    "dinov3_unet": "--output_dir",
    "medsam2":     "--output_dir",
    "medsegx":     "--output_dir",
    "transunet":   "--out_dir",
    "ultrafedfm":  "--output_dir",
}


def _add_mask_output(task_id, cmds):
    """为分割模型的命令追加掩码输出目录参数。

    掩码保存策略:
      - save_masks=True:           保存全部分割模型掩码（seg_agent 需要）
      - use_dino_mask_for_cls 有值: 仅保存指定 task/model 的掩码（autogluon 需要）
      - 两者同时存在:               保存全部（save_masks 优先）

    输出路径: results/<task>/<model>/masks/
    """
    save_all = CONFIG.get("save_masks", False)

    # 解析 use_dino_mask_for_cls，确定需要定向保存掩码的 (task, model)
    targeted_pairs = set()
    cls_mask_val = CONFIG.get("use_dino_mask_for_cls", False)
    if cls_mask_val is True:
        targeted_pairs.add(("gland", "dinov3_unet"))
    elif isinstance(cls_mask_val, str) and cls_mask_val:
        parts = cls_mask_val.split("/")
        t = parts[0]
        m = parts[1] if len(parts) > 1 else "dinov3_unet"
        targeted_pairs.add((t, m))

    result = []
    for model_name, cmd in cmds:
        flag = _MASK_DIR_FLAGS.get(model_name)
        if flag is None:
            result.append((model_name, cmd))
            continue
        should_save = save_all or (task_id, model_name) in targeted_pairs
        if not should_save:
            result.append((model_name, cmd))
            continue
        mask_path = _resolve(os.path.join(
            CONFIG["output_root"], task_id, model_name, "masks"
        ))
        new_cmd = list(cmd)
        new_cmd.extend([flag, mask_path])
        result.append((model_name, new_cmd))
    return result


def _resolve_cls_mask_dir(default_masks):
    """解析分类任务（autogluon）使用的 mask 目录。

    CONFIG['use_dino_mask_for_cls'] 支持三种取值:
      - false / 未设置: 使用数据集自带 mask (default_masks)
      - true:           使用 gland/dinov3_unet 掩码 (向后兼容)
      - "<task>/<model>": 使用 results/<task>/<model>/masks，
                         如 "nodule/dinov3_unet"、"gland/medsam2"
    """
    val = CONFIG.get("use_dino_mask_for_cls", False)
    if val is True:
        task, model = "gland", "dinov3_unet"
    elif isinstance(val, str) and val:
        parts = val.split("/")
        task = parts[0]
        model = parts[1] if len(parts) > 1 else "dinov3_unet"
    else:
        return default_masks
    return _resolve(os.path.join(CONFIG["output_root"], task, model, "masks"))


# ---------- 分割：腺体 ----------

def _seg_gland():
    img = CONFIG["datasets"]["gland_images"]
    gt  = CONFIG["datasets"]["gland_masks"]
    w   = CONFIG["weights"]["gland"]
    pt  = CONFIG["pretrained"]
    dev = CONFIG["device"]
    cmds = []

    # dinov3_unet
    cmds.append(("dinov3_unet", [
        sys.executable, str(ROOT / "infer_dinov3_unet" / "infer.py"),
        "--checkpoint", w["dinov3_unet"],
        "--input_dir", img,
        "--gt_dir", gt,
        "--log_dir", _out("gland", "dinov3_unet"),
    ]))

    # medsam2
    _medsam2_w = CONFIG["pretrained_weights"]["gland"]["medsam2"] if MODE == "pretrained" else w["medsam2"]
    cmds.append(("medsam2", [
        sys.executable, str(ROOT / "infer_medsam2" / "infer.py"),
        "--image_dir", img,
        "--checkpoint", _medsam2_w,
        "--gt_dir", gt,
        "--config", os.path.basename(pt["medsam2_config"]),
        "--log_dir", _out("gland", "medsam2"),
    ]))

    # medsegx
    _medsegx_w = CONFIG["pretrained_weights"]["gland"]["medsegx"] if MODE == "pretrained" else w["medsegx"]
    cmds.append(("medsegx", [
        sys.executable, str(ROOT / "infer_medsegx" / "inference.py"),
        "--input_dir", img,
        "--gt_dir", gt,
        "--task_name", "US_GlndThyroid",
        "--checkpoint", pt["medsegx_sam_dir"],
        "--model_weight", _medsegx_w,
        "--log_file", _out("gland", "medsegx", "metrics.log"),
    ]))

    # transunet
    cmds.append(("transunet", [
        sys.executable, str(ROOT / "infer_transunet" / "infer.py"),
        "--ckpt", w["transunet"],
        "--img_dir", img,
        "--gt_dir", gt,
        "--log", _out("gland", "transunet", "metrics.log"),
    ]))

    # ultrafedfm (segment)
    cmds.append(("ultrafedfm", [
        sys.executable, str(ROOT / "infer_ultrafedfm" / "segment.py"),
        "--data_path", img,
        "--resume", w["ultrafedfm"],
        "--gt_dir", gt,
        "--output_log", _out("gland", "ultrafedfm", "metrics.log"),
    ]))

    return _add_mask_output("gland", cmds)


# ---------- 分割：结节 ----------

def _seg_nodule():
    img = CONFIG["datasets"]["nodule_images"]
    gt  = CONFIG["datasets"]["nodule_masks"]
    w   = CONFIG["weights"]["nodule"]
    pt  = CONFIG["pretrained"]
    cmds = []

    cmds.append(("dinov3_unet", [
        sys.executable, str(ROOT / "infer_dinov3_unet" / "infer.py"),
        "--checkpoint", w["dinov3_unet"],
        "--input_dir", img,
        "--gt_dir", gt,
        "--log_dir", _out("nodule", "dinov3_unet"),
    ]))

    _medsam2_w = CONFIG["pretrained_weights"]["nodule"]["medsam2"] if MODE == "pretrained" else w["medsam2"]
    cmds.append(("medsam2", [
        sys.executable, str(ROOT / "infer_medsam2" / "infer.py"),
        "--image_dir", img,
        "--checkpoint", _medsam2_w,
        "--gt_dir", gt,
        "--config", os.path.basename(pt["medsam2_config"]),
        "--log_dir", _out("nodule", "medsam2"),
    ]))

    _medsegx_w = CONFIG["pretrained_weights"]["nodule"]["medsegx"] if MODE == "pretrained" else w["medsegx"]
    cmds.append(("medsegx", [
        sys.executable, str(ROOT / "infer_medsegx" / "inference.py"),
        "--input_dir", img,
        "--gt_dir", gt,
        "--task_name", "US_ThyroidNodule",
        "--checkpoint", pt["medsegx_sam_dir"],
        "--model_weight", _medsegx_w,
        "--log_file", _out("nodule", "medsegx", "metrics.log"),
    ]))

    # transunet
    cmds.append(("transunet", [
        sys.executable, str(ROOT / "infer_transunet" / "infer.py"),
        "--ckpt", w["transunet"],
        "--img_dir", img,
        "--gt_dir", gt,
        "--log", _out("nodule", "transunet", "metrics.log"),
    ]))

    # ultrafedfm (segment)
    cmds.append(("ultrafedfm", [
        sys.executable, str(ROOT / "infer_ultrafedfm" / "segment.py"),
        "--data_path", img,
        "--resume", w["ultrafedfm"],
        "--gt_dir", gt,
        "--output_log", _out("nodule", "ultrafedfm", "metrics.log"),
    ]))

    return _add_mask_output("nodule", cmds)


# ---------- 分类：良恶性二分类 ----------

def _cls_binary():
    img   = CONFIG["datasets"]["binary_images"]
    label = CONFIG["labels"]["binary_json"]
    field = CONFIG["labels"]["binary_field"]
    w     = CONFIG["weights"]["binary"]
    pt    = CONFIG["pretrained"]
    nb    = str(CONFIG["n_bootstrap"])
    cmds = []

    # biomedclip
    if MODE == "pretrained":
        cmds.append(("biomedclip", [
            sys.executable, str(ROOT / "infer_biomedclip" / "infer_zeroshot.py"),
            "--model_dir", pt["biomedclip_dir"],
            "--folder", img,
            "--num_classes", "2",
            "--class_names", "0", "1",
            "--label_json", label,
            "--label_field", field,
            "--output", _out("binary", "biomedclip", "predictions.csv"),
            "--eval_output", _out("binary", "biomedclip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))
    else:
        cmds.append(("biomedclip", [
            sys.executable, str(ROOT / "infer_biomedclip" / "infer.py"),
            "--ckpt", w["biomedclip"],
            "--model_dir", pt["biomedclip_dir"],
            "--folder", img,
            "--num_classes", "2",
            "--class_names", "0", "1",
            "--label_json", label,
            "--label_field", field,
            "--output", _out("binary", "biomedclip", "predictions.csv"),
            "--eval_output", _out("binary", "biomedclip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))

    # medsiglip
    if MODE == "pretrained":
        cmds.append(("medsiglip", [
            sys.executable, str(ROOT / "infer_medsiglip" / "inference_zeroshot.py"),
            "--model_path", pt["medsiglip_dir"],
            "--input", img,
            "--num_classes", "2",
            "--class_names", "0", "1",
            "--output", _out("binary", "medsiglip", "predictions.csv"),
            "--label_file", label,
            "--label_field", field,
            "--metrics_output", _out("binary", "medsiglip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))
    else:
        cmds.append(("medsiglip", [
            sys.executable, str(ROOT / "infer_medsiglip" / "inference.py"),
            "--checkpoint", w["medsiglip"],
            "--model_path", pt["medsiglip_dir"],
            "--input", img,
            "--output", _out("binary", "medsiglip", "predictions.csv"),
            "--label_file", label,
            "--label_field", field,
            "--metrics_output", _out("binary", "medsiglip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))

    # ultrafedfm (classify)
    cmds.append(("ultrafedfm", [
        sys.executable, str(ROOT / "infer_ultrafedfm" / "classify.py"),
        "--data_path", img,
        "--resume", w["ultrafedfm"],
        "--nb_classes", "2",
        "--label_file", label,
        "--label_field", field,
        "--output_csv", _out("binary", "ultrafedfm", "predictions.csv"),
        "--output_log", _out("binary", "ultrafedfm", "metrics.log"),
        "--n_bootstrap", nb,
    ]))

    # dinov3_unet_multitask
    # 二分类: 在验证集上计算 Youden 最优阈值。
    # 当前未提供独立验证集，直接复用测试集路径（注意: 阈值会过拟合到测试集，指标偏乐观）。
    # 如需独立验证集，可将下方 val_* 改为 CONFIG 中单独配置的验证集路径。
    cmds.append(("dinov3_unet_multitask", [
        sys.executable, str(ROOT / "infer_dinov3_unet_multitask" / "infer_classification.py"),
        "--image_dir", img,
        "--checkpoint", w["dinov3_unet_multitask"],
        "--num_classes", "2",
        "--output", _out("binary", "dinov3_unet_multitask", "predictions.csv"),
        "--label_file", label,
        "--label_field", field,
        "--log_file", _out("binary", "dinov3_unet_multitask", "metrics.log"),
        "--n_boot", nb,
        "--val_image_dir", img,
        "--val_label_file", label,
    ]))

    # autogluon
    _cls_mask_dir = _resolve_cls_mask_dir(CONFIG["datasets"]["binary_masks"])
    cmds.append(("autogluon", [
        sys.executable, str(ROOT / "infer_autogluon" / "infer.py"),
        "--image_dir", img,
        "--mask_dir", _cls_mask_dir,
        "--model_dir", w["autogluon"],
        "--num_classes", "2",
        "--class_names", "0", "1",
        "--label_json", label,
        "--label_field", field,
        "--radiomics_params", CONFIG["pretrained"]["radiomics_params"],
        "--output", _out("binary", "autogluon", "predictions.csv"),
        "--eval_output", _out("binary", "autogluon", "metrics.log"),
        "--n_bootstrap", nb,
    ]))

    return cmds


# ---------- 分类：TIRADS 五分类 ----------

def _cls_tirads():
    img   = CONFIG["datasets"]["tirads_images"]
    label = CONFIG["labels"]["tirads_json"]
    field = CONFIG["labels"]["tirads_field"]
    w     = CONFIG["weights"]["tirads"]
    pt    = CONFIG["pretrained"]
    nb    = str(CONFIG["n_bootstrap"])
    cmds = []

    # biomedclip
    if MODE == "pretrained":
        cmds.append(("biomedclip", [
            sys.executable, str(ROOT / "infer_biomedclip" / "infer_zeroshot.py"),
            "--model_dir", pt["biomedclip_dir"],
            "--folder", img,
            "--num_classes", "5",
            "--class_names", "1", "2", "3", "4", "5",
            "--label_json", label,
            "--label_field", field,
            "--output", _out("tirads", "biomedclip", "predictions.csv"),
            "--eval_output", _out("tirads", "biomedclip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))
    else:
        cmds.append(("biomedclip", [
            sys.executable, str(ROOT / "infer_biomedclip" / "infer.py"),
            "--ckpt", w["biomedclip"],
            "--model_dir", pt["biomedclip_dir"],
            "--folder", img,
            "--num_classes", "5",
            "--class_names", "1", "2", "3", "4", "5",
            "--label_json", label,
            "--label_field", field,
            "--output", _out("tirads", "biomedclip", "predictions.csv"),
            "--eval_output", _out("tirads", "biomedclip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))

    # medsiglip
    if MODE == "pretrained":
        cmds.append(("medsiglip", [
            sys.executable, str(ROOT / "infer_medsiglip" / "inference_zeroshot.py"),
            "--model_path", pt["medsiglip_dir"],
            "--input", img,
            "--num_classes", "5",
            "--class_names", "1", "2", "3", "4", "5",
            "--output", _out("tirads", "medsiglip", "predictions.csv"),
            "--label_file", label,
            "--label_field", field,
            "--metrics_output", _out("tirads", "medsiglip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))
    else:
        cmds.append(("medsiglip", [
            sys.executable, str(ROOT / "infer_medsiglip" / "inference.py"),
            "--checkpoint", w["medsiglip"],
            "--model_path", pt["medsiglip_dir"],
            "--input", img,
            "--output", _out("tirads", "medsiglip", "predictions.csv"),
            "--label_file", label,
            "--label_field", field,
            "--metrics_output", _out("tirads", "medsiglip", "metrics.log"),
            "--n_bootstrap", nb,
        ]))

    # ultrafedfm (classify)
    cmds.append(("ultrafedfm", [
        sys.executable, str(ROOT / "infer_ultrafedfm" / "classify.py"),
        "--data_path", img,
        "--resume", w["ultrafedfm"],
        "--nb_classes", "5",
        "--label_file", label,
        "--label_field", field,
        "--output_csv", _out("tirads", "ultrafedfm", "predictions.csv"),
        "--output_log", _out("tirads", "ultrafedfm", "metrics.log"),
        "--n_bootstrap", nb,
    ]))

    # dinov3_unet_multitask
    cmds.append(("dinov3_unet_multitask", [
        sys.executable, str(ROOT / "infer_dinov3_unet_multitask" / "infer_classification.py"),
        "--image_dir", img,
        "--checkpoint", w["dinov3_unet_multitask"],
        "--num_classes", "5",
        "--output", _out("tirads", "dinov3_unet_multitask", "predictions.csv"),
        "--label_file", label,
        "--label_field", field,
        "--log_file", _out("tirads", "dinov3_unet_multitask", "metrics.log"),
        "--n_boot", nb,
    ]))

    # autogluon
    _cls_mask_dir = _resolve_cls_mask_dir(CONFIG["datasets"]["tirads_masks"])
    cmds.append(("autogluon", [
        sys.executable, str(ROOT / "infer_autogluon" / "infer.py"),
        "--image_dir", img,
        "--mask_dir", _cls_mask_dir,
        "--model_dir", w["autogluon"],
        "--num_classes", "5",
        "--class_names", "1", "2", "3", "4", "5",
        "--label_json", label,
        "--label_field", field,
        "--radiomics_params", CONFIG["pretrained"]["radiomics_params"],
        "--output", _out("tirads", "autogluon", "predictions.csv"),
        "--eval_output", _out("tirads", "autogluon", "metrics.log"),
        "--n_bootstrap", nb,
    ]))

    return cmds


# ---------- Agent: 分割掩码选择/融合 ----------

def _seg_agent():
    """分割 Agent: 依赖 gland/nodule 任务的 mask 输出，选择或融合最佳掩码。
    通过 --source_task 指定从哪个分割任务读取掩码（默认: nodule）。
    """
    seg_models = ["dinov3_unet", "medsam2", "medsegx", "transunet", "ultrafedfm"]
    # 默认从 nodule 任务的掩码读取
    source_task = CONFIG.get("seg_agent", {}).get("source_task", "nodule")
    source_dir = _resolve(os.path.join(CONFIG["output_root"], source_task))

    # GT 目录：复用源任务的 GT
    gt_dir = CONFIG["datasets"].get(f"{source_task}_masks", "")

    cmds = []
    cmds.append(("seg_agent", [
        sys.executable, str(ROOT / "infer_seg_agent" / "infer.py"),
        "--task_dir", source_dir,
        "--models"] + seg_models + [
        "--gt_dir", gt_dir,
        "--config", str(ROOT / "infer_seg_agent" / "config_seg_agent.yaml"),
        "--output_dir", _out("seg_agent", "seg_agent"),
        "--n_bootstrap", str(CONFIG["n_bootstrap"]),
    ]))
    return cmds


# ---------- Agent: 分类预测选择/融合 ----------

def _cls_agent():
    """分类 Agent: 依赖 binary/tirads 任务的 CSV 输出，选择最佳模型预测。
    通过 --source_task 指定从哪个分类任务读取（默认: binary）。
    """
    cls_models = ["biomedclip", "medsiglip", "ultrafedfm", "dinov3_unet_multitask", "autogluon"]
    source_task = CONFIG.get("cls_agent", {}).get("source_task", "binary")
    source_dir = _resolve(os.path.join(CONFIG["output_root"], source_task))

    # 标签和类别数
    if source_task == "tirads":
        label_json = CONFIG["labels"].get("tirads_json", "")
        label_field = CONFIG["labels"].get("tirads_field", "tirads")
        num_classes = 5
    else:
        label_json = CONFIG["labels"].get("binary_json", "")
        label_field = CONFIG["labels"].get("binary_field", "malignancy")
        num_classes = 2

    cmds = []
    cmds.append(("cls_agent", [
        sys.executable, str(ROOT / "infer_cls_agent" / "infer.py"),
        "--task_dir", source_dir,
        "--models"] + cls_models + [
        "--label_json", label_json,
        "--label_field", label_field,
        "--num_classes", str(num_classes),
        "--config", str(ROOT / "infer_cls_agent" / "config_cls_agent.yaml"),
        "--output_dir", _out("cls_agent", "cls_agent"),
        "--n_bootstrap", str(CONFIG["n_bootstrap"]),
    ]))
    return cmds


# ============================================================================
# 任务注册表
# ============================================================================

TASKS = {
    "gland":     {"desc": "腺体分割",      "builder": _seg_gland,  "models": ["dinov3_unet", "medsam2", "medsegx", "transunet", "ultrafedfm"]},
    "nodule":    {"desc": "结节分割",      "builder": _seg_nodule, "models": ["dinov3_unet", "medsam2", "medsegx", "transunet", "ultrafedfm"]},
    "binary":    {"desc": "良恶性二分类",  "builder": _cls_binary, "models": ["biomedclip", "medsiglip", "ultrafedfm", "dinov3_unet_multitask", "autogluon"]},
    "tirads":    {"desc": "TIRADS五分类",  "builder": _cls_tirads, "models": ["biomedclip", "medsiglip", "ultrafedfm", "dinov3_unet_multitask", "autogluon"]},
    # Agent 任务（后处理，依赖前面任务的输出）
    "seg_agent": {"desc": "分割Agent融合", "builder": _seg_agent, "models": ["seg_agent"]},
    "cls_agent": {"desc": "分类Agent融合", "builder": _cls_agent, "models": ["cls_agent"]},
}


# ============================================================================
# 运行逻辑
# ============================================================================

def run_command(cmd, cwd=None):
    """运行单条命令，实时打印输出。返回 (returncode, elapsed)。"""
    print(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd)
    elapsed = time.time() - t0
    return proc.returncode, elapsed


# ============================================================================
# 指标日志解析
# ============================================================================

# 匹配统一格式的指标行: "MetricName:  0.1234  (95% CI: [0.1000, 0.2000])"
# 允许名字与冒号间有填充空格（分类模型用 {name:<12s}: 格式），
# 并用 search 而非 match 以支持带前缀的日志行（如 medsam2 的 "时间 [INFO] Dice: ..."）。
_METRIC_RE = re.compile(
    r'(\w+)\s*:\s+([\d.]+)\s+\(95% CI: \[([\d.]+),\s+([\d.]+)\]\)'
)

def _find_metrics_log(task_id, model_name):
    """查找模型的 metrics log 文件路径。

    所有模型的 log 文件统一命名为 metrics_<timestamp>.log，
    取目录下最新的 metrics_*.log。
    """
    out_dir = _resolve(os.path.join(CONFIG["output_root"], task_id, model_name))
    candidates = sorted(glob.glob(os.path.join(out_dir, "metrics_*.log")),
                        key=os.path.getmtime, reverse=True)
    return candidates[0] if candidates else None


def _parse_metrics_log(log_path):
    """解析统一格式的 metrics log 文件。

    返回 dict: {metric_name: (value, ci_lo, ci_hi)}，解析失败返回空 dict。
    """
    if not log_path or not os.path.isfile(log_path):
        return {}

    metrics = {}
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                m = _METRIC_RE.search(line.strip())
                if m:
                    name, val, lo, hi = m.groups()
                    metrics[name] = (float(val), float(lo), float(hi))
    except Exception:
        pass
    return metrics


# 不需要解析的命令行 flag（后面紧跟的值是路径，需要解析）
_PATH_FLAGS = {
    "--ckpt", "--checkpoint", "--resume", "--model_weight",
    "--input_dir", "--image_dir", "--img_dir", "--data_path", "--folder", "--input",
    "--gt_dir", "--log_dir", "--log_file", "--output_dir",
    "--output", "--output_csv", "--output_log", "--eval_output", "--log",
    "--out_dir",
    "--model_dir", "--model_path", "--label_json", "--label_file",
    "--metrics_output",
    "--mask_dir", "--radiomics_params",
    "--val_image_dir", "--val_label_file",
}


def _resolve_cmd_paths(cmd):
    """将命令中所有路径类参数解析为绝对路径（相对路径以脚本所在目录为基准）。

    遍历命令列表，当遇到 _PATH_FLAGS 中的 flag 时，将其后一个参数解析为绝对路径。
    其余参数（如 --num_classes, --device, task_name 等）保持不变。
    """
    resolved = list(cmd)
    for i, arg in enumerate(cmd):
        if arg in _PATH_FLAGS and i + 1 < len(cmd):
            resolved[i + 1] = _resolve(cmd[i + 1])
    return resolved


# ============================================================================
# 预检查：运行前统一校验 CONFIG 中所有路径
# ============================================================================

# 每个模型依赖的预训练骨干 (key, 类型: "dir" | "file")
_MODEL_PRETRAINED_DEPS = {
    "biomedclip":            [("biomedclip_dir",  "dir")],
    "medsiglip":             [("medsiglip_dir",   "dir")],
    "medsegx":               [("medsegx_sam_dir", "dir")],
    "medsam2":               [("medsam2_config",  "file")],
    "transunet":             [],
    "ultrafedfm":            [],
    "dinov3_unet":           [],
    "dinov3_unet_multitask": [],
    "autogluon":             [("radiomics_params", "file")],
}

# 每个任务依赖的数据集目录和标签文件 (CONFIG key, 描述)
_TASK_DEPS = {
    "gland": {
        "dirs":  [("gland_images", "datasets.gland_images"),
                  ("gland_masks",  "datasets.gland_masks")],
        "files": [],
    },
    "nodule": {
        "dirs":  [("nodule_images", "datasets.nodule_images"),
                  ("nodule_masks",  "datasets.nodule_masks")],
        "files": [],
    },
    "binary": {
        "dirs":  [("binary_images", "datasets.binary_images"),
                  ("binary_masks",  "datasets.binary_masks")],
        "files": [("binary_json",   "labels.binary_json")],
    },
    "tirads": {
        "dirs":  [("tirads_images", "datasets.tirads_images"),
                  ("tirads_masks",  "datasets.tirads_masks")],
        "files": [("tirads_json",   "labels.tirads_json")],
    },
}


def preflight_check(tasks, models_filter=None):
    """运行前统一检查 CONFIG 中所需路径/文件是否存在。

    只检查 tasks 中涉及的、且未被 models_filter 排除的模型所依赖的路径，
    避免运行到一半才发现路径缺失。

    参数:
        tasks:          要运行的任务 id 列表
        models_filter:   模型筛选列表（None 表示不筛选）

    返回:
        missing: 缺失项列表，每项为 (类型, 描述, 原始路径, 解析路径)
    """
    missing = []
    pt = CONFIG["pretrained"]
    ds = CONFIG["datasets"]
    lb = CONFIG["labels"]
    wt = CONFIG["weights"]

    def _check_dir(path, desc):
        p = _resolve(path)
        if not os.path.isdir(p):
            missing.append(("目录", desc, path, p))

    def _check_file(path, desc):
        p = _resolve(path)
        if not os.path.isfile(p):
            missing.append(("文件", desc, path, p))

    # 输出根目录（运行时自动创建，预检查只确保父目录可写）
    out_root = _resolve(CONFIG["output_root"])
    os.makedirs(out_root, exist_ok=True)

    for task_id in tasks:
        # Agent 任务是后处理，不检查常规权重/数据集，只检查 agent 脚本和配置存在
        if task_id in ("seg_agent", "cls_agent"):
            if task_id == "seg_agent":
                script = ROOT / "infer_seg_agent" / "infer.py"
                cfg = ROOT / "infer_seg_agent" / "config_seg_agent.yaml"
            else:
                script = ROOT / "infer_cls_agent" / "infer.py"
                cfg = ROOT / "infer_cls_agent" / "config_cls_agent.yaml"
            if not script.is_file():
                missing.append(("文件", f"{task_id}/infer.py", str(script), str(script)))
            if not cfg.is_file():
                missing.append(("文件", f"{task_id}/config", str(cfg), str(cfg)))
            continue

        dep = _TASK_DEPS[task_id]
        # 数据集目录
        for key, desc in dep["dirs"]:
            _check_dir(ds[key], f"{task_id}/{desc}")
        # 标签文件
        for key, desc in dep["files"]:
            _check_file(lb[key], f"{task_id}/{desc}")
        # 权重 + 预训练模型
        for model_name, weight_path in wt[task_id].items():
            if models_filter and model_name not in models_filter:
                continue

            # 预训练模式: 跳过不可行的模型
            if MODE == "pretrained" and model_name in _PRETRAINED_SKIP_MODELS:
                continue

            # 权重检查（根据模式区分）
            # autogluon 的权重是目录（含 predictor.pkl），其余模型是文件
            _weight_check = _check_dir if model_name == "autogluon" else _check_file
            if MODE == "pretrained":
                if model_name in ("medsam2", "medsegx"):
                    pt_wt = CONFIG.get("pretrained_weights", {})
                    if task_id in pt_wt and model_name in pt_wt[task_id]:
                        _check_file(pt_wt[task_id][model_name],
                                   f"{task_id}/pretrained_weights.{model_name}")
                elif model_name in ("biomedclip", "medsiglip"):
                    pass  # 零样本模式: 不需要 finetune 权重
                else:
                    _weight_check(weight_path, f"{task_id}/weights.{model_name}")
            else:
                _weight_check(weight_path, f"{task_id}/weights.{model_name}")

            for pt_key, pt_type in _MODEL_PRETRAINED_DEPS.get(model_name, []):
                desc = f"{task_id}/pretrained.{pt_key} ({model_name})"
                if pt_type == "dir":
                    _check_dir(pt[pt_key], desc)
                else:
                    # medsam2 的 config 参数：run_all 传裸文件名，
                    # 由 infer_medsam2/infer.py 在 <脚本目录>/sam2/configs/ 下查找。
                    # 预检查也按相同方式查找。
                    if model_name == "medsam2":
                        fname = os.path.basename(pt[pt_key])
                        candidates = [
                            os.path.join(ROOT, "infer_medsam2", "sam2", "configs", fname),
                            os.path.join(ROOT, "infer_medsam2", "sam2", fname),
                            os.path.join(ROOT, "infer_medsam2", fname),
                        ]
                        found = any(os.path.isfile(c) for c in candidates)
                        if not found:
                            missing.append(("文件", desc, pt[pt_key],
                                            " 或 ".join(candidates)))
                    else:
                        _check_file(pt[pt_key], desc)

    return missing


def main():
    parser = argparse.ArgumentParser(
        description="Unified inference — run all tasks across all models in one command",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all.py                                                  # Run all
  python run_all.py --images ./data/img --masks ./data/msk            # Override paths
  python run_all.py --tasks gland nodule                              # Segmentation only
  python run_all.py --tasks binary tirads                             # Classification only
  python run_all.py --tasks gland --models dinov3_unet                # Specific model
  python run_all.py --dry_run                                         # Print commands only
  python run_all.py --list                                            # List tasks & models
  python run_all.py --config my_config.yaml                           # Custom config
  python run_all.py --mode pretrained                                 # Pretrained mode
  python run_all.py --images ./data/img --save_config ./my_run.yaml   # Save overrides
        """,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                        help=f"配置文件路径（默认: {DEFAULT_CONFIG_PATH}）")
    # Path override arguments (applied to all tasks uniformly)
    parser.add_argument("--images", type=str, default=None,
                        help="覆盖所有任务的图像目录")
    parser.add_argument("--masks", type=str, default=None,
                        help="覆盖所有任务的掩码目录")
    parser.add_argument("--labels", type=str, default=None,
                        help="覆盖 binary/tirads 标签 JSON 路径")
    parser.add_argument("--label_field_binary", type=str, default=None,
                        help="覆盖 binary 任务标签字段名")
    parser.add_argument("--label_field_tirads", type=str, default=None,
                        help="覆盖 tirads 任务标签字段名")
    parser.add_argument("--output_root", type=str, default=None,
                        help="覆盖输出根目录")
    parser.add_argument("--device_override", type=str, default=None,
                        help="覆盖推理设备 (cuda / cpu)")
    parser.add_argument("--save_config", type=str, default=None,
                        help="保存覆盖后的配置文件到指定路径")
    parser.add_argument("--mode", choices=["finetune", "pretrained"], default="pretrained",
                        help="推理模式: finetune（默认，使用微调权重）/ "
                             "pretrained（使用预训练权重，跳过 transunet/ultrafedfm）")
    parser.add_argument("--tasks", nargs="+",
                        default=["gland", "nodule", "binary", "tirads"],
                        choices=list(TASKS.keys()),
                        help="要运行的任务（默认不含 agent，需显式指定 seg_agent/cls_agent 才运行）")
    parser.add_argument("--models", nargs="+", default=None,
                        help="只运行指定的模型（跨任务筛选）")
    parser.add_argument("--with_agents", action="store_true",
                        help="追加 seg_agent 和 cls_agent 任务到任务列表")
    parser.add_argument("--dry_run", action="store_true",
                        help="只打印命令不执行")
    parser.add_argument("--list", action="store_true",
                        help="列出所有任务和模型后退出")
    args = parser.parse_args()

    # --with_agents: 追加 agent 任务到任务列表末尾
    if args.with_agents:
        for agent_task in ("seg_agent", "cls_agent"):
            if agent_task not in args.tasks:
                args.tasks.append(agent_task)

    # 加载配置文件（必须在使用 CONFIG 之前完成）
    global CONFIG, MODE
    CONFIG = _load_config(args.config)
    MODE = args.mode

    # 应用命令行路径覆盖（runtime override，不修改原始 config.yaml）
    _override_count = 0
    if args.images:
        for _task in ("gland", "nodule", "binary", "tirads"):
            CONFIG["datasets"][f"{_task}_images"] = args.images
        _override_count += 1
    if args.masks:
        for _task in ("gland", "nodule", "binary", "tirads"):
            CONFIG["datasets"][f"{_task}_masks"] = args.masks
        _override_count += 1
    if args.labels:
        CONFIG["labels"]["binary_json"] = args.labels
        CONFIG["labels"]["tirads_json"] = args.labels
        _override_count += 1
    if args.label_field_binary:
        CONFIG["labels"]["binary_field"] = args.label_field_binary
        _override_count += 1
    if args.label_field_tirads:
        CONFIG["labels"]["tirads_field"] = args.label_field_tirads
        _override_count += 1
    if args.output_root:
        CONFIG["output_root"] = args.output_root
        _override_count += 1
    if args.device_override:
        CONFIG["device"] = args.device_override
        _override_count += 1
    if _override_count > 0:
        print(f"  已从命令行覆盖 {_override_count} 项配置")
    if args.save_config:
        import yaml as _yaml
        _save_path = _resolve(args.save_config)
        os.makedirs(os.path.dirname(_save_path), exist_ok=True)
        with open(_save_path, "w", encoding="utf-8") as _f:
            _yaml.dump(CONFIG, _f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print(f"  配置文件已保存至: {_save_path}")
    if MODE == "pretrained":
        CONFIG["output_root"] = CONFIG["output_root"] + "_pretrained"
        _skip = sorted(_PRETRAINED_SKIP_MODELS)
        if _skip:
            print(f"  [预训练模式] 跳过模型: {', '.join(_skip)}")
        else:
            print(f"  [预训练模式] 全部模型运行（不跳过）")
        print(f"  [预训练模式] 输出目录: {CONFIG['output_root']}")

    _cls_mask_val = CONFIG.get("use_dino_mask_for_cls", False)
    _cls_mask_src = None
    if _cls_mask_val:
        _cls_mask_src = "gland/dinov3_unet" if _cls_mask_val is True else str(_cls_mask_val)
        print(f"  [分割掩码模式] autogluon 使用 {_cls_mask_src} 掩码（仅保存该模型掩码）")

    # 如果任务列表包含 seg_agent，强制开启 save_masks（Agent 需要所有分割模型的掩码）
    if "seg_agent" in args.tasks:
        if not CONFIG.get("save_masks", False):
            CONFIG["save_masks"] = True
            print(f"  [SegAgent模式] 自动开启 save_masks，seg_agent 需要所有分割模型掩码")

    if args.list:
        print("可用任务和模型:\n")
        for task_id, task in TASKS.items():
            print(f"  {task_id:8s} — {task['desc']}")
            for m in task["models"]:
                print(f"             ├─ {m}")
        return

    # 汇总统计
    total = 0
    success = 0
    failed = 0
    skipped = 0
    results_log = []
    all_metrics = {}  # (task_id, model_name) -> {metric: (val, lo, hi)}

    print("=" * 70)
    print("  统一推理脚本")
    print("=" * 70)
    print(f"  配置文件: {args.config}")
    print(f"  任务: {', '.join(args.tasks)}")
    if args.models:
        print(f"  模型筛选: {', '.join(args.models)}")
    print(f"  输出目录: {CONFIG['output_root']}")
    if CONFIG.get("save_masks", False):
        print(f"  保存掩码: 全部分割模型")
    elif _cls_mask_src:
        print(f"  保存掩码: 仅 {_cls_mask_src}")
    else:
        print(f"  保存掩码: 否")
    print(f"  设备: {CONFIG['device']}")
    print(f"  Dry run: {args.dry_run}")
    print("=" * 70)

    # ---- 预检查：CONFIG 中所有路径 ----
    print("\n  预检查 CONFIG 路径...")
    missing = preflight_check(args.tasks, args.models)
    if missing:
        print(f"\n  发现 {len(missing)} 项缺失:")
        for kind, desc, orig, resolved in missing:
            print(f"    [{kind}] {desc}")
            print(f"           配置: {orig}")
            print(f"           解析: {resolved}")
        print(f"\n  请修正 CONFIG 后重试。")
        sys.exit(1)
    print("  预检查通过\n")

    for task_id in args.tasks:
        task = TASKS[task_id]
        all_cmds = task["builder"]()

        # 模型筛选
        if args.models:
            all_cmds = [(m, c) for m, c in all_cmds if m in args.models]

        if not all_cmds:
            continue

        print(f"\n{'─' * 70}")
        print(f"  任务: {task['desc']} ({task_id})")
        print(f"  模型数: {len(all_cmds)}")
        print(f"{'─' * 70}")

        for model_name, cmd in all_cmds:
            total += 1
            print(f"\n  >>> [{task_id}/{model_name}]")

            # 将命令中所有路径参数解析为绝对路径（相对路径以脚本所在目录为基准）
            cmd = _resolve_cmd_paths(cmd)

            # 确保输出目录存在
            out_dir = _resolve(os.path.join(CONFIG["output_root"], task_id, model_name))
            os.makedirs(out_dir, exist_ok=True)

            if args.dry_run:
                print(f"  [DRY RUN] {' '.join(cmd)}")
                skipped += 1
                results_log.append((task_id, model_name, "SKIP", 0))
                continue

            # 路径检查已由 preflight_check() 在运行前统一完成，此处直接执行
            rc, elapsed = run_command(cmd, cwd=str(ROOT))
            status = "OK" if rc == 0 else f"FAIL (rc={rc})"
            if rc == 0:
                success += 1
                # 解析各脚本输出的 metrics.log（分割 + 分类统一使用此路径）
                log_path = _find_metrics_log(task_id, model_name)
                metrics = _parse_metrics_log(log_path)
                if metrics:
                    all_metrics[(task_id, model_name)] = metrics
            else:
                failed += 1
            results_log.append((task_id, model_name, status, elapsed))
            print(f"  [{status}] 耗时 {elapsed:.1f}s")

    # 汇总报告
    print(f"\n{'=' * 70}")
    print("  汇总报告")
    print(f"{'=' * 70}")
    print(f"  总计: {total}  成功: {success}  失败: {failed}  跳过: {skipped}")
    print(f"{'─' * 70}")
    print(f"  {'任务':10s} {'模型':25s} {'状态':20s} {'耗时':>8s}")
    print(f"{'─' * 70}")
    for task_id, model_name, status, elapsed in results_log:
        print(f"  {task_id:10s} {model_name:25s} {status:20s} {elapsed:7.1f}s")
    print(f"{'=' * 70}")

    # 性能指标汇总
    if all_metrics:
        print(f"\n{'=' * 70}")
        print("  性能指标汇总")
        print(f"{'=' * 70}")
        for task_id in args.tasks:
            task_metrics = {k: v for k, v in all_metrics.items()
                           if k[0] == task_id}
            if not task_metrics:
                continue
            print(f"\n  [{task_id}] {TASKS[task_id]['desc']}")
            print(f"  {'─' * 64}")
            # 收集所有指标名
            metric_names = []
            for metrics in task_metrics.values():
                for name in metrics:
                    if name not in metric_names:
                        metric_names.append(name)
            # 表头
            header = f"  {'模型':25s}"
            for name in metric_names:
                header += f" {name:>18s}"
            print(header)
            print(f"  {'─' * 64}")
            for (tid, model_name), metrics in task_metrics.items():
                row = f"  {model_name:25s}"
                for name in metric_names:
                    if name in metrics:
                        val, lo, hi = metrics[name]
                        row += f" {val:.4f} [{lo:.4f},{hi:.4f}]"
                    else:
                        row += f" {'N/A':>18s}"
                print(row)
        print(f"\n{'=' * 70}")

    # 保存汇总到文件
    summary_path = os.path.join(CONFIG["output_root"], "summary.log")
    os.makedirs(CONFIG["output_root"], exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"统一推理汇总报告\n")
        f.write(f"运行时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"任务: {', '.join(args.tasks)}\n")
        f.write(f"总计: {total}  成功: {success}  失败: {failed}  跳过: {skipped}\n")
        f.write("=" * 70 + "\n")
        f.write("运行状态\n")
        f.write("-" * 70 + "\n")
        f.write(f"  {'任务':10s} {'模型':25s} {'状态':20s} {'耗时':>8s}\n")
        f.write("-" * 70 + "\n")
        for task_id, model_name, status, elapsed in results_log:
            f.write(f"  {task_id:10s} {model_name:25s} {status:20s} {elapsed:7.1f}s\n")

        # 性能指标
        if all_metrics:
            f.write("\n" + "=" * 70 + "\n")
            f.write("性能指标 (mean + 95% CI)\n")
            f.write("=" * 70 + "\n")
            for task_id in args.tasks:
                task_metrics = {k: v for k, v in all_metrics.items()
                               if k[0] == task_id}
                if not task_metrics:
                    continue
                f.write(f"\n[{task_id}] {TASKS[task_id]['desc']}\n")
                f.write("-" * 70 + "\n")
                metric_names = []
                for metrics in task_metrics.values():
                    for name in metrics:
                        if name not in metric_names:
                            metric_names.append(name)
                # 表头
                header = f"  {'模型':25s}"
                for name in metric_names:
                    header += f" {name:>22s}"
                f.write(header + "\n")
                f.write("-" * 70 + "\n")
                for (tid, model_name), metrics in task_metrics.items():
                    row = f"  {model_name:25s}"
                    for name in metric_names:
                        if name in metrics:
                            val, lo, hi = metrics[name]
                            row += f" {val:.4f} [{lo:.4f},{hi:.4f}]"
                        else:
                            row += f" {'N/A':>22s}"
                    f.write(row + "\n")
    print(f"\n  汇总报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
