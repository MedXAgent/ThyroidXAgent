# Thyroid Inference Toolkit

A unified inference toolkit for thyroid ultrasound image analysis, supporting both **segmentation** and **classification** tasks across multiple deep learning models.

## Table of Contents

- [Overview](#overview)
- [Directory Structure](#directory-structure)
- [Tasks and Models](#tasks-and-models)
- [Download from HuggingFace and Run](#download-from-huggingface-and-run)
- [Download from ModelScope and Run](#download-from-modelscope-and-run)
- [Environment Setup](#environment-setup)
- [Quick Start](#quick-start)
- [ROI Preprocessing](#roi-preprocessing-batch_roi_extractorpy)
- [Dataset Guide](#dataset-guide)
- [Unified Metrics](#unified-metrics)

---

## Overview

This project consolidates inference code for 8 models used in automatic thyroid ultrasound image analysis.

The main entry point is `run_all.py`, which runs all four tasks across all models and aggregates performance metrics. Paths in `config.yaml` can be overridden directly from the command line without editing the file. For raw data, `my_ThyroidROI/` provides batch ROI extraction before inference. |

All inference subdirectories share two unified metric modules located in the project root:

| Module | Purpose |
|---|---|
| `seg_metrics.py` | Segmentation metrics: Dice / HD95 / ECE + Bootstrap CI95 |
| `cls_metrics.py` | Classification metrics: AUROC / AUPRC / Accuracy / Precision / Recall / F1 + Bootstrap CI95 |

---

## Directory Structure

```
infer_SegCls/
├── config.yaml                       # Unified configuration (dataset paths, weights, pretrained models)
├── run_all.py                        # Unified inference script (with CLI path overrides)
├── seg_metrics.py                    # Shared segmentation metrics (used by 5 segmentation models)
├── cls_metrics.py                    # Shared classification metrics (used by 4 classification models)
├── README.md                         # This file
│
├── checkpoints/                      # Model weights directory (user-provided)
│
├── datasets/                         # Test datasets (user-provided)
│
├── my_ThyroidROI/                    # ROI extraction tool (batch preprocessing)
├── infer_autogluon/                  # AutoGluon radiomics + image classification inference
├── infer_biomedclip/                 # BiomedCLIP classification inference
├── infer_dinov3_unet/                # DINOv3-UNet segmentation inference
├── infer_dinov3_unet_multitask/      # DINOv3-UNet multi-task classification inference
├── infer_medsam2/                    # MedSAM2 segmentation inference
├── infer_medsegx/                    # MedSegX segmentation inference
├── infer_medsiglip/                  # MedSigLIP classification inference
├── infer_transunet/                  # TransUNet segmentation inference
├── infer_ultrafedfm/                 # UltraFedFM segmentation + classification inference
├── infer_seg_agent/                  # Segmentation Agent (multi-model mask selection/fusion)
├── infer_cls_agent/                  # Classification Agent (multi-model prediction selection/fusion)
├── infer_explain/                    # Explainability analysis (SHAP classification + GradCAM segmentation)
│
└── results/                          # Inference results (masks, prediction CSVs, metric logs, summary reports)
```

---

## Tasks and Models

### Segmentation Models (Gland / Nodule)

| Model | Backbone | Entry Script | Highlights |
|---|---|---|---|
| **DINOv3-UNet** | DINOv3 ViT-S | `infer_dinov3_unet/infer.py` | UNet + DINOv3 pretrained encoder |
| **MedSAM2** | SAM2 Hiera | `infer_medsam2/infer.py` | SAM2-based 2D segmentation with full-image box prompt |
| **MedSegX** | SAM ViT-B | `infer_medsegx/inference.py` | SAM-based medical segmentation, supports GT box / full box |
| **TransUNet** | R50-ViT-B_16 | `infer_transunet/infer.py` | CNN + Transformer hybrid architecture |
| **UltraFedFM** | MAE ViT-B | `infer_ultrafedfm/segment.py` | Federated pretraining + UNet decoder |

### Classification Models (Binary Malignancy / TIRADS 5-Class)

| Model | Backbone | Entry Script | Highlights |
|---|---|---|---|
| **BiomedCLIP** | BiomedCLIP ViT | `infer_biomedclip/infer.py` | CLIP vision encoder + classification head |
| **MedSigLIP** | MedSigLIP-448 | `infer_medsiglip/inference.py` | SigLIP vision encoder + classification head |
| **DINOv3-UNet (multi-task)** | DINOv3 ViT-S | `infer_dinov3_unet_multitask/infer_classification.py` | Multi-task classification head from segmentation model |
| **UltraFedFM** | ViT-B | `infer_ultrafedfm/classify.py` | Federated pretrained ViT classifier |

### Agent Models (Multi-Model Selection/Fusion)

| Agent | Task | Entry Script | Highlights |
|---|---|---|---|
| **SegAgent** | Segmentation mask selection/fusion | `infer_seg_agent/infer.py` | LLM-based best mask selection or weighted fusion |
| **ClsAgent** | Classification prediction selection/fusion | `infer_cls_agent/infer.py` | LLM-based best prediction selection or soft voting |

> Agents use `local_gpt_oss` (local GPT-OSS model) by default without external API calls. Cloud LLMs (e.g., Qwen via Alibaba Bailian) can be configured. Agent tasks are post-processing steps; the corresponding base tasks (e.g., `nodule` / `binary`) must run first.

---

## Download from HuggingFace and Run

This project is available on HuggingFace (includes all code and weights, ~14.7 GB, excluding `datasets/`).

```bash
# 1. Install and log in to HuggingFace CLI
pip install -U huggingface_hub
hf auth login

# 2. Download the project
hf download USERNAME/my_Thyroid_infer --repo-type model --local-dir ./my_Thyroid_infer
cd my_Thyroid_infer

# 3. Set up the environment (see "Environment Setup" below)
#    Option A: Online install (requires internet, pulls from PyPI)
conda create -n thyroid_infer python=3.11 -y && conda activate thyroid_infer
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r unified_requirements.txt
#
#    Option B: Offline install (uses wheels/ in repo, no internet needed)
conda create -n thyroid_infer python=3.11 -y && conda activate thyroid_infer
pip install --no-index --find-links=./wheels/ torch==2.4.1 torchvision==0.19.1
pip install --no-index --find-links=./wheels/ -r unified_requirements.txt
#
#    Option C: conda-pack offline environment (extract and use, no package installation)
mkdir -p ~/envs/thyroid_infer
tar -xzf thyroid_infer_env.tar.gz -C ~/envs/thyroid_infer
source ~/envs/thyroid_infer/bin/activate && conda-unpack

# 4. Prepare datasets (see "Dataset Guide", place data in datasets/ accordingly)

# 5. Run inference
python run_all.py          # Unified inference (requires datasets and weights ready)
```

> If access is slow from certain regions, set a mirror: `export HF_ENDPOINT=https://hf-mirror.com`

---

## Download from ModelScope and Run

This project is also available on ModelScope (syncs with HuggingFace).

```bash
# 1. Install ModelScope CLI
pip install modelscope

# 2. Download the project
ms download USERNAME/my_Thyroid_infer --local_dir ./my_Thyroid_infer
cd my_Thyroid_infer

# 3. Set up the environment (see "Environment Setup" below)
#    Option A: Online install (requires internet, pulls from PyPI)
conda create -n thyroid_infer python=3.11 -y && conda activate thyroid_infer
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r unified_requirements.txt
#
#    Option B: Offline install (uses wheels/ in repo, no internet needed)
conda create -n thyroid_infer python=3.11 -y && conda activate thyroid_infer
pip install --no-index --find-links=./wheels/ torch==2.4.1 torchvision==0.19.1
pip install --no-index --find-links=./wheels/ -r unified_requirements.txt
#
#    Option C: conda-pack offline environment (extract and use, no package installation)
mkdir -p ~/envs/thyroid_infer
tar -xzf thyroid_infer_env.tar.gz -C ~/envs/thyroid_infer
source ~/envs/thyroid_infer/bin/activate && conda-unpack

# 4. Prepare datasets (see "Dataset Guide", place data in datasets/ accordingly)

# 5. Run inference
python run_all.py          # Unified inference (requires datasets and weights ready)
```

> ModelScope is a China-based platform with typically faster download speeds domestically; no mirror setup needed.

---

## Environment Setup

### Prerequisites

- Python 3.11
- CUDA 11.8
- PyTorch 2.4.1

### Option 1: Online Install (requires internet)

```bash
# 1. Create conda environment
conda create -n thyroid_infer python=3.11 -y
conda activate thyroid_infer

# 2. Install PyTorch (CUDA 11.8)
pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu118

# 3. Install remaining dependencies
pip install -r unified_requirements.txt
```

### Option 2: Offline Install (using wheels/, no internet)

The `wheels/` directory in the repository contains precompiled wheel files for all dependencies (Linux x86_64 + Python 3.11 + CUDA 11.8). Ideal for offline or reproducibility-critical environments.

```bash
# 1. Create conda environment
conda create -n thyroid_infer python=3.11 -y
conda activate thyroid_infer

# 2. Offline PyTorch install (--no-index disables PyPI access, only uses wheels/)
pip install --no-index --find-links=./wheels/ \
    torch==2.4.1 torchvision==0.19.1

# 3. Offline install of remaining dependencies
pip install --no-index --find-links=./wheels/ \
    -r unified_requirements.txt
```

> **Note**: Wheels in `wheels/` are platform-specific and only valid for **Linux x86_64 + Python 3.11**. Use online installation for other platforms.

### Option 3: conda-pack Offline Environment (extract and use, no package installation)

The `thyroid_infer_env.tar.gz` file is a complete conda environment packaged with `conda-pack` (includes Python interpreter + all dependencies, ~3.4 GB). Extract it and activate directly — no `pip install` required.

```bash
# 1. Extract the environment (any directory, no conda prerequisite)
mkdir -p ~/envs/thyroid_infer
tar -xzf thyroid_infer_env.tar.gz -C ~/envs/thyroid_infer

# 2. Activate the environment
source ~/envs/thyroid_infer/bin/activate

# 3. Fix paths (run once after first activation)
conda-unpack

# 4. Run inference
cd my_Thyroid_infer
python run_all.py
```

> **Notes**:
> - This environment only works on **Linux x86_64** (depends on the packaging machine's OS / glibc version)
> - No conda or Python pre-installation required — extract and use
> - Activation is via `source ~/envs/thyroid_infer/bin/activate` (not `conda activate`)

See each subdirectory's `README.md` for model weight preparation and usage instructions.

---

## Quick Start

### Option 1: Edit config.yaml then run

```bash
# 1. Edit config.yaml to configure dataset paths, weights, and pretrained models

# 2. Run all tasks (segmentation + classification)
python run_all.py

# Run specific tasks only
python run_all.py --tasks gland nodule
python run_all.py --tasks binary tirads
```

### Option 2: Override paths from command line (no config editing needed)

```bash
# Override dataset and label paths
python run_all.py --images ./datasets/my_data/images --masks ./datasets/my_data/masks \
    --labels ./datasets/my_data/labels.json

# Save the overridden config for reuse
python run_all.py --images ./datasets/my_data/images --save_config ./my_run.yaml
```

### More options

```bash
# Run specific models only
python run_all.py --models dinov3_unet medsam2

# Dry run (print commands without executing)
python run_all.py --dry_run

# List all tasks and models
python run_all.py --list

# Run Agent tasks only (base tasks must complete first)
python run_all.py --tasks seg_agent cls_agent

# Run segmentation Agent standalone
python infer_seg_agent/infer.py \
    --task_dir results/nodule \
    --models dinov3_unet medsam2 medsegx transunet ultrafedfm \
    --gt_dir ./datasets/nodule_dataset/sample/masks \
    --output_dir results/nodule/seg_agent

# Run classification Agent standalone
python infer_cls_agent/infer.py \
    --task_dir results/binary \
    --models biomedclip medsiglip dinov3_unet_multitask ultrafedfm autogluon \
    --label_json ./datasets/nodule_dataset/sample/nodule_dataset_sample_label.json \
    --label_field malignancy \
    --output_dir results/binary/cls_agent
```

---

## ROI Preprocessing (batch_roi_extractor.py)

Before running inference, raw ultrasound images can be preprocessed to crop the thyroid region of interest (ROI). This step improves downstream model performance by removing irrelevant background.

The script `my_ThyroidROI/newcode/batch_roi_extractor.py` supports two modes:

### Mode 1: Images only (`--mode images`)

Process standalone images — crop each to the detected thyroid ROI.

```bash
python my_ThyroidROI/newcode/batch_roi_extractor.py \
    --mode images \
    --checkpoint ./checkpoints/thyroid_roi/gland/best_dice_model.pth \
    --input_dir ./datasets/raw_images \
    --output_dir ./datasets/roi_images
```

| Parameter | Required | Description |
|---|---|---|
| `--mode images` | Yes | Process standalone images only |
| `--checkpoint` | Yes | Path to the thyroid ROI detection model (`.pth`) |
| `--input_dir` | Yes | Directory containing raw ultrasound images (`.png`, `.jpg`, `.jpeg`) |
| `--output_dir` | Yes | Output directory for ROI-cropped images (preserves subdirectory structure) |

Any `report_text.json` files found alongside images are automatically copied to the output.

### Mode 2: Image-mask pairs (`--mode pairs`)

Process images and their corresponding masks together — both are cropped using the same ROI bounding box, and the mask is further filtered to only retain pixels inside the detected thyroid region.

```bash
python my_ThyroidROI/newcode/batch_roi_extractor.py \
    --mode pairs \
    --checkpoint ./checkpoints/thyroid_roi/gland/best_dice_model.pth \
    --images_dir ./datasets/raw_images \
    --masks_dir ./datasets/raw_masks \
    --output_images_dir ./datasets/roi_images \
    --output_masks_dir ./datasets/roi_masks
```

| Parameter | Required | Description |
|---|---|---|
| `--mode pairs` | Yes | Process image-mask pairs |
| `--checkpoint` | Yes | Path to the thyroid ROI detection model (`.pth`) |
| `--images_dir` | Yes | Directory containing raw ultrasound images |
| `--masks_dir` | Yes | Directory containing corresponding masks (matched by relative path) |
| `--output_images_dir` | Yes | Output directory for ROI-cropped images |
| `--output_masks_dir` | Yes | Output directory for ROI-cropped masks |

Masks are matched to images by relative path. Masks without a matching image are skipped with a warning.

### Typical workflow

```bash
# 1. Crop raw images and masks to thyroid ROI
python my_ThyroidROI/newcode/batch_roi_extractor.py \
    --mode pairs \
    --checkpoint ./checkpoints/thyroid_roi/gland/best_dice_model.pth \
    --images_dir ./datasets/nodule_dataset/images \
    --masks_dir ./datasets/nodule_dataset/masks \
    --output_images_dir ./datasets/nodule_dataset_roi/images \
    --output_masks_dir ./datasets/nodule_dataset_roi/masks

# 2. Run inference on the cropped data
python run_all.py \
    --images ./datasets/nodule_dataset_roi/images \
    --masks ./datasets/nodule_dataset_roi/masks
```

---

### Option 3: Run a Single Model

```bash
# DINOv3-UNet gland segmentation
python infer_dinov3_unet/infer.py \
    --checkpoint ./checkpoints/dinov3_unet/gland/dino_unet_train_task_dataset_epoch_30.pth \
    --input_dir ./datasets/gland_dataset/sample/images \
    --gt_dir ./datasets/gland_dataset/sample/masks \
    --log_dir ./logs

# BiomedCLIP binary malignancy classification
python infer_biomedclip/infer.py \
    --ckpt ./checkpoints/biomedclip/binary/best_model.pth \
    --model_dir ./checkpoints/biomedclip/pretrained/biomedclip \
    --folder ./datasets/nodule_dataset/sample/images \
    --num_classes 2 \
    --class_names 0 1 \
    --label_json ./datasets/nodule_dataset/sample/nodule_dataset_sample_label.json \
    --label_field malignancy \
    --output ./results.csv
```

---

## Dataset Guide

### Test Datasets

Dataset paths are configured in `config.yaml`. Two types of data sources are supported:

**Public datasets** (place directly into the corresponding directories):

| Dataset | Task | Path in config.yaml |
|---|---|---|
| **gland_dataset** | Gland segmentation | `datasets/gland_dataset/sample/` |
| **nodule_dataset** | Nodule segmentation + binary classification | `datasets/nodule_dataset/sample/` |
| **nodule_dataset** | TIRADS 5-class classification | `datasets/nodule_dataset/sample/` |

For custom datasets, place images and masks under the directories configured in `config.yaml` (e.g., `./datasets/gland_dataset/sample/images`), or override paths at runtime via `run_all.py`:

```bash
python run_all.py --images ./path/to/images --masks ./path/to/masks --labels ./path/to/labels.json
```

### Label File Format

Classification tasks require a JSON label file (configured in the `labels` section of `config.yaml`):

```json
[
    {"filename": "a.jpg", "malignancy": 0, "tirads": 2},
    {"filename": "b.jpg", "malignancy": 1, "tirads": 4}
]
```

- `malignancy`: binary label (0 = benign, 1 = malignant, -1 = missing → filtered out)
- `tirads`: TI-RADS grading (1–5, -1 = missing → filtered out)

GT masks are matched to images by **filename**. They are grayscale images; pixels > 0 are treated as foreground.

---

## Unified Metrics

The project uses `seg_metrics.py` and `cls_metrics.py` to standardize metric computation across all models, ensuring fair cross-model comparison.

### Segmentation Metrics (seg_metrics.py)

All 5 segmentation models share the same metric computation:

| Metric | Calculation | Edge Cases |
|---|---|---|
| **Dice** | `2\|P∩G\| / (\|P\|+\|G\|)`, no smooth | TN (both empty) = 1.0, FP/FN = 0.0 |
| **HD95** | `max(p95(d(pred→gt)), p95(d(gt→pred)))`, scipy EDT | Either side empty = 0.0 |
| **CI95** | Bootstrap percentile method, `n_boot=2000`, `seed=42` | — |

GT binarization: `> 0` (any nonzero pixel is foreground).

> **Note**: `seg_metrics.py` also provides class-based APIs (`Dice`, `HD95`, `ECE`, used by `dinov3_unet`) that return `None` (skipping the sample) when GT is empty, which differs slightly from the functional API. `infer_dinov3_unet/metrics.py` is a legacy version superseded by the project-level `seg_metrics.py`.

### Classification Metrics (cls_metrics.py)

All 4 classification models share the same metric computation:

| Metric | Description |
|---|---|
| AUROC | Area under the ROC curve |
| AUPRC | Area under the PR curve (macro average) |
| Accuracy | Accuracy |
| Precision | Precision |
| Recall | Recall |
| F1 | F1 score |

- Binary classification: `average="binary"` (default positive class index = 1)
- Multi-class classification: `average="macro"`
- CI95: Bootstrap percentile method, `n_boot=2000`, `seed=42`
- Samples with label `-1` (missing) are automatically filtered out

### Performance Summary

`run_all.py` automatically generates a summary report after execution:

- Terminal output: per-task performance table with CI95
- `results/summary.log`: full run status + performance metrics

The summary parser reads each model's `metrics.log` file in a unified format:

```
MetricName:  0.1234  (95% CI: [0.1000, 0.2000])
```

### Configuration Parameters

Key parameters in `config.yaml`:

```yaml
n_bootstrap: 2000    # Bootstrap CI95 iterations (shared by all models)
device: cuda         # Inference device
output_root: ./results   # Output root directory
save_masks: false        # Whether to save predicted segmentation masks
```
