# ThyroidXAgent

[模型权重](https://huggingface.co/MedXAgent/ThyroidXAgent) |
[数据集](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) |
[论文](#) |
[English](README.md)

[![ThyroidXAgent 演示](assets/demo_fast.gif)](assets/demo.mp4)

[查看完整 Demo 视频](assets/demo.mp4)

ThyroidXAgent 是用于甲状腺超声图像分析、报告生成和报告审阅的 Agent 系统。项目包含网页 Demo、
LangGraph 工作流、医学视觉工具、报告模板、MCP/REST 接口以及完整实验复现代码。

## 安装

### 主环境

```bash
git clone https://github.com/MedXAgent/ThyroidXAgent.git
cd ThyroidXAgent

conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install -e .
```

主环境用于运行 Demo、医学工具、GPT-OSS Transformers、MedGemma、KMVE、Poe、报告生成和评价指标。

### 前端依赖

```bash
cd online_frontend
npm ci --no-audit --no-fund
cd ..
```

## 模型权重

从 [Hugging Face](https://huggingface.co/MedXAgent/ThyroidXAgent) 下载
`model_weights` 文件夹，并放到项目根目录：

该仓库采用人工审批访问。先在模型页面申请访问权限，再登录 Hugging Face：

```bash
hf auth login
```

```bash
hf download MedXAgent/ThyroidXAgent \
  --include "model_weights/**" \
  --local-dir .
```

```text
ThyroidXAgent/
├── model_weights/
├── thyrgagent/
├── online_frontend/
└── experiments/
```

检查路径：

```bash
export THYRG_MODEL_ROOT="$PWD/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PWD/agent_config.json"
python -m thyrgagent.gpu_service --check-config
```

`model_root`、`tage_config_json` 和 `tage_runtime_root` 均应为 `exists`。

## Demo

推荐使用本地 GPT-OSS-20B + vLLM。DeepSeek API 也可作为 LLM Backbone。

- [GPT-OSS-20B + vLLM / DeepSeek Demo](docs/demo/README_zh.md)
- [MCP 使用](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## 实验复现

### 1. 下载数据

从页面顶部的 [数据集链接](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB)
下载完整实验数据，并解压到任意目录，例如：

数据集同样采用人工审批访问。请先在数据集页面申请权限，并使用已获批的同一 Hugging Face 账号下载。

```text
/data/ThyroidOpenDB
```

### 2. 创建实验配置

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

编辑 `experiments/scripts/config.local.sh`：

| 变量 | 内容 |
|---|---|
| `DATASET_ROOT` | 下载并解压后的完整数据集根目录 |
| `EXPERIMENT_DATA_ROOT` | `$DATASET_ROOT/experiment_reproduction`，包含 Phase 1 contexts、参考报告、归档模型输出和评价输入 |
| `MODEL_ROOT` | 项目中的 `model_weights` 目录 |
| `OUTPUT_ROOT` | 新实验结果保存目录 |
| `HF_HOME` | Hugging Face 缓存目录 |
| `PYTHON_BIN` | `thyroid_agent` 环境的 Python |
| `PHASE1_GPU` | 报告生成医学工具使用的 GPU |
| `GPT_OSS_TRANSFORMERS_MODEL` | 本地 GPT-OSS-20B 权重目录 |
| `MEDGEMMA_MODEL` | MedGemma 权重目录 |
| `KMVE_CODE_ROOT` | KMVE_RG 源码目录 |
| `POE_API_KEY` | 运行 Poe zero-shot、翻译或默认 ThyClin 时需要 |

推荐配置形式：

```bash
DATASET_ROOT="/data/ThyroidOpenDB"
EXPERIMENT_DATA_ROOT="${DATASET_ROOT}/experiment_reproduction"

MODEL_ROOT="${PROJECT_ROOT}/model_weights"
OUTPUT_ROOT="${PROJECT_ROOT}/experiments/outputs/reproduction"
HF_HOME="/data/hf_cache"

PYTHON_BIN="/path/to/condaenv/thyroid_agent/bin/python"
MEDGEMMA_PYTHON="${PYTHON_BIN}"
KMVE_PYTHON="${PYTHON_BIN}"

GPT_OSS_TRANSFORMERS_MODEL="/path/to/gpt-oss-20b"
MEDGEMMA_MODEL="/path/to/medgemma-1.5-4b-it"
KMVE_CODE_ROOT="/path/to/KMVE_RG"
```

`EXPERIMENT_DATA_ROOT` 对应下载数据中的实验复现目录。运行前检查：

```bash
bash experiments/scripts/00_verify_release.sh
```

该命令会检查三中心 Phase 1 contexts、参考文件、归档输出、固定 150 病例名单、报告模板和最终表格。

### 3. 报告生成实验

以下两个入口都会完成“原始图像 → Phase 1 → 最终报告”，并保存 Phase 1 contexts 和报告文件。

推荐使用进程内 Transformers GPT-OSS：

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

使用已经启动的 GPT-OSS vLLM：

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

若使用 vLLM 结果继续评价，在 `config.local.sh` 中设置：

```bash
REPORT_GENERATION_RUNTIME="vllm"
```

### 4. 其他实验

| 脚本 | 实验 |
|---|---|
| `03_static_rule_controller.sh` | Static Rule Controller |
| `04_zeroshot_poe.sh` | GPT-4o、GPT-5、Gemini、Qwen、Claude zero-shot |
| [`05_zeroshot_llavamed.sh`](experiments/zeroshot/README.md#llava-med) | LLaVA-Med 三中心 zero-shot |
| `06_zeroshot_medgemma.sh` | MedGemma 三中心 zero-shot |
| `07_zeroshot_kmve.sh` | KMVE 外部中心实验 |
| `08_nlg_evaluation.sh` | BLEU、METEOR、ROUGE-L 和 Bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin 结构化评价和 Bootstrap 95% CI |
| `10_tool_ablation.sh` | 工具消融 |
| `11_verify_tables.sh` | 最终 CSV、TSV 和 Overleaf 表格校验 |

ThyClin 默认使用 Poe GPT-4o-mini。使用本地结构化模型时配置：

```bash
THYCLIN_STRUCTURING_BACKEND="local_transformers"
THYCLIN_LOCAL_MODEL="/path/to/Qwen2.5-3B-Instruct"
```

完整实验脚本说明见 [实验脚本指南](experiments/scripts/README_zh.md)。

## 文档

- [环境配置](environments/README_zh.md)
- [Demo 部署](docs/demo/README_zh.md)
- [实验说明](experiments/README.md)
- [报告模板](report_profiles/README.md)
- [MCP](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## 引用

论文信息发布后在此补充 BibTeX。
