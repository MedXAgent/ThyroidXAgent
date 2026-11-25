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
python -m pip install --no-deps --upgrade "timm==1.0.24"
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

模型仓库和数据集仓库均采用人工审批访问。先在对应 Hugging Face 页面申请访问权限，再登录：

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
export THYRG_TOOL_BACKEND=local
python -m thyrgagent.gpu_service --check-config
```

`model_root`、`tage_config_json`、`tage_runtime_root` 和 `dinov3_backbone` 均应为 `exists`。

## Demo

推荐使用本地 GPT-OSS-20B + vLLM。DeepSeek API 也可作为 LLM Backbone。

- [GPT-OSS-20B + vLLM / DeepSeek Demo](docs/demo/README_zh.md)
- [网页导入语料](docs/demo/README_zh.md#网页导入语料)
- [MCP 使用](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## 实验复现

### 分割与分类

独立的分割与分类基准实验位于 [`infer_SegCls/`](infer_SegCls/README.md)，其中提供甲状腺腺体与
结节分割、良恶性与 TI-RADS 分类、Agent 多模型融合及可解释性分析的统一推理和评价入口。

### 报告生成

下载 [ThyroidOpenDB](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB)，并解压
SMU-HMC、KMVE 和 ZJH-TS 三个数据压缩包：

```bash
hf download MedXAgent/ThyroidOpenDB \
  --repo-type dataset \
  --local-dir /path/to/ThyroidOpenDB
```

创建本地实验配置：

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

在 `config.local.sh` 中配置：

| 变量 | 内容 |
|---|---|
| `DATASET_ROOT` | 下载后的 ThyroidOpenDB 仓库目录 |
| `SMU_HMC_DATA_ROOT` | 解压后的 SMU-HMC 目录，内部包含 `Batch*` |
| `KMVE_DATA_ROOT` | 解压后的 KMVE 目录，内部包含 `new_Thyroid2.json` 和 `Thyroid_report/` |
| `ZJH_TS_IMAGE_ROOT` | 解压后的 ZJH-TS 目录，内部包含 `Case_*/Report_*` |
| `OUTPUT_ROOT` | 新实验输出目录 |
| `PYTHON_BIN` | `thyroid_agent` 环境的 Python |
| `REPORT_GENERATION_GPU` | Agent 医学工具执行使用的 GPU |
| `GPT_OSS_TRANSFORMERS_MODEL` | 本地 GPT-OSS-20B 权重目录 |
| `MEDGEMMA_MODEL` | MedGemma 权重目录 |
| `KMVE_CODE_ROOT` | KMVE_RG 源码目录 |
| `POE_API_KEY` | Poe zero-shot 与默认 ThyClin 使用的 API key |

检查运行环境、模型路径、报告模板和 zero-shot 模型矩阵：

```bash
bash experiments/scripts/00_verify_release.sh
```

以下两个入口都会完成完整报告生成流程：

```text
超声图像 -> Agent 医学工具调用 -> 结构化诊断证据
         -> 模板检索与填充 -> 最终报告
```

结构化诊断证据会被保留，用于后续评价和工具消融。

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

其他实验脚本：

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
- [分割与分类实验](infer_SegCls/README.md)
- [报告模板](report_profiles/README.md)
- [MCP](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## 引用

论文信息发布后在此补充 BibTeX。
