# 环境复现

[English](README.md)

本目录整合了实验服务器导出的 `thyroid_agent` 与 `llava_med` 两套环境。结论是：**不要将
两者强行合并**。

## 环境职责

| 环境 | 用途 | 关键运行栈 |
|---|---|---|
| `thyroid_agent` | 主系统、医学工具、GPT-OSS、MedGemma、Poe、指标与消融 | Torch 2.9.1、Transformers 4.56.2、Accelerate 1.11、Pydantic 2 |
| `llava_med` | 仅运行 LLaVA-Med zero-shot | Torch 2.10、Transformers 4.36.2、Accelerate 0.21、PEFT 0.4、Pydantic 1 |
| `thyrg_vllm` | Demo 的 GPT-OSS vLLM 服务 | 见根目录 `requirements-vllm.txt` |

LLaVA-Med 与主环境在 Transformers、Accelerate、PEFT、Pydantic、HTTP/Gradio 依赖上存在
明显代际差异。虽然主环境的快照中也出现了 `llava_med` 包，但论文 zero-shot 验收实际使用的是
独立 `llava_med` 环境，因此 Release 继续保持双环境。

## 推荐创建方式

主环境：

```bash
cd /path/to/ThyroidXAgent
conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .
```

LLaVA-Med 可选环境：

```bash
conda env create -f environments/llava_med.yml
conda activate llava_med
python -c "import torch, transformers, llava; print(torch.__version__, transformers.__version__)"
```

随后在 `experiments/scripts/config.local.sh` 中设置：

```bash
PYTHON_BIN="/path/to/condaenv/thyroid_agent/bin/python"
MEDGEMMA_PYTHON="$PYTHON_BIN"
KMVE_PYTHON="$PYTHON_BIN"
LLAVAMED_PYTHON="/path/to/condaenv/llava_med/bin/python"
```

## 文件含义

- `thyroid_agent.yml`、`llava_med.yml`：精简的跨服务器创建入口。
- `*.snapshot.yml`：去除绝对环境名和本地 `file://` 引用后的完整导出快照。
- `*.requirements.lock.txt`：清理不可迁移本地引用后的完整 pip 快照。

完整导出快照记录的是“服务器当前能运行的安装集合”，不保证 pip 新解析器一次安装即可重建。
例如主环境中的 AutoGluon 与后装 `timm==1.0.24` 存在声明约束差异。精简 YAML 优先保证可安装；
复现后仍应运行 `bash experiments/scripts/00_verify_release.sh`。

若要求同 Linux/CUDA 平台上的最高保真迁移，建议在原实验服务器进一步执行：

```bash
conda pack -p /path/to/condaenv/thyroid_agent \
  -o thyroid_agent-conda-pack.tar.gz
conda pack -p /path/to/condaenv/llava_med \
  -o llava_med-conda-pack.tar.gz
```
