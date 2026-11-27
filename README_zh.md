# ThyroidXAgent

论文
[*Auditable agentic AI for evidence-grounded thyroid ultrasound diagnosis and reporting*](https://arxiv.org/abs/2608.12590)
的官方代码。

[论文](https://arxiv.org/abs/2608.12590) |
[模型权重](https://huggingface.co/MedXAgent/ThyroidXAgent) |
[数据集](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) |
[English](README.md)

[![ThyroidXAgent 演示](assets/demo_fast.gif)](assets/demo.mp4)

[查看完整 Demo 视频](assets/demo.mp4)

ThyroidXAgent 是用于甲状腺超声图像分析、报告生成和报告审阅的 Agent 系统。项目包含网页 Demo、
LangGraph 工作流、医学视觉工具、报告模板、MCP/REST 接口以及完整实验复现代码。

## 安装

```bash
git clone https://github.com/MedXAgent/ThyroidXAgent.git
cd ThyroidXAgent

conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .
```

主环境用于运行 Demo、医学工具、GPT-OSS Transformers、MedGemma、KMVE、Poe、报告生成和评价指标。
LLaVA-Med 与 vLLM 服务使用单独的环境（见[环境配置](environments/README_zh.md)）。

## 模型权重

从 [Hugging Face](https://huggingface.co/MedXAgent/ThyroidXAgent) 下载 `model_weights` 文件夹（需申请访问），
放到项目根目录：

```text
ThyroidXAgent/
├── model_weights/
├── thyrgagent/
├── online_frontend/
└── experiments/
```

## Demo

推荐使用本地 GPT-OSS-20B + vLLM。DeepSeek API 也可作为 LLM Backbone。

- [GPT-OSS-20B + vLLM / DeepSeek Demo](docs/demo/README_zh.md)
- [网页导入语料](docs/demo/README_zh.md#网页导入语料)
- [MCP 使用](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## 实验复现

- [分割与分类](infer_SegCls/README.md)：甲状腺腺体与结节分割、良恶性与 TI-RADS 分类、Agent 多模型融合及可解释性分析。
- [报告生成](experiments/README.md)（[中文脚本指南](experiments/scripts/README_zh.md)）：SMU-HMC、KMVE、ZJH-TS
  三个数据集的报告生成、zero-shot 基线、NLG 与 ThyClin 评价、工具消融，以及
  [用论文的报告复现补充表](experiments/README.md#supplementary-tables-from-the-papers-reports)。

## 目录结构

| 目录 | 内容 |
|---|---|
| [`thyrgagent/`](thyrgagent) | Agent 运行时：LangGraph 工作流、医学工具客户端、报告生成、MCP 与 REST 服务 |
| [`online_frontend/`](online_frontend) | 临床工作台 Demo 的网页前端 |
| [`report_profiles/`](report_profiles/README.md) | 报告模板（`default` 用于 SMU-HMC 与 ZJH-TS，`KMVE`） |
| [`skills/`](skills) | Agent 技能：报告生成，以及从报告语料构建模板 |
| [`experiments/`](experiments/README.md) | 报告生成实验、基线、评价，以及论文表格复现 |
| [`infer_SegCls/`](infer_SegCls/README.md) | 分割与分类基准实验 |
| [`environments/`](environments/README_zh.md) | Conda 环境 |
| [`docs/`](docs) | Demo 部署、MCP 与 REST API 文档 |

## 引用

```bibtex
@misc{gong2026auditable,
  title         = {Auditable agentic AI for evidence-grounded thyroid ultrasound diagnosis and reporting},
  author        = {Gong, Haifan and Chen, Shiyu and Wang, Bodong and Wang, Yuqi and Wang, Shijie and
                   You, Guoliang and Xiong, Xinyu and Wang, Haowei and Mao, Mingzhi and Kong, Dexing and
                   Liu, Qinghua and Lou, Wei and Chen, Fei and Li, Guanbin},
  year          = {2026},
  eprint        = {2608.12590},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.12590}
}
```
