# ThyroidXAgent

Official code for the paper
[*Auditable agentic AI for evidence-grounded thyroid ultrasound diagnosis and reporting*](https://arxiv.org/abs/2608.12590).

[Paper](https://arxiv.org/abs/2608.12590) |
[Model Weights](https://huggingface.co/MedXAgent/ThyroidXAgent) |
[Dataset](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) |
[简体中文](README_zh.md)

[![ThyroidXAgent demo](assets/demo_fast.gif)](assets/demo.mp4)

[Watch the full demo video](assets/demo.mp4)

ThyroidXAgent is an agent system for thyroid ultrasound analysis, report generation, and report
review. The release includes the web demo, LangGraph workflow, medical vision tools, report
templates, MCP/REST interfaces, and reproducible experiment code.

## Installation

```bash
git clone https://github.com/MedXAgent/ThyroidXAgent.git
cd ThyroidXAgent

conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .
```

The main environment runs the demo, medical tools, GPT-OSS Transformers, MedGemma, KMVE, Poe,
report generation, and evaluation. LLaVA-Med and the vLLM service use separate environments
([Environment configuration](environments/README.md)).

## Model Weights

Download the `model_weights` folder from [Hugging Face](https://huggingface.co/MedXAgent/ThyroidXAgent)
(access is granted on request) and place it in the project root:

```text
ThyroidXAgent/
├── model_weights/
├── thyrgagent/
├── online_frontend/
└── experiments/
```

## Demo

The recommended deployment uses local GPT-OSS-20B with vLLM. DeepSeek API is also supported.

- [GPT-OSS-20B + vLLM / DeepSeek demo](docs/demo/README.md)
- [Importing a report corpus](docs/demo/README.md#importing-a-report-corpus)
- [MCP usage](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## Experiment Reproduction

- [Segmentation and classification](infer_SegCls/README.md): gland and nodule segmentation, malignancy and
  TI-RADS classification, agent-based model fusion, and explainability analysis.
- [Report generation](experiments/README.md): report generation on SMU-HMC, KMVE, and ZJH-TS, zero-shot
  baselines, NLG and ThyClin evaluation, tool ablation, and the
  [supplementary tables from the paper's reports](experiments/README.md#supplementary-tables-from-the-papers-reports).

## Repository Structure

| Directory | Content |
|---|---|
| [`thyrgagent/`](thyrgagent) | Agent runtime: LangGraph workflow, medical-tool clients, report generation, MCP and REST services |
| [`online_frontend/`](online_frontend) | Web frontend of the clinical workspace demo |
| [`report_profiles/`](report_profiles/README.md) | Report-template profiles (`default` for SMU-HMC and ZJH-TS, `KMVE`) |
| [`skills/`](skills) | Agent skills for report generation and for building a template profile from a report corpus |
| [`experiments/`](experiments/README.md) | Report-generation experiments, baselines, evaluation, and reproduction of the paper's tables |
| [`infer_SegCls/`](infer_SegCls/README.md) | Segmentation and classification benchmarks |
| [`environments/`](environments/README.md) | Conda environments |
| [`docs/`](docs) | Demo deployment, MCP, and REST API documentation |

## Citation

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
