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

### Main Environment

```bash
git clone https://github.com/MedXAgent/ThyroidXAgent.git
cd ThyroidXAgent

conda env create -f environments/thyroid_agent.yml
conda activate thyroid_agent
python -m pip install --no-deps --upgrade "timm==1.0.24"
python -m pip install -e .
```

The main environment runs the demo, medical tools, GPT-OSS Transformers, MedGemma, KMVE, Poe,
report generation, and evaluation.

### Frontend

```bash
cd online_frontend
npm ci --no-audit --no-fund
cd ..
```

## Model Weights

The model and dataset repositories use manual access approval. Request access on their Hugging Face
pages, then authenticate once:

```bash
hf auth login
```

Download the `model_weights` folder from
[Hugging Face](https://huggingface.co/MedXAgent/ThyroidXAgent) and place it in the project root:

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

Verify the paths:

```bash
export THYRG_MODEL_ROOT="$PWD/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PWD/agent_config.json"
export THYRG_TOOL_BACKEND=local
python -m thyrgagent.gpu_service --check-config
```

`model_root`, `tage_config_json`, `tage_runtime_root`, and `dinov3_backbone` must report `exists`.

## Demo

The recommended deployment uses local GPT-OSS-20B with vLLM. DeepSeek API is also supported.

- [GPT-OSS-20B + vLLM / DeepSeek demo](docs/demo/README.md)
- [Importing a report corpus](docs/demo/README.md#importing-a-report-corpus)
- [MCP usage](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## Experiment Reproduction

### Segmentation and Classification

The standalone segmentation and classification benchmark suite is available under
[`infer_SegCls/`](infer_SegCls/README.md). It provides unified inference and evaluation entrypoints
for thyroid gland and nodule segmentation, malignancy and TI-RADS classification, agent-based
model fusion, and explainability analysis.

### Report Generation

Download [ThyroidOpenDB](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB), then extract the
SMU-HMC, KMVE, and ZJH-TS archives:

```bash
hf download MedXAgent/ThyroidOpenDB \
  --repo-type dataset \
  --local-dir /path/to/ThyroidOpenDB
```

Create the local experiment configuration:

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Set these paths in `config.local.sh`:

| Variable | Value |
|---|---|
| `DATASET_ROOT` | Downloaded ThyroidOpenDB repository |
| `SMU_HMC_DATA_ROOT` | Extracted SMU-HMC directory containing `Batch*` |
| `KMVE_DATA_ROOT` | Extracted KMVE directory containing `new_Thyroid2.json` and `Thyroid_report/` |
| `ZJH_TS_IMAGE_ROOT` | Extracted ZJH-TS directory containing `Case_*/Report_*` |
| `OUTPUT_ROOT` | New experiment output directory |
| `PYTHON_BIN` | `thyroid_agent` Python executable |
| `REPORT_GENERATION_GPU` | GPU used for agent medical-tool execution |
| `GPT_OSS_TRANSFORMERS_MODEL` | Local GPT-OSS-20B checkpoint |
| `MEDGEMMA_MODEL` | MedGemma checkpoint |
| `KMVE_CODE_ROOT` | KMVE_RG source directory |
| `POE_API_KEY` | Poe zero-shot and default ThyClin API key |

Verify the runtime, model paths, report profiles, and zero-shot model matrix:

```bash
bash experiments/scripts/00_verify_release.sh
```

Both report-generation entries execute the complete workflow:

```text
Ultrasound images -> agent medical-tool execution -> structured diagnostic evidence
                  -> template retrieval and completion -> final report
```

The structured diagnostic evidence is retained for evaluation and tool ablation.

Recommended process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Set `REPORT_GENERATION_RUNTIME="vllm"` before evaluating vLLM outputs.

Other experiment scripts:

| Script | Experiment |
|---|---|
| `03_static_rule_controller.sh` | Static Rule Controller |
| [`04_zeroshot_poe.sh`](experiments/zeroshot/README.md#poe-models) | GPT-4o, GPT-5, Gemini, Qwen, and Claude zero-shot |
| [`05_zeroshot_llavamed.sh`](experiments/zeroshot/README.md#llava-med) | LLaVA-Med on three centers |
| [`06_zeroshot_medgemma.sh`](experiments/zeroshot/README.md#medgemma) | MedGemma on three centers |
| [`07_zeroshot_kmve.sh`](experiments/zeroshot/README.md#kmve-method-on-external-centers) | KMVE external-center evaluation |
| `08_nlg_evaluation.sh` | BLEU, METEOR, ROUGE-L, and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin and bootstrap 95% CI |
| `10_tool_ablation.sh` | Tool ablation |
| [`11_paper_nlg_tables.sh`](experiments/README.md#supplementary-tables-from-the-papers-reports) | Supplementary Tables S14, S16 (lexical metrics), and S17 from the paper's reports |
| [`12_paper_clinical_tables.sh`](experiments/README.md#supplementary-tables-from-the-papers-reports) | Supplementary Tables S15 and S16 (clinical semantic metrics) from the paper's structured reports |
| [`13_paper_template_exchange.sh`](experiments/README.md#supplementary-tables-from-the-papers-reports) | Template-exchange table from the paper's reports |
| [`14_paper_clinician_validation.sh`](experiments/README.md#supplementary-tables-from-the-papers-reports) | Validation of ThyClinScore against clinician ratings |

Scripts 11–14 use the paper data package instead of rerunning the models, and compare every cell with
the published values.

ThyClin uses Poe GPT-4o-mini by default. For local structuring:

```bash
THYCLIN_STRUCTURING_BACKEND="local_transformers"
THYCLIN_LOCAL_MODEL="/path/to/Qwen2.5-3B-Instruct"
```

See [the experiment script guide](experiments/scripts/README.md) for script-specific configuration.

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

## Documentation

- [Environment configuration](environments/README.md)
- [Demo deployment](docs/demo/README.md)
- [Experiments](experiments/README.md)
- [Segmentation and classification experiments](infer_SegCls/README.md)
- [Report profiles](report_profiles/README.md)
- [MCP](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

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
