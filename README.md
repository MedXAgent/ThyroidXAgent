# ThyroidXAgent

[Model Weights](https://huggingface.co/MedXAgent/ThyroidXAgent) |
[Dataset](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) |
[Paper](#) |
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

Download the `model_weights` folder from
[Hugging Face](https://huggingface.co/MedXAgent/ThyroidXAgent) and place it in the project root:

The repository uses manual access approval. Request access on the model page, then authenticate once:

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

Verify the paths:

```bash
export THYRG_MODEL_ROOT="$PWD/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PWD/agent_config.json"
python -m thyrgagent.gpu_service --check-config
```

`model_root`, `tage_config_json`, and `tage_runtime_root` must report `exists`.

## Demo

The recommended deployment uses local GPT-OSS-20B with vLLM. DeepSeek API is also supported.

- [GPT-OSS-20B + vLLM / DeepSeek demo](docs/demo/README.md)
- [MCP usage](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## Experiment Reproduction

### 1. Download Data

Download the complete experiment data from the
[dataset link](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) and extract it, for example:

The dataset also uses manual access approval. Request access on the dataset page and use the same authenticated Hugging Face account for downloading.

```text
/data/ThyroidOpenDB
```

### 2. Configure Paths

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Edit `experiments/scripts/config.local.sh`:

| Variable | Value |
|---|---|
| `DATASET_ROOT` | Root of the downloaded dataset |
| `EXPERIMENT_DATA_ROOT` | `$DATASET_ROOT/experiment_reproduction`, containing Phase 1 contexts, references, archived outputs, and evaluation inputs |
| `MODEL_ROOT` | Project `model_weights` directory |
| `OUTPUT_ROOT` | Directory for newly generated results |
| `HF_HOME` | Hugging Face cache |
| `PYTHON_BIN` | Python from `thyroid_agent` |
| `PHASE1_GPU` | GPU used by report-generation medical tools |
| `GPT_OSS_TRANSFORMERS_MODEL` | Local GPT-OSS-20B checkpoint |
| `MEDGEMMA_MODEL` | MedGemma checkpoint |
| `KMVE_CODE_ROOT` | KMVE_RG source directory |
| `POE_API_KEY` | Required for Poe zero-shot, translation, and default ThyClin |

Example:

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

Validate the downloaded experiment files:

```bash
bash experiments/scripts/00_verify_release.sh
```

The command verifies all three Phase 1 cohorts, references, archived outputs, the fixed 150-case
list, report profiles, and final tables.

### 3. Report Generation

Both entrypoints run raw images through Phase 1 and final report generation while retaining all
Phase 1 contexts.

Recommended process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Set `REPORT_GENERATION_RUNTIME="vllm"` before evaluating vLLM outputs.

### 4. Other Experiments

| Script | Experiment |
|---|---|
| `03_static_rule_controller.sh` | Static Rule Controller |
| `04_zeroshot_poe.sh` | GPT-4o, GPT-5, Gemini, Qwen, and Claude zero-shot |
| [`05_zeroshot_llavamed.sh`](experiments/zeroshot/README.md#llava-med) | LLaVA-Med on three centers |
| `06_zeroshot_medgemma.sh` | MedGemma on three centers |
| `07_zeroshot_kmve.sh` | KMVE external-center evaluation |
| `08_nlg_evaluation.sh` | BLEU, METEOR, ROUGE-L, and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin and bootstrap 95% CI |
| `10_tool_ablation.sh` | Tool ablation |
| `11_verify_tables.sh` | Final CSV, TSV, and Overleaf validation |

ThyClin uses Poe GPT-4o-mini by default. For local structuring:

```bash
THYCLIN_STRUCTURING_BACKEND="local_transformers"
THYCLIN_LOCAL_MODEL="/path/to/Qwen2.5-3B-Instruct"
```

See [the experiment script guide](experiments/scripts/README.md) for script-specific configuration.

## Documentation

- [Environment configuration](environments/README.md)
- [Demo deployment](docs/demo/README.md)
- [Experiments](experiments/README.md)
- [Report profiles](report_profiles/README.md)
- [MCP](docs/mcp-usage.md)
- [REST API](docs/public-contract.md)

## Citation

BibTeX will be added after publication.
