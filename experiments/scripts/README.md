# Experiment Scripts

All scripts run the complete configured cohorts by default. Create a local configuration first:

```bash
cd /path/to/ThyroidXAgent
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

## Configuration

Edit `config.local.sh`:

- `DATASET_ROOT`: downloaded ThyroidOpenDB repository.
- `INHOUSE_DATA_ROOT`, `KMVE_DATA_ROOT`, `CENTER353_IMAGE_ROOT`: extracted cohort directories.
- `MODEL_ROOT`: project `model_weights` directory.
- `OUTPUT_ROOT`: output directory for new runs.
- `PYTHON_BIN`: Python from `thyroid_agent`.
- `LLAVAMED_PYTHON`: Python from `llava_med`.
- `GPT_OSS_TRANSFORMERS_MODEL`, `LLAVAMED_MODEL`, and `MEDGEMMA_MODEL`: model paths.
- `KMVE_CODE_ROOT`: KMVE_RG source directory.
- `POE_API_KEY`: Poe API key.
- GPU variables: `PHASE1_GPU`, `LLAVAMED_GPU`, `MEDGEMMA_GPU`, and `KMVE_GPU`.

Validate model paths and public release files:

```bash
bash experiments/scripts/00_verify_release.sh
```

## Report Generation

Recommended Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

vLLM GPT-OSS:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Both scripts retain Phase 1 contexts, tool outputs, and final reports.

## Script Index

| Script | Experiment |
|---|---|
| `00_verify_release.sh` | Model paths, profiles, model matrix, and final tables |
| `01_report_generation_vllm.sh` | vLLM GPT-OSS report generation |
| `02_report_generation_transformers.sh` | Transformers GPT-OSS report generation |
| `03_static_rule_controller.sh` | Static Rule Controller |
| `04_zeroshot_poe.sh` | Poe zero-shot |
| `05_zeroshot_llavamed.sh` | LLaVA-Med zero-shot |
| `06_zeroshot_medgemma.sh` | MedGemma zero-shot |
| `07_zeroshot_kmve.sh` | KMVE external-center experiment |
| `08_nlg_evaluation.sh` | NLG metrics and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin and bootstrap 95% CI |
| `10_tool_ablation.sh` | Tool ablation |
| `11_verify_tables.sh` | Final table validation |

Print commands without execution:

```bash
EXPERIMENT_CONFIG=experiments/scripts/config.example.sh \
DRY_RUN=1 bash experiments/scripts/02_report_generation_transformers.sh
```

Set `EXPERIMENT_DATA_ROOT` only when optional article-supplement files are available for exact
historical-output verification. Raw-data report generation, evaluation, and tool ablation use the
newly generated outputs under `OUTPUT_ROOT`.

`NLG_INHOUSE_GT_POLICY=embedded` evaluates the SMU-HMC references stored in newly generated result
JSON. Set it to `inhouse_csv` only when the optional historical reference supplement is available.
