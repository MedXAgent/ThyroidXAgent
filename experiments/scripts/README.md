# Experiment Scripts

The category scripts provide the recommended interface for reproducing the experiments.

## Configuration

```bash
cd /path/to/ThyroidXAgent
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Edit `config.local.sh` and set:

- `DATASET_ROOT`: downloaded ThyroidOpenDB repository.
- `SMU_HMC_DATA_ROOT`, `KMVE_DATA_ROOT`, `ZJH_TS_IMAGE_ROOT`: extracted dataset directories.
- `MODEL_ROOT`: downloaded ThyroidXAgent `model_weights` directory.
- `OUTPUT_ROOT`: directory for newly generated results.
- `PYTHON_BIN`: Python from the `thyroid_agent` environment.
- `LLAVAMED_PYTHON`: Python from the dedicated LLaVA-Med environment.
- `GPT_OSS_TRANSFORMERS_MODEL`, `LLAVAMED_MODEL`, `MEDGEMMA_MODEL`: local model paths.
- `KMVE_CODE_ROOT`: KMVE_RG source directory.
- `POE_API_KEY`: Poe API key for API-based experiments.
- `TRANSLATE_LLAVAMED`: `1` (default) translates the LLaVA-Med reports into Chinese through Poe; the
  paper evaluates LLaVA-Med on these `*_cn.json` files.
- `REPORT_GENERATION_GPU`, `LLAVAMED_GPU`, `MEDGEMMA_GPU`, `KMVE_GPU`, `THYCLIN_GPU`: GPU IDs.
- `REPORT_GENERATION_RUNTIME`: `transformers` (default) or `vllm`; set `vllm` before evaluating vLLM outputs.
- `THYCLIN_STRUCTURING_BACKEND`: `poe` (default, GPT-4o-mini) or `local_transformers` with
  `THYCLIN_LOCAL_MODEL` (for example Qwen2.5-3B-Instruct).
- `PAPER_DATA_ROOT`: the paper data package (the archived reports and references behind the supplementary tables).
- `CLINICIAN_RATINGS`: the clinician ratings for script 14 (human-subject data, available on request).
- `NLG_REFERENCE_SMU_HMC`: optional; the pre-tokenized SMU-HMC reference reports of the package
  (`nlg/references/smu_hmc_reference_tokenized.csv`). The paper scores every method on SMU-HMC against them.

Leave `MAX_CASES` empty for the complete datasets. Set a positive value to limit each run.

## Verification

```bash
bash experiments/scripts/00_verify_release.sh
```

## Report generation

Recommended process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Both scripts save structured diagnostic evidence, medical-tool outputs, and final reports for
SMU-HMC, KMVE, and ZJH-TS.

## Script index

| Script | Experiment |
|---|---|
| `00_verify_release.sh` | Runtime, report-profile, and model-matrix checks |
| `01_report_generation_vllm.sh` | End-to-end report generation with vLLM GPT-OSS |
| `02_report_generation_transformers.sh` | End-to-end report generation with Transformers GPT-OSS |
| `03_static_rule_controller.sh` | Static Rule Controller baseline |
| `04_zeroshot_poe.sh` | Poe API zero-shot baselines |
| `05_zeroshot_llavamed.sh` | LLaVA-Med zero-shot baseline |
| `06_zeroshot_medgemma.sh` | MedGemma zero-shot baseline |
| `07_zeroshot_kmve.sh` | KMVE method on SMU-HMC and ZJH-TS |
| `08_nlg_evaluation.sh` | NLG metrics and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin evaluation and bootstrap 95% CI |
| `10_tool_ablation.sh` | Cumulative medical-tool ablation |
| `11_paper_nlg_tables.sh` | Supplementary Tables S14, S16 (lexical metrics) and S17 from the paper's reports, compared cell by cell with the published values |
| `12_paper_clinical_tables.sh` | Supplementary Tables S15 and S16 (clinical semantic metrics) from the paper's structured reports, compared cell by cell with the published values |
| `13_paper_template_exchange.sh` | Template-exchange table (Supplementary Table S19) from the paper's reports, compared cell by cell with the published values |
| `14_paper_clinician_validation.sh` | Validation of ThyClinScore against clinician ratings (Supplementary Table S18), compared cell by cell with the published values; needs `CLINICIAN_RATINGS` (available on request) |

Print commands without executing them:

```bash
EXPERIMENT_CONFIG=experiments/scripts/config.example.sh \
DRY_RUN=1 bash experiments/scripts/02_report_generation_transformers.sh
```
