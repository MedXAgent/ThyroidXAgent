# ThyroidXAgent Reproducible Experiments

This directory contains the public experiment entrypoints for report generation, zero-shot
baselines, automatic evaluation, tool ablation, and the reproduction of the paper's tables.

## Report-generation workflow

The report-generation experiment follows the same workflow as the released agent:

```text
Ultrasound images
  -> agent-planned medical tool execution
  -> structured diagnostic evidence
  -> template retrieval and completion
  -> final report
```

Structured diagnostic evidence contains the image metadata, execution plan, and medical-tool
outputs required by the report template profile. It is saved as one JSON file per case so report
generation and tool ablation can reuse the same evidence.

## Test sets

| Dataset | Cases | Report template profile |
|---|---:|---|
| SMU-HMC | 400 | `default` |
| KMVE | 492 | `KMVE` |
| ZJH-TS | 150 | `default` |

Download [ThyroidOpenDB](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) and extract all three datasets.

## Configuration

Create a local configuration file:

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Set the following paths in `config.local.sh`:

- `DATASET_ROOT`: downloaded ThyroidOpenDB repository.
- `SMU_HMC_DATA_ROOT`: extracted SMU-HMC image directory containing `Batch*` case folders.
- `KMVE_DATA_ROOT`: extracted KMVE directory containing `new_Thyroid2.json` and
  `Thyroid_report/`.
- `ZJH_TS_IMAGE_ROOT`: extracted ZJH-TS image directory containing `Case_*/Report_*`.
- `MODEL_ROOT`: downloaded ThyroidXAgent `model_weights` directory.
- `OUTPUT_ROOT`: output directory for new experiment runs.
- Local model paths and API credentials required by the selected baseline.

The complete configuration reference is available in the [script guide](scripts/README.md).

## Verification

```bash
bash experiments/scripts/00_verify_release.sh
```

This checks the medical model configuration, report profiles, and zero-shot model matrix. Dataset
paths are checked by each experiment script before execution.

## Report generation and evaluation

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Recommended, process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

Both scripts run all enabled datasets from raw images to structured diagnostic evidence and final
reports. Set `MAX_CASES` in `config.local.sh` to limit each dataset during development.

Baseline, evaluation, and ablation:

| Script | Experiment |
|---|---|
| `03_static_rule_controller.sh` | Static Rule Controller baseline |
| `08_nlg_evaluation.sh` | BLEU, METEOR, ROUGE-L, and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin clinical-semantic evaluation and bootstrap 95% CI |
| `10_tool_ablation.sh` | Cumulative medical-tool ablation |

Scripts 08–10 use the results of script 02 by default; set `REPORT_GENERATION_RUNTIME="vllm"` in
`config.local.sh` to use those of script 01.

## Zero-shot baselines

| Script | Experiment |
|---|---|
| `04_zeroshot_poe.sh` | GPT-4o, GPT-5, Gemini, Qwen, and Claude through the Poe API |
| `05_zeroshot_llavamed.sh` | LLaVA-Med (separate environment) |
| `06_zeroshot_medgemma.sh` | MedGemma |
| `07_zeroshot_kmve.sh` | KMVE method on SMU-HMC and ZJH-TS |

Model setup is described in [`zeroshot/README.md`](zeroshot/README.md). To score a baseline, set
`NLG_INPUT_SMU_HMC`, `NLG_INPUT_KMVE`, `NLG_INPUT_ZJH_TS`, and `EVAL_MODEL_NAME` to its outputs and run
scripts 08 and 09.

## Reproducing the paper's tables

Scripts 11–14 recompute the supplementary tables from the paper data package (available from the corresponding author
on reasonable request; a public download link will be added here) without calling any model or API, and compare every
cell with the published values. Set `PAPER_DATA_ROOT` in `config.local.sh`.

```bash
bash experiments/scripts/11_paper_nlg_tables.sh            # Supplementary Tables S14, S16 (lexical metrics), S17
bash experiments/scripts/12_paper_clinical_tables.sh       # Supplementary Tables S15, S16 (clinical semantic metrics)
bash experiments/scripts/13_paper_template_exchange.sh     # Supplementary Table S19 (template exchange)
bash experiments/scripts/14_paper_clinician_validation.sh  # Supplementary Table S18 (clinician ratings)
```

Script 14 also needs the clinician ratings (`CLINICIAN_RATINGS`), which are available on request.

## Direct CLI access

The shell scripts are the recommended reproduction interface. Individual components are also
available through:

```bash
python -m experiments.cli --help
```

Report-generation entrypoints are dataset-specific:

```text
experiments.report_generation.run_smu_hmc
experiments.report_generation.run_kmve
experiments.report_generation.run_zjh_ts
```

Each entrypoint also has a `_transformers` variant for process-local GPT-OSS loading.

## Evaluation policy

- NLG evaluation computes BLEU-1 through BLEU-4, METEOR, and ROUGE-L. BLEU and METEOR are corpus scores; ROUGE-L is
  the mean of the per-report scores. METEOR requires Java.
- Confidence intervals resample the reports 10,000 times with seed 42 by default.
- ThyClin first structures generated and reference reports, then applies the released clinical
  semantic evaluator. Structuring uses Poe GPT-4o-mini by default; for a local model set
  `THYCLIN_STRUCTURING_BACKEND="local_transformers"` and `THYCLIN_LOCAL_MODEL` (for example
  Qwen2.5-3B-Instruct).
- Fresh API-based generation or structuring may produce different text while preserving the same
  evaluation procedure.
