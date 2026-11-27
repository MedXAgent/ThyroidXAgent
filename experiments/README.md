# ThyroidXAgent Reproducible Experiments

This directory contains the public experiment entrypoints for report generation, zero-shot
baselines, automatic evaluation, and tool ablation.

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

## Datasets

| Dataset | Cases | Report template profile |
|---|---:|---|
| SMU-HMC | 400 | `default` |
| KMVE | 492 | `KMVE` |
| ZJH-TS | 150 | `default` |

Download [ThyroidOpenDB](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) and extract all three datasets. ZJH-TS uses
the public `test_150cases_manifest.csv` distributed with ThyroidOpenDB.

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

## Verification

```bash
bash experiments/scripts/00_verify_release.sh
```

This checks the medical model configuration, report profiles, and zero-shot model matrix. Dataset
paths are checked by each experiment script before execution.

## Report generation

Recommended, process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Both scripts run all enabled datasets from raw images to structured diagnostic evidence and final
reports. Set `MAX_CASES` in `config.local.sh` to limit each dataset during development. Set
`REPORT_GENERATION_RUNTIME="vllm"` before evaluating vLLM outputs.

## Other experiments

| Script | Experiment |
|---|---|
| `03_static_rule_controller.sh` | Static Rule Controller baseline |
| [`04_zeroshot_poe.sh`](zeroshot/README.md#poe-models) | Poe API zero-shot baselines |
| [`05_zeroshot_llavamed.sh`](zeroshot/README.md#llava-med) | LLaVA-Med zero-shot baseline |
| [`06_zeroshot_medgemma.sh`](zeroshot/README.md#medgemma) | MedGemma zero-shot baseline |
| [`07_zeroshot_kmve.sh`](zeroshot/README.md#kmve-method-on-external-centers) | KMVE method on SMU-HMC and ZJH-TS |
| `08_nlg_evaluation.sh` | BLEU, METEOR, ROUGE-L, and bootstrap 95% CI |
| `09_thyclin_evaluation.sh` | ThyClin clinical-semantic evaluation |
| `10_tool_ablation.sh` | Cumulative medical-tool ablation |
| `11_paper_nlg_tables.sh` | Supplementary Tables S14, S16 (lexical metrics) and S17 from the paper's reports |
| `12_paper_clinical_tables.sh` | Supplementary Tables S15 and S16 (clinical semantic metrics) from the paper's structured reports |
| `13_paper_template_exchange.sh` | Template-exchange table (SMU-HMC and KMVE templates exchanged) from the paper's reports |
| `14_paper_clinician_validation.sh` | Validation of ThyClinScore against clinician ratings (ratings available on request) |

The complete configuration reference is available in `experiments/scripts/README.md`.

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
  the mean of the per-report scores.
- Confidence intervals resample the reports 10,000 times with seed 42 by default. For BLEU and METEOR the corpus score
  is recomputed in every resample; all methods of a dataset share the resamples in the supplementary tables.
- On SMU-HMC the paper scores every method against the same pre-tokenized reference reports
  (`NLG_REFERENCE_SMU_HMC`, from the paper data package); KMVE and ZJH-TS use the reference stored with each result.
- ThyClin first structures generated and reference reports, then applies the released clinical
  semantic evaluator. Structuring uses Poe GPT-4o-mini by default; for a local model set
  `THYCLIN_STRUCTURING_BACKEND="local_transformers"` and `THYCLIN_LOCAL_MODEL` (for example
  Qwen2.5-3B-Instruct).
- Tool ablation reuses the structured diagnostic evidence generated by the report experiment.
- Fresh API-based generation or structuring may produce different text while preserving the same
  evaluation procedure.

## Supplementary tables from the paper's reports

The archived reports behind Supplementary Tables S14 to S17 and the template-exchange table are distributed in the
paper data package
(available from the corresponding author on reasonable request; a public download link will be added here). Set
`PAPER_DATA_ROOT` and run

```bash
bash experiments/scripts/11_paper_nlg_tables.sh       # S14, S16 (lexical metrics), S17
bash experiments/scripts/12_paper_clinical_tables.sh  # S15, S16 (clinical semantic metrics)
bash experiments/scripts/13_paper_template_exchange.sh  # template exchange
```

Script 11 scores every table row from the archived reports (Java is required for METEOR). Script 12 scores the
archived structured reports (the GPT-4o-mini extraction of the generated and reference reports) with the released
clinical semantic evaluator and resamples every row as in the original analysis. Script 13 does both for the
template-exchange table. None of them calls an API; each compares every cell with the published values
(`paper_tables_expected.csv` in `experiments/evaluation/nlg/` and `experiments/evaluation/clinical_semantic/`,
`paper_table_expected.csv` in `experiments/template_exchange/`).

The template-exchange reports themselves are generated from structured diagnostic evidence with
`python -m experiments.cli template-exchange-generate --output-root OUT` (see `experiments/template_exchange/`); from
the tool outputs of the paper run this reproduces the reports of the data package exactly.

The validation of ThyClinScore against clinician ratings (script 14, `experiments/clinician_validation/`) needs the
clinicians' ratings in addition to the structured reports of the data package. The ratings are human-subject data and
are available from the corresponding author on reasonable request (see Data availability); set `CLINICIAN_RATINGS`
to the ratings file to reproduce the table.
