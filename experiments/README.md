# ThyroidXAgent Reproducible Experiments

Entrypoints for report generation, baselines, evaluation, tool ablation, and the paper's supplementary tables.
Report generation follows the same workflow as the released agent:

```text
Ultrasound images
  -> agent-planned medical tool execution
  -> structured diagnostic evidence
  -> template retrieval and completion
  -> final report
```

The structured diagnostic evidence is saved as one JSON file per case and reused by evaluation and tool ablation.

## Test sets

| Dataset | Cases | Report template profile |
|---|---:|---|
| SMU-HMC | 400 | `default` |
| KMVE | 492 | `KMVE` |
| ZJH-TS | 150 | `default` |

Download [ThyroidOpenDB](https://huggingface.co/datasets/MedXAgent/ThyroidOpenDB) and extract all three datasets.

## Configuration

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Set in `config.local.sh` (all variables are listed in the [script guide](scripts/README.md)):

- `DATASET_ROOT`: downloaded ThyroidOpenDB repository.
- `SMU_HMC_DATA_ROOT`: extracted SMU-HMC directory containing `Batch*`.
- `KMVE_DATA_ROOT`: extracted KMVE directory containing `new_Thyroid2.json` and `Thyroid_report/`.
- `ZJH_TS_IMAGE_ROOT`: extracted ZJH-TS directory containing `Case_*/Report_*`.
- `MODEL_ROOT`: downloaded `model_weights` directory.
- `OUTPUT_ROOT`: output directory.
- Local model paths and API keys for the baselines.

Check the models, report profiles, and zero-shot model matrix:

```bash
bash experiments/scripts/00_verify_release.sh
```

## Report generation and evaluation

```bash
bash experiments/scripts/02_report_generation_transformers.sh  # ThyroidXAgent, process-local GPT-OSS (recommended)
bash experiments/scripts/01_report_generation_vllm.sh          # ThyroidXAgent, GPT-OSS served by vLLM
bash experiments/scripts/03_static_rule_controller.sh          # Static Rule Controller baseline
bash experiments/scripts/08_nlg_evaluation.sh                  # BLEU, METEOR, ROUGE-L with 95% CI
bash experiments/scripts/09_thyclin_evaluation.sh              # ThyClin with 95% CI
bash experiments/scripts/10_tool_ablation.sh                   # cumulative tool ablation
```

- Scripts 08–10 use the outputs of script 02; set `REPORT_GENERATION_RUNTIME="vllm"` to use those of script 01.
  `MAX_CASES` limits each dataset during development.
- BLEU and METEOR are corpus scores (METEOR requires Java); ROUGE-L is the mean of the per-report scores. Confidence
  intervals resample the reports 10,000 times with seed 42.
- ThyClin structures the generated and reference reports with Poe GPT-4o-mini, then scores them. For a local model set
  `THYCLIN_STRUCTURING_BACKEND="local_transformers"` and `THYCLIN_LOCAL_MODEL`.
- Rerunning API-based generation or structuring can change the text, so new results may differ slightly from the
  paper; the published values are recomputed in [Reproducing the paper's tables](#reproducing-the-papers-tables).

## Zero-shot baselines

```bash
bash experiments/scripts/04_zeroshot_poe.sh       # GPT-4o, GPT-5, Gemini, Qwen, and Claude via Poe
bash experiments/scripts/05_zeroshot_llavamed.sh  # LLaVA-Med (separate environment)
bash experiments/scripts/06_zeroshot_medgemma.sh  # MedGemma
bash experiments/scripts/07_zeroshot_kmve.sh      # KMVE method on SMU-HMC and ZJH-TS
```

Model setup is described in [`zeroshot/README.md`](zeroshot/README.md). To score a baseline, set `NLG_INPUT_SMU_HMC`,
`NLG_INPUT_KMVE`, `NLG_INPUT_ZJH_TS`, and `EVAL_MODEL_NAME` to its outputs and run scripts 08 and 09.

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

## Command-line interface

The scripts call `python -m experiments.cli` (`--help` lists all commands). The report-generation entrypoints are
`experiments.report_generation.run_smu_hmc`, `run_kmve`, and `run_zjh_ts`, each with a `_transformers` variant.
