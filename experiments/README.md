# ThyroidXAgent Reproducible Experiments

This directory is the release-grade experiment layer for thyroid ultrasound report generation.
It keeps the production MCP, LangGraph workflow, medical tools, and frozen report profiles unchanged.

## Dataset names

| Paper name | Historical name | Key | Cases | Final report profile |
|---|---|---|---:|---|
| SMU-HMC | InHouse / In-house | `inhouse` | 400 | `default` |
| KMVE | KMVE / USData | `kmve` | 492 | `KMVE` |
| ZJH-TS-159 | Center353 | `center353` | 159 | `default` |
| ZJH-TS | Center353 fixed subset | `zjh_ts` | 150 | `default` |

The fixed 150-case list is `manifests/zjh_ts_150_report_ids.txt`.

## Experiment data

Download ThyroidOpenDB from the link in the root README and extract SMU-HMC, KMVE, and ZJH-TS.
Configure the downloaded repository, extracted cohort directories, model paths, and output path in
`experiments/scripts/config.local.sh`. The report-generation scripts create fresh Phase 1 contexts
from raw images; NLG, ThyClin, and tool-ablation scripts consume those new outputs.

Frozen Phase 1 contexts, archived model outputs, and per-case historical scores are optional article
supplements for exact table verification. Set `EXPERIMENT_DATA_ROOT` only when those files are
available.

## Install and verify

Use the `thyroid_agent` environment from `environments/thyroid_agent.yml`. Install missing
experiment extras only when needed:

```bash
python -m pip install -r experiments/requirements-core.txt
```

For API baselines:

```bash
python -m pip install -r experiments/requirements-api.txt
```

For local MedGemma and shared vision dependencies:

```bash
python -m pip install -r experiments/requirements-local-models.txt
```

LLaVA-Med and KMVE additionally require their upstream source packages/checkpoints, as documented
in `zeroshot/README.md`.

Verify the installed runtime and public release assets before running:

```bash
THYRG_TOOL_BACKEND=local python -m thyrgagent.gpu_service --check-config
python -m experiments.cli verify --scope public
python -m experiments.cli verify-tables
```

## Recommended Shell Reproduction

For release reproduction, configure paths once and use the category scripts instead of assembling
individual Python commands:

```bash
cp experiments/scripts/config.example.sh experiments/scripts/config.local.sh
```

Edit `config.local.sh`, then run the complete experiments:

```bash
bash experiments/scripts/00_verify_release.sh
bash experiments/scripts/02_report_generation_transformers.sh
bash experiments/scripts/08_nlg_evaluation.sh
```

Inspect generated commands without loading models:

```bash
EXPERIMENT_CONFIG=experiments/scripts/config.example.sh \
DRY_RUN=1 bash experiments/scripts/02_report_generation_transformers.sh
```

The complete script index and required configuration fields are documented in
`experiments/scripts/README.md`. The lower-level commands below remain available for advanced use
and debugging.

## 1. Image to Phase 1 and Final Report

The existing released batch entrypoints remain authoritative. They execute the current
ThyroidXAgent Planner/ReAct/medical-tool implementation and final template report generation
directly in one experiment process;
the Online backend, frontend, MCP server, and GPU service are not required.

OpenAI-compatible/vLLM example:

```bash
python -m experiments.report_generation.run_inhouse \
  --llm-runtime openai_compatible \
  --tool-backend local \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/Report_ROI_testset \
  --output-dir experiments/outputs/phase1/inhouse
```

Process-local GPT-OSS Transformers example:

```bash
python -m experiments.report_generation.run_inhouse_transformers \
  --transformers-model-path /path/to/gpt-oss-20b \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/Report_ROI_testset \
  --output-dir experiments/outputs/phase1/inhouse_transformers
```

Equivalent entrypoints exist for KMVE and Center353:

```text
run_usdata / run_usdata_transformers
run_center353 / run_center353_transformers
```

Static Rule Controller baseline:

```bash
python -m experiments.cli static-controller \
  --dataset inhouse \
  --inhouse-test-set /path/to/test_set_single.json \
  --inhouse-data-root /path/to/Report_ROI_testset \
  --output-dir experiments/outputs/static_controller/inhouse
```

## 2. Frozen Phase 1 to final reports

This path reuses `thyrgagent.report_profiles.ReportProfileRegistry`; it does not copy or fork the
template engines.

```bash
python -m experiments.cli generate-reports \
  --dataset inhouse kmve center353 zjh_ts
```

Expected profiles:

```text
SMU-HMC, ZJH-TS -> default + nodule_template_bank_v6
KMVE            -> KMVE + usdata_template_bank
```

## 3. Zero-shot baselines

The finalized comparison matrix and dataset-specific commands are documented in
`zeroshot/README.md`; the machine-readable authority is `zeroshot/MODEL_MATRIX.csv`.

Final coverage is SMU-HMC 8 models, KMVE 7 models, and ZJH-TS 8 models. The five API models are
GPT-4o, GPT-5, Gemini 2.5 Pro, Qwen3.5 Plus, and Claude Sonnet 4.6. Local entries are LLaVA-Med
and MedGemma on all three datasets, plus the KMVE method on SMU-HMC and ZJH-TS. The removed local
Qwen3.5-27B scripts are not part of the final experiment; Qwen uses Poe `qwen3.5-397b-a17b`, with
the archived rerun02 output retained for the final ZJH-TS row.

Portable Poe example:

```bash
export POE_API_KEY='...'

python -m experiments.cli zeroshot-poe \
  --dataset center353 \
  --manifest /path/to/ThyroidOpenDB/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv \
  --server-raw-root /path/to/extracted/ZJH-TS \
  --model-key qwen3.5-397b-a17b \
  --seed 42 \
  --output experiments/outputs/zeroshot/center353_qwen.json
```

The runner selects random five images with seed 42 for SMU-HMC/ZJH-TS and the first 15 images for
KMVE. Dataset-specific compatibility entries remain under `zeroshot/poe/`. Local LLaVA-Med,
MedGemma, and KMVE commands are listed in the zero-shot README.

The archived paper Qwen ZJH-TS row uses `qwen_zjh_ts_rerun02.json`. A fresh API run is an independent
replication and is not expected to reproduce the same text.

## 4. NLG metrics and 95% CI

The finalized policy computes BLEU-1..4, METEOR, and ROUGE-L, then performs 10,000 case-level
bootstrap resamples with seed 42.

```bash
python -m experiments.cli evaluate-nlg \
  --input experiments/outputs/report_generation/from_phase1/inhouse/generated_reports_inhouse.json \
  --dataset SMU-HMC \
  --model ThyroidXAgent \
  --gt-policy embedded \
  --output-dir experiments/outputs/evaluation/nlg/inhouse_thyroidxagent
```

Use `--gt-policy embedded` for all newly generated raw-data outputs. The historical SMU-HMC
`inhouse_csv` policy requires the optional article-supplement reference files.

The general historical tables use `--center-policy corpus`. The selected Qwen rerun02 path used the
mean of per-case scores and the fourth position in the shared seed-42 RNG sequence:

```bash
python -m experiments.cli evaluate-nlg \
  --input "$THYRG_EXPERIMENT_DATA_ROOT/model_outputs/qwen_zjh_ts_rerun02.json" \
  --dataset Center353-159 \
  --model 'Qwen3.5 Plus rerun02' \
  --gt-policy embedded \
  --center-policy per_case \
  --job-index 3 \
  --output-dir experiments/outputs/evaluation/nlg/qwen_rerun02_159
```

This exact text-to-score path was validated on 2026-07-16: all 159 report IDs and all six per-case
metrics matched the historical CSV at eight decimal places; the 159-case and fixed 150-case CI rows
also matched exactly. See `validation/qwen_rerun02_nlg_e2e.json`.

To reproduce confidence intervals from archived per-case scores without installing or rerunning
`pycocoevalcap`:

```bash
python -m experiments.cli bootstrap-nlg \
  --input /path/to/per_case_nlg.csv \
  --dataset Center353-150 \
  --model 'Qwen3.5 Plus' \
  --authority experiments/tables/authority/final_results.csv \
  --authority-dataset Center353-150 \
  --authority-model 'Qwen3.5 Plus' \
  --job-index 3 \
  --output-dir experiments/outputs/evaluation/nlg/qwen_zjh_ts_150
```

## 5. Medical semantic metrics

Fresh ThyClin evaluation first structures report text with an LLM, then applies the frozen
`ReportEvaluator`. Structuring is cached and can vary across fresh API runs.

```bash
export POE_API_KEY='...'

python -m experiments.cli evaluate-clinical \
  --input /path/to/generated_reports.json \
  --dataset ZJH-TS \
  --output-model 'Qwen3.5 Plus' \
  --output experiments/outputs/evaluation/clinical/qwen_rows.csv \
  --cache-file experiments/outputs/evaluation/clinical/struct_cache.json
```

Bootstrap new or archived per-case ThyClin rows:

```bash
python -m experiments.cli bootstrap-clinical \
  --input /path/to/per_case_thyclin.csv \
  --dataset ZJH-TS \
  --model 'Qwen3.5 Plus' \
  --selected-ids experiments/manifests/zjh_ts_150_report_ids.txt \
  --job-index 3 \
  --output-dir experiments/outputs/evaluation/clinical/qwen_zjh_ts_150
```

`--job-index` preserves the position of a row in the historical shared RNG sequence. The final
Qwen rerun02 ZJH-TS row used index 3; the final ThyroidXAgent ZJH-TS row used index 8.

The paper table uses the selected archived per-case semantic runs documented in
`RUN_STATUS.md`, not a newly sampled structuring run.

## 6. Tool ablation

The four cumulative configurations are unchanged:

```text
config1_seg          segmentation
config2_seg_cls      segmentation + classification
config3_seg_cls_cap  segmentation + classification + gland caption
config4_full         segmentation + classification + gland caption + measurement
```

Fusion, lymph-node, spacing, and image metadata remain always on, matching the finalized study.

```bash
python -m experiments.cli ablation-generate \
  --dataset inhouse kmve center353 zjh_ts

python -m experiments.cli ablation-evaluate \
  --dataset inhouse kmve center353 zjh_ts
```

## 7. Final tables

The machine-readable authority is:

```text
tables/authority/final_results.csv
```

The TSV and four Overleaf tables are frozen companions. Run:

```bash
python -m experiments.cli verify-tables
```

Do not manually combine fresh stochastic ThyClin runs with archived NLG rows. See
`manifests/reproduction_artifacts.json` and `RUN_STATUS.md` for the exact boundary.

## Unified command list

```bash
python -m experiments.cli --help
```
