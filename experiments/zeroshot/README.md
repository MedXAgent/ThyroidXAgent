# Zero-shot Report Generation Experiments

This directory contains the zero-shot and comparison-model report-generation code for SMU-HMC,
KMVE, and ZJH-TS. The model-dataset execution matrix is provided in `MODEL_MATRIX.csv`.

## Evaluated models

- GPT-4o
- GPT-5
- Gemini 2.5 Pro
- Qwen3.5 Plus
- Claude Sonnet 4.6
- LLaVA-Med
- MedGemma
- KMVE

## Poe models

The portable entrypoint is:

```bash
python -m experiments.cli zeroshot-poe --help
```

The runner applies the dataset-specific image-selection policy:

- SMU-HMC: full-report prompt, random five images, seed 42.
- KMVE: findings-only prompt, first 15 available images.
- ZJH-TS: SMU-HMC full-report prompt, random five images, seed 42.
- Poe protocol for GPT/Gemini/Qwen; OpenAI-compatible Poe endpoint for Claude.
- Gemini: `thinking_budget=0`; Claude: `reasoning_effort=none`.
- Default throughput: 20 concurrent requests and 150 requests/minute.

Example for ZJH-TS Qwen:

```bash
export POE_API_KEY='...'

python -m experiments.zeroshot.prepare_zjh_ts_manifest \
  --input /path/to/ThyroidOpenDB/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv \
  --image-root /path/to/extracted/ZJH-TS \
  --output experiments/outputs/prepared_inputs/zjh_ts_manifest.csv

python -m experiments.cli zeroshot-poe \
  --dataset zjh_ts \
  --manifest experiments/outputs/prepared_inputs/zjh_ts_manifest.csv \
  --model-key qwen3.5-397b-a17b \
  --seed 42 \
  --output experiments/outputs/zeroshot/zjh_ts_qwen.json
```

Run once per model key. A provider bot name can be overridden with `--model`.

## LLaVA-Med

LLaVA-Med uses a separate environment because its validated Transformers, Accelerate, PEFT,
Pydantic, and Torch versions differ from the main `thyroid_agent` environment.

Create the environment from the project root:

```bash
conda env create -f environments/llava_med.yml
conda activate llava_med

python -c "import torch, transformers, llava; print(torch.__version__, transformers.__version__)"
```

Configure the LLaVA-Med interpreter, checkpoint, and GPU in
`experiments/scripts/config.local.sh`:

```bash
LLAVAMED_PYTHON="/path/to/condaenv/llava_med/bin/python"
LLAVAMED_MODEL="/path/to/llava-med-v1.5-mistral-7b"
LLAVAMED_GPU="0"
TRANSLATE_LLAVAMED=1
```

Run all three datasets with the release script:

```bash
bash experiments/scripts/05_zeroshot_llavamed.sh
```

LLaVA-Med receives an English version of the prompt and writes English reports (`*_en.json`).
With `TRANSLATE_LLAVAMED=1` (the default), the script translates each report into Chinese with
GPT-4o-mini through Poe (`POE_API_KEY` required) and writes `smu_hmc_cn.json`, `kmve_cn.json` and
`zjh_ts_cn.json`. The LLaVA-Med results in the paper were computed on these Chinese translations;
point the NLG and ThyClinScore inputs to the `*_cn.json` files when evaluating LLaVA-Med.

Dataset-specific Python entries are:

```text
local_models/llavamed/run_zeroshot_llavamed_smu_hmc.py
local_models/llavamed/run_zeroshot_llavamed_kmve.py
local_models/llavamed/run_zeroshot_llavamed_zjh_ts.py
```

Examples:

```bash
python -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed_smu_hmc \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/extracted/SMU-HMC \
  --model-path /path/to/llava-med-v1.5-mistral-7b \
  --output experiments/outputs/zeroshot/smu_hmc_llavamed.json

python -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed_kmve \
  --test-set /path/to/new_Thyroid2.json \
  --image-root /path/to/Thyroid_report \
  --model-path /path/to/llava-med-v1.5-mistral-7b \
  --output experiments/outputs/zeroshot/kmve_llavamed_en.json
```

All three LLaVA-Med runners generate English reports. Translate each dataset output before
Chinese-reference NLG or clinical-semantic evaluation. The translator is dataset-agnostic and
preserves the remaining row fields:

```bash
export POE_API_KEY='...'
python -m experiments.zeroshot.local_models.llavamed.translate_reports_to_cn \
  --input experiments/outputs/zeroshot/<dataset>_llavamed_en.json \
  --output experiments/outputs/zeroshot/<dataset>_llavamed_cn.json
```

## MedGemma

Final dataset-specific entries:

```text
local_models/medgemma/run_zeroshot_medgemma_smu_hmc.py
local_models/medgemma/run_zeroshot_medgemma_kmve.py
local_models/medgemma/run_zeroshot_medgemma_zjh_ts.py
```

Example:

```bash
python -m experiments.zeroshot.local_models.medgemma.run_zeroshot_medgemma_smu_hmc \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/extracted/SMU-HMC \
  --model-path /path/to/medgemma-1.5-4b-it \
  --output experiments/outputs/zeroshot/smu_hmc_medgemma.json
```

Use `--no-quantization` when 4-bit `bitsandbytes` loading is not desired.

## KMVE method on external centers

The KMVE checkpoint and upstream `KMVE_RG` code are external dependencies. The code root must
contain `config.py`, `models/`, and `modules/`.

`--annotation` must point to the checkpoint-matched tokenizer corpus `new_thyroid_kmve.json`
(about 17 MB in the released assets). The approximately 1 MB KMVE test-set file
`new_Thyroid2.json` has a different vocabulary and will cause embedding/logit shape mismatches.

```bash
export KMVE_CODE_ROOT=/path/to/KMVE_RG
export KMVE_MODEL_PATH=/path/to/model_best.pth
export KMVE_ANNOTATION=/path/to/new_thyroid_kmve.json

python -m experiments.zeroshot.local_models.kmve.run_kmve_on_smu_hmc \
  --technical-words /path/to/key_technical_words.txt \
  --annotation "$KMVE_ANNOTATION" \
  --test-set /path/to/test_set_single.json \
  --image-root /path/to/extracted/SMU-HMC \
  --max-cases 2 \
  --output experiments/outputs/zeroshot/smu_hmc_kmve.json

python -m experiments.zeroshot.local_models.kmve.run_kmve_on_zjh_ts \
  --technical-words /path/to/key_technical_words.txt \
  --annotation "$KMVE_ANNOTATION" \
  --manifest /path/to/prepared_zjh_ts_manifest.csv \
  --max-cases 2 \
  --output experiments/outputs/zeroshot/zjh_ts_kmve.json
```

## Matrix check

```bash
python -m experiments.zeroshot.matrix
```

This checks the 8/7/8 matrix, forbids a local Qwen final row, and confirms that every listed entry
exists in the release.

Dataset migration helpers are also included:

```bash
python -m experiments.zeroshot.pack_smu_hmc_test_cases --help
python -m experiments.zeroshot.prepare_zjh_ts_manifest --help
```
