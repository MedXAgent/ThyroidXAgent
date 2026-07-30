# Final Zero-shot and Comparison-model Matrix

This directory contains the generation code for the final SMU-HMC, KMVE, and ZJH-TS comparison
models. The authoritative row-level inventory is `MODEL_MATRIX.csv`.

## Model coverage

| Model | SMU-HMC | KMVE | ZJH-TS |
|---|---|---|---|
| GPT-4o | Poe | Poe | Poe |
| GPT-5 | Poe | Poe | Poe |
| Gemini 2.5 Pro | Poe | Poe | Poe |
| Qwen3.5 Plus | Poe | Poe | Poe, final rerun02 |
| Claude Sonnet 4.6 | Poe | Poe | Poe |
| LLaVA-Med | Local | Local | Local |
| MedGemma | Local | Local | Local |
| KMVE | Local | Not evaluated | Local |

SMU-HMC and ZJH-TS have eight comparison models. KMVE has seven because the KMVE method is not
compared with itself. Local Qwen3.5-27B is intentionally absent: the final Qwen rows use Poe
`qwen3.5-397b-a17b`.

## Poe models

The portable entrypoint is:

```bash
python -m experiments.cli zeroshot-poe --help
```

Final model keys and Poe bot names:

```text
gpt-4o                 -> GPT-4o
gpt-5                  -> gpt-5-chat
gemini-2.5-pro         -> Gemini-2.5-Pro
qwen3.5-397b-a17b      -> qwen3.5-397b-a17b
claude-sonnet-4.6      -> Claude-Sonnet-4.6
```

The runner automatically preserves the finalized dataset policy:

- SMU-HMC: frozen full-report prompt, random five images, seed 42.
- KMVE: frozen findings-only prompt, first 15 available images.
- ZJH-TS: SMU-HMC full-report prompt, random five images, seed 42.
- Historical transport: Poe protocol for GPT/Gemini/Qwen; OpenAI-compatible Poe endpoint for Claude.
- Gemini: `thinking_budget=0`; Claude: `reasoning_effort=none`.
- Historical throughput defaults: 20 concurrent requests and 150 requests/minute.

Example for ZJH-TS Qwen:

```bash
export POE_API_KEY='...'

python -m experiments.zeroshot.rebase_center353_manifest \
  --input /path/to/ThyroidOpenDB/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv \
  --image-root /path/to/extracted/ZJH-TS \
  --output experiments/outputs/manifests/zjh_ts_150_rebased.csv

python -m experiments.cli zeroshot-poe \
  --dataset center353 \
  --manifest experiments/outputs/manifests/zjh_ts_150_rebased.csv \
  --model-key qwen3.5-397b-a17b \
  --seed 42 \
  --output experiments/outputs/zeroshot/zjh_ts_qwen.json
```

Run once per model key. A provider bot name can be overridden with `--model`. The final ZJH-TS
Qwen paper row uses the archived rerun02 output, not a fresh API run.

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
TRANSLATE_LLAVAMED=0
```

Run all three datasets with the release script:

```bash
bash experiments/scripts/05_zeroshot_llavamed.sh
```

Dataset-specific Python entries are:

```text
local_models/llavamed/run_zeroshot_llavamed.py
local_models/llavamed/run_zeroshot_llavamed_usdata.py
local_models/llavamed/run_zeroshot_llavamed_center353.py
```

Examples:

```bash
python -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/ReportData_ROI \
  --model-path /path/to/llava-med-v1.5-mistral-7b \
  --output experiments/outputs/zeroshot/smu_hmc_llavamed.json

python -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed_usdata \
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
local_models/medgemma/run_zeroshot_medgemma.py
local_models/medgemma/run_zeroshot_usdata.py
local_models/medgemma/run_zeroshot_medgemma_center353.py
```

Example:

```bash
python -m experiments.zeroshot.local_models.medgemma.run_zeroshot_medgemma \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/ReportData_ROI \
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
  --image-root /path/to/ReportData_ROI \
  --max-cases 2 \
  --output experiments/outputs/zeroshot/smu_hmc_kmve.json

python -m experiments.zeroshot.local_models.kmve.run_kmve_on_zjh_ts \
  --technical-words /path/to/key_technical_words.txt \
  --annotation "$KMVE_ANNOTATION" \
  --manifest /path/to/rebased_center353_manifest.csv \
  --report-ids experiments/manifests/zjh_ts_150_report_ids.txt \
  --max-cases 2 \
  --output experiments/outputs/zeroshot/zjh_ts_kmve.json
```

## Validation

```bash
python -m experiments.zeroshot.matrix
```

This checks the 8/7/8 matrix, forbids a local Qwen final row, and confirms that every listed entry
exists in the release.

Dataset migration helpers are also included:

```bash
python -m experiments.zeroshot.pack_inhouse_test_cases --help
python -m experiments.zeroshot.rebase_center353_manifest --help
```
