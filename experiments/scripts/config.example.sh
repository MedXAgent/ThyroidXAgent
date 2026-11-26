#!/usr/bin/env bash
# Copy this file to config.local.sh and edit the values below.
# Secrets and local paths in config.local.sh are ignored by Git.

# ---------- Full reproduction policy ----------
# Leave MAX_CASES empty to run every case in each cohort.
MAX_CASES=""
BOOTSTRAP_SAMPLES=10000
SEED=42

# Python executables. For reproducible runs, use absolute interpreter paths from
# environments/thyroid_agent.yml and environments/llava_med.yml.
PYTHON_BIN="python"
LLAVAMED_PYTHON="python"
MEDGEMMA_PYTHON="python"
KMVE_PYTHON="python"

# GPU IDs visible to each process.
REPORT_GENERATION_GPU="0"
LLAVAMED_GPU="0"
MEDGEMMA_GPU="0"
KMVE_GPU="0"
THYCLIN_GPU="0"

# ---------- Release resources and outputs ----------
# PROJECT_ROOT is set automatically by the scripts.
MODEL_ROOT="${PROJECT_ROOT}/model_weights"
AGENT_CONFIG="${PROJECT_ROOT}/agent_config.json"
DATASET_ROOT="/path/to/ThyroidOpenDB"
OUTPUT_ROOT="${PROJECT_ROOT}/experiments/outputs/reproduction"
HF_HOME="/path/to/hf_cache"

# ---------- Raw datasets ----------
# Extract the three archives downloaded from ThyroidOpenDB, then set these paths.
# SMU-HMC: directory containing Batch*/case folders.
SMU_HMC_DATA_ROOT="/path/to/extracted/SMU-HMC"
SMU_HMC_TEST_SET="${DATASET_ROOT}/MedXAgentDatasets/SMU-HMC/test_set_single.json"

# KMVE: directory containing new_Thyroid2.json and Thyroid_report/.
KMVE_DATA_ROOT="/path/to/extracted/KMVE"
KMVE_TEST_SET="${KMVE_DATA_ROOT}/new_Thyroid2.json"
KMVE_IMAGE_ROOT="${KMVE_DATA_ROOT}/Thyroid_report"

# ZJH-TS: public fixed 150-case manifest. Scripts derive raw_image_paths from data_dir/Images.
ZJH_TS_MANIFEST_SOURCE="${DATASET_ROOT}/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv"
ZJH_TS_IMAGE_ROOT="/path/to/extracted/ZJH-TS"
ZJH_TS_MANIFEST_PREPARED="${OUTPUT_ROOT}/prepared_inputs/zjh_ts_manifest.csv"

# ---------- Agent LLM backbones ----------
# OpenAI-compatible mode also supports DeepSeek by changing these four values.
EXPERIMENT_LLM_PROVIDER="openai_compatible"
EXPERIMENT_LLM_BASE_URL="http://127.0.0.1:8001/v1"
EXPERIMENT_LLM_MODEL="gpt-oss-20b"
EXPERIMENT_LLM_API_KEY="${EXPERIMENT_LLM_API_KEY:-local-vllm}"
EXPERIMENT_LLM_TIMEOUT=300

# Process-local Transformers GPT-OSS path or Hugging Face model ID.
GPT_OSS_TRANSFORMERS_MODEL="${GPT_OSS_TRANSFORMERS_MODEL:-/path/to/gpt-oss-20b}"

# Dataset sets. Remove names when reproducing only selected cohorts.
REPORT_GENERATION_DATASETS="smu_hmc kmve zjh_ts"

# ---------- Zero-shot API models ----------
POE_API_KEY="${POE_API_KEY:-}"
POE_MODEL_KEYS="gpt-4o gpt-5 gemini-2.5-pro qwen3.5-397b-a17b claude-sonnet-4.6"
POE_MAX_CONCURRENT=5
POE_REQUESTS_PER_MINUTE=30

# ---------- Local zero-shot models ----------
LLAVAMED_MODEL="/path/to/llava-med-v1.5-mistral-7b"
TRANSLATE_LLAVAMED=1            # 1: translate the English outputs to Chinese through Poe (GPT-4o-mini);
                                # the paper evaluates these *_cn.json files. 0 skips translation.

MEDGEMMA_MODEL="/path/to/medgemma-1.5-4b-it"
MEDGEMMA_NO_QUANTIZATION=0      # 1: disable bitsandbytes 4-bit loading

# KMVE is evaluated only on the two external centers.
KMVE_CODE_ROOT="/path/to/KMVE_RG"
KMVE_CHECKPOINT="${MODEL_ROOT}/kmve_rag/models/model_best.pth"
KMVE_TECHNICAL_WORDS="${MODEL_ROOT}/kmve_rag/key_technical_words.txt"
# Must match the checkpoint vocabulary; do not use the KMVE test-set new_Thyroid2.json.
KMVE_ANNOTATION="${MODEL_ROOT}/kmve_rag/new_thyroid_kmve.json"

# ---------- Evaluation inputs ----------
# Recommended default: reports produced by 02_report_generation_transformers.sh.
# Change to "vllm" after running 01_report_generation_vllm.sh.
REPORT_GENERATION_RUNTIME="${REPORT_GENERATION_RUNTIME:-transformers}"
REPORT_GENERATION_RESULT_ROOT="${OUTPUT_ROOT}/report_generation/${REPORT_GENERATION_RUNTIME}"
EVAL_MODEL_NAME="ThyroidXAgent"
NLG_INPUT_SMU_HMC="${REPORT_GENERATION_RESULT_ROOT}/smu_hmc/generated_reports_thyrgagent_smu_hmc.json"
NLG_INPUT_KMVE="${REPORT_GENERATION_RESULT_ROOT}/kmve/generated_reports_thyrgagent_kmve.json"
NLG_INPUT_ZJH_TS="${REPORT_GENERATION_RESULT_ROOT}/zjh_ts/generated_reports_thyrgagent_zjh_ts.json"
NLG_DATASETS="smu_hmc kmve zjh_ts"
# Pre-tokenized SMU-HMC reference reports used in the paper for all methods (paper data package, nlg/references/).
# Leave empty to use the reference stored with each result.
NLG_REFERENCE_SMU_HMC="${NLG_REFERENCE_SMU_HMC:-}"
# Fresh ThyClin structuring. Poe GPT-4o-mini remains the default.
THYCLIN_STRUCTURING_BACKEND="${THYCLIN_STRUCTURING_BACKEND:-poe}"  # poe | local_transformers
THYCLIN_MODEL="GPT-4o-mini"
THYCLIN_BASE_URL="https://api.poe.com/v1"
THYCLIN_LOCAL_MODEL="${THYCLIN_LOCAL_MODEL:-/path/to/Qwen2.5-3B-Instruct}"
THYCLIN_LOCAL_MAX_NEW_TOKENS=2048
THYCLIN_LOCAL_DEVICE_MAP="auto"
THYCLIN_DATASETS="smu_hmc kmve zjh_ts"
THYCLIN_MAX_CONCURRENT=5
THYCLIN_REQUESTS_PER_MINUTE=30
THYCLIN_FORCE_REFRESH=0

# ---------- Supplementary tables from the paper's reports ----------
# Paper data package (the archived reports and references behind the supplementary tables).
PAPER_DATA_ROOT="${PAPER_DATA_ROOT:-/path/to/ThyroidXAgent_paper_data}"
# Clinician ratings of the ThyClinScore validation (human-subject data, available on request; see Data availability).
CLINICIAN_RATINGS="${CLINICIAN_RATINGS:-}"

# ---------- Ablation and static baseline ----------
ABLATION_DATASETS="smu_hmc kmve zjh_ts"
RUN_STATIC_NLG=1
