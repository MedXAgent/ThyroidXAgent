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
PHASE1_GPU="0"
LLAVAMED_GPU="0"
MEDGEMMA_GPU="0"
KMVE_GPU="0"
THYCLIN_GPU="0"

# ---------- Release resources and outputs ----------
# PROJECT_ROOT is set automatically by the scripts.
MODEL_ROOT="${PROJECT_ROOT}/model_weights"
AGENT_CONFIG="${PROJECT_ROOT}/agent_config.json"
DATASET_ROOT="/path/to/ThyroidOpenDB"
# Optional article-supplement directory containing frozen historical contexts and outputs.
# It is not required for raw-data experiment reproduction.
EXPERIMENT_DATA_ROOT=""
OUTPUT_ROOT="${PROJECT_ROOT}/experiments/outputs/reproduction"
HF_HOME="/path/to/hf_cache"

# ---------- Raw datasets ----------
# Extract the three archives downloaded from ThyroidOpenDB, then set these paths.
# SMU-HMC: directory containing Batch*/case folders.
INHOUSE_DATA_ROOT="/path/to/extracted/SMU-HMC"
INHOUSE_TEST_SET="${DATASET_ROOT}/MedXAgentDatasets/SMU-HMC/test_set_single.json"

# KMVE: directory containing new_Thyroid2.json and Thyroid_report/.
KMVE_DATA_ROOT="/path/to/extracted/KMVE"
KMVE_TEST_SET="${KMVE_DATA_ROOT}/new_Thyroid2.json"
KMVE_IMAGE_ROOT="${KMVE_DATA_ROOT}/Thyroid_report"

# ZJH-TS: public fixed 150-case manifest. Scripts derive raw_image_paths from data_dir/Images.
CENTER353_MANIFEST_SOURCE="${DATASET_ROOT}/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv"
CENTER353_IMAGE_ROOT="/path/to/extracted/ZJH-TS"
CENTER353_MANIFEST_REBASED="${OUTPUT_ROOT}/manifests/zjh_ts_150_rebased.csv"

# ---------- Phase 1 LLM backbones ----------
# OpenAI-compatible mode also supports DeepSeek by changing these four values.
EXPERIMENT_LLM_PROVIDER="openai_compatible"
EXPERIMENT_LLM_BASE_URL="http://127.0.0.1:8001/v1"
EXPERIMENT_LLM_MODEL="gpt-oss-20b"
EXPERIMENT_LLM_API_KEY="${EXPERIMENT_LLM_API_KEY:-local-vllm}"
EXPERIMENT_LLM_TIMEOUT=300

# Process-local Transformers GPT-OSS path or Hugging Face model ID.
GPT_OSS_TRANSFORMERS_MODEL="${GPT_OSS_TRANSFORMERS_MODEL:-/path/to/gpt-oss-20b}"

# Dataset sets. Remove names when reproducing only selected cohorts.
PHASE1_DATASETS="inhouse kmve center353"
# Set to 1 only when EXPERIMENT_DATA_ROOT contains frozen Phase 1 contexts.
PHASE1_COMPARE=0

# ---------- Zero-shot API models ----------
POE_API_KEY="${POE_API_KEY:-}"
POE_MODEL_KEYS="gpt-4o gpt-5 gemini-2.5-pro qwen3.5-397b-a17b claude-sonnet-4.6"
POE_MAX_CONCURRENT=5
POE_REQUESTS_PER_MINUTE=30

# ---------- Local zero-shot models ----------
LLAVAMED_MODEL="/path/to/llava-med-v1.5-mistral-7b"
TRANSLATE_LLAVAMED=0            # 1: translate all three English outputs through Poe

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
NLG_INPUT_INHOUSE="${REPORT_GENERATION_RESULT_ROOT}/inhouse/generated_reports_thyrgagent_inhouse.json"
NLG_INPUT_KMVE="${REPORT_GENERATION_RESULT_ROOT}/kmve/generated_reports_thyrgagent_usdata.json"
NLG_INPUT_CENTER353="${REPORT_GENERATION_RESULT_ROOT}/center353/generated_reports_thyrgagent_center353.json"
NLG_INPUT_ZJH_TS="${REPORT_GENERATION_RESULT_ROOT}/center353/generated_reports_thyrgagent_center353.json"
NLG_DATASETS="inhouse kmve zjh_ts"
# Raw-data runs store the SMU-HMC reference report in each generated JSON item.
# Set to inhouse_csv only with the optional historical reference supplement.
NLG_INHOUSE_GT_POLICY="${NLG_INHOUSE_GT_POLICY:-embedded}"

# Fresh ThyClin structuring. Poe GPT-4o-mini remains the default.
THYCLIN_STRUCTURING_BACKEND="${THYCLIN_STRUCTURING_BACKEND:-poe}"  # poe | local_transformers
THYCLIN_MODEL="GPT-4o-mini"
THYCLIN_BASE_URL="https://api.poe.com/v1"
THYCLIN_LOCAL_MODEL="${THYCLIN_LOCAL_MODEL:-/path/to/Qwen2.5-3B-Instruct}"
THYCLIN_LOCAL_MAX_NEW_TOKENS=2048
THYCLIN_LOCAL_DEVICE_MAP="auto"
THYCLIN_DATASETS="inhouse kmve zjh_ts"
THYCLIN_MAX_CONCURRENT=5
THYCLIN_REQUESTS_PER_MINUTE=30
THYCLIN_FORCE_REFRESH=0

# ---------- Ablation and static baseline ----------
ABLATION_DATASETS="inhouse kmve zjh_ts"
RUN_STATIC_NLG=1
