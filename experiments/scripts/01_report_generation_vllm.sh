#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "End-to-end report generation with GPT-OSS served by vLLM"
require_base_runtime
require_value EXPERIMENT_LLM_BASE_URL "${EXPERIMENT_LLM_BASE_URL}"
require_value EXPERIMENT_LLM_MODEL "${EXPERIMENT_LLM_MODEL}"
require_value EXPERIMENT_LLM_API_KEY "${EXPERIMENT_LLM_API_KEY}"
ensure_output_root
limit_args

export THYRG_TOOL_BACKEND=local
export THYRG_LLM_PROVIDER="${EXPERIMENT_LLM_PROVIDER}"
export THYRG_LLM_BASE_URL="${EXPERIMENT_LLM_BASE_URL}"
export THYRG_LLM_MODEL="${EXPERIMENT_LLM_MODEL}"
export THYRG_LLM_API_KEY="${EXPERIMENT_LLM_API_KEY}"
export THYRG_LLM_REQUEST_TIMEOUT_SECONDS="${EXPERIMENT_LLM_TIMEOUT}"
export TAGE_LLM_BACKEND=openai_compatible
export TAGE_LLM_BASE_URL="${EXPERIMENT_LLM_BASE_URL}"
export TAGE_LLM_MODEL="${EXPERIMENT_LLM_MODEL}"
export TAGE_LLM_API_KEY="${EXPERIMENT_LLM_API_KEY}"

runtime_root="${OUTPUT_ROOT}/report_generation/vllm"

run_dataset() {
  local dataset="$1"
  local module="$2"
  local profile="$3"
  shift 3
  local out="${runtime_root}/${dataset}"
  run_cmd mkdir -p "${out}"
  run_cmd env CUDA_VISIBLE_DEVICES="${REPORT_GENERATION_GPU}" "${PYTHON_BIN}" -m "${module}" \
    --tool-backend local \
    --llm-runtime openai_compatible \
    --report-template-profile "${profile}" \
    --output-dir "${out}" \
    --resume \
    --fail-fast \
    "${LIMIT_ARGS[@]}" \
    "$@"

}

if dataset_enabled smu_hmc "${REPORT_GENERATION_DATASETS}"; then
  require_file "${SMU_HMC_TEST_SET}"
  require_dir "${SMU_HMC_DATA_ROOT}"
  run_dataset smu_hmc experiments.report_generation.run_smu_hmc default \
    --test-set "${SMU_HMC_TEST_SET}" --data-root "${SMU_HMC_DATA_ROOT}"
fi

if dataset_enabled kmve "${REPORT_GENERATION_DATASETS}"; then
  require_file "${KMVE_TEST_SET}"
  require_dir "${KMVE_DATA_ROOT}"
  run_dataset kmve experiments.report_generation.run_kmve KMVE \
    --test-set "${KMVE_TEST_SET}" --data-root "${KMVE_DATA_ROOT}" --split test
fi

if dataset_enabled zjh_ts "${REPORT_GENERATION_DATASETS}"; then
  ensure_zjh_ts_manifest
  run_dataset zjh_ts experiments.report_generation.run_zjh_ts default \
    --manifest "${ZJH_TS_MANIFEST_PREPARED}"
fi

log "vLLM report-generation experiment complete"
echo "Structured diagnostic evidence and final reports are under: ${runtime_root}"
