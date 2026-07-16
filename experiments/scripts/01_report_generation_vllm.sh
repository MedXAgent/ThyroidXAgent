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
  run_cmd env CUDA_VISIBLE_DEVICES="${PHASE1_GPU}" "${PYTHON_BIN}" -m "${module}" \
    --tool-backend local \
    --llm-runtime openai_compatible \
    --report-template-profile "${profile}" \
    --output-dir "${out}" \
    --resume \
    --fail-fast \
    "${LIMIT_ARGS[@]}" \
    "$@"

  if [[ "${PHASE1_COMPARE:-1}" == "1" ]]; then
    run_cmd "${PYTHON_BIN}" -m experiments.report_generation.compare_phase1 \
      --reference-dir "${EXPERIMENT_DATA_ROOT}/inputs/phase1_contexts/${dataset}" \
      --candidate-dir "${out}/phase1_contexts" \
      "${LIMIT_ARGS[@]}" \
      --output "${out}/phase1_comparison.json"
  fi
}

if dataset_enabled inhouse "${PHASE1_DATASETS}"; then
  require_file "${INHOUSE_TEST_SET}"
  require_dir "${INHOUSE_DATA_ROOT}"
  run_dataset inhouse experiments.report_generation.run_inhouse default \
    --test-set "${INHOUSE_TEST_SET}" --data-root "${INHOUSE_DATA_ROOT}"
fi

if dataset_enabled kmve "${PHASE1_DATASETS}"; then
  require_file "${KMVE_TEST_SET}"
  require_dir "${KMVE_DATA_ROOT}"
  run_dataset kmve experiments.report_generation.run_usdata KMVE \
    --test-set "${KMVE_TEST_SET}" --data-root "${KMVE_DATA_ROOT}" --split test
fi

if dataset_enabled center353 "${PHASE1_DATASETS}"; then
  ensure_center353_manifest
  run_dataset center353 experiments.report_generation.run_center353 default \
    --manifest "${CENTER353_MANIFEST_REBASED}"
fi

log "vLLM report-generation experiment complete"
echo "Phase 1 contexts and final reports are under: ${runtime_root}"
