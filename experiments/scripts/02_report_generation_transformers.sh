#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "End-to-end report generation with process-local Transformers GPT-OSS"
require_base_runtime
require_value GPT_OSS_TRANSFORMERS_MODEL "${GPT_OSS_TRANSFORMERS_MODEL}"
ensure_output_root
limit_args

export THYRG_TOOL_BACKEND=local
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

runtime_root="${OUTPUT_ROOT}/report_generation/transformers"

run_dataset() {
  local dataset="$1"
  local module="$2"
  local profile="$3"
  shift 3
  local out="${runtime_root}/${dataset}"
  run_cmd mkdir -p "${out}"
  run_cmd env CUDA_VISIBLE_DEVICES="${PHASE1_GPU}" "${PYTHON_BIN}" -m "${module}" \
    --tool-backend local \
    --transformers-model-path "${GPT_OSS_TRANSFORMERS_MODEL}" \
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
  run_dataset inhouse experiments.report_generation.run_inhouse_transformers default \
    --test-set "${INHOUSE_TEST_SET}" --data-root "${INHOUSE_DATA_ROOT}"
fi

if dataset_enabled kmve "${PHASE1_DATASETS}"; then
  require_file "${KMVE_TEST_SET}"
  require_dir "${KMVE_DATA_ROOT}"
  run_dataset kmve experiments.report_generation.run_usdata_transformers KMVE \
    --test-set "${KMVE_TEST_SET}" --data-root "${KMVE_DATA_ROOT}" --split test
fi

if dataset_enabled center353 "${PHASE1_DATASETS}"; then
  ensure_center353_manifest
  run_dataset center353 experiments.report_generation.run_center353_transformers default \
    --manifest "${CENTER353_MANIFEST_REBASED}"
fi

log "Transformers report-generation experiment complete"
echo "Phase 1 contexts and final reports are under: ${runtime_root}"
