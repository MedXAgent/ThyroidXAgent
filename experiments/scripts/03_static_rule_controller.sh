#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Static Rule Controller baseline"
require_base_runtime
ensure_output_root
limit_args

run_static() {
  local dataset="$1"
  local profile="$2"
  local label="$3"
  shift 3
  local out="${OUTPUT_ROOT}/static_controller/${dataset}"
  run_cmd mkdir -p "${out}"
  run_cmd env CUDA_VISIBLE_DEVICES="${REPORT_GENERATION_GPU}" "${PYTHON_BIN}" -m experiments.cli static-controller \
    --dataset "${dataset}" \
    --report-template-profile "${profile}" \
    --output-dir "${out}" \
    --fail-fast \
    "${LIMIT_ARGS[@]}" \
    "$@"

  if [[ "${RUN_STATIC_NLG:-1}" == "1" ]]; then
    run_cmd "${PYTHON_BIN}" -m experiments.cli evaluate-nlg \
      --input "${out}/generated_reports_static_rule_controller_${dataset}.json" \
      --dataset "${label}" \
      --model StaticRuleController \
      --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
      --output-dir "${out}/evaluation_nlg"
  fi
}

require_file "${SMU_HMC_TEST_SET}"
require_dir "${SMU_HMC_DATA_ROOT}"
run_static smu_hmc default SMU-HMC \
  --smu-hmc-test-set "${SMU_HMC_TEST_SET}" --smu-hmc-data-root "${SMU_HMC_DATA_ROOT}"

require_file "${KMVE_TEST_SET}"
require_dir "${KMVE_DATA_ROOT}"
run_static kmve KMVE KMVE \
  --kmve-test-set "${KMVE_TEST_SET}" --kmve-data-root "${KMVE_DATA_ROOT}" --kmve-split test

ensure_zjh_ts_manifest
run_static zjh_ts default ZJH-TS \
  --zjh-ts-manifest "${ZJH_TS_MANIFEST_PREPARED}"

log "Static Rule Controller experiment complete"
