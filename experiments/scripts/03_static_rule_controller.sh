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
  run_cmd env CUDA_VISIBLE_DEVICES="${PHASE1_GPU}" "${PYTHON_BIN}" -m experiments.cli static-controller \
    --dataset "${dataset}" \
    --report-template-profile "${profile}" \
    --output-dir "${out}" \
    --fail-fast \
    "${LIMIT_ARGS[@]}" \
    "$@"

  if [[ "${RUN_STATIC_NLG:-1}" == "1" ]]; then
    local gt_policy="embedded"
    [[ "${dataset}" == "inhouse" ]] && gt_policy="${NLG_INHOUSE_GT_POLICY:-embedded}"
    run_cmd "${PYTHON_BIN}" -m experiments.cli evaluate-nlg \
      --input "${out}/generated_reports_static_rule_controller_${dataset}.json" \
      --dataset "${label}" \
      --model StaticRuleController \
      --gt-policy "${gt_policy}" \
      --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
      --output-dir "${out}/evaluation_nlg"
  fi
}

require_file "${INHOUSE_TEST_SET}"
require_dir "${INHOUSE_DATA_ROOT}"
run_static inhouse default SMU-HMC \
  --inhouse-test-set "${INHOUSE_TEST_SET}" --inhouse-data-root "${INHOUSE_DATA_ROOT}"

require_file "${KMVE_TEST_SET}"
require_dir "${KMVE_DATA_ROOT}"
run_static usdata KMVE KMVE \
  --usdata-test-set "${KMVE_TEST_SET}" --usdata-data-root "${KMVE_DATA_ROOT}" --usdata-split test

ensure_center353_manifest
run_static center353 default ZJH-TS \
  --center353-manifest "${CENTER353_MANIFEST_REBASED}"

log "Static Rule Controller experiment complete"
