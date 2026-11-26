#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "NLG metrics and bootstrap 95% CI"
ensure_output_root

evaluate_dataset() {
  local key="$1"
  local input="$2"
  local label="$3"
  require_file "${input}"
  local reference_args=()
  if [[ "${key}" == "smu_hmc" && -n "${NLG_REFERENCE_SMU_HMC:-}" ]]; then
    require_file "${NLG_REFERENCE_SMU_HMC}"
    reference_args=(--reference-csv "${NLG_REFERENCE_SMU_HMC}")
  fi
  run_cmd "${PYTHON_BIN}" -m experiments.cli evaluate-nlg \
    --input "${input}" \
    --dataset "${label}" \
    --model "${EVAL_MODEL_NAME}" \
    --seed "${SEED}" \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
    --output-dir "${OUTPUT_ROOT}/evaluation/nlg/${key}" \
    ${reference_args[@]+"${reference_args[@]}"}
}

if dataset_enabled smu_hmc "${NLG_DATASETS}"; then
  evaluate_dataset smu_hmc "${NLG_INPUT_SMU_HMC}" SMU-HMC
fi
if dataset_enabled kmve "${NLG_DATASETS}"; then
  evaluate_dataset kmve "${NLG_INPUT_KMVE}" KMVE
fi
if dataset_enabled zjh_ts "${NLG_DATASETS}"; then
  evaluate_dataset zjh_ts "${NLG_INPUT_ZJH_TS}" ZJH-TS
fi

log "NLG evaluation complete"
