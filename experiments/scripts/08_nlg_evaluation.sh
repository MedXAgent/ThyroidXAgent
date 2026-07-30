#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "NLG metrics and bootstrap 95% CI"
ensure_output_root

evaluate_dataset() {
  local key="$1"
  local input="$2"
  local label="$3"
  local gt_policy="$4"
  local selected_ids="${5:-}"
  require_file "${input}"
  local selected_args=()
  if [[ -n "${selected_ids}" ]]; then
    selected_args=(--selected-ids "${selected_ids}")
    [[ -n "${MAX_CASES}" ]] && selected_args+=(--allow-missing-selected)
  fi
  run_cmd "${PYTHON_BIN}" -m experiments.cli evaluate-nlg \
    --input "${input}" \
    --dataset "${label}" \
    --model "${EVAL_MODEL_NAME}" \
    --gt-policy "${gt_policy}" \
    --seed "${SEED}" \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
    "${selected_args[@]}" \
    --output-dir "${OUTPUT_ROOT}/evaluation/nlg/${key}"
}

if dataset_enabled inhouse "${NLG_DATASETS}"; then
  evaluate_dataset inhouse "${NLG_INPUT_INHOUSE}" SMU-HMC "${NLG_INHOUSE_GT_POLICY:-embedded}"
fi
if dataset_enabled kmve "${NLG_DATASETS}"; then
  evaluate_dataset kmve "${NLG_INPUT_KMVE}" KMVE embedded
fi
if dataset_enabled center353 "${NLG_DATASETS}"; then
  evaluate_dataset center353 "${NLG_INPUT_CENTER353}" ZJH-TS-159 embedded
fi
if dataset_enabled zjh_ts "${NLG_DATASETS}"; then
  evaluate_dataset zjh_ts "${NLG_INPUT_ZJH_TS}" ZJH-TS embedded \
    "${PROJECT_ROOT}/experiments/manifests/zjh_ts_150_report_ids.txt"
fi

log "NLG evaluation complete"
