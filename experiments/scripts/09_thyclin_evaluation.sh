#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Fresh ThyClin clinical-semantic evaluation"
ensure_output_root
clinical_limit_args

if [[ "${THYCLIN_STRUCTURING_BACKEND}" == "poe" ]]; then
  require_value POE_API_KEY "${POE_API_KEY}"
  export POE_API_KEY
elif [[ "${THYCLIN_STRUCTURING_BACKEND}" == "local_transformers" ]]; then
  require_value THYCLIN_LOCAL_MODEL "${THYCLIN_LOCAL_MODEL}"
else
  echo "Unsupported THYCLIN_STRUCTURING_BACKEND: ${THYCLIN_STRUCTURING_BACKEND}" >&2
  exit 2
fi

evaluate_dataset() {
  local key="$1"
  local input="$2"
  local label="$3"
  require_file "${input}"
  local out="${OUTPUT_ROOT}/evaluation/thyclin/${THYCLIN_STRUCTURING_BACKEND}/${key}"
  local per_case="${out}/per_case_scores.csv"
  local cache="${out}/structuring_cache.json"
  local refresh_args=()
  local selected_args=()
  [[ "${THYCLIN_FORCE_REFRESH:-0}" == "1" ]] && refresh_args=(--force-refresh)
  [[ "${key}" == "zjh_ts" ]] && selected_args=(--selected-ids "${PROJECT_ROOT}/experiments/manifests/zjh_ts_150_report_ids.txt")

  run_cmd mkdir -p "${out}"
  local backend_args=(--structuring-backend "${THYCLIN_STRUCTURING_BACKEND}")
  if [[ "${THYCLIN_STRUCTURING_BACKEND}" == "local_transformers" ]]; then
    backend_args+=(
      --local-model-path "${THYCLIN_LOCAL_MODEL}"
      --local-max-new-tokens "${THYCLIN_LOCAL_MAX_NEW_TOKENS}"
      --local-device-map "${THYCLIN_LOCAL_DEVICE_MAP}"
    )
  fi

  run_cmd env CUDA_VISIBLE_DEVICES="${THYCLIN_GPU}" "${PYTHON_BIN}" -m experiments.cli evaluate-clinical \
    --input "${input}" \
    --dataset "${label}" \
    --output-model "${EVAL_MODEL_NAME}" \
    --output "${per_case}" \
    --cache-file "${cache}" \
    --api-key-env POE_API_KEY \
    --base-url "${THYCLIN_BASE_URL}" \
    --model "${THYCLIN_MODEL}" \
    --max-concurrent "${THYCLIN_MAX_CONCURRENT}" \
    --requests-per-minute "${THYCLIN_REQUESTS_PER_MINUTE}" \
    "${backend_args[@]}" "${CLINICAL_LIMIT_ARGS[@]}" "${refresh_args[@]}"

  run_cmd "${PYTHON_BIN}" -m experiments.cli bootstrap-clinical \
    --input "${per_case}" \
    --dataset "${label}" \
    --model "${EVAL_MODEL_NAME}" \
    --seed "${SEED}" \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
    "${selected_args[@]}" \
    --output-dir "${out}/bootstrap"
}

if dataset_enabled inhouse "${THYCLIN_DATASETS}"; then
  evaluate_dataset inhouse "${NLG_INPUT_INHOUSE}" SMU-HMC
fi
if dataset_enabled kmve "${THYCLIN_DATASETS}"; then
  evaluate_dataset kmve "${NLG_INPUT_KMVE}" KMVE
fi
if dataset_enabled center353 "${THYCLIN_DATASETS}"; then
  evaluate_dataset center353 "${NLG_INPUT_CENTER353}" ZJH-TS-159
fi
if dataset_enabled zjh_ts "${THYCLIN_DATASETS}"; then
  evaluate_dataset zjh_ts "${NLG_INPUT_ZJH_TS}" ZJH-TS
fi

log "ThyClin evaluation complete"
echo "Fresh LLM structuring is stochastic; archived paper rows remain authoritative."
