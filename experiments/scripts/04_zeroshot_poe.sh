#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Final Poe zero-shot model matrix"
require_value POE_API_KEY "${POE_API_KEY}"
ensure_output_root
ensure_center353_manifest
limit_args

export POE_API_KEY
out_root="${OUTPUT_ROOT}/zeroshot/poe"
run_cmd mkdir -p "${out_root}"

for model_key in ${POE_MODEL_KEYS}; do
  require_file "${INHOUSE_TEST_SET}"
  require_dir "${INHOUSE_DATA_ROOT}"
  run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.poe.poe_zeroshot_inhouse \
    --test-set "${INHOUSE_TEST_SET}" \
    --data-root "${INHOUSE_DATA_ROOT}" \
    --model-key "${model_key}" \
    --transport auto \
    --max-concurrent "${POE_MAX_CONCURRENT}" \
    --requests-per-minute "${POE_REQUESTS_PER_MINUTE}" \
    "${LIMIT_ARGS[@]}" \
    --output "${out_root}/smu_hmc_${model_key}.json"

  require_file "${KMVE_TEST_SET}"
  require_dir "${KMVE_DATA_ROOT}"
  run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.poe.poe_zeroshot_kmve \
    --manifest "${KMVE_TEST_SET}" \
    --data-root "${KMVE_DATA_ROOT}" \
    --model-key "${model_key}" \
    --transport auto \
    --max-concurrent "${POE_MAX_CONCURRENT}" \
    --requests-per-minute "${POE_REQUESTS_PER_MINUTE}" \
    "${LIMIT_ARGS[@]}" \
    --output "${out_root}/kmve_${model_key}.json"

  run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.poe.poe_zeroshot_center353 \
    --manifest "${CENTER353_MANIFEST_REBASED}" \
    --model-key "${model_key}" \
    --transport auto \
    --max-concurrent "${POE_MAX_CONCURRENT}" \
    --requests-per-minute "${POE_REQUESTS_PER_MINUTE}" \
    "${LIMIT_ARGS[@]}" \
    --output "${out_root}/zjh_ts_${model_key}.json"
done

log "Poe zero-shot generation complete"
echo "Note: the final ZJH-TS Qwen paper row uses the archived rerun02 output, not a fresh API run."
