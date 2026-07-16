#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "LLaVA-Med zero-shot generation"
require_value LLAVAMED_MODEL "${LLAVAMED_MODEL}"
require_file "${INHOUSE_TEST_SET}"
require_dir "${INHOUSE_DATA_ROOT}"
require_file "${KMVE_TEST_SET}"
require_dir "${KMVE_IMAGE_ROOT}"
ensure_center353_manifest
ensure_output_root
limit_args

out_root="${OUTPUT_ROOT}/zeroshot/llavamed"
run_cmd mkdir -p "${out_root}"

run_cmd env CUDA_VISIBLE_DEVICES="${LLAVAMED_GPU}" "${LLAVAMED_PYTHON}" \
  -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed \
  --test-set "${INHOUSE_TEST_SET}" \
  --data-root "${INHOUSE_DATA_ROOT}" \
  --model-path "${LLAVAMED_MODEL}" \
  "${LIMIT_ARGS[@]}" \
  --output "${out_root}/smu_hmc_en.json"

run_cmd env CUDA_VISIBLE_DEVICES="${LLAVAMED_GPU}" "${LLAVAMED_PYTHON}" \
  -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed_usdata \
  --test-set "${KMVE_TEST_SET}" \
  --image-root "${KMVE_IMAGE_ROOT}" \
  --model-path "${LLAVAMED_MODEL}" \
  "${LIMIT_ARGS[@]}" \
  --output "${out_root}/kmve_en.json"

run_cmd env CUDA_VISIBLE_DEVICES="${LLAVAMED_GPU}" "${LLAVAMED_PYTHON}" \
  -m experiments.zeroshot.local_models.llavamed.run_zeroshot_llavamed_center353 \
  --manifest "${CENTER353_MANIFEST_REBASED}" \
  --model-path "${LLAVAMED_MODEL}" \
  "${LIMIT_ARGS[@]}" \
  --output "${out_root}/zjh_ts_en.json"

if [[ "${TRANSLATE_LLAVAMED:-0}" == "1" ]]; then
  require_value POE_API_KEY "${POE_API_KEY}"
  export POE_API_KEY
  for dataset in smu_hmc kmve zjh_ts; do
    run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.local_models.llavamed.translate_reports_to_cn \
      --input "${out_root}/${dataset}_en.json" \
      --output "${out_root}/${dataset}_cn.json"
  done
else
  echo "Translation skipped. Set TRANSLATE_LLAVAMED=1 after configuring POE_API_KEY."
fi

log "LLaVA-Med zero-shot experiment complete"
