#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "MedGemma zero-shot generation"
require_value MEDGEMMA_MODEL "${MEDGEMMA_MODEL}"
require_file "${INHOUSE_TEST_SET}"
require_dir "${INHOUSE_DATA_ROOT}"
require_file "${KMVE_TEST_SET}"
require_dir "${KMVE_IMAGE_ROOT}"
ensure_center353_manifest
ensure_output_root
limit_args

quant_args=()
if [[ "${MEDGEMMA_NO_QUANTIZATION:-0}" == "1" ]]; then
  quant_args=(--no-quantization)
fi

out_root="${OUTPUT_ROOT}/zeroshot/medgemma"
run_cmd mkdir -p "${out_root}"

run_cmd env CUDA_VISIBLE_DEVICES="${MEDGEMMA_GPU}" "${MEDGEMMA_PYTHON}" \
  -m experiments.zeroshot.local_models.medgemma.run_zeroshot_medgemma \
  --test-set "${INHOUSE_TEST_SET}" \
  --data-root "${INHOUSE_DATA_ROOT}" \
  --model-path "${MEDGEMMA_MODEL}" \
  "${LIMIT_ARGS[@]}" "${quant_args[@]}" \
  --output "${out_root}/smu_hmc.json"

run_cmd env CUDA_VISIBLE_DEVICES="${MEDGEMMA_GPU}" "${MEDGEMMA_PYTHON}" \
  -m experiments.zeroshot.local_models.medgemma.run_zeroshot_usdata \
  --test-set "${KMVE_TEST_SET}" \
  --image-root "${KMVE_IMAGE_ROOT}" \
  --model-path "${MEDGEMMA_MODEL}" \
  "${LIMIT_ARGS[@]}" "${quant_args[@]}" \
  --output "${out_root}/kmve.json"

run_cmd env CUDA_VISIBLE_DEVICES="${MEDGEMMA_GPU}" "${MEDGEMMA_PYTHON}" \
  -m experiments.zeroshot.local_models.medgemma.run_zeroshot_medgemma_center353 \
  --manifest "${CENTER353_MANIFEST_REBASED}" \
  --model-path "${MEDGEMMA_MODEL}" \
  "${LIMIT_ARGS[@]}" "${quant_args[@]}" \
  --output "${out_root}/zjh_ts.json"

log "MedGemma zero-shot experiment complete"
