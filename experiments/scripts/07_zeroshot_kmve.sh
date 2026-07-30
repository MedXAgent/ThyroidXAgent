#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "KMVE method on external centers"
require_dir "${KMVE_CODE_ROOT}"
require_file "${KMVE_CHECKPOINT}"
require_file "${KMVE_TECHNICAL_WORDS}"
require_file "${KMVE_ANNOTATION}"
require_file "${SMU_HMC_TEST_SET}"
require_dir "${SMU_HMC_DATA_ROOT}"
ensure_zjh_ts_manifest
ensure_output_root
limit_args

out_root="${OUTPUT_ROOT}/zeroshot/kmve_method"
run_cmd mkdir -p "${out_root}"

run_cmd env CUDA_VISIBLE_DEVICES="${KMVE_GPU}" "${KMVE_PYTHON}" \
  -m experiments.zeroshot.local_models.kmve.run_kmve_on_smu_hmc \
  --kmve-code-root "${KMVE_CODE_ROOT}" \
  --model-path "${KMVE_CHECKPOINT}" \
  --technical-words "${KMVE_TECHNICAL_WORDS}" \
  --annotation "${KMVE_ANNOTATION}" \
  --test-set "${SMU_HMC_TEST_SET}" \
  --image-root "${SMU_HMC_DATA_ROOT}" \
  "${LIMIT_ARGS[@]}" \
  --output "${out_root}/smu_hmc.json"

run_cmd env CUDA_VISIBLE_DEVICES="${KMVE_GPU}" "${KMVE_PYTHON}" \
  -m experiments.zeroshot.local_models.kmve.run_kmve_on_zjh_ts \
  --kmve-code-root "${KMVE_CODE_ROOT}" \
  --model-path "${KMVE_CHECKPOINT}" \
  --technical-words "${KMVE_TECHNICAL_WORDS}" \
  --annotation "${KMVE_ANNOTATION}" \
  --manifest "${ZJH_TS_MANIFEST_PREPARED}" \
  "${LIMIT_ARGS[@]}" \
  --output "${out_root}/zjh_ts.json"

log "KMVE external-center experiment complete"
