#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Cumulative tool-ablation generation and NLG evaluation"
require_dir "${REPORT_GENERATION_RESULT_ROOT}"
ensure_output_root
limit_args

ablation_root="${OUTPUT_ROOT}/ablation"
generate_args=(
  --dataset ${ABLATION_DATASETS}
  --phase1-root "${REPORT_GENERATION_RESULT_ROOT}"
  --output-root "${ablation_root}"
)
if [[ -n "${MAX_CASES}" ]]; then
  generate_args+=(--max-cases "${MAX_CASES}")
fi

run_cmd "${PYTHON_BIN}" -m experiments.cli ablation-generate "${generate_args[@]}"
run_cmd "${PYTHON_BIN}" -m experiments.cli ablation-evaluate \
  --dataset ${ABLATION_DATASETS} \
  --input-root "${ablation_root}" \
  --output-root "${ablation_root}/evaluation_nlg" \
  --inhouse-gt-policy "${NLG_INHOUSE_GT_POLICY:-embedded}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}"

log "Tool-ablation experiment complete"
