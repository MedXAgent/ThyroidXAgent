#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Cumulative tool-ablation generation and NLG evaluation"
require_dir "${REPORT_GENERATION_RESULT_ROOT}"
ensure_output_root
limit_args

ablation_root="${OUTPUT_ROOT}/ablation"
generate_args=(
  --dataset ${ABLATION_DATASETS}
  --structured-evidence-root "${REPORT_GENERATION_RESULT_ROOT}"
  --output-root "${ablation_root}"
)
if [[ -n "${MAX_CASES}" ]]; then
  generate_args+=(--max-cases "${MAX_CASES}")
fi

run_cmd "${PYTHON_BIN}" -m experiments.cli ablation-generate "${generate_args[@]}"
reference_args=()
if [[ -n "${NLG_REFERENCE_SMU_HMC:-}" ]]; then
  require_file "${NLG_REFERENCE_SMU_HMC}"
  reference_args=(--smu-hmc-reference-csv "${NLG_REFERENCE_SMU_HMC}")
fi
run_cmd "${PYTHON_BIN}" -m experiments.cli ablation-evaluate \
  --dataset ${ABLATION_DATASETS} \
  --input-root "${ablation_root}" \
  --output-root "${ablation_root}/evaluation_nlg" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  ${reference_args[@]+"${reference_args[@]}"}

log "Tool-ablation experiment complete"
