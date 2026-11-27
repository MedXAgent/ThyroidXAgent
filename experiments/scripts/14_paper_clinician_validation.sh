#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Validation of ThyClinScore against clinician ratings (Supplementary Table S18)"
ensure_output_root
require_value CLINICIAN_RATINGS "${CLINICIAN_RATINGS:-}"
require_file "${CLINICIAN_RATINGS}"
require_file "${PAPER_DATA_ROOT}/clinician_validation/structured_pairs.json"

run_cmd "${PYTHON_BIN}" -m experiments.cli paper-clinician-validation \
  --structured-pairs "${PAPER_DATA_ROOT}/clinician_validation/structured_pairs.json" \
  --ratings "${CLINICIAN_RATINGS}" \
  --expected "${PROJECT_ROOT}/experiments/clinician_validation/paper_table_expected.csv" \
  --seed "${SEED}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  --output-dir "${OUTPUT_ROOT}/paper_tables/clinician_validation"

log "Clinician-validation table reproduced"
