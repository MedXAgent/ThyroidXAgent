#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Supplementary Tables S15 and S16 (clinical semantic metrics) from the paper's structured reports"
ensure_output_root
require_file "${PAPER_DATA_ROOT}/clinical/manifest.json"

run_cmd "${PYTHON_BIN}" -m experiments.cli paper-clinical-tables \
  --package "${PAPER_DATA_ROOT}/clinical" \
  --expected "${PROJECT_ROOT}/experiments/evaluation/clinical_semantic/paper_tables_expected.csv" \
  --seed "${SEED}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  --output-dir "${OUTPUT_ROOT}/paper_tables/clinical"

log "Supplementary clinical semantic tables reproduced"
