#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Template-exchange table (Supplementary Table S19) from the paper's reports"
ensure_output_root
require_file "${PAPER_DATA_ROOT}/template_exchange/manifest.json"

run_cmd "${PYTHON_BIN}" -m experiments.cli paper-template-exchange \
  --paper-data "${PAPER_DATA_ROOT}" \
  --expected "${PROJECT_ROOT}/experiments/template_exchange/paper_table_expected.csv" \
  --seed "${SEED}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  --output-dir "${OUTPUT_ROOT}/paper_tables/template_exchange"

log "Template-exchange table reproduced"
