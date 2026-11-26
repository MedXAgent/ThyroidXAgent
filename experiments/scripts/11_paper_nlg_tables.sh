#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Supplementary Tables S14, S16 (lexical metrics) and S17 from the paper's reports"
ensure_output_root
require_file "${PAPER_DATA_ROOT}/nlg/manifest.json"

run_cmd "${PYTHON_BIN}" -m experiments.cli paper-nlg-tables \
  --package "${PAPER_DATA_ROOT}/nlg" \
  --expected "${PROJECT_ROOT}/experiments/evaluation/nlg/paper_tables_expected.csv" \
  --seed "${SEED}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
  --output-dir "${OUTPUT_ROOT}/paper_tables/nlg"

log "Supplementary NLG tables reproduced"
