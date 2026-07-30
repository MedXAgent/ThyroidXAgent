#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Verify release assets and configuration"
require_base_runtime
require_dir "${EXPERIMENT_DATA_ROOT}"
ensure_output_root

run_cmd "${PYTHON_BIN}" -m thyrgagent.gpu_service --check-config
run_cmd "${PYTHON_BIN}" -m experiments.cli verify --scope all \
  --output "${OUTPUT_ROOT}/verification.json"
run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.matrix
run_cmd "${PYTHON_BIN}" -m experiments.cli verify-tables

log "Release verification complete"
