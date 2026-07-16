#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/_common.sh"

log "Verify frozen experiment authorities"
run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.matrix
run_cmd "${PYTHON_BIN}" -m experiments.cli verify-tables
log "Final table verification complete"
