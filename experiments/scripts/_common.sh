#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_FILE="${EXPERIMENT_CONFIG:-${SCRIPT_DIR}/config.local.sh}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Missing experiment configuration: ${CONFIG_FILE}" >&2
  echo "Create it with:" >&2
  echo "  cp ${SCRIPT_DIR}/config.example.sh ${SCRIPT_DIR}/config.local.sh" >&2
  exit 2
fi

# shellcheck source=/dev/null
source "${CONFIG_FILE}"

export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${EXPERIMENT_DATA_ROOT:-}" ]]; then
  export THYRG_EXPERIMENT_DATA_ROOT="${EXPERIMENT_DATA_ROOT}"
else
  unset THYRG_EXPERIMENT_DATA_ROOT || true
fi
export THYRG_EXPERIMENT_OUTPUT_ROOT="${OUTPUT_ROOT}"
export THYRG_MODEL_ROOT="${MODEL_ROOT}"
export THYRG_TAGE_CONFIG_JSON="${AGENT_CONFIG}"
export HF_HOME

DRY_RUN="${DRY_RUN:-0}"
MAX_CASES="${MAX_CASES:-}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"

cd "${PROJECT_ROOT}"

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

run_cmd() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

require_value() {
  local name="$1"
  local value="${2:-}"
  if [[ "${DRY_RUN}" != "1" && -z "${value}" ]]; then
    echo "Required configuration is empty: ${name}" >&2
    exit 2
  fi
}

require_file() {
  local path="$1"
  if [[ "${DRY_RUN}" != "1" && ! -f "${path}" ]]; then
    echo "Required file does not exist: ${path}" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  if [[ "${DRY_RUN}" != "1" && ! -d "${path}" ]]; then
    echo "Required directory does not exist: ${path}" >&2
    exit 2
  fi
}

limit_args() {
  LIMIT_ARGS=()
  if [[ -n "${MAX_CASES}" ]]; then
    LIMIT_ARGS=(--max-cases "${MAX_CASES}")
  fi
}

clinical_limit_args() {
  CLINICAL_LIMIT_ARGS=()
  if [[ -n "${MAX_CASES}" ]]; then
    CLINICAL_LIMIT_ARGS=(--limit "${MAX_CASES}")
  fi
}

ensure_output_root() {
  run_cmd mkdir -p "${OUTPUT_ROOT}"
}

ensure_center353_manifest() {
  require_file "${CENTER353_MANIFEST_SOURCE}"
  require_dir "${CENTER353_IMAGE_ROOT}"
  if [[ "${DRY_RUN}" == "1" || ! -f "${CENTER353_MANIFEST_REBASED}" ]]; then
    run_cmd mkdir -p "$(dirname "${CENTER353_MANIFEST_REBASED}")"
    run_cmd "${PYTHON_BIN}" -m experiments.zeroshot.rebase_center353_manifest \
      --input "${CENTER353_MANIFEST_SOURCE}" \
      --output "${CENTER353_MANIFEST_REBASED}" \
      --image-root "${CENTER353_IMAGE_ROOT}"
  fi
}

dataset_enabled() {
  local needle="$1"
  local values="$2"
  [[ " ${values} " == *" ${needle} "* ]]
}

require_base_runtime() {
  require_dir "${MODEL_ROOT}"
  require_file "${AGENT_CONFIG}"
}
