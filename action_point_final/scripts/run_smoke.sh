#!/usr/bin/env bash
# Run a short final smoke rebuild. Defaults to 3 epochs and writes under
# outputs/action_point_final/smoke3 unless RUN_ROOT is overridden.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
FINAL_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PROJECT_ROOT="$(cd -- "${FINAL_DIR}/.." && pwd -P)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_ROOT="${RUN_ROOT:-outputs/action_point_final/smoke3}"
TRIAL_EPOCHS="${TRIAL_EPOCHS:-3}"

cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" -m action_point_final.runner \
  --processed-dir "${RUN_ROOT}/data/processed/action_transductive" \
  --generated-root "${RUN_ROOT}" \
  --trial-epochs "${TRIAL_EPOCHS}" \
  "$@"
