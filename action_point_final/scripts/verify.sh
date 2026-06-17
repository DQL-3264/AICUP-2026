#!/usr/bin/env bash
# Verify a final generated submission. Defaults match the official output
# layout; override GENERATED_ROOT/PROCESSED_DIR for smoke runs.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
FINAL_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PROJECT_ROOT="$(cd -- "${FINAL_DIR}/.." && pwd -P)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
GENERATED_ROOT="${GENERATED_ROOT:-outputs/action_point_final}"
PROCESSED_DIR="${PROCESSED_DIR:-data/processed/action_point_final/action_transductive}"

cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" -m action_point_final.verify \
  --processed-dir "${PROCESSED_DIR}" \
  --generated-root "${GENERATED_ROOT}" \
  "$@"
