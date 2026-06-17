#!/usr/bin/env bash
# Run the official final rebuild with the production epoch schedule.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
FINAL_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PROJECT_ROOT="$(cd -- "${FINAL_DIR}/.." && pwd -P)"

PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" -m action_point_final.runner "$@"
