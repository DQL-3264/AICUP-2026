#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m data.build_short_prefix_features \
  --clean-rows-csv data/processed/core/clean_rows.csv \
  --fold-assignments-csv data/processed/core/fold_assignments.csv \
  --out-dir data/processed/sliding \
  --buckets 1,2

