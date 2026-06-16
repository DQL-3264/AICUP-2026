#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m training.train_short_prefix_gnn \
  --clean-rows-csv data/processed/core/clean_rows.csv \
  --feature-dir data/processed/sliding \
  --out-dir artifacts/models/gnn

