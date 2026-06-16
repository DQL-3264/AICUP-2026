#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m training.train_lgbm \
  --feature-dir data/processed/sliding \
  --model-dir artifacts/models/lgbm \
  --report-dir artifacts/reports/lgbm_retrained

PYTHONPATH=src python -m evaluation.blend_lgbm_gnn \
  --lgbm-oof artifacts/reports/lgbm_retrained/winner_oof_predictions.csv \
  --gnn-oof artifacts/reports/gnn/oof_predictions.csv \
  --feature-dir data/processed/sliding \
  --train-csv data/processed/core/clean_rows.csv \
  --out-dir artifacts/reports/blend_recomputed

