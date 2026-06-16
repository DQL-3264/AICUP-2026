#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m evaluation.validate_full_hybrid \
  --short-oof artifacts/reports/blend_recomputed/oof_predictions.csv \
  --long-oof artifacts/reports/long_blend/oof_predictions.csv \
  --out-dir artifacts/reports/full_hybrid_validation

