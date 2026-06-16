#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/predict_short_prefix.sh INPUT_CSV [OUTPUT_CSV]" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
INPUT_CSV="$1"
OUTPUT_CSV="${2:-output/predictions_short_prefix.csv}"

PYTHONPATH=src python -m inference.predict_short_prefix_winner \
  --input-csv "$INPUT_CSV" \
  --output-csv "$OUTPUT_CSV"
