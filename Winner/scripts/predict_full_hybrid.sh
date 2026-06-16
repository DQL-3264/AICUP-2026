#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m inference.predict_full_hybrid \
  --test-csv data/raw/test.csv \
  --out-csv output/server_get_point_test.csv \
  --detail-csv output/server_get_point_test_details.csv
