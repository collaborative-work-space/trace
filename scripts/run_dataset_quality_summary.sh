#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 OUTPUTS_ROOT" >&2
  exit 2
fi

python src/summarize_dataset_quality.py \
  --outputs-root "$1" \
  --summary-json "$1/trace_dataset_quality_summary.json" \
  --summary-csv "$1/trace_dataset_quality_summary.csv"

