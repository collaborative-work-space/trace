#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 SOURCE_IMAGE_DIR OUTPUT_DIR [SAM3_CHECKPOINT]" >&2
  exit 2
fi

SOURCE_DIR="$1"
OUTPUT_DIR="$2"
if [ "$#" -ge 3 ]; then
  export SAM3_CHECKPOINT="$3"
fi

python src/run_trace_pipeline.py \
  --source-dir "${SOURCE_DIR}" \
  --output-root "${OUTPUT_DIR}" \
  --prompt insect

