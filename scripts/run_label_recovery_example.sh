#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
  echo "usage: $0 SOURCE_IMAGE_DIR INSECT_CONSENSUS_ROOT INSECT_RAW_ROOT LABEL_RAW_ROOT OUTPUT_ROOT" >&2
  exit 2
fi

python src/associate_label_tracks.py \
  --source-dir "$1" \
  --insect-consensus-root "$2" \
  --insect-raw-root "$3" \
  --label-raw-root "$4" \
  --output-root "$5"

