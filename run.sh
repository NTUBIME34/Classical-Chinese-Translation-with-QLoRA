#!/usr/bin/env bash
set -euo pipefail
BASE_MODEL="${1}"
ADAPTER_PATH="${2}"
INPUT_PATH="${3}"
OUTPUT_PATH="${4}"

python3 code/infer_generate.py \
  --base_model "${BASE_MODEL}" \
  --adapter_path "${ADAPTER_PATH}" \
  --input_json "${INPUT_PATH}" \
  --output_json "${OUTPUT_PATH}"
