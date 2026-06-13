#!/bin/bash

#SBATCH --job-name=rfd3_prep
#SBATCH --partition=cpu
#SBATCH -n 2
#SBATCH --mem=8G
#SBATCH --output=rfd3_prep_%j.out
#SBATCH --error=rfd3_prep_%j.err

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_CMD="${PYTHON_CMD:-python}"

DATASET_BASE=${DATASET_BASE:-"${PROJECT_ROOT}/dataset_backup"}
FILTER_DIR=${FILTER_DIR:-"${PROJECT_ROOT}/dataset_filter"}

echo "Running Step 1: data_label.py"
DATASET_BASE="${DATASET_BASE}" OUTPUT_JSON="${FILTER_DIR}/data_label.json" "${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/1_data_label.py"

echo "Running Step 2: data_filter.py"
"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/2_data_filter.py" \
  --input_dir "${DATASET_BASE}" \
  --output_dir "${FILTER_DIR}"

echo "Prep complete."
