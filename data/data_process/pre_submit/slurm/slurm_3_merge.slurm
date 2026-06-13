#!/bin/bash

#SBATCH --job-name=rfd3_merge
#SBATCH --partition=cpu
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --output=rfd3_merge_%j.out
#SBATCH --error=rfd3_merge_%j.err

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_CMD="${PYTHON_CMD:-python}"

DATASET_DIR=${DATASET_DIR:-"${PROJECT_ROOT}/dataset"}

echo "Running Step 4.5: Merge Parquets"
"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/4.5_merge_parquets.py" \
  --input_dir "${DATASET_DIR}" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train.parquet"

echo "Running Step 5: make_strict_parquet.py"
"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/5_make_strict_parquet.py" \
  --input_parquet "${DATASET_DIR}/interfaces_df_train.parquet" \
  --strict_json "${DATASET_DIR}/strict_trainable_examples.json" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train_strict.parquet"

echo "Merge complete."
