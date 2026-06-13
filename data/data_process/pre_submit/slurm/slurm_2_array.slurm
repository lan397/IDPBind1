#!/bin/bash

#SBATCH --job-name=rfd3_array
#SBATCH --partition=cpu
#SBATCH -n 4
#SBATCH --mem=128G
#SBATCH --array=0-19
#SBATCH --output=rfd3_array_%A_%a.out
#SBATCH --error=rfd3_array_%A_%a.err

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_CMD="${PYTHON_CMD:-python}"

FILTER_DIR=${FILTER_DIR:-"${PROJECT_ROOT}/dataset_filter"}
DATASET_DIR=${DATASET_DIR:-"${PROJECT_ROOT}/dataset"}

echo "Running Step 4: refresh_mmcif_and_make_parquet.py (Batch ${SLURM_ARRAY_TASK_ID} / 20)"
"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py" \
  --input_dir "${FILTER_DIR}" \
  --output_dir "${DATASET_DIR}" \
  --batch_idx "${SLURM_ARRAY_TASK_ID}" \
  --total_batches 20

echo "Batch ${SLURM_ARRAY_TASK_ID} complete."
