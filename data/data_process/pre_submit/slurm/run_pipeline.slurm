#!/bin/bash

#SBATCH --job-name=rfd3_data_pipeline        # 作业名
#SBATCH --partition=cpu        # cpu 队列
#SBATCH -n 20                 # 总核数 20
#SBATCH --mem=64G              # 请求64GB内存，防止OOM
#SBATCH --output=rfd3_data_pipeline%j.out
#SBATCH --error=rfd3_data_pipeline%j.err

set -euo pipefail

# 指定使用 rfd3 环境的 Python 解释器
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_CMD="${PYTHON_CMD:-python}"

DATASET_BASE=${DATASET_BASE:-"${PROJECT_ROOT}/dataset_backup"}
FILTER_DIR=${FILTER_DIR:-"${PROJECT_ROOT}/dataset_filter"}
DATASET_DIR=${DATASET_DIR:-"${PROJECT_ROOT}/dataset"}

# 直接使用 $PYTHON_CMD 运行各个脚本，无需转换为数组
DATASET_BASE="${DATASET_BASE}" OUTPUT_JSON="${FILTER_DIR}/data_label.json" "${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/1_data_label.py"

"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/2_data_filter.py" \
  --input_dir "${DATASET_BASE}" \
  --output_dir "${FILTER_DIR}"

"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py" \
  --input_dir "${FILTER_DIR}" \
  --output_dir "${DATASET_DIR}"

"${PYTHON_CMD}" "${PROJECT_ROOT}/data/data_process/pre_submit/5_make_strict_parquet.py" \
  --input_parquet "${DATASET_DIR}/interfaces_df_train.parquet" \
  --strict_json "${DATASET_DIR}/strict_trainable_examples.json" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train_strict.parquet"
