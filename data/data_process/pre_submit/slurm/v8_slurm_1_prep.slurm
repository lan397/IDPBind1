#!/bin/bash
#SBATCH --job-name=v8_1_prep
#SBATCH --partition=cpu
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --output=v8_1_prep_%j.out
#SBATCH --error=v8_1_prep_%j.err

set -euo pipefail

# 自动激活环境并找到 python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rfd3
PYTHON_CMD=$(command -v python)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

# 配置 V8 全量数据集目录
DATASET_BASE="${PROJECT_ROOT}/dataset_full"
FILTER_DIR="${PROJECT_ROOT}/dataset_full_filter_v8"

echo "=========================================================="
echo "启动 V8 数据处理 Step 1: 预处理与初步过滤"
echo "源数据集: ${DATASET_BASE}"
echo "过滤目录: ${FILTER_DIR}"
echo "=========================================================="

mkdir -p "${FILTER_DIR}"

echo "[1/2] 正在运行 1_data_label.py ..."
DATASET_BASE="${DATASET_BASE}" OUTPUT_JSON="${FILTER_DIR}/data_label.json" "${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/1_data_label.py"

echo "[2/2] 正在运行 2_data_filter.py ..."
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/2_data_filter.py" \
  --input_dir "${DATASET_BASE}" \
  --output_dir "${FILTER_DIR}" \
  --overlap_policy "move_to_prot1" \
  --require_single_chain_binder 0

echo "=========================================================="
echo "Step 1 预处理完成！"
echo "请检查日志确认无误后，提交 Step 2: sbatch v8_slurm_2_array.slurm"
echo "=========================================================="
