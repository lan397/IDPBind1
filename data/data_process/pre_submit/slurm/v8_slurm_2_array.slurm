#!/bin/bash
#SBATCH --job-name=v8_2_array
#SBATCH --partition=cpu
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --array=0-19
#SBATCH --output=v8_2_array_%A_%a.out
#SBATCH --error=v8_2_array_%A_%a.err

set -euo pipefail

# 自动激活环境并找到 python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rfd3
PYTHON_CMD=$(command -v python)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

# 配置 V8 全量数据集目录
FILTER_DIR="${PROJECT_ROOT}/dataset_full_filter_v8"
DATASET_DIR="${PROJECT_ROOT}/dataset_full_v8"

echo "=========================================================="
echo "启动 V8 数据处理 Step 2: 并行解析 mmCIF (关闭假坐标并注入 Hotspot)"
echo "当前批次: ${SLURM_ARRAY_TASK_ID} / 20"
echo "输入目录: ${FILTER_DIR}"
echo "输出目录: ${DATASET_DIR}"
echo "=========================================================="

mkdir -p "${DATASET_DIR}"

"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py" \
  --input_dir "${FILTER_DIR}" \
  --output_dir "${DATASET_DIR}" \
  --batch_idx "${SLURM_ARRAY_TASK_ID}" \
  --total_batches 20

echo "=========================================================="
echo "批次 ${SLURM_ARRAY_TASK_ID} 处理完成！"
echo "请等待所有 array 任务完成后，提交 Step 3: sbatch v8_slurm_3_merge.slurm"
echo "=========================================================="
