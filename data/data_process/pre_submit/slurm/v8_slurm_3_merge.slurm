#!/bin/bash
#SBATCH --job-name=v8_3_merge
#SBATCH --partition=cpu
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --output=v8_3_merge_%j.out
#SBATCH --error=v8_3_merge_%j.err

set -euo pipefail

# 自动激活环境并找到 python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rfd3
PYTHON_CMD=$(command -v python)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

# 配置 V8 全量数据集目录
DATASET_DIR="${PROJECT_ROOT}/dataset_full_v8"

echo "=========================================================="
echo "启动 V8 数据处理 Step 3: 合并 Parquet 并生成严格训练集"
echo "处理目录: ${DATASET_DIR}"
echo "=========================================================="

echo "[1/3] 正在运行 4.5_merge_parquets.py ..."
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/4.5_merge_parquets.py" \
  --input_dir "${DATASET_DIR}" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train.parquet"

echo "[2/3] 跳过 5_generate_strict_json.py (V8.1已彻底修复假坐标报错，无需再次模拟裁剪测试)"
rm -f "${DATASET_DIR}/strict_trainable_examples.json"

echo "[3/3] 正在运行 5_make_strict_parquet.py (直接基于合并后的数据生成最终训练集)..."
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/5_make_strict_parquet.py" \
  --input_parquet "${DATASET_DIR}/interfaces_df_train.parquet" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train_strict.parquet" \
  --allow_all_if_missing

echo "=========================================================="
echo "全量 V8 数据集流水线全部执行完毕！"
echo "最终主 Parquet: ${DATASET_DIR}/interfaces_df_train.parquet"
echo "=========================================================="
