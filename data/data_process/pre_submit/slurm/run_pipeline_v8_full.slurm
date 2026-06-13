#!/bin/bash
#SBATCH --job-name=rfd3_data_v8_full
#SBATCH --partition=cpu
#SBATCH -n 40                   # 申请更多 CPU 核心用于并行下载和处理
#SBATCH --mem=128G              # 申请充足内存，处理 full dataset 可能比较吃内存
#SBATCH --output=rfd3_data_v8_full_%j.out
#SBATCH --error=rfd3_data_v8_full_%j.err

set -euo pipefail

# 获取当前脚本所在目录
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

# 激活 conda 环境
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rfd3
PYTHON_CMD=$(command -v python)

# 配置目录 (针对 V8 全量数据集)
DATASET_BASE="${PROJECT_ROOT}/dataset_full"
FILTER_DIR="${PROJECT_ROOT}/dataset_full_filter_v8"
DATASET_DIR="${PROJECT_ROOT}/dataset_full_v8"

echo "=========================================================="
echo "启动 V8 全量数据预处理流水线"
echo "源数据集: ${DATASET_BASE}"
echo "过滤目录: ${FILTER_DIR}"
echo "输出目录: ${DATASET_DIR}"
echo "优化内容: 关闭 Biotite 假坐标补全, 自动注入 select_hotspots"
echo "=========================================================="

mkdir -p "${FILTER_DIR}"
mkdir -p "${DATASET_DIR}"

echo "[1/4] 正在运行 1_data_label.py ..."
DATASET_BASE="${DATASET_BASE}" OUTPUT_JSON="${FILTER_DIR}/data_label.json" "${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/1_data_label.py"

echo "[2/4] 正在运行 2_data_filter.py ..."
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/2_data_filter.py" \
  --input_dir "${DATASET_BASE}" \
  --output_dir "${FILTER_DIR}"

echo "[3/4] 正在运行 4_refresh_mmcif_and_make_parquet.py (核心步骤: 提取真实坐标 & 计算 hotspots) ..."
# 由于处理 dataset_full 比较耗时，这里可以直接运行。如果需要并行，可后续使用 --batch_idx
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py" \
  --input_dir "${FILTER_DIR}" \
  --output_dir "${DATASET_DIR}"

echo "[4/4] 正在运行 5_generate_strict_json.py 和 5_make_strict_parquet.py ..."
"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/5_generate_strict_json.py" \
  --input_parquet "${DATASET_DIR}/interfaces_df_train.parquet" \
  --output_json "${DATASET_DIR}/strict_trainable_examples.json"

"${PYTHON_CMD}" "${PROJECT_ROOT}/data_process/pre_submit/5_make_strict_parquet.py" \
  --input_parquet "${DATASET_DIR}/interfaces_df_train.parquet" \
  --strict_json "${DATASET_DIR}/strict_trainable_examples.json" \
  --output_parquet "${DATASET_DIR}/interfaces_df_train_strict.parquet" \
  --allow_all_if_missing

echo "=========================================================="
echo "V8 全量数据预处理完成！"
echo "新的 Parquet 文件位于: ${DATASET_DIR}/interfaces_df_train.parquet"
echo "=========================================================="
