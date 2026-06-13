#!/bin/bash
#SBATCH --job-name=02_rebuild_bioinf_parquet
#SBATCH --partition=cpu
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --output=02_rebuild_bioinf_parquet_%j.out
#SBATCH --error=02_rebuild_bioinf_parquet_%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
if [[ -f "${SCRIPT_DIR}/bioinf_pipeline_common.sh" ]]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  echo "[FATAL] 无法定位项目根目录，未找到 bioinf_pipeline_common.sh" >&2
  exit 1
fi

CURRENT_STEP=0
START_TIME=$(date +%s)

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

start_step() {
  CURRENT_STEP=$((CURRENT_STEP + 1))
  log "STEP ${CURRENT_STEP} START - $*"
}

finish_step() {
  log "STEP ${CURRENT_STEP} DONE - $*"
}

fail_now() {
  log "STEP ${CURRENT_STEP} FAIL - $*" >&2
  exit 1
}

cd "${PROJECT_ROOT}"

start_step "加载数据处理环境"
source "$(conda info --base)/etc/profile.d/conda.sh"
DATA_CONDA_ENV="${DATA_CONDA_ENV:-rfd3}"
if conda env list | awk '{print $1}' | grep -qx "${DATA_CONDA_ENV}"; then
  conda activate "${DATA_CONDA_ENV}"
elif conda env list | awk '{print $1}' | grep -qx "foundry"; then
  log "未找到 conda 环境 ${DATA_CONDA_ENV}，自动回退到 foundry"
  conda activate foundry
else
  fail_now "未找到可用 conda 环境：${DATA_CONDA_ENV} 或 foundry"
fi
PYTHON_BIN=$(command -v python)
export PYTHONPATH="${PROJECT_ROOT}/models/rfd3/src:${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TMPDIR="${PROJECT_ROOT}/system_tmp"
mkdir -p "${TMPDIR}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
finish_step "数据处理环境就绪"

start_step "解析路径"
DATASET_DIR="${DATASET_DIR:-${PROJECT_ROOT}/dataset_full_fixed}"
FALLBACK_METADATA_DIR="${FALLBACK_METADATA_DIR:-${DATASET_DIR}}"
TRAIN_PARQUET="${DATASET_DIR}/interfaces_df_train.parquet"
STRICT_JSON="${DATASET_DIR}/strict_trainable_examples.json"
STRICT_PARQUET="${DATASET_DIR}/interfaces_df_train_strict.parquet"
STRICT_SUMMARY_JSON="${DATASET_DIR}/interfaces_df_train_strict_summary.json"
BACKUP_DIR="${DATASET_DIR}/parquet_rebuild_backups"
mkdir -p "${DATASET_DIR}" "${BACKUP_DIR}"
finish_step "路径解析完成"

start_step "检查 dataset_full_fixed 基础目录"
[[ -d "${DATASET_DIR}/IDR_PDBs" ]] || fail_now "缺少 ${DATASET_DIR}/IDR_PDBs"
[[ -d "${DATASET_DIR}/Combined_PDBs" ]] || fail_now "缺少 ${DATASET_DIR}/Combined_PDBs"
finish_step "dataset_full_fixed 基础目录检查通过"

start_step "补齐可选序列元数据"
for meta_name in Uniprot_seq.json Disobind_Uniprot_seq.json; do
  if [[ ! -f "${DATASET_DIR}/${meta_name}" ]] && [[ -f "${FALLBACK_METADATA_DIR}/${meta_name}" ]]; then
    cp "${FALLBACK_METADATA_DIR}/${meta_name}" "${DATASET_DIR}/${meta_name}"
    log "已补齐 ${meta_name} <- ${FALLBACK_METADATA_DIR}/${meta_name}"
  fi
done
finish_step "可选序列元数据已就绪"

start_step "备份旧 parquet 产物"
timestamp="$(date +%Y%m%d_%H%M%S)"
for path in "${TRAIN_PARQUET}" "${STRICT_JSON}" "${STRICT_PARQUET}" "${STRICT_SUMMARY_JSON}"; do
  if [[ -f "${path}" ]]; then
    cp "${path}" "${BACKUP_DIR}/$(basename "${path}").${timestamp}.bak"
  fi
done
finish_step "旧 parquet 产物已备份"

start_step "重建 full train parquet"
"${PYTHON_BIN}" "${PROJECT_ROOT}/data/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py" \
  --input_dir "${DATASET_DIR}" \
  --output_dir "${DATASET_DIR}" || fail_now "4_refresh_mmcif_and_make_parquet.py 失败"
[[ -f "${TRAIN_PARQUET}" ]] || fail_now "未生成 ${TRAIN_PARQUET}"
finish_step "full train parquet 已生成"

start_step "生成 strict_trainable_examples.json"
"${PYTHON_BIN}" "${PROJECT_ROOT}/data/data_process/pre_submit/5_generate_strict_json.py" \
  --input_parquet "${TRAIN_PARQUET}" \
  --output_json "${STRICT_JSON}" || fail_now "5_generate_strict_json.py 失败"
[[ -f "${STRICT_JSON}" ]] || fail_now "未生成 ${STRICT_JSON}"
finish_step "strict 样本清单已生成"

start_step "生成 strict parquet"
"${PYTHON_BIN}" "${PROJECT_ROOT}/data/data_process/pre_submit/5_make_strict_parquet.py" \
  --input_parquet "${TRAIN_PARQUET}" \
  --strict_json "${STRICT_JSON}" \
  --output_parquet "${STRICT_PARQUET}" \
  --summary_json "${STRICT_SUMMARY_JSON}" || fail_now "5_make_strict_parquet.py 失败"
[[ -f "${STRICT_PARQUET}" ]] || fail_now "未生成 ${STRICT_PARQUET}"
finish_step "strict parquet 已生成"

start_step "校验重建产物契约"
"${PYTHON_BIN}" - <<PY || fail_now "重建产物契约校验失败"
from pathlib import Path
import json
import pandas as pd

train_path = Path(r"${TRAIN_PARQUET}")
strict_path = Path(r"${STRICT_PARQUET}")
required_columns = [
    "example_id",
    "pdb_id",
    "pn_unit_2_iid",
    "select_hotspots",
    "idr_features_json",
]
payload = {}
for name, path in [("train", train_path), ("strict", strict_path)]:
    df = pd.read_parquet(path)
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise SystemExit(f"{name} parquet 缺少列: {missing}")
    if len(df) == 0:
        raise SystemExit(f"{name} parquet 为空")
    payload[name] = {
        "rows": int(len(df)),
        "required_columns": required_columns,
        "available_hotspot_columns": [c for c in df.columns if "hotspot" in c or "idr" in c],
    }
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
finish_step "重建产物契约校验通过"

END_TIME=$(date +%s)
log "rebuild_time_sec=$((END_TIME-START_TIME))"
cat <<EOF
========== Bioinf Parquet Rebuild ==========
[OK] dataset_dir: ${DATASET_DIR}
[OK] train parquet: ${TRAIN_PARQUET}
[OK] strict json: ${STRICT_JSON}
[OK] strict parquet: ${STRICT_PARQUET}
[OK] strict summary: ${STRICT_SUMMARY_JSON}
[OK] backup dir: ${BACKUP_DIR}
[NEXT] 现在可以继续做 runtime ids / dry-run / 正式训练
===========================================
EOF
