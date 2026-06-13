#!/bin/bash
#SBATCH --job-name=04b_preflight_full_dataset_training
#SBATCH --partition=cpu
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --output=04b_preflight_full_dataset_training_%j.out
#SBATCH --error=04b_preflight_full_dataset_training_%j.err

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
FIXED_PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
FIXED_FULL_DATASET_DIR="${DATASET_FULL_FIXED_OVERRIDE:-${FIXED_PROJECT_ROOT}/dataset_full_fixed}"
cd "${SCRIPT_DIR}"

if [ -d "${FIXED_PROJECT_ROOT}" ] && [ -f "${FIXED_PROJECT_ROOT}/pipeline/bioinf_pipeline_common.sh" ]; then
  PROJECT_ROOT="${FIXED_PROJECT_ROOT}"
elif [ -f "${SCRIPT_DIR}/bioinf_pipeline_common.sh" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  echo "[FATAL] 无法定位项目根目录，未找到 bioinf_pipeline_common.sh" >&2
  exit 1
fi

CURRENT_STEP=0
START_TIME=$(date +%s)
AUTODL_TMP_ROOT_DEFAULT="${PROJECT_ROOT}"
export AUTODL_TMP_ROOT="${AUTODL_TMP_ROOT:-${AUTODL_TMP_ROOT_DEFAULT}}"
[ -d "${AUTODL_TMP_ROOT}" ] || mkdir -p "${AUTODL_TMP_ROOT}"
PREFERRED_FULL_DATASET_DIR="${FIXED_FULL_DATASET_DIR}"

remap_full_dataset_path() {
  local raw_path="${1:-}"
  if [ -z "${raw_path}" ]; then
    return 0
  fi
  case "${raw_path}" in
    */dataset_full_fixed/*)
      printf '%s\n' "${PREFERRED_FULL_DATASET_DIR}/${raw_path##*/dataset_full_fixed/}"
      ;;
    */dataset_full_fixed)
      printf '%s\n' "${PREFERRED_FULL_DATASET_DIR}"
      ;;
    dataset_full_fixed/*)
      printf '%s\n' "${PREFERRED_FULL_DATASET_DIR}/${raw_path#dataset_full_fixed/}"
      ;;
    dataset_full_fixed)
      printf '%s\n' "${PREFERRED_FULL_DATASET_DIR}"
      ;;
    *)
      printf '%s\n' "${raw_path}"
      ;;
  esac
}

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
source "${PROJECT_ROOT}/pipeline/bioinf_pipeline_common.sh"

start_step "加载训练环境"
source "$(conda info --base)/etc/profile.d/conda.sh"
TRAIN_CONDA_ENV="${TRAIN_CONDA_ENV:-rfd3}"
TRAIN_CONDA_ENV_PATH="${TRAIN_CONDA_ENV_PATH:-}"
if [ -n "${TRAIN_CONDA_ENV_PATH}" ] && [ -d "${TRAIN_CONDA_ENV_PATH}" ]; then
  conda activate "${TRAIN_CONDA_ENV_PATH}"
elif conda env list | awk '{print $1}' | grep -qx "${TRAIN_CONDA_ENV}"; then
  conda activate "${TRAIN_CONDA_ENV}"
elif conda env list | awk '{print $1}' | grep -qx "foundry"; then
  log "未找到 conda 环境路径 ${TRAIN_CONDA_ENV_PATH} 或环境名 ${TRAIN_CONDA_ENV}，自动回退到 foundry"
  conda activate foundry
else
  fail_now "未找到可用 conda 环境：${TRAIN_CONDA_ENV_PATH}、${TRAIN_CONDA_ENV} 或 foundry"
fi
PYTHON_BIN=$(command -v python)
export DISABLE_CUEQUIVARIANCE="${DISABLE_CUEQUIVARIANCE:-1}"
export PYTHONPATH="${PROJECT_ROOT}/models/rfd3/src:${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TMPDIR="${AUTODL_TMP_ROOT}/system_tmp"
mkdir -p "${TMPDIR}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
finish_step "训练环境就绪"

start_step "解析固定路径与默认参数"
if [ -z "${DATASET_DIR:-}" ] && [ -f "${SCRIPT_DIR}/interfaces_df_train.parquet" ] && [ -d "${SCRIPT_DIR}/Combined_PDBs" ]; then
  export DATASET_DIR="${SCRIPT_DIR}"
fi
if [ -n "${DATASET_DIR:-}" ] && [ -d "${DATASET_DIR}" ]; then
  DATASET_DIR="$(remap_full_dataset_path "${DATASET_DIR}")"
  export DATASET_DIR
elif [ -d "${PREFERRED_FULL_DATASET_DIR}" ]; then
  export DATASET_DIR="${PREFERRED_FULL_DATASET_DIR}"
elif [ -d "${PROJECT_ROOT}/dataset_full_fixed" ]; then
  export DATASET_DIR="$(remap_full_dataset_path "${PROJECT_ROOT}/dataset_full_fixed")"
else
  fail_now "未找到可用的完整数据集目录 dataset_full_fixed"
fi
DATASET_BASENAME=$(basename "${DATASET_DIR}")
if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
  DEFAULT_SPLIT_SUBDIR="split_full"
else
  DEFAULT_SPLIT_SUBDIR="split_part_2000"
fi
export SOURCE_DATASET_FOR_SPLITS="${DATASET_DIR}"
export SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${DATASET_DIR}/${DEFAULT_SPLIT_SUBDIR}}"
if [ -f "${DATASET_DIR}/interfaces_df_train.parquet" ]; then
  export SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train.parquet"
elif [ -f "${DATASET_DIR}/interfaces_df_train_strict.parquet" ]; then
  export SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train_strict.parquet"
else
  fail_now "缺少训练 parquet: ${DATASET_DIR}/interfaces_df_train.parquet"
fi
export PDB_PARQUET_DIR="${DATASET_DIR}"
export PDB_DATA_DIR="${DATASET_DIR}/Combined_PDBs"
export IDR_SOURCE_DIR="${DATASET_DIR}/IDR_PDBs"
export AUTO_BAD_EXAMPLES_JSON="${AUTO_BAD_EXAMPLES_JSON:-${DATASET_DIR}/auto_bad_train_examples.json}"
export MANUAL_BAD_EXAMPLES_JSON="${MANUAL_BAD_EXAMPLES_JSON:-${DATASET_DIR}/manual_bad_examples.json}"
export BIOLOGICAL_EXCLUDED_IDS_FILE="${BIOLOGICAL_EXCLUDED_IDS_FILE:-${SPLIT_OUTPUT_DIR}/excluded_ids.json}"
export ENGINEERING_UNSTABLE_IDS_FILE="${ENGINEERING_UNSTABLE_IDS_FILE:-${SPLIT_OUTPUT_DIR}/unstable_ids.json}"
export RUNTIME_TRAIN_IDS_FILE="${RUNTIME_TRAIN_IDS_FILE:-${DATASET_DIR}/runtime_train_ids.json}"
export RUNTIME_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE:-${DATASET_DIR}/runtime_val_dev_ids.json}"
export RUNTIME_VAL_STRICT_IDS_FILE="${RUNTIME_VAL_STRICT_IDS_FILE:-${DATASET_DIR}/runtime_val_strict_ids.json}"
export RUNTIME_CLEANING_SUMMARY_FILE="${RUNTIME_CLEANING_SUMMARY_FILE:-${DATASET_DIR}/runtime_cleaning_summary.json}"
export RUNTIME_CANDIDATE_IDS_FILE="${RUNTIME_CANDIDATE_IDS_FILE:-${DATASET_DIR}/runtime_candidate_example_ids.json}"
export RUNTIME_PREP_SUMMARY_FILE="${RUNTIME_PREP_SUMMARY_FILE:-${DATASET_DIR}/runtime_prep_summary.json}"
export RUNTIME_PREFLIGHT_SUMMARY_FILE="${RUNTIME_PREFLIGHT_SUMMARY_FILE:-${DATASET_DIR}/runtime_preflight_summary.json}"
export EFFECTIVE_VAL_DEV_IDS_FILE="${EFFECTIVE_VAL_DEV_IDS_FILE:-${DATASET_DIR}/runtime_val_dev_effective_ids.json}"
DATASET_DIR="$(remap_full_dataset_path "${DATASET_DIR}")"
SPLIT_OUTPUT_DIR="$(remap_full_dataset_path "${SPLIT_OUTPUT_DIR}")"
SOURCE_PARQUET="$(remap_full_dataset_path "${SOURCE_PARQUET}")"
PDB_PARQUET_DIR="$(remap_full_dataset_path "${PDB_PARQUET_DIR}")"
PDB_DATA_DIR="$(remap_full_dataset_path "${PDB_DATA_DIR}")"
IDR_SOURCE_DIR="$(remap_full_dataset_path "${IDR_SOURCE_DIR}")"
AUTO_BAD_EXAMPLES_JSON="$(remap_full_dataset_path "${AUTO_BAD_EXAMPLES_JSON}")"
MANUAL_BAD_EXAMPLES_JSON="$(remap_full_dataset_path "${MANUAL_BAD_EXAMPLES_JSON}")"
BIOLOGICAL_EXCLUDED_IDS_FILE="$(remap_full_dataset_path "${BIOLOGICAL_EXCLUDED_IDS_FILE}")"
ENGINEERING_UNSTABLE_IDS_FILE="$(remap_full_dataset_path "${ENGINEERING_UNSTABLE_IDS_FILE}")"
RUNTIME_TRAIN_IDS_FILE="$(remap_full_dataset_path "${RUNTIME_TRAIN_IDS_FILE}")"
RUNTIME_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${RUNTIME_VAL_DEV_IDS_FILE}")"
RUNTIME_VAL_STRICT_IDS_FILE="$(remap_full_dataset_path "${RUNTIME_VAL_STRICT_IDS_FILE}")"
RUNTIME_CLEANING_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_CLEANING_SUMMARY_FILE}")"
RUNTIME_CANDIDATE_IDS_FILE="$(remap_full_dataset_path "${RUNTIME_CANDIDATE_IDS_FILE}")"
RUNTIME_PREP_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_PREP_SUMMARY_FILE}")"
RUNTIME_PREFLIGHT_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_PREFLIGHT_SUMMARY_FILE}")"
EFFECTIVE_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${EFFECTIVE_VAL_DEV_IDS_FILE}")"
PREPARE_FULL_RUNTIME_SCRIPT="${PREPARE_FULL_RUNTIME_SCRIPT:-${PROJECT_ROOT}/04_prepare_full_dataset_runtime.sh}"
AUTO_RUN_PREPARE_RUNTIME_SCRIPT="${AUTO_RUN_PREPARE_RUNTIME_SCRIPT:-0}"
REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED="${REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED:-1}"
MIN_EFFECTIVE_VAL_DEV_IDS="${MIN_EFFECTIVE_VAL_DEV_IDS:-8}"
MIN_EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE="${MIN_EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE:-2}"
N_EXAMPLES_PER_EPOCH_CAP="${N_EXAMPLES_PER_EPOCH_CAP:-512}"
ENABLE_STRUCTURAL_PRESCAN="${ENABLE_STRUCTURAL_PRESCAN:-1}"
STRUCTURAL_PRESCAN_MAX_EXAMPLES="${STRUCTURAL_PRESCAN_MAX_EXAMPLES:-0}"
STRUCTURAL_PRESCAN_MAX_MISSING_STRUCTURE_RATIO="${STRUCTURAL_PRESCAN_MAX_MISSING_STRUCTURE_RATIO:-0.20}"
STRUCTURAL_PRESCAN_FAIL_ON_MISSING_STRUCTURE_BURST="${STRUCTURAL_PRESCAN_FAIL_ON_MISSING_STRUCTURE_BURST:-1}"
STRUCTURAL_PRESCAN_FAIL_ON_UNKNOWN_FAILURES="${STRUCTURAL_PRESCAN_FAIL_ON_UNKNOWN_FAILURES:-1}"
HOTSPOT_PREFLIGHT_MAX_EXAMPLES="${HOTSPOT_PREFLIGHT_MAX_EXAMPLES:-24}"
HOTSPOT_PREFLIGHT_MIN_SUCCESS="${HOTSPOT_PREFLIGHT_MIN_SUCCESS:-4}"
INTERFACE_HOTSPOT_WEIGHT="${INTERFACE_HOTSPOT_WEIGHT:-1.0}"
INTERFACE_ANCHOR_WEIGHT="${INTERFACE_ANCHOR_WEIGHT:-0.75}"
DATASETS_CONFIG="${DATASETS_CONFIG:-idp_binder_v10}"
BASE_TRAIN_IDS_FILE="${DATASET_DIR}/train_ids.json"
BASE_VAL_DEV_IDS_FILE="${DATASET_DIR}/val_dev_ids.json"
BASE_VAL_STRICT_IDS_FILE="${DATASET_DIR}/val_strict_ids.json"
BASE_TRAIN_IDS_FILE="$(remap_full_dataset_path "${BASE_TRAIN_IDS_FILE}")"
BASE_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${BASE_VAL_DEV_IDS_FILE}")"
BASE_VAL_STRICT_IDS_FILE="$(remap_full_dataset_path "${BASE_VAL_STRICT_IDS_FILE}")"
BASE_CLEANING_PROFILE="bubble_split"
finish_step "基础参数解析完成"

start_step "检查关键输入文件"
[ -d "${PDB_DATA_DIR}" ] || fail_now "缺少 Combined_PDBs 目录: ${PDB_DATA_DIR}"
[ -f "${SOURCE_PARQUET}" ] || fail_now "缺少训练 parquet: ${SOURCE_PARQUET}"
[ -d "${IDR_SOURCE_DIR}" ] || fail_now "缺少 IDR_PDBs 目录: ${IDR_SOURCE_DIR}"
[ -f "${MANUAL_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${MANUAL_BAD_EXAMPLES_JSON}"
[ -f "${AUTO_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${AUTO_BAD_EXAMPLES_JSON}"
[ -f "${BIOLOGICAL_EXCLUDED_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BIOLOGICAL_EXCLUDED_IDS_FILE}"
[ -f "${ENGINEERING_UNSTABLE_IDS_FILE}" ] || echo '{"example_ids": []}' > "${ENGINEERING_UNSTABLE_IDS_FILE}"
finish_step "关键输入文件检查通过"

prepared_runtime_assets_ready() {
  [ -f "${RUNTIME_TRAIN_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_STRICT_IDS_FILE}" ] \
    && [ -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ] \
    && [ -f "${RUNTIME_CANDIDATE_IDS_FILE}" ]
}

prepared_runtime_assets_stale() {
  if [ "${REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED}" != "1" ]; then
    return 1
  fi
  [ "${SOURCE_PARQUET}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${MANUAL_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${AUTO_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${BIOLOGICAL_EXCLUDED_IDS_FILE}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${ENGINEERING_UNSTABLE_IDS_FILE}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  return 1
}

build_runtime_ids() {
  local prepare_help
  prepare_help=$("${PYTHON_BIN}" "${PROJECT_ROOT}/prepare_runtime_training_assets.py" --help 2>&1) || return 1

  local prepare_args=(
    --source-parquet "${SOURCE_PARQUET}"
    --base-train-ids "${BASE_TRAIN_IDS_FILE}"
    --base-val-dev-ids "${BASE_VAL_DEV_IDS_FILE}"
    --base-val-strict-ids "${BASE_VAL_STRICT_IDS_FILE}"
    --manual-bad-examples-json "${MANUAL_BAD_EXAMPLES_JSON}"
    --auto-bad-examples-json "${AUTO_BAD_EXAMPLES_JSON}"
    --biological-excluded-ids-file "${BIOLOGICAL_EXCLUDED_IDS_FILE}"
    --engineering-unstable-ids-file "${ENGINEERING_UNSTABLE_IDS_FILE}"
    --runtime-train-ids-out "${RUNTIME_TRAIN_IDS_FILE}"
    --runtime-val-dev-ids-out "${RUNTIME_VAL_DEV_IDS_FILE}"
    --runtime-val-strict-ids-out "${RUNTIME_VAL_STRICT_IDS_FILE}"
    --runtime-cleaning-summary-out "${RUNTIME_CLEANING_SUMMARY_FILE}"
    --runtime-candidate-example-ids-out "${RUNTIME_CANDIDATE_IDS_FILE}"
    --base-cleaning-profile "${BASE_CLEANING_PROFILE}"
  )
  if printf '%s' "${prepare_help}" | grep -q -- "--existing-structure-dir"; then
    prepare_args+=(--existing-structure-dir "${PDB_DATA_DIR}")
  fi

  "${PYTHON_BIN}" "${PROJECT_ROOT}/prepare_runtime_training_assets.py" "${prepare_args[@]}" > /dev/null || return 1

  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

def load_ids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("example_ids", []))
    return list(payload)

summary = json.loads(Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}").read_text(encoding="utf-8"))
filtered_bad_count = int(summary.get("manual_bad_count", 0)) + int(summary.get("auto_bad_count", 0))
print(
    summary.get("runtime_train_count", len(load_ids(Path(r"${RUNTIME_TRAIN_IDS_FILE}")))),
    summary.get("runtime_val_dev_count", len(load_ids(Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")))),
    summary.get("runtime_val_strict_count", len(load_ids(Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")))),
    filtered_bad_count,
    summary.get("biological_excluded_count", 0),
    summary.get("engineering_unstable_count", 0),
    summary.get("filtered_train_query_count", 0),
    summary.get("filtered_val_dev_query_count", 0),
    summary.get("filtered_val_strict_query_count", 0),
)
PY
}

read_runtime_summary_counts() {
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

def load_ids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("example_ids", []))
    return list(payload)

summary = json.loads(Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}").read_text(encoding="utf-8"))
filtered_bad_count = int(summary.get("manual_bad_count", 0)) + int(summary.get("auto_bad_count", 0))
print(
    summary.get("runtime_train_count", len(load_ids(Path(r"${RUNTIME_TRAIN_IDS_FILE}")))),
    summary.get("runtime_val_dev_count", len(load_ids(Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")))),
    summary.get("runtime_val_strict_count", len(load_ids(Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")))),
    filtered_bad_count,
    summary.get("biological_excluded_count", 0),
    summary.get("engineering_unstable_count", 0),
    summary.get("filtered_train_query_count", 0),
    summary.get("filtered_val_dev_query_count", 0),
    summary.get("filtered_val_strict_query_count", 0),
)
PY
}

start_step "准备本轮运行 ids"
RUNTIME_ASSET_SOURCE="runtime_refreshed_for_preflight"
if prepared_runtime_assets_ready && ! prepared_runtime_assets_stale; then
  RUNTIME_ASSET_SOURCE="runtime_prepare_reused"
  ID_COUNTS=$(read_runtime_summary_counts) || fail_now "读取 runtime prepare 产物失败"
elif [ "${AUTO_RUN_PREPARE_RUNTIME_SCRIPT}" = "1" ] && [ -f "${PREPARE_FULL_RUNTIME_SCRIPT}" ]; then
  bash "${PREPARE_FULL_RUNTIME_SCRIPT}" || fail_now "自动执行 04_prepare_full_dataset_runtime.sh 失败"
  prepared_runtime_assets_ready || fail_now "04_prepare_full_dataset_runtime.sh 未生成 runtime 资产"
  ID_COUNTS=$(read_runtime_summary_counts) || fail_now "读取 runtime prepare 产物失败"
  RUNTIME_ASSET_SOURCE="runtime_prepare_autorun"
else
  ID_COUNTS=$(build_runtime_ids) || fail_now "运行 ids 生成失败；请先运行 04_prepare_full_dataset_runtime.sh"
fi
read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT <<< "${ID_COUNTS}"
EFFECTIVE_EXAMPLES_PER_EPOCH="${ACTUAL_TRAIN_DATASET_LEN}"
if [ "${EFFECTIVE_EXAMPLES_PER_EPOCH}" -gt "${N_EXAMPLES_PER_EPOCH_CAP}" ]; then
  EFFECTIVE_EXAMPLES_PER_EPOCH="${N_EXAMPLES_PER_EPOCH_CAP}"
fi
finish_step "运行 ids 已就绪 source=${RUNTIME_ASSET_SOURCE} train=${ACTUAL_TRAIN_DATASET_LEN} val_dev=${ACTUAL_VAL_DEV_DATASET_LEN} val_strict=${ACTUAL_VAL_STRICT_DATASET_LEN} filtered=${FILTERED_BAD_COUNT}"

STRUCTURAL_PRESCAN_SUMMARY_FILE="${DATASET_DIR}/structural_prescan_summary_preflight.json"
STRUCTURAL_PRESCAN_NEW_BAD_COUNT=0
STRUCTURAL_PRESCAN_SCANNED=0
STRUCTURAL_PRESCAN_MISSING_STRUCTURE_COUNT=0
if [ "${ENABLE_STRUCTURAL_PRESCAN}" = "1" ]; then
  start_step "结构坏样本预扫描"
  STRUCTURAL_PRESCAN_OUTPUT=$("${PYTHON_BIN}" "${PROJECT_ROOT}/preblacklist_structurally_invalid_examples.py" \
    --project-root "${PROJECT_ROOT}" \
    --datasets-config "${DATASETS_CONFIG}" \
    --source-parquet "${SOURCE_PARQUET}" \
    --dataset-dir "${DATASET_DIR}" \
    --runtime-train-ids "${RUNTIME_TRAIN_IDS_FILE}" \
    --runtime-val-dev-ids "${RUNTIME_VAL_DEV_IDS_FILE}" \
    --runtime-val-strict-ids "${RUNTIME_VAL_STRICT_IDS_FILE}" \
    --auto-bad-examples-json "${AUTO_BAD_EXAMPLES_JSON}" \
    --summary-out "${STRUCTURAL_PRESCAN_SUMMARY_FILE}" \
    --max-examples "${STRUCTURAL_PRESCAN_MAX_EXAMPLES}") || fail_now "结构坏样本预扫描失败"
  echo "${STRUCTURAL_PRESCAN_OUTPUT}"
  STRUCTURAL_PRESCAN_NEW_BAD_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_new_bad_count=/{print $2}')
  STRUCTURAL_PRESCAN_SCANNED=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_scanned=/{print $2}')
  STRUCTURAL_PRESCAN_MISSING_STRUCTURE_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_missing_structure_count=/{print $2}')
  STRUCTURAL_PRESCAN_NO_CROP_CENTER_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_no_crop_center_count=/{print $2}')
  STRUCTURAL_PRESCAN_CENTER_TOKEN_MISMATCH_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_center_token_mismatch_count=/{print $2}')
  STRUCTURAL_PRESCAN_AMBIGUOUS_RESIDUE_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_ambiguous_residue_annotations_count=/{print $2}')
  STRUCTURAL_PRESCAN_UNRESOLVED_TOKEN_ATOMS_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_unresolved_token_atoms_count=/{print $2}')
  STRUCTURAL_PRESCAN_UNKNOWN_FAILURE_COUNT=$(echo "${STRUCTURAL_PRESCAN_OUTPUT}" | awk -F= '/structural_prescan_unknown_failure_count=/{print $2}')
  if [ "${STRUCTURAL_PRESCAN_FAIL_ON_UNKNOWN_FAILURES}" = "1" ] && [ "${STRUCTURAL_PRESCAN_UNKNOWN_FAILURE_COUNT:-0}" -gt 0 ]; then
    fail_now "结构坏样本预扫描发现 ${STRUCTURAL_PRESCAN_UNKNOWN_FAILURE_COUNT} 个未知异常，请先检查 ${STRUCTURAL_PRESCAN_SUMMARY_FILE}"
  fi
  if [ "${STRUCTURAL_PRESCAN_FAIL_ON_MISSING_STRUCTURE_BURST}" = "1" ]; then
    PRESCAN_GUARD_OUTPUT=$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
summary = json.loads(Path(r"${STRUCTURAL_PRESCAN_SUMMARY_FILE}").read_text(encoding="utf-8"))
scanned = int(summary.get("scanned", 0))
failure_type_counts = summary.get("failure_type_counts", {}) or {}
missing = int(failure_type_counts.get("missing_structure", 0))
ratio = (missing / scanned) if scanned else 0.0
limit = float("${STRUCTURAL_PRESCAN_MAX_MISSING_STRUCTURE_RATIO}")
guard_fail = int(scanned > 0 and ratio > limit)
print(f"missing_structure_ratio={ratio:.4f}")
print(f"missing_structure_guard_fail={guard_fail}")
PY
    ) || fail_now "结构预扫描异常闸门计算失败"
    echo "${PRESCAN_GUARD_OUTPUT}"
    STRUCTURAL_PRESCAN_MISSING_STRUCTURE_GUARD_FAIL=$(echo "${PRESCAN_GUARD_OUTPUT}" | awk -F= '/missing_structure_guard_fail=/{print $2}')
    if [ "${STRUCTURAL_PRESCAN_MISSING_STRUCTURE_GUARD_FAIL:-0}" = "1" ]; then
      fail_now "结构预扫描发现缺失 CIF 比例异常高，当前 Combined_PDBs 目录可能不是完整修补版: ${PDB_DATA_DIR}"
    fi
  fi
  if [ -n "${STRUCTURAL_PRESCAN_NEW_BAD_COUNT}" ] && [ "${STRUCTURAL_PRESCAN_NEW_BAD_COUNT}" -gt 0 ]; then
    ID_COUNTS=$(build_runtime_ids) || fail_now "结构坏样本预扫描后刷新运行 ids 失败"
    read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT <<< "${ID_COUNTS}"
    EFFECTIVE_EXAMPLES_PER_EPOCH="${ACTUAL_TRAIN_DATASET_LEN}"
    if [ "${EFFECTIVE_EXAMPLES_PER_EPOCH}" -gt "${N_EXAMPLES_PER_EPOCH_CAP}" ]; then
      EFFECTIVE_EXAMPLES_PER_EPOCH="${N_EXAMPLES_PER_EPOCH_CAP}"
    fi
  fi
  finish_step "结构坏样本预扫描完成 new_bad=${STRUCTURAL_PRESCAN_NEW_BAD_COUNT:-0} no_crop_center=${STRUCTURAL_PRESCAN_NO_CROP_CENTER_COUNT:-0} center_token_mismatch=${STRUCTURAL_PRESCAN_CENTER_TOKEN_MISMATCH_COUNT:-0} ambiguous_residue=${STRUCTURAL_PRESCAN_AMBIGUOUS_RESIDUE_COUNT:-0} unresolved_token_atoms=${STRUCTURAL_PRESCAN_UNRESOLVED_TOKEN_ATOMS_COUNT:-0} train=${ACTUAL_TRAIN_DATASET_LEN} val_dev=${ACTUAL_VAL_DEV_DATASET_LEN} val_strict=${ACTUAL_VAL_STRICT_DATASET_LEN}"
fi

start_step "检查并扩充最小可用 val_dev"
VAL_DEV_REBALANCE_OUTPUT=$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

source_parquet = Path(r"${SOURCE_PARQUET}")
val_dev_path = Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")
val_strict_path = Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")
effective_path = Path(r"${EFFECTIVE_VAL_DEV_IDS_FILE}")
min_ids = int("${MIN_EFFECTIVE_VAL_DEV_IDS}")
min_hotspot = int("${MIN_EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE}")

def load_ids(path: Path):
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(map(str, payload.get("example_ids", [])))
    return list(map(str, payload))

def has_structured_hotspot_items(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    items = payload.get("items", [])
    if not isinstance(items, list):
        return False
    return any(isinstance(item, dict) and str(item.get("tag", "")).strip() for item in items)

def has_hotspot_high_conf(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    return any(isinstance(v, dict) and bool(v.get("hotspot_high_conf", 0)) for v in payload.values())

parquet_columns = pq.read_schema(source_parquet).names
if "select_hotspots_json" in parquet_columns:
    select_hotspots_col = "select_hotspots_json"
elif "select_hotspots" in parquet_columns:
    select_hotspots_col = "select_hotspots"
else:
    raise SystemExit("missing hotspot column: expected one of select_hotspots_json/select_hotspots")

df = pd.read_parquet(source_parquet, columns=["example_id", select_hotspots_col, "idr_features_json"])
df["example_id"] = df["example_id"].astype(str)
positive_ids = set(
    df.loc[
        df[select_hotspots_col].map(has_structured_hotspot_items) | df["idr_features_json"].map(has_hotspot_high_conf),
        "example_id",
    ].tolist()
)

val_dev_ids = load_ids(val_dev_path)
val_strict_ids = load_ids(val_strict_path)
effective_ids = list(val_dev_ids)
effective_pos = sum(1 for x in effective_ids if x in positive_ids)

if len(effective_ids) < min_ids or effective_pos < min_hotspot:
    for x in val_strict_ids:
        if x in positive_ids and x not in effective_ids:
            effective_ids.append(x)
        effective_pos = sum(1 for y in effective_ids if y in positive_ids)
        if len(effective_ids) >= min_ids and effective_pos >= min_hotspot:
            break
    for x in val_strict_ids:
        if x not in effective_ids:
            effective_ids.append(x)
        if len(effective_ids) >= min_ids:
            break

effective_path.write_text(json.dumps({"example_ids": effective_ids}, indent=2), encoding="utf-8")
print(f"effective_val_dev_ids_file={effective_path}")
print(f"effective_val_dev_count={len(effective_ids)}")
print(f"effective_val_dev_hotspot_positive={sum(1 for x in effective_ids if x in positive_ids)}")
PY
)
echo "${VAL_DEV_REBALANCE_OUTPUT}"
EFFECTIVE_VAL_DEV_IDS_FILE=$(echo "${VAL_DEV_REBALANCE_OUTPUT}" | awk -F= '/effective_val_dev_ids_file=/{print $2}')
EFFECTIVE_VAL_DEV_COUNT=$(echo "${VAL_DEV_REBALANCE_OUTPUT}" | awk -F= '/effective_val_dev_count=/{print $2}')
EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE=$(echo "${VAL_DEV_REBALANCE_OUTPUT}" | awk -F= '/effective_val_dev_hotspot_positive=/{print $2}')
finish_step "val_dev 已检查/扩充"

start_step "统计 train/dev/strict 热点正例概况"
HOTSPOT_SPLIT_STATS=$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

source_parquet = Path(r"${SOURCE_PARQUET}")
train_ids_path = Path(r"${RUNTIME_TRAIN_IDS_FILE}")
val_dev_ids_path = Path(r"${EFFECTIVE_VAL_DEV_IDS_FILE}")
val_strict_ids_path = Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")

def load_ids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(map(str, payload.get("example_ids", [])))
    return list(map(str, payload))

def has_structured_hotspot_items(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    items = payload.get("items", [])
    if not isinstance(items, list):
        return False
    return any(isinstance(item, dict) and str(item.get("tag", "")).strip() for item in items)

def has_hotspot_high_conf(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    return any(isinstance(v, dict) and bool(v.get("hotspot_high_conf", 0)) for v in payload.values())

parquet_columns = pq.read_schema(source_parquet).names
if "select_hotspots_json" in parquet_columns:
    select_hotspots_col = "select_hotspots_json"
elif "select_hotspots" in parquet_columns:
    select_hotspots_col = "select_hotspots"
else:
    raise SystemExit("missing hotspot column: expected one of select_hotspots_json/select_hotspots")

df = pd.read_parquet(source_parquet, columns=["example_id", select_hotspots_col, "idr_features_json"])
df["example_id"] = df["example_id"].astype(str)
df["json_items_nonempty"] = df[select_hotspots_col].map(has_structured_hotspot_items)
df["hotspot_positive"] = df["json_items_nonempty"] | df["idr_features_json"].map(has_hotspot_high_conf)

def stats(name, ids):
    sub = df[df["example_id"].isin(set(ids))]
    if len(sub) == 0:
        print(f"{name}_count=0")
        print(f"{name}_json_items_nonempty_ratio=0.0000")
        print(f"{name}_hotspot_positive_ratio=0.0000")
        return
    print(f"{name}_count={len(sub)}")
    print(f"{name}_json_items_nonempty_ratio={sub['json_items_nonempty'].mean():.4f}")
    print(f"{name}_hotspot_positive_ratio={sub['hotspot_positive'].mean():.4f}")

stats("train", load_ids(train_ids_path))
stats("val_dev_effective", load_ids(val_dev_ids_path))
stats("val_strict", load_ids(val_strict_ids_path))
PY
)
echo "${HOTSPOT_SPLIT_STATS}"
TRAIN_HOTSPOT_POSITIVE_RATIO=$(echo "${HOTSPOT_SPLIT_STATS}" | awk -F= '/train_hotspot_positive_ratio=/{print $2}')
VAL_DEV_EFFECTIVE_HOTSPOT_POSITIVE_RATIO=$(echo "${HOTSPOT_SPLIT_STATS}" | awk -F= '/val_dev_effective_hotspot_positive_ratio=/{print $2}')
VAL_STRICT_HOTSPOT_POSITIVE_RATIO=$(echo "${HOTSPOT_SPLIT_STATS}" | awk -F= '/val_strict_hotspot_positive_ratio=/{print $2}')
finish_step "热点正例概况统计完成"

start_step "热点映射与代码路径预检"
HOTSPOT_PREFLIGHT_OUTPUT=$("${PYTHON_BIN}" - <<PY
import hashlib
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import biotite.structure.io as strucio

import rfd3.transforms.ppi_transforms as ppi_mod
from rfd3.transforms.ppi_transforms import normalize_select_hotspots, get_atom_mask_from_select_hotspots

source_parquet = Path(r"${SOURCE_PARQUET}")
pdb_dir = Path(r"${PDB_DATA_DIR}")
max_examples = int("${HOTSPOT_PREFLIGHT_MAX_EXAMPLES}")
min_success = int("${HOTSPOT_PREFLIGHT_MIN_SUCCESS}")

if float("${INTERFACE_HOTSPOT_WEIGHT}") <= 0 or float("${INTERFACE_ANCHOR_WEIGHT}") <= 0:
    raise SystemExit(
        "interface weights disabled: "
        + "hotspot=${INTERFACE_HOTSPOT_WEIGHT} "
        + "anchor=${INTERFACE_ANCHOR_WEIGHT}"
    )

ppi_path = Path(ppi_mod.__file__).resolve()
source_text = ppi_path.read_text(encoding="utf-8")
source_sha = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16]
print(f"loaded_ppi_transforms={ppi_path}")
print(f"loaded_ppi_transforms_sha16={source_sha}")
print("ordinal_fallback_present=" + str("_build_chain_ordinal_tag_variants_by_residue_start" in source_text))
print("hotspot_debug_fields_present=" + str("failed_select_hotspots_parse" in source_text and "hotspot_source_select" in source_text))

schema_names = pq.read_schema(source_parquet).names
if "select_hotspots_json" in schema_names:
    hotspot_col = "select_hotspots_json"
elif "select_hotspots" in schema_names:
    hotspot_col = "select_hotspots"
else:
    raise SystemExit("missing hotspot column in parquet")

columns = ["pdb_id", "pn_unit_2_iid", hotspot_col, "idr_features_json"]
df = pd.read_parquet(source_parquet, columns=columns)
checked = 0
success = 0
missing_cif = 0
for _, row in df.iterrows():
    raw_select = row.get(hotspot_col)
    raw_idr = row.get("idr_features_json")
    select_hotspots = normalize_select_hotspots(
        None if hotspot_col == "select_hotspots_json" else raw_select,
        raw_select if hotspot_col == "select_hotspots_json" else None,
        raw_idr,
    )
    if not select_hotspots:
        continue
    pdb_path = pdb_dir / f"{row['pdb_id']}.cif"
    if not pdb_path.is_file():
        missing_cif += 1
        continue
    aa = strucio.load_structure(str(pdb_path))
    if aa.array_length() > 0 and len(aa.shape) > 1:
        aa = aa[0]
    if "label_asym_id" not in aa.get_annotation_categories():
        aa.set_annotation("label_asym_id", aa.chain_id)
    if "pn_unit_iid" not in aa.get_annotation_categories():
        aa.set_annotation("pn_unit_iid", aa.chain_id)
    mask = get_atom_mask_from_select_hotspots(
        aa,
        select_hotspots=select_hotspots,
        binder_pn_unit_iid=str(row["pn_unit_2_iid"]),
    )
    checked += 1
    if int(mask.sum()) > 0:
        success += 1
    if checked >= max_examples:
        break

print(f"hotspot_preflight_checked={checked}")
print(f"hotspot_preflight_success={success}")
print(f"hotspot_preflight_missing_cif={missing_cif}")
if checked == 0:
    raise SystemExit("hotspot preflight checked 0 examples")
if success < min_success:
    raise SystemExit(
        f"hotspot preflight insufficient success: success={success} checked={checked} min_success={min_success}"
    )
PY
) || fail_now "热点映射预检失败，请先修复代码路径/数据映射问题后再训练"
echo "${HOTSPOT_PREFLIGHT_OUTPUT}"
HOTSPOT_PREFLIGHT_CHECKED=$(echo "${HOTSPOT_PREFLIGHT_OUTPUT}" | awk -F= '/hotspot_preflight_checked=/{print $2}')
HOTSPOT_PREFLIGHT_SUCCESS=$(echo "${HOTSPOT_PREFLIGHT_OUTPUT}" | awk -F= '/hotspot_preflight_success=/{print $2}')
HOTSPOT_PREFLIGHT_MISSING_CIF=$(echo "${HOTSPOT_PREFLIGHT_OUTPUT}" | awk -F= '/hotspot_preflight_missing_cif=/{print $2}')
LOADED_PPI_TRANSFORMS=$(echo "${HOTSPOT_PREFLIGHT_OUTPUT}" | awk -F= '/loaded_ppi_transforms=/{print $2}')
LOADED_PPI_TRANSFORMS_SHA16=$(echo "${HOTSPOT_PREFLIGHT_OUTPUT}" | awk -F= '/loaded_ppi_transforms_sha16=/{print $2}')
finish_step "热点映射与代码路径预检通过"

start_step "写出训练前预检摘要"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

summary = {
    "dataset_dir": r"${DATASET_DIR}",
    "source_parquet": r"${SOURCE_PARQUET}",
    "runtime_asset_source": r"${RUNTIME_ASSET_SOURCE}",
    "runtime_train_count": int("${ACTUAL_TRAIN_DATASET_LEN}"),
    "runtime_val_dev_count": int("${ACTUAL_VAL_DEV_DATASET_LEN}"),
    "runtime_val_strict_count": int("${ACTUAL_VAL_STRICT_DATASET_LEN}"),
    "effective_examples_per_epoch": int("${EFFECTIVE_EXAMPLES_PER_EPOCH}"),
    "filtered_bad_count": int("${FILTERED_BAD_COUNT}"),
    "biological_excluded_count": int("${BIOLOGICAL_EXCLUDED_COUNT}"),
    "engineering_unstable_count": int("${ENGINEERING_UNSTABLE_COUNT}"),
    "filtered_train_query_count": int("${FILTERED_TRAIN_QUERY_COUNT}"),
    "filtered_val_dev_query_count": int("${FILTERED_VAL_DEV_QUERY_COUNT}"),
    "filtered_val_strict_query_count": int("${FILTERED_VAL_STRICT_QUERY_COUNT}"),
    "effective_val_dev_ids_file": r"${EFFECTIVE_VAL_DEV_IDS_FILE}",
    "effective_val_dev_count": int("${EFFECTIVE_VAL_DEV_COUNT:-0}"),
    "effective_val_dev_hotspot_positive": int("${EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE:-0}"),
    "train_hotspot_positive_ratio": float("${TRAIN_HOTSPOT_POSITIVE_RATIO:-0}"),
    "val_dev_effective_hotspot_positive_ratio": float("${VAL_DEV_EFFECTIVE_HOTSPOT_POSITIVE_RATIO:-0}"),
    "val_strict_hotspot_positive_ratio": float("${VAL_STRICT_HOTSPOT_POSITIVE_RATIO:-0}"),
    "structural_prescan_enabled": int("${ENABLE_STRUCTURAL_PRESCAN}"),
    "structural_prescan_scanned": int("${STRUCTURAL_PRESCAN_SCANNED:-0}"),
    "structural_prescan_new_bad_count": int("${STRUCTURAL_PRESCAN_NEW_BAD_COUNT:-0}"),
    "structural_prescan_missing_structure_count": int("${STRUCTURAL_PRESCAN_MISSING_STRUCTURE_COUNT:-0}"),
    "structural_prescan_no_crop_center_count": int("${STRUCTURAL_PRESCAN_NO_CROP_CENTER_COUNT:-0}"),
    "structural_prescan_center_token_mismatch_count": int("${STRUCTURAL_PRESCAN_CENTER_TOKEN_MISMATCH_COUNT:-0}"),
    "structural_prescan_ambiguous_residue_count": int("${STRUCTURAL_PRESCAN_AMBIGUOUS_RESIDUE_COUNT:-0}"),
    "structural_prescan_unresolved_token_atoms_count": int("${STRUCTURAL_PRESCAN_UNRESOLVED_TOKEN_ATOMS_COUNT:-0}"),
    "structural_prescan_unknown_failure_count": int("${STRUCTURAL_PRESCAN_UNKNOWN_FAILURE_COUNT:-0}"),
    "structural_prescan_summary_file": r"${STRUCTURAL_PRESCAN_SUMMARY_FILE}",
    "hotspot_preflight_checked": int("${HOTSPOT_PREFLIGHT_CHECKED:-0}"),
    "hotspot_preflight_success": int("${HOTSPOT_PREFLIGHT_SUCCESS:-0}"),
    "hotspot_preflight_missing_cif": int("${HOTSPOT_PREFLIGHT_MISSING_CIF:-0}"),
    "loaded_ppi_transforms": r"${LOADED_PPI_TRANSFORMS:-}",
    "loaded_ppi_transforms_sha16": r"${LOADED_PPI_TRANSFORMS_SHA16:-}",
}
Path(r"${RUNTIME_PREFLIGHT_SUMMARY_FILE}").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
finish_step "训练前预检摘要已写出"

END_TIME=$(date +%s)
log "preflight_time_sec=$((END_TIME-START_TIME))"
echo "========== Full Training Preflight =========="
echo "[OK] dataset_dir: ${DATASET_DIR}"
echo "[OK] runtime_preflight_summary: ${RUNTIME_PREFLIGHT_SUMMARY_FILE}"
echo "[OK] effective_val_dev_ids: ${EFFECTIVE_VAL_DEV_IDS_FILE}"
echo "[OK] runtime_train_count: ${ACTUAL_TRAIN_DATASET_LEN}"
echo "[OK] hotspot_preflight_success: ${HOTSPOT_PREFLIGHT_SUCCESS:-0}/${HOTSPOT_PREFLIGHT_CHECKED:-0}"
echo "[NEXT] 现在可以提交 05_submit_bubble_sy_medium.sh"
echo "============================================="
