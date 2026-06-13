#!/bin/bash

set -euo pipefail

SCRIPT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FIXED_PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-${PROJECT_ROOT:-${SCRIPT_ROOT}}}"
if [ -d "${FIXED_PROJECT_ROOT}" ]; then
  ROOT="${FIXED_PROJECT_ROOT}"
else
  ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi

export PYTHON_BIN="${PYTHON_BIN:-python}"
if [ -n "${DATASET_DIR:-}" ] && [ -d "${DATASET_DIR}" ]; then
  export DATASET_DIR
elif [ -d "${ROOT}/dataset_full_fixed" ]; then
  export DATASET_DIR="${ROOT}/dataset_full_fixed"
else
  echo "[FATAL] 未找到完整数据集: ${ROOT}/dataset_full_fixed" >&2
  return 1 2>/dev/null || exit 1
fi

DATASET_BASENAME=$(basename "${DATASET_DIR}")
DEFAULT_SPLIT_SUBDIR="split_full"

export SOURCE_DATASET_FOR_SPLITS="${SOURCE_DATASET_FOR_SPLITS:-${DATASET_DIR}}"
export SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${SOURCE_DATASET_FOR_SPLITS}/${DEFAULT_SPLIT_SUBDIR}}"
export INPUT_DIR="${INPUT_DIR:-${DATASET_DIR}}"
export OUTPUT_DIR="${OUTPUT_DIR:-${DATASET_DIR}}"

if [ ! -d "${INPUT_DIR}" ] && [ -d "${DATASET_DIR}" ]; then
  export INPUT_DIR="${DATASET_DIR}"
fi
export TOTAL_BATCHES="${TOTAL_BATCHES:-20}"
export BATCH_IDX="${BATCH_IDX:-0}"

export SOURCE_PARQUET_NAME="${SOURCE_PARQUET_NAME:-interfaces_df_train.parquet}"
if [ -z "${SOURCE_PARQUET:-}" ]; then
  if [ "${TOTAL_BATCHES:-20}" != "1" ]; then
    export SOURCE_PARQUET="${OUTPUT_DIR}/interfaces_df_train_part_${BATCH_IDX:-0}.parquet"
  else
    export SOURCE_PARQUET="${OUTPUT_DIR}/${SOURCE_PARQUET_NAME}"
  fi
else
  export SOURCE_PARQUET
fi

export BASE_TRAIN_IDS_FILE="${BASE_TRAIN_IDS_FILE:-${SPLIT_OUTPUT_DIR}/train_ids.json}"
export BASE_VAL_DEV_IDS_FILE="${BASE_VAL_DEV_IDS_FILE:-${SPLIT_OUTPUT_DIR}/val_dev_ids.json}"
export BASE_VAL_STRICT_IDS_FILE="${BASE_VAL_STRICT_IDS_FILE:-${SPLIT_OUTPUT_DIR}/val_strict_ids.json}"

export MANUAL_BAD_EXAMPLES_JSON="${MANUAL_BAD_EXAMPLES_JSON:-${SOURCE_DATASET_FOR_SPLITS}/manual_bad_examples.json}"
export AUTO_BAD_EXAMPLES_JSON="${AUTO_BAD_EXAMPLES_JSON:-${SOURCE_DATASET_FOR_SPLITS}/auto_bad_train_examples.json}"
export BIOLOGICAL_EXCLUDED_IDS_FILE="${BIOLOGICAL_EXCLUDED_IDS_FILE:-${SPLIT_OUTPUT_DIR}/excluded_ids.json}"
export ENGINEERING_UNSTABLE_IDS_FILE="${ENGINEERING_UNSTABLE_IDS_FILE:-${SPLIT_OUTPUT_DIR}/unstable_ids.json}"

export RUNTIME_TRAIN_IDS_FILE="${RUNTIME_TRAIN_IDS_FILE:-${SOURCE_DATASET_FOR_SPLITS}/runtime_train_ids.json}"
export RUNTIME_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE:-${SOURCE_DATASET_FOR_SPLITS}/runtime_val_dev_ids.json}"
export RUNTIME_VAL_STRICT_IDS_FILE="${RUNTIME_VAL_STRICT_IDS_FILE:-${SOURCE_DATASET_FOR_SPLITS}/runtime_val_strict_ids.json}"
export RUNTIME_CLEANING_SUMMARY_FILE="${RUNTIME_CLEANING_SUMMARY_FILE:-${SOURCE_DATASET_FOR_SPLITS}/runtime_cleaning_summary.json}"
export RUNTIME_CANDIDATE_IDS_FILE="${RUNTIME_CANDIDATE_IDS_FILE:-${SOURCE_DATASET_FOR_SPLITS}/runtime_candidate_example_ids.json}"

export BIOINF_CACHE_DIR="${BIOINF_CACHE_DIR:-${SOURCE_DATASET_FOR_SPLITS}/bioinf_cache}"
export UNIPROT_SEQ_JSON="${UNIPROT_SEQ_JSON:-${SOURCE_DATASET_FOR_SPLITS}/Uniprot_seq.json}"
export DISOBIND_UNIPROT_SEQ_JSON="${DISOBIND_UNIPROT_SEQ_JSON:-${SOURCE_DATASET_FOR_SPLITS}/Disobind_Uniprot_seq.json}"

export IUPRED2A_PY="${IUPRED2A_PY:-${ROOT}/bioinf/iupred2a}"
export IUPRED_TYPE="${IUPRED_TYPE:-short}"
export IUPRED2A_CMD="${IUPRED2A_CMD:-}"
export ESPRITZ_CMD="${ESPRITZ_CMD:-}"
export ANCHOR2_CMD="${ANCHOR2_CMD:-}"
export IDR_THRESHOLD="${IDR_THRESHOLD:-0.5}"
export ANCHOR_THRESHOLD="${ANCHOR_THRESHOLD:-0.5}"
export DISABLE_GEOMETRY_ANCHOR_BLEND="${DISABLE_GEOMETRY_ANCHOR_BLEND:-0}"

export PREPARE_SCRIPT="${PREPARE_SCRIPT:-${ROOT}/prepare_runtime_training_assets.py}"
export PARQUET_BUILD_SCRIPT="${PARQUET_BUILD_SCRIPT:-${ROOT}/data/data_process/pre_submit/4_refresh_mmcif_and_make_parquet.py}"
export BUBBLE_SCRIPT="${BUBBLE_SCRIPT:-${ROOT}/05_submit_bubble_sy_medium.sh}"

normalize_iupred_path() {
  if [ -d "${IUPRED2A_PY}" ] && [ -f "${IUPRED2A_PY}/iupred2a.py" ]; then
    export IUPRED2A_PY="${IUPRED2A_PY}/iupred2a.py"
  fi

  # Auto-detect ESpritz in common bioinf path if not provided.
  # Prefer the perl entrypoint because some clusters ship a non-executable
  # `espritz` file that causes PermissionError when invoked directly.
  if [ -z "${ESPRITZ_CMD}" ]; then
    if [ -f "${ROOT}/bioinf/espritz/espritz.pl" ]; then
      export ESPRITZ_CMD="perl ${ROOT}/bioinf/espritz/espritz.pl {input_fasta}"
    elif [ -x "${ROOT}/bioinf/espritz/espritz" ]; then
      export ESPRITZ_CMD="${ROOT}/bioinf/espritz/espritz {input_fasta}"
    fi
  fi

  # If explicit script path to iupred2a exists, auto-fill commands
  if [ -z "${IUPRED2A_CMD}" ] && [ -f "${IUPRED2A_PY}" ]; then
    export IUPRED2A_CMD="python ${IUPRED2A_PY} {input_fasta} ${IUPRED_TYPE}"
  fi
  if [ -z "${ANCHOR2_CMD}" ] && [ -f "${IUPRED2A_PY}" ]; then
    export ANCHOR2_CMD="python ${IUPRED2A_PY} -a {input_fasta} ${IUPRED_TYPE}"
  fi
}

normalize_iupred_path
