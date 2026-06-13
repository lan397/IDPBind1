#!/bin/bash
#SBATCH --job-name=05_submit_bubble_sy_medium_epoch0080
#SBATCH --partition=a800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1  
#SBATCH --output=05_submit_bubble_sy_medium_epoch0080%j.out
#SBATCH --error=05_submit_bubble_sy_medium_epoch0080%j.err

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
FIXED_PROJECT_ROOT="${PROJECT_ROOT_OVERRIDE:-${SCRIPT_DIR}}"
FIXED_FULL_DATASET_DIR="${DATASET_FULL_FIXED_OVERRIDE:-${FIXED_PROJECT_ROOT}/dataset_full_fixed}"
cd "${SCRIPT_DIR}"

if [ -z "${SLURM_JOB_ID:-}" ]; then
  SUBMIT_LOG_PATH="${SCRIPT_DIR}/submit.out"
  : > "${SUBMIT_LOG_PATH}"
  exec > >(tee -a "${SUBMIT_LOG_PATH}") 2>&1
  echo "[INFO] 检测到直接通过 bash 运行，已将 stdout/stderr 重定向到 ${SUBMIT_LOG_PATH}"
fi

SCRIPT_SHA16=$(sha256sum "${BASH_SOURCE[0]}" | awk '{print substr($1,1,16)}')
SCRIPT_SHA256=$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')
RUNTIME_MARKER="BUBBLE_SUBMIT_FINGERPRINT_V20260427A"

emit_runtime_fingerprint() {
  local now_utc
  now_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
  {
    echo "========== ${RUNTIME_MARKER} =========="
    echo "fingerprint.script=${BASH_SOURCE[0]}"
    echo "fingerprint.script_dir=${SCRIPT_DIR}"
    echo "fingerprint.cwd=$(pwd)"
    echo "fingerprint.sha16=${SCRIPT_SHA16}"
    echo "fingerprint.sha256=${SCRIPT_SHA256}"
    echo "fingerprint.timestamp_utc=${now_utc}"
    echo "======================================="
  } | tee /dev/stderr
}

emit_runtime_fingerprint

if [ -d "${FIXED_PROJECT_ROOT}" ] && [ -f "${FIXED_PROJECT_ROOT}/pipeline/bioinf_pipeline_common.sh" ]; then
  PROJECT_ROOT="${FIXED_PROJECT_ROOT}"
elif [ -f "${SCRIPT_DIR}/pipeline/bioinf_pipeline_common.sh" ]; then
  PROJECT_ROOT="${SCRIPT_DIR}"
elif [ -f "$(cd "${SCRIPT_DIR}/.." && pwd)/pipeline/bioinf_pipeline_common.sh" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  echo "[FATAL] 无法定位项目根目录，未找到 bioinf_pipeline_common.sh" >&2
  exit 1
fi

# 某些提交/同步环境会丢失这个隐藏标记文件，导致 rfd3/train.py 的 rootutils 在启动前直接失败。
if [ ! -f "${PROJECT_ROOT}/.project-root" ]; then
  : > "${PROJECT_ROOT}/.project-root" || {
    echo "[FATAL] 无法创建项目根目录标记文件: ${PROJECT_ROOT}/.project-root" >&2
    exit 1
  }
fi

cd "${PROJECT_ROOT}"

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

if [ -z "${DATASET_DIR:-}" ] && [ -f "${SCRIPT_DIR}/interfaces_df_train.parquet" ] && [ -d "${SCRIPT_DIR}/Combined_PDBs" ]; then
  export DATASET_DIR="${SCRIPT_DIR}"
fi

if [ -n "${DATASET_DIR:-}" ] && [ -d "${DATASET_DIR}" ]; then
  DATASET_DIR="$(remap_full_dataset_path "${DATASET_DIR}")"
  export DATASET_DIR
elif [ -d "${PREFERRED_FULL_DATASET_DIR}" ]; then
  export DATASET_DIR="${PREFERRED_FULL_DATASET_DIR}"
elif [ -d "${PROJECT_ROOT}/dataset_full_fixed" ]; then
  export DATASET_DIR="${PROJECT_ROOT}/dataset_full_fixed"
else
  echo "[FATAL] 未找到完整数据集 ${PROJECT_ROOT}/dataset_full_fixed" >&2
  exit 1
fi
DATASET_BASENAME=$(basename "${DATASET_DIR}")
DEFAULT_SPLIT_SUBDIR="split_full"
DATASET_MODE_LABEL="full dataset"
export OUTPUT_DIR="${OUTPUT_DIR:-${AUTODL_TMP_ROOT}/outputs_train}"
export TOTAL_BATCHES="${TOTAL_BATCHES:-1}"
export BATCH_IDX="${BATCH_IDX:-0}"
export SOURCE_DATASET_FOR_SPLITS="${DATASET_DIR}"
export SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${DATASET_DIR}/${DEFAULT_SPLIT_SUBDIR}}"

source "${PROJECT_ROOT}/pipeline/bioinf_pipeline_common.sh"

echo "[INFO] 使用 ${DATASET_MODE_LABEL} 训练"
echo "[INFO] SCRIPT_SHA16=${SCRIPT_SHA16}"
echo "[INFO] DATASET_DIR=${DATASET_DIR}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[INFO] TOTAL_BATCHES=${TOTAL_BATCHES} BATCH_IDX=${BATCH_IDX}"
if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
  echo "[INFO] 当前默认优先使用完整数据集 dataset_full_fixed"
else
  echo "[INFO] 当前未检测到完整数据集，回退到子集数据集"
fi

export PROJECT_ROOT
export DATASET_DIR
export SOURCE_DATASET_FOR_SPLITS="${DATASET_DIR}"
export SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${DATASET_DIR}/${DEFAULT_SPLIT_SUBDIR}}"
if [ -f "${DATASET_DIR}/interfaces_df_train.parquet" ]; then
  export SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train.parquet"
elif [ -f "${DATASET_DIR}/interfaces_df_train_strict.parquet" ]; then
  export SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train_strict.parquet"
else
  export SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train.parquet"
fi
export PDB_PARQUET_DIR="${DATASET_DIR}"
export PDB_DATA_DIR="${DATASET_DIR}/Combined_PDBs"
export IDR_SOURCE_DIR="${DATASET_DIR}/IDR_PDBs"
export AUTO_BAD_EXAMPLES_JSON="${DATASET_DIR}/auto_bad_train_examples.json"
export MANUAL_BAD_EXAMPLES_JSON="${DATASET_DIR}/manual_bad_examples.json"
export BIOLOGICAL_EXCLUDED_IDS_FILE="${SPLIT_OUTPUT_DIR}/excluded_ids.json"
export ENGINEERING_UNSTABLE_IDS_FILE="${SPLIT_OUTPUT_DIR}/unstable_ids.json"
export RUNTIME_TRAIN_IDS_FILE="${DATASET_DIR}/runtime_train_ids.json"
export RUNTIME_VAL_DEV_IDS_FILE="${DATASET_DIR}/runtime_val_dev_ids.json"
export RUNTIME_VAL_STRICT_IDS_FILE="${DATASET_DIR}/runtime_val_strict_ids.json"
export RUNTIME_CLEANING_SUMMARY_FILE="${DATASET_DIR}/runtime_cleaning_summary.json"
export RUNTIME_CANDIDATE_IDS_FILE="${DATASET_DIR}/runtime_candidate_example_ids.json"

if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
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

write_validation_transform_cache_stats() {
  local cache_root="$1"
  local summary_path="$2"
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

cache_root = Path(r"""${cache_root}""")
summary_path = Path(r"""${summary_path}""")
totals = {"hits": 0, "misses": 0, "writes": 0, "stat_files": 0}
namespaces = {}

if cache_root.is_dir():
    for stats_file in sorted(cache_root.glob("*/_stats/*.json")):
        try:
            payload = json.loads(stats_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        namespace = stats_file.parent.parent.name
        namespace_counts = namespaces.setdefault(
            namespace, {"hits": 0, "misses": 0, "writes": 0, "stat_files": 0}
        )
        namespace_counts["stat_files"] += 1
        totals["stat_files"] += 1
        for key in ("hits", "misses", "writes"):
            value = int(payload.get(key, 0) or 0)
            namespace_counts[key] += value
            totals[key] += value

payload = {
    "cache_type": "validation_transform",
    "cache_root": str(cache_root),
    "namespaces": namespaces,
    **totals,
}
summary_path.write_text(
    json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
}

write_metadata_cache_stats() {
  local cache_root="$1"
  local summary_path="$2"
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

cache_root = Path(r"""${cache_root}""")
summary_path = Path(r"""${summary_path}""")
totals = {"hits": 0, "misses": 0, "writes": 0, "stat_files": 0}
namespaces = {}

stats_root = cache_root / "_stats"
if stats_root.is_dir():
    for stats_file in sorted(stats_root.glob("*.json")):
        try:
            payload = json.loads(stats_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        totals["stat_files"] += 1
        for namespace, counts in payload.get("namespaces", {}).items():
            namespace_counts = namespaces.setdefault(
                str(namespace),
                {"hits": 0, "misses": 0, "writes": 0},
            )
            for key in ("hits", "misses", "writes"):
                value = int(counts.get(key, 0) or 0)
                namespace_counts[key] += value
                totals[key] += value

payload = {
    "cache_type": "ppi_metadata",
    "cache_root": str(cache_root),
    "namespaces": namespaces,
    **totals,
}
summary_path.write_text(
    json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
}

write_directory_inventory() {
  local cache_root="$1"
  local summary_path="$2"
  local cache_label="$3"
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

cache_root = Path(r"""${cache_root}""")
summary_path = Path(r"""${summary_path}""")
file_count = 0
total_bytes = 0

if cache_root.is_dir():
    for path in cache_root.rglob("*"):
        if path.is_file():
            file_count += 1
            try:
                total_bytes += path.stat().st_size
            except Exception:
                pass

payload = {
    "cache_type": r"""${cache_label}""",
    "cache_root": str(cache_root),
    "file_count": file_count,
    "total_bytes": total_bytes,
}
summary_path.write_text(
    json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
PY
}

materialize_sampled_ids_file() {
  local source_path="$1"
  local target_count="$2"
  local output_path="$3"
  local sample_seed="$4"
  "${PYTHON_BIN}" - <<PY
import json
import random
from pathlib import Path

source_path = Path(r"""${source_path}""")
output_path = Path(r"""${output_path}""")
target_count = int(r"""${target_count}""")
sample_seed = int(r"""${sample_seed}""")

with source_path.open("r", encoding="utf-8") as f:
    payload = json.load(f)

if isinstance(payload, dict):
    ids = list(map(str, payload.get("example_ids", [])))
else:
    ids = list(map(str, payload))

original_count = len(ids)
if target_count <= 0 or original_count <= target_count:
    selected_ids = ids
else:
    rng = random.Random(sample_seed)
    shuffled_ids = list(ids)
    rng.shuffle(shuffled_ids)
    selected_ids = shuffled_ids[:target_count]

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    json.dumps({"example_ids": selected_ids}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(f"original_count={original_count}")
print(f"selected_count={len(selected_ids)}")
print(f"output_path={output_path}")
PY
}

count_ids_file() {
  local input_path="$1"
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

input_path = Path(r"""${input_path}""")
with input_path.open("r", encoding="utf-8") as f:
    payload = json.load(f)
if isinstance(payload, dict):
    ids = list(map(str, payload.get("example_ids", [])))
else:
    ids = list(map(str, payload))
print(len(ids))
PY
}

base_split_assets_ready() {
  [ -f "${BASE_TRAIN_IDS_FILE}" ] \
    && [ -f "${BASE_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${BASE_VAL_STRICT_IDS_FILE}" ]
}

runtime_prep_assets_ready() {
  [ -f "${RUNTIME_PREP_SUMMARY_FILE}" ] \
    && base_split_assets_ready \
    && [ -f "${RUNTIME_TRAIN_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_STRICT_IDS_FILE}" ] \
    && [ -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ] \
    && [ -f "${RUNTIME_CANDIDATE_IDS_FILE}" ]
}

runtime_prep_assets_stale() {
  if ! runtime_prep_assets_ready; then
    return 0
  fi
  if [ "${ENABLE_RUNTIME_ASSET_STALE_CHECK:-0}" != "1" ]; then
    return 1
  fi
  [ "${SOURCE_PARQUET}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${BASE_TRAIN_IDS_FILE}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${BASE_VAL_DEV_IDS_FILE}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${BASE_VAL_STRICT_IDS_FILE}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${MANUAL_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${AUTO_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${BIOLOGICAL_EXCLUDED_IDS_FILE}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  [ "${ENGINEERING_UNSTABLE_IDS_FILE}" -nt "${RUNTIME_PREP_SUMMARY_FILE}" ] && return 0
  return 1
}

runtime_prep_assets_reusable() {
  runtime_prep_assets_ready || return 1
  if [ "${STRICT_REUSE_PREPARED_RUNTIME_SETUP}" = "1" ]; then
    return 0
  fi
  ! runtime_prep_assets_stale
}

runtime_preflight_assets_ready() {
  [ -f "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] \
    && [ -f "${EFFECTIVE_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${RUNTIME_TRAIN_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_STRICT_IDS_FILE}" ] \
    && [ -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ]
}

runtime_preflight_assets_stale() {
  if ! runtime_preflight_assets_ready; then
    return 0
  fi
  if [ "${ENABLE_RUNTIME_ASSET_STALE_CHECK:-0}" != "1" ]; then
    return 1
  fi
  runtime_prep_assets_stale && return 0
  [ "${SOURCE_PARQUET}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${BASE_TRAIN_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${BASE_VAL_DEV_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${BASE_VAL_STRICT_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${MANUAL_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${AUTO_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${RUNTIME_CLEANING_SUMMARY_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${PROJECT_ROOT}/models/rfd3/src/rfd3/transforms/ppi_transforms.py" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  [ "${PROJECT_ROOT}/models/rfd3/src/rfd3/transforms/pipelines.py" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && return 0
  return 1
}

describe_runtime_preflight_asset_status() {
  local reasons=()
  [ -f "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] || reasons+=("missing_runtime_preflight_summary")
  [ -f "${EFFECTIVE_VAL_DEV_IDS_FILE}" ] || reasons+=("missing_effective_val_dev_ids")
  [ -f "${RUNTIME_TRAIN_IDS_FILE}" ] || reasons+=("missing_runtime_train_ids")
  [ -f "${RUNTIME_VAL_DEV_IDS_FILE}" ] || reasons+=("missing_runtime_val_dev_ids")
  [ -f "${RUNTIME_VAL_STRICT_IDS_FILE}" ] || reasons+=("missing_runtime_val_strict_ids")
  [ -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ] || reasons+=("missing_runtime_cleaning_summary")
  if [ "${ENABLE_RUNTIME_ASSET_STALE_CHECK:-0}" != "1" ]; then
    reasons+=("stale_check_disabled")
  fi
  if [ "${#reasons[@]}" -eq 0 ]; then
    runtime_prep_assets_stale && reasons+=("runtime_prep_assets_stale")
    [ "${SOURCE_PARQUET}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("source_parquet_newer_than_preflight")
    [ "${BASE_TRAIN_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("base_train_ids_newer_than_preflight")
    [ "${BASE_VAL_DEV_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("base_val_dev_ids_newer_than_preflight")
    [ "${BASE_VAL_STRICT_IDS_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("base_val_strict_ids_newer_than_preflight")
    [ "${MANUAL_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("manual_bad_examples_newer_than_preflight")
    [ "${AUTO_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("auto_bad_examples_newer_than_preflight")
    [ "${RUNTIME_CLEANING_SUMMARY_FILE}" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("runtime_cleaning_summary_newer_than_preflight")
    [ "${PROJECT_ROOT}/models/rfd3/src/rfd3/transforms/ppi_transforms.py" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("ppi_transforms_newer_than_preflight")
    [ "${PROJECT_ROOT}/models/rfd3/src/rfd3/transforms/pipelines.py" -nt "${RUNTIME_PREFLIGHT_SUMMARY_FILE}" ] && reasons+=("pipelines_py_newer_than_preflight")
  fi
  if [ "${#reasons[@]}" -eq 0 ]; then
    echo "reusable"
  else
    local IFS=","
    echo "${reasons[*]}"
  fi
}

runtime_preflight_assets_reusable() {
  runtime_preflight_assets_ready || return 1
  if [ "${STRICT_REUSE_PREPARED_PREFLIGHT}" = "1" ]; then
    return 0
  fi
  ! runtime_preflight_assets_stale
}

print_run_checklist() {
  log "===== 运行前检查清单 ====="
  [ -n "${RUN_DIR:-}" ] && log "RUN_DIR=${RUN_DIR}"
  [ -n "${LOG_FILE:-}" ] && log "LOG_FILE=${LOG_FILE}"
  log "重点确认: crop_size=${CROP_SIZE}, train_crop_mode=${TRAIN_CROP_MODE}, precision=${TRAIN_PRECISION}"
  log "低显存参数: max_atoms_in_crop=${MAX_ATOMS_IN_CROP}, n_attn_keys=${DIFFUSION_N_ATTN_KEYS}, n_attn_seq_neighbours=${DIFFUSION_N_ATTN_SEQ_NEIGHBOURS}, keep_full_binder=${KEEP_FULL_BINDER_IN_SPATIAL_CROP}, low_memory=${RFD3_LOW_MEMORY_MODE}"
  log "重点关注训练指标: train/val total_loss, mean_lddt_protein, lowest_t_seq_recovery, n_skip"
  log "重点关注界面指标: fraction_hotspots_contacted, fraction_examples_with_hotspot_contact, binder_hotspot_min_distance, binder_target_min_distance"
  log "若 strict 验证中的界面指标缺失或长期全 0，优先检查 hotspot_preserved、n_hotspot_tokens_in_crop 与 crop_center_source"
  log "=========================="
}

print_post_run_checklist() {
  log "===== 训练后检查清单 ====="
  [ -n "${RUN_DIR:-}" ] && log "结果目录=${RUN_DIR}"
  [ -n "${LOG_FILE:-}" ] && log "训练日志=${LOG_FILE}"
  log "先看 train/val total_loss 是否只有局部波动、平滑趋势是否继续下降"
  log "再看 mean_lddt_protein 与界面指标是否同步改善，而不是只看 total_loss"
  log "重点看 strict 验证: fraction_hotspots_contacted 是否高于 0，binder_target_min_distance 是否下降"
  log "若 n_skip 偏高或界面指标长期全 0，优先复查 crop、bad examples 与 fallback 日志"
  log "=========================="
}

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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export RFD3_LOW_MEMORY_MODE="${RFD3_LOW_MEMORY_MODE:-1}"
export TMPDIR="${AUTODL_TMP_ROOT}/system_tmp"
mkdir -p "${TMPDIR}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
finish_step "训练环境就绪"

start_step "校验运行时代码版本"
RUNTIME_PPI_TRANSFORMS_FILE="${PROJECT_ROOT}/models/rfd3/src/rfd3/transforms/ppi_transforms.py"
RUNTIME_PPI_VERIFY_OUTPUT=$("${PYTHON_BIN}" - <<PY
from pathlib import Path
import hashlib

path = Path(r"${RUNTIME_PPI_TRANSFORMS_FILE}")
needle = "query_budget_if_keep_full_binder"
if not path.is_file():
    raise SystemExit(f"missing_runtime_ppi_transforms={path}")

text = path.read_text(encoding="utf-8", errors="ignore")
print(f"runtime_ppi_transforms={path}")
print(f"runtime_ppi_transforms_sha16={hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")
print(f"runtime_ppi_contains_query_budget={int(needle in text)}")

for i, line in enumerate(text.splitlines(), 1):
    if "Auto-disabled full binder crop for example_id=%s" in line or "Auto-disabled full binder crop for " in line:
        print(f"runtime_ppi_auto_disable_log_line={i}")
    if needle in line:
        print(f"runtime_ppi_query_budget_line={i}")
PY
) || fail_now "运行时代码版本校验失败: ${RUNTIME_PPI_TRANSFORMS_FILE}"
echo "${RUNTIME_PPI_VERIFY_OUTPUT}"
RUNTIME_PPI_CONTAINS_QUERY_BUDGET=$(echo "${RUNTIME_PPI_VERIFY_OUTPUT}" | awk -F= '/runtime_ppi_contains_query_budget=/{print $2}' | tail -n 1)
if [ "${RUNTIME_PPI_CONTAINS_QUERY_BUDGET:-0}" != "1" ]; then
  fail_now "当前运行环境仍在使用旧版 ppi_transforms.py，缺少 query_budget_if_keep_full_binder 参数，请先同步最新代码后再提交"
fi
finish_step "运行时代码版本校验通过"

start_step "解析固定路径与默认参数"
TRAIN_TAG="${TRAIN_TAG:-v10_bubble_$(date +%Y%m%d_%H%M%S)}"
CKPT_PATH="${CKPT_PATH:-${PROJECT_ROOT}/checkpoints/epoch-0080.ckpt}"
FINETUNE_FROM_PRETRAIN="${FINETUNE_FROM_PRETRAIN:-0}"
OUTPUT_ROOT="${PROJECT_ROOT}/outputs_train"
OUTPUT_ROOT="${OUTPUT_DIR}"
mkdir -p "${OUTPUT_ROOT}"
FIXED_SAMPLE_SET_DIR="${FIXED_SAMPLE_SET_DIR:-${OUTPUT_ROOT}/fixed_sample_set_${TRAIN_TAG}}"
if [ ! -f "${SOURCE_PARQUET}" ]; then
  if [ -f "${DATASET_DIR}/interfaces_df_train.parquet" ]; then
    SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train.parquet"
  elif [ -f "${DATASET_DIR}/interfaces_df_train_strict.parquet" ]; then
    SOURCE_PARQUET="${DATASET_DIR}/interfaces_df_train_strict.parquet"
  fi
fi
PDB_DATA_DIR="${DATASET_DIR}/Combined_PDBs"
PDB_PARQUET_DIR="${DATASET_DIR}"
ENABLE_CIF_CACHE="${ENABLE_CIF_CACHE:-1}"
ENABLE_RESIDUE_CACHE="${ENABLE_RESIDUE_CACHE:-1}"
PURGE_CIF_CACHE_BEFORE_RUN="${PURGE_CIF_CACHE_BEFORE_RUN:-0}"
PURGE_RESIDUE_CACHE_BEFORE_RUN="${PURGE_RESIDUE_CACHE_BEFORE_RUN:-0}"
PURGE_VAL_TRANSFORM_CACHE_BEFORE_RUN="${PURGE_VAL_TRANSFORM_CACHE_BEFORE_RUN:-0}"
HOTSPOT_PREFLIGHT_MAX_EXAMPLES="${HOTSPOT_PREFLIGHT_MAX_EXAMPLES:-24}"
HOTSPOT_PREFLIGHT_MIN_SUCCESS="${HOTSPOT_PREFLIGHT_MIN_SUCCESS:-4}"
RESIDUE_CACHE_DIR="${RESIDUE_CACHE_DIR:-${AUTODL_TMP_ROOT}/residue_cache/${DATASET_BASENAME}}"
CIF_CACHE_DIR="${CIF_CACHE_DIR:-${AUTODL_TMP_ROOT}/cif_cache/${DATASET_BASENAME}}"
PPI_METADATA_CACHE_DIR="${PPI_METADATA_CACHE_DIR:-${AUTODL_TMP_ROOT}/ppi_metadata_cache/${DATASET_BASENAME}}"
VALIDATION_TRANSFORM_CACHE_DIR="${VALIDATION_TRANSFORM_CACHE_DIR:-${AUTODL_TMP_ROOT}/validation_transform_cache/${DATASET_BASENAME}}"
mkdir -p "${RESIDUE_CACHE_DIR}" "${CIF_CACHE_DIR}" "${PPI_METADATA_CACHE_DIR}" "${VALIDATION_TRANSFORM_CACHE_DIR}"
if [ "${PURGE_VAL_TRANSFORM_CACHE_BEFORE_RUN}" = "1" ]; then
  rm -rf "${VALIDATION_TRANSFORM_CACHE_DIR}"
  mkdir -p "${VALIDATION_TRANSFORM_CACHE_DIR}"
fi
export FOUNDRY_VAL_TRANSFORM_CACHE_DIR="${VALIDATION_TRANSFORM_CACHE_DIR}"
export FOUNDRY_PPI_METADATA_CACHE_DIR="${PPI_METADATA_CACHE_DIR}"
export FOUNDRY_VALIDATION_PROFILE="${FOUNDRY_VALIDATION_PROFILE:-light}"
export FOUNDRY_LOG_CHUNKED_PAIRWISE="${FOUNDRY_LOG_CHUNKED_PAIRWISE:-0}"
export FOUNDRY_LOG_FULL_BINDER_CROP_DECISIONS="${FOUNDRY_LOG_FULL_BINDER_CROP_DECISIONS:-0}"
export FOUNDRY_LOG_VAL_PER_EXAMPLE="${FOUNDRY_LOG_VAL_PER_EXAMPLE:-0}"
if [ "${ENABLE_RESIDUE_CACHE}" = "1" ]; then
  RESIDUE_CACHE_OVERRIDE="${RESIDUE_CACHE_DIR}"
else
  RESIDUE_CACHE_OVERRIDE="null"
fi
CROP_SIZE="${CROP_SIZE:-128}"
MAX_ATOMS_IN_CROP="${MAX_ATOMS_IN_CROP:-1280}"
DIFFUSION_BATCH_SIZE_TRAIN="${DIFFUSION_BATCH_SIZE_TRAIN:-1}"
DIFFUSION_BATCH_SIZE_INFERENCE="${DIFFUSION_BATCH_SIZE_INFERENCE:-1}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-2}"
VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-1}"
if [ "${TRAIN_NUM_WORKERS}" -gt 0 ]; then
  TRAIN_PERSISTENT_WORKERS=true
else
  TRAIN_PERSISTENT_WORKERS=false
fi
if [ "${VAL_NUM_WORKERS}" -gt 0 ]; then
  VAL_PERSISTENT_WORKERS=true
else
  VAL_PERSISTENT_WORKERS=false
fi
TRAIN_PRECISION="${TRAIN_PRECISION:-32-true}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MAX_AUTO_RETRIES="${MAX_AUTO_RETRIES:-10}"
TRAIN_FALLBACK_RETRIES="${TRAIN_FALLBACK_RETRIES:-1}"
VAL_FALLBACK_RETRIES="${VAL_FALLBACK_RETRIES:-1}"
VALIDATE_EVERY_N_EPOCHS="${VALIDATE_EVERY_N_EPOCHS:-2}"
CHECKPOINT_EVERY_N_EPOCHS="${CHECKPOINT_EVERY_N_EPOCHS:-10}"
TRAIN_CROP_MODE="${TRAIN_CROP_MODE:-spatial}"
KEEP_FULL_BINDER_IN_SPATIAL_CROP="${KEEP_FULL_BINDER_IN_SPATIAL_CROP:-true}"
PPI_CROSS_ATTN_ENABLED="${PPI_CROSS_ATTN_ENABLED:-true}"
PPI_CROSS_ATTN_DIRECTION="${PPI_CROSS_ATTN_DIRECTION:-binder_to_target}"
PPI_CROSS_ATTN_N_HEAD="${PPI_CROSS_ATTN_N_HEAD:-4}"
PPI_CROSS_ATTN_C_HIDDEN="${PPI_CROSS_ATTN_C_HIDDEN:-null}"
PPI_CROSS_ATTN_DROPOUT="${PPI_CROSS_ATTN_DROPOUT:-0.0}"
PPI_CROSS_ATTN_USE_PAIR_BIAS="${PPI_CROSS_ATTN_USE_PAIR_BIAS:-true}"
PPI_CROSS_ATTN_GATED_RESIDUAL="${PPI_CROSS_ATTN_GATED_RESIDUAL:-true}"
PPI_CROSS_ATTN_N_BLOCKS="${PPI_CROSS_ATTN_N_BLOCKS:-1}"
PPI_CROSS_ATTN_USE_HOTSPOT_BIAS="${PPI_CROSS_ATTN_USE_HOTSPOT_BIAS:-true}"
PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS="${PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS:-true}"
PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS="${PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS:-true}"
PPI_CROSS_ATTN_HOTSPOT_BIAS_SCALE="${PPI_CROSS_ATTN_HOTSPOT_BIAS_SCALE:-0.1}"
PPI_CROSS_ATTN_ANCHOR_BIAS_SCALE="${PPI_CROSS_ATTN_ANCHOR_BIAS_SCALE:-0.05}"
PPI_CROSS_ATTN_IDR_SCORE_BIAS_SCALE="${PPI_CROSS_ATTN_IDR_SCORE_BIAS_SCALE:-0.05}"
INTERFACE_LOSS_WEIGHT="${INTERFACE_LOSS_WEIGHT:-0.1}"
INTERFACE_HOTSPOT_WEIGHT="${INTERFACE_HOTSPOT_WEIGHT:-1.0}"
INTERFACE_ANCHOR_WEIGHT="${INTERFACE_ANCHOR_WEIGHT:-0.75}"
INTERFACE_TARGET_WEIGHT="${INTERFACE_TARGET_WEIGHT:-0.25}"
INTERFACE_HOTSPOT_CUTOFF="${INTERFACE_HOTSPOT_CUTOFF:-3.0}"
INTERFACE_ANCHOR_CUTOFF="${INTERFACE_ANCHOR_CUTOFF:-2.5}"
INTERFACE_TARGET_CUTOFF="${INTERFACE_TARGET_CUTOFF:-2.5}"
ENABLE_STRUCTURAL_PRESCAN="${ENABLE_STRUCTURAL_PRESCAN:-1}"
STRUCTURAL_PRESCAN_MAX_EXAMPLES="${STRUCTURAL_PRESCAN_MAX_EXAMPLES:-0}"
STRUCTURAL_PRESCAN_MAX_MISSING_STRUCTURE_RATIO="${STRUCTURAL_PRESCAN_MAX_MISSING_STRUCTURE_RATIO:-0.20}"
STRUCTURAL_PRESCAN_FAIL_ON_MISSING_STRUCTURE_BURST="${STRUCTURAL_PRESCAN_FAIL_ON_MISSING_STRUCTURE_BURST:-1}"
DRY_RUN="${DRY_RUN:-0}"
DATASETS_CONFIG="${DATASETS_CONFIG:-idp_binder_v10}"
SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${DATASET_DIR}/${DEFAULT_SPLIT_SUBDIR}}"
IDR_SOURCE_DIR="${IDR_SOURCE_DIR:-${DATASET_DIR}/IDR_PDBs}"
if [ ! -d "${IDR_SOURCE_DIR}" ]; then
  if [ -d "${AUTODL_TMP_ROOT}/dataset_full/IDR_PDBs" ]; then
    IDR_SOURCE_DIR="${AUTODL_TMP_ROOT}/dataset_full/IDR_PDBs"
  else
    IDR_SOURCE_DIR="${PROJECT_ROOT}/dataset_full/IDR_PDBs"
  fi
fi
if [ -z "${DEV_RATIO+x}" ]; then
  if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
    DEV_RATIO="0.10"
  else
    DEV_RATIO="0.20"
  fi
fi
if [ -z "${STRICT_RATIO+x}" ]; then
  if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
    STRICT_RATIO="0.10"
  else
    STRICT_RATIO="0.00"
  fi
fi
SPLIT_SEED="${SPLIT_SEED:-42}"
MIN_BASE_VAL_DEV_IDS="${MIN_BASE_VAL_DEV_IDS:-100}"
MIN_BASE_VAL_STRICT_IDS="${MIN_BASE_VAL_STRICT_IDS:-100}"
BUBBLE_REUSE_VAL_DEV_FOR_STRICT="${BUBBLE_REUSE_VAL_DEV_FOR_STRICT:-1}"
USE_PREPARED_RUNTIME_ASSETS="${USE_PREPARED_RUNTIME_ASSETS:-1}"
ENABLE_RUNTIME_ASSET_STALE_CHECK="${ENABLE_RUNTIME_ASSET_STALE_CHECK:-0}"
REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED="${REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED:-1}"
PREWARM_HISTORICAL_BAD_EXAMPLES="${PREWARM_HISTORICAL_BAD_EXAMPLES:-0}"
AUTO_BAD_MAX_TRAIN_BLOCK_RATIO="${AUTO_BAD_MAX_TRAIN_BLOCK_RATIO:-0.25}"
ALLOW_LARGE_AUTO_BAD_BLACKLIST="${ALLOW_LARGE_AUTO_BAD_BLACKLIST:-0}"
MIN_EFFECTIVE_VAL_DEV_IDS="${MIN_EFFECTIVE_VAL_DEV_IDS:-8}"
MIN_EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE="${MIN_EFFECTIVE_VAL_DEV_HOTSPOT_POSITIVE:-2}"
PINNED_NAN_OFFENDER_PDB_IDS="${PINNED_NAN_OFFENDER_PDB_IDS:-1jsw,3lss}"
AUTO_BLACKLIST_REPEAT_NAN_THRESHOLD="${AUTO_BLACKLIST_REPEAT_NAN_THRESHOLD:-2}"
MANUAL_BAD_EXAMPLES_JSON="${MANUAL_BAD_EXAMPLES_JSON:-${DATASET_DIR}/manual_bad_examples.json}"
if [ -z "${AUTO_BAD_EXAMPLES_JSON:-}" ]; then
  if [ -f "${DATASET_DIR}/auto_bad_train_examples.json" ]; then
    AUTO_BAD_EXAMPLES_JSON="${DATASET_DIR}/auto_bad_train_examples.json"
  elif [ -f "${DATASET_DIR}/auto_bad_examples.json" ]; then
    AUTO_BAD_EXAMPLES_JSON="${DATASET_DIR}/auto_bad_examples.json"
  else
    AUTO_BAD_EXAMPLES_JSON="${DATASET_DIR}/auto_bad_train_examples.json"
  fi
fi
N_EXAMPLES_PER_EPOCH_CAP="${N_EXAMPLES_PER_EPOCH_CAP:-2048}"
TARGET_TRAIN_SET_SIZE="${TARGET_TRAIN_SET_SIZE:-2048}"
TARGET_VAL_DEV_SET_SIZE="${TARGET_VAL_DEV_SET_SIZE:-256}"
TARGET_VAL_STRICT_SET_SIZE="${TARGET_VAL_STRICT_SET_SIZE:-256}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
INFERENCE_NUM_TIMESTEPS="${INFERENCE_NUM_TIMESTEPS:-10}"
DIFFUSION_N_ATTN_KEYS="${DIFFUSION_N_ATTN_KEYS:-96}"
DIFFUSION_N_ATTN_SEQ_NEIGHBOURS="${DIFFUSION_N_ATTN_SEQ_NEIGHBOURS:-4}"
BIOLOGICAL_EXCLUDED_IDS_FILE="${BIOLOGICAL_EXCLUDED_IDS_FILE:-${SPLIT_OUTPUT_DIR}/excluded_ids.json}"
ENGINEERING_UNSTABLE_IDS_FILE="${ENGINEERING_UNSTABLE_IDS_FILE:-${SPLIT_OUTPUT_DIR}/unstable_ids.json}"
RUNTIME_TRAIN_IDS_FILE="${RUNTIME_TRAIN_IDS_FILE:-${DATASET_DIR}/runtime_train_ids.json}"
RUNTIME_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE:-${DATASET_DIR}/runtime_val_dev_ids.json}"
RUNTIME_VAL_STRICT_IDS_FILE="${RUNTIME_VAL_STRICT_IDS_FILE:-${DATASET_DIR}/runtime_val_strict_ids.json}"
RUNTIME_CLEANING_SUMMARY_FILE="${RUNTIME_CLEANING_SUMMARY_FILE:-${DATASET_DIR}/runtime_cleaning_summary.json}"
RUNTIME_CANDIDATE_IDS_FILE="${RUNTIME_CANDIDATE_IDS_FILE:-${DATASET_DIR}/runtime_candidate_example_ids.json}"
RUNTIME_CACHE_PREWARM_SUMMARY_FILE="${RUNTIME_CACHE_PREWARM_SUMMARY_FILE:-${DATASET_DIR}/runtime_cache_prewarm_summary.json}"
RUNTIME_PREP_SUMMARY_FILE="${RUNTIME_PREP_SUMMARY_FILE:-${DATASET_DIR}/runtime_prep_summary.json}"
RUNTIME_PREFLIGHT_SUMMARY_FILE="${RUNTIME_PREFLIGHT_SUMMARY_FILE:-${DATASET_DIR}/runtime_preflight_summary.json}"
PREPARE_FULL_RUNTIME_SCRIPT="${PREPARE_FULL_RUNTIME_SCRIPT:-${PROJECT_ROOT}/04_prepare_full_dataset_runtime.sh}"
PREPARE_FULL_PREFLIGHT_SCRIPT="${PREPARE_FULL_PREFLIGHT_SCRIPT:-${PROJECT_ROOT}/04b_preflight_full_dataset_training.sh}"
REUSE_PREPARED_RUNTIME_SETUP="${REUSE_PREPARED_RUNTIME_SETUP:-1}"
STRICT_REUSE_PREPARED_RUNTIME_SETUP="${STRICT_REUSE_PREPARED_RUNTIME_SETUP:-0}"
AUTO_RUN_PREPARE_RUNTIME_SCRIPT="${AUTO_RUN_PREPARE_RUNTIME_SCRIPT:-0}"
REUSE_PREPARED_PREFLIGHT="${REUSE_PREPARED_PREFLIGHT:-1}"
STRICT_REUSE_PREPARED_PREFLIGHT="${STRICT_REUSE_PREPARED_PREFLIGHT:-0}"
AUTO_RUN_PREPARE_PREFLIGHT_SCRIPT="${AUTO_RUN_PREPARE_PREFLIGHT_SCRIPT:-0}"
EFFECTIVE_VAL_DEV_IDS_FILE="${EFFECTIVE_VAL_DEV_IDS_FILE:-${DATASET_DIR}/runtime_val_dev_effective_ids.json}"
BASE_TRAIN_IDS_FILE="${DATASET_DIR}/train_ids.json"
BASE_VAL_DEV_IDS_FILE="${DATASET_DIR}/val_dev_ids.json"
BASE_VAL_STRICT_IDS_FILE="${DATASET_DIR}/val_strict_ids.json"
if [ "${DATASET_BASENAME}" = "dataset_full_fixed" ]; then
  RUNTIME_CACHE_PREWARM_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_CACHE_PREWARM_SUMMARY_FILE}")"
  RUNTIME_PREP_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_PREP_SUMMARY_FILE}")"
  RUNTIME_PREFLIGHT_SUMMARY_FILE="$(remap_full_dataset_path "${RUNTIME_PREFLIGHT_SUMMARY_FILE}")"
  EFFECTIVE_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${EFFECTIVE_VAL_DEV_IDS_FILE}")"
  BASE_TRAIN_IDS_FILE="$(remap_full_dataset_path "${BASE_TRAIN_IDS_FILE}")"
  BASE_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${BASE_VAL_DEV_IDS_FILE}")"
  BASE_VAL_STRICT_IDS_FILE="$(remap_full_dataset_path "${BASE_VAL_STRICT_IDS_FILE}")"
fi
BASE_CLEANING_PROFILE="bubble_split"
if [ ! -f "${BASE_VAL_DEV_IDS_FILE}" ] && [ -f "${DATASET_DIR}/val_ids.json" ]; then
  BASE_VAL_DEV_IDS_FILE="${DATASET_DIR}/val_ids.json"
fi
if [ -n "${TRAIN_IDS_FILE:-}" ]; then
  BASE_TRAIN_IDS_FILE="${TRAIN_IDS_FILE}"
  BASE_CLEANING_PROFILE="manual"
fi
if [ -n "${VAL_DEV_IDS_FILE:-}" ]; then
  BASE_VAL_DEV_IDS_FILE="${VAL_DEV_IDS_FILE}"
  BASE_CLEANING_PROFILE="manual"
elif [ -n "${VAL_IDS_FILE:-}" ]; then
  BASE_VAL_DEV_IDS_FILE="${VAL_IDS_FILE}"
  BASE_CLEANING_PROFILE="manual"
fi
if [ -n "${VAL_STRICT_IDS_FILE:-}" ]; then
  BASE_VAL_STRICT_IDS_FILE="${VAL_STRICT_IDS_FILE}"
  BASE_CLEANING_PROFILE="manual"
fi
if [ ! -f "${BASE_TRAIN_IDS_FILE}" ] && [ -f "${SPLIT_OUTPUT_DIR}/train_ids.json" ]; then
  BASE_TRAIN_IDS_FILE="${SPLIT_OUTPUT_DIR}/train_ids.json"
  BASE_CLEANING_PROFILE="part2000_split"
fi
if [ ! -f "${BASE_VAL_DEV_IDS_FILE}" ] && [ -f "${SPLIT_OUTPUT_DIR}/val_dev_ids.json" ]; then
  BASE_VAL_DEV_IDS_FILE="${SPLIT_OUTPUT_DIR}/val_dev_ids.json"
  BASE_CLEANING_PROFILE="part2000_split"
fi
if [ ! -f "${BASE_VAL_STRICT_IDS_FILE}" ] && [ -f "${SPLIT_OUTPUT_DIR}/val_strict_ids.json" ]; then
  BASE_VAL_STRICT_IDS_FILE="${SPLIT_OUTPUT_DIR}/val_strict_ids.json"
  BASE_CLEANING_PROFILE="part2000_split"
fi
finish_step "基础参数解析完成"

start_step "检查关键输入文件"
[ -d "${PDB_DATA_DIR}" ] || fail_now "缺少 Combined_PDBs 目录: ${PDB_DATA_DIR}"
[ -f "${SOURCE_PARQUET}" ] || fail_now "缺少训练 parquet: ${SOURCE_PARQUET}"
[ -d "${IDR_SOURCE_DIR}" ] || fail_now "缺少 IDR_PDBs 目录: ${IDR_SOURCE_DIR}"
[ -f "${CKPT_PATH}" ] || fail_now "缺少预训练权重 checkpoint: ${CKPT_PATH}"
[ -d "${SPLIT_OUTPUT_DIR}" ] || mkdir -p "${SPLIT_OUTPUT_DIR}"
[ -f "${MANUAL_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${MANUAL_BAD_EXAMPLES_JSON}"
[ -f "${AUTO_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${AUTO_BAD_EXAMPLES_JSON}"
[ -f "${BIOLOGICAL_EXCLUDED_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BIOLOGICAL_EXCLUDED_IDS_FILE}"
[ -f "${ENGINEERING_UNSTABLE_IDS_FILE}" ] || echo '{"example_ids": []}' > "${ENGINEERING_UNSTABLE_IDS_FILE}"
[ -f "${BASE_VAL_STRICT_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BASE_VAL_STRICT_IDS_FILE}"
finish_step "关键输入文件检查通过"

PREPARED_RUNTIME_SETUP_REUSED=0
if [ "${REUSE_PREPARED_RUNTIME_SETUP}" = "1" ] && runtime_prep_assets_reusable; then
  start_step "复用前置准备产物"
  echo "runtime_prep_summary=${RUNTIME_PREP_SUMMARY_FILE}"
  if runtime_prep_assets_stale; then
    echo "runtime_prep_reuse_mode=force_reuse_existing"
  else
    echo "runtime_prep_reuse_mode=fresh_reuse"
  fi
  PREPARED_RUNTIME_SETUP_REUSED=1
  finish_step "已复用 04_prepare_full_dataset_runtime.sh 的产物"
elif [ "${AUTO_RUN_PREPARE_RUNTIME_SCRIPT}" = "1" ] && [ -f "${PREPARE_FULL_RUNTIME_SCRIPT}" ]; then
  start_step "自动执行前置准备脚本"
  bash "${PREPARE_FULL_RUNTIME_SCRIPT}" || fail_now "前置准备脚本执行失败: ${PREPARE_FULL_RUNTIME_SCRIPT}"
  if runtime_prep_assets_ready && ! runtime_prep_assets_stale; then
    echo "runtime_prep_summary=${RUNTIME_PREP_SUMMARY_FILE}"
    PREPARED_RUNTIME_SETUP_REUSED=1
    finish_step "前置准备脚本执行完成，已复用产物"
  else
    fail_now "前置准备脚本执行后仍未产出有效 runtime 资产"
  fi
fi

if [ "${PREPARED_RUNTIME_SETUP_REUSED}" != "1" ]; then

start_step "预热已知坏样本 blacklist"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

target = Path(r"${AUTO_BAD_EXAMPLES_JSON}")
candidates = []
current_dir = Path(r"${DATASET_DIR}")
for name in ("auto_bad_train_examples.json", "auto_bad_examples.json"):
    path = current_dir / name
    if path != target:
        candidates.append(path)
if str("${PREWARM_HISTORICAL_BAD_EXAMPLES}") == "1":
    candidates.extend([
    ])

base_id_files = [
    Path(r"${BASE_TRAIN_IDS_FILE}"),
    Path(r"${BASE_VAL_DEV_IDS_FILE}"),
    Path(r"${BASE_VAL_STRICT_IDS_FILE}"),
]

def load_bad_ids(path: Path):
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        return list(map(str, payload.get("bad_example_ids", [])))
    if isinstance(payload, list):
        return list(map(str, payload))
    return []

def load_example_ids(path: Path):
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        values = payload.get("example_ids", [])
    elif isinstance(payload, list):
        values = payload
    else:
        values = []
    return list(map(str, values))

valid_base_ids = set()
base_train_ids = set(load_example_ids(Path(r"${BASE_TRAIN_IDS_FILE}")))
for path in base_id_files:
    valid_base_ids.update(load_example_ids(path))

target_ids = set(load_bad_ids(target))
merged = set(target_ids)
for path in candidates:
    merged.update(load_bad_ids(path))

if valid_base_ids:
    merged = {x for x in merged if x in valid_base_ids}

train_overlap = len(merged & base_train_ids)
base_train_count = len(base_train_ids)
max_ratio = float("${AUTO_BAD_MAX_TRAIN_BLOCK_RATIO}")
allow_large = str("${ALLOW_LARGE_AUTO_BAD_BLACKLIST}") == "1"
reset_triggered = (
    base_train_count > 0
    and train_overlap > max_ratio * base_train_count
    and not allow_large
)
backup_path = None
if reset_triggered:
    backup_path = target.with_name(target.name + ".prewarm_overflow_backup")
    if target.is_file():
        backup_path.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
    merged = set()

if merged != target_ids:
    target.write_text(
        json.dumps(
            {
                "bad_example_ids": sorted(merged),
                "last_prewarm_valid_base_count": len(valid_base_ids),
                "last_prewarm_train_overlap": train_overlap,
                "last_prewarm_reset_triggered": reset_triggered,
                "last_prewarm_overflow_backup": str(backup_path) if backup_path else None,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
print(f"seeded_bad_examples={len(merged)}")
print(f"seeded_bad_examples_train_overlap={train_overlap}")
print(f"seeded_bad_examples_base_train_count={base_train_count}")
print(f"seeded_bad_examples_reset_triggered={int(reset_triggered)}")
PY
finish_step "坏样本 blacklist 已预热"

start_step "补齐基础 split ids"
"${PYTHON_BIN}" - <<PY
import json
import random
from pathlib import Path

import pandas as pd

dataset_dir = Path(r"${DATASET_DIR}")
split_dir = Path(r"${SPLIT_OUTPUT_DIR}")
source_parquet = Path(r"${SOURCE_PARQUET}")
train_ids_path = Path(r"${BASE_TRAIN_IDS_FILE}")
val_dev_ids_path = Path(r"${BASE_VAL_DEV_IDS_FILE}")
val_strict_ids_path = Path(r"${BASE_VAL_STRICT_IDS_FILE}")
val_ids_path = dataset_dir / "val_ids.json"
split_val_ids_path = split_dir / "val_ids.json"
split_dir.mkdir(parents=True, exist_ok=True)

def load_ids(path: Path):
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        payload = payload.get("example_ids", [])
    return [str(x) for x in payload]

def write_ids(path: Path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"example_ids": list(map(str, values))}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

existing_train = load_ids(train_ids_path)
existing_val_dev = load_ids(val_dev_ids_path)
existing_val_strict = load_ids(val_strict_ids_path)
min_val_dev = int("${MIN_BASE_VAL_DEV_IDS}")
min_val_strict = int("${MIN_BASE_VAL_STRICT_IDS}")
df = pd.read_parquet(source_parquet, columns=["example_id", "pdb_id"])
df["example_id"] = df["example_id"].astype(str)
df["pdb_id"] = df["pdb_id"].astype(str)
source_example_ids = set(df["example_id"].tolist())

existing_train_overlap = sum(1 for x in existing_train if x in source_example_ids)
existing_val_dev_overlap = sum(1 for x in existing_val_dev if x in source_example_ids)
existing_val_strict_overlap = sum(1 for x in existing_val_strict if x in source_example_ids)

need_rebuild = (
    len(existing_train) == 0
    or len(existing_val_dev) < min_val_dev
    or len(existing_val_strict) < min_val_strict
    or existing_train_overlap != len(existing_train)
    or existing_val_dev_overlap != len(existing_val_dev)
    or existing_val_strict_overlap != len(existing_val_strict)
)

if not need_rebuild:
    print(f"base_split_reused=1")
    print(f"base_train_ids={len(existing_train)}")
    print(f"base_val_dev_ids={len(existing_val_dev)}")
    print(f"base_val_strict_ids={len(existing_val_strict)}")
    print(f"base_train_ids_in_source={existing_train_overlap}")
    print(f"base_val_dev_ids_in_source={existing_val_dev_overlap}")
    print(f"base_val_strict_ids_in_source={existing_val_strict_overlap}")
    raise SystemExit(0)

print("base_split_reused=0")
print("base_split_rebuild_reason=source_parquet_changed_or_ids_missing")
print(f"base_train_ids_existing={len(existing_train)}")
print(f"base_val_dev_ids_existing={len(existing_val_dev)}")
print(f"base_val_strict_ids_existing={len(existing_val_strict)}")
print(f"base_train_ids_in_source={existing_train_overlap}")
print(f"base_val_dev_ids_in_source={existing_val_dev_overlap}")
print(f"base_val_strict_ids_in_source={existing_val_strict_overlap}")

pdb_groups = sorted(df.groupby("pdb_id")["example_id"].apply(list).items(), key=lambda x: x[0])
rng = random.Random(int("${SPLIT_SEED}"))
rng.shuffle(pdb_groups)

total_pdb = len(pdb_groups)
strict_pdb_target = max(1, int(round(total_pdb * float("${STRICT_RATIO}"))))
val_dev_pdb_target = max(1, int(round(total_pdb * float("${DEV_RATIO}"))))
if strict_pdb_target + val_dev_pdb_target >= total_pdb:
    strict_pdb_target = max(1, min(strict_pdb_target, total_pdb // 5))
    val_dev_pdb_target = max(1, min(val_dev_pdb_target, total_pdb // 5))

strict_groups = pdb_groups[:strict_pdb_target]
val_dev_groups = pdb_groups[strict_pdb_target:strict_pdb_target + val_dev_pdb_target]
train_groups = pdb_groups[strict_pdb_target + val_dev_pdb_target:]

strict_ids = [example_id for _, ids in strict_groups for example_id in ids]
val_dev_ids = [example_id for _, ids in val_dev_groups for example_id in ids]
train_ids = [example_id for _, ids in train_groups for example_id in ids]

if len(val_dev_ids) < min_val_dev or len(strict_ids) < min_val_strict:
    raise SystemExit(
        f"auto split insufficient: train={len(train_ids)} val_dev={len(val_dev_ids)} "
        f"val_strict={len(strict_ids)} min_val_dev={min_val_dev} min_val_strict={min_val_strict}"
    )

write_ids(train_ids_path, train_ids)
write_ids(val_dev_ids_path, val_dev_ids)
write_ids(val_strict_ids_path, strict_ids)
write_ids(val_ids_path, val_dev_ids)
write_ids(split_dir / "train_ids.json", train_ids)
write_ids(split_dir / "val_dev_ids.json", val_dev_ids)
write_ids(split_dir / "val_strict_ids.json", strict_ids)
write_ids(split_val_ids_path, val_dev_ids)

for aux_path in [
    split_dir / "excluded_ids.json",
    split_dir / "unstable_ids.json",
]:
    if not aux_path.is_file():
        aux_path.write_text(json.dumps({"example_ids": []}, indent=2), encoding="utf-8")

summary = {
    "mode": "auto_generated_from_source_parquet",
    "source_parquet": str(source_parquet),
    "dataset_dir": str(dataset_dir),
    "split_output_dir": str(split_dir),
    "seed": int("${SPLIT_SEED}"),
    "dev_ratio": float("${DEV_RATIO}"),
    "strict_ratio": float("${STRICT_RATIO}"),
    "unique_pdb_count": total_pdb,
    "train_count": len(train_ids),
    "val_dev_count": len(val_dev_ids),
    "val_strict_count": len(strict_ids),
}
(split_dir / "split_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(f"base_train_ids={len(train_ids)}")
print(f"base_val_dev_ids={len(val_dev_ids)}")
print(f"base_val_strict_ids={len(strict_ids)}")
print(f"base_split_summary={split_dir / 'split_summary.json'}")
PY
finish_step "基础 split ids 已补齐"

start_step "刷新高风险缓存"
if [ "${PURGE_CIF_CACHE_BEFORE_RUN}" = "1" ] && [ -d "${CIF_CACHE_DIR}" ]; then
  rm -rf "${CIF_CACHE_DIR}"
fi
mkdir -p "${CIF_CACHE_DIR}"
if [ "${PURGE_RESIDUE_CACHE_BEFORE_RUN}" = "1" ] && [ -d "${RESIDUE_CACHE_DIR}" ]; then
  rm -rf "${RESIDUE_CACHE_DIR}"
fi
mkdir -p "${RESIDUE_CACHE_DIR}"
finish_step "缓存目录已处理 cif_cache=${ENABLE_CIF_CACHE} residue_cache=${ENABLE_RESIDUE_CACHE}"

start_step "检查 bubble 切分 ids"
[ -f "${BASE_TRAIN_IDS_FILE}" ] || fail_now "缺少基础 train ids: ${BASE_TRAIN_IDS_FILE}"
[ -f "${BASE_VAL_DEV_IDS_FILE}" ] || fail_now "缺少基础 val_dev ids: ${BASE_VAL_DEV_IDS_FILE}"
[ -f "${BASE_VAL_STRICT_IDS_FILE}" ] || fail_now "缺少基础 val_strict ids: ${BASE_VAL_STRICT_IDS_FILE}"
finish_step "bubble 切分 ids 已就绪"

start_step "定点预清理高频 NaN offender"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

import pandas as pd

source_parquet = Path(r"${SOURCE_PARQUET}")
auto_bad_path = Path(r"${AUTO_BAD_EXAMPLES_JSON}")
pinned_pdb_ids = [
    x.strip().lower()
    for x in str("${PINNED_NAN_OFFENDER_PDB_IDS}").split(",")
    if x.strip()
]

if not pinned_pdb_ids or not source_parquet.is_file():
    print("pinned_offender_pdb_ids=0")
    print("pinned_offender_matches=0")
    raise SystemExit(0)

df = pd.read_parquet(source_parquet, columns=["example_id", "pdb_id"])
df["example_id"] = df["example_id"].astype(str)
df["pdb_id"] = df["pdb_id"].astype(str).str.lower()
matched_ids = sorted(df.loc[df["pdb_id"].isin(set(pinned_pdb_ids)), "example_id"].tolist())

payload = {}
existing = set()
if auto_bad_path.is_file():
    try:
        raw = json.loads(auto_bad_path.read_text(encoding="utf-8"))
    except Exception:
        raw = {}
    if isinstance(raw, dict):
        payload = raw
        existing = set(map(str, raw.get("bad_example_ids", [])))
    elif isinstance(raw, list):
        existing = set(map(str, raw))

merged = sorted(existing | set(matched_ids))
if matched_ids:
    payload["bad_example_ids"] = merged
    payload["last_seeded_pinned_nan_offenders"] = pinned_pdb_ids
    payload["last_seeded_pinned_nan_example_ids"] = matched_ids
    auto_bad_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

print(f"pinned_offender_pdb_ids={len(pinned_pdb_ids)}")
print(f"pinned_offender_matches={len(matched_ids)}")
PY
finish_step "高频 NaN offender 预清理完成"
fi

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

read_preflight_summary_values() {
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

summary = json.loads(Path(r"${RUNTIME_PREFLIGHT_SUMMARY_FILE}").read_text(encoding="utf-8"))
print(
    summary.get("runtime_train_count", 0),
    summary.get("runtime_val_dev_count", 0),
    summary.get("runtime_val_strict_count", 0),
    summary.get("filtered_bad_count", 0),
    summary.get("biological_excluded_count", 0),
    summary.get("engineering_unstable_count", 0),
    summary.get("filtered_train_query_count", 0),
    summary.get("filtered_val_dev_query_count", 0),
    summary.get("filtered_val_strict_query_count", 0),
    summary.get("effective_examples_per_epoch", 0),
    summary.get("effective_val_dev_ids_file", ""),
    summary.get("hotspot_preflight_checked", 0),
    summary.get("hotspot_preflight_success", 0),
    summary.get("runtime_asset_source", ""),
)
PY
}

prepared_runtime_assets_ready() {
  [ -f "${RUNTIME_TRAIN_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_DEV_IDS_FILE}" ] \
    && [ -f "${RUNTIME_VAL_STRICT_IDS_FILE}" ] \
    && [ -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ]
}

prepared_runtime_assets_stale() {
  if [ "${REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED}" != "1" ]; then
    return 1
  fi
  [ "${MANUAL_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${AUTO_BAD_EXAMPLES_JSON}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${BIOLOGICAL_EXCLUDED_IDS_FILE}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  [ "${ENGINEERING_UNSTABLE_IDS_FILE}" -nt "${RUNTIME_CLEANING_SUMMARY_FILE}" ] && return 0
  return 1
}

extract_new_bad_examples() {
  attempt_log_path="$1"
  "${PYTHON_BIN}" - <<PY
import json
import re
from collections import Counter
from pathlib import Path

attempt_log_path = Path(r"${attempt_log_path}")
auto_bad_path = Path(r"${AUTO_BAD_EXAMPLES_JSON}")
summary_path = attempt_log_path.parent / "bad_example_parse_summary.json"
text = attempt_log_path.read_text(encoding="utf-8", errors="ignore") if attempt_log_path.is_file() else ""
repeat_threshold = int("${AUTO_BLACKLIST_REPEAT_NAN_THRESHOLD}")

patterns = {
    "failure_occurred": r"Failure occurred for example ID: (.+?)\\.",
    "x_noisy_nonfinite": r"network_input \\(X_noisy_L\\) for example_id: (.+?): Tensor contains (?:NaNs|non-finite values)!",
    "coord_to_be_noised_nonfinite": r"coord_atom_lvl_to_be_noised contains non-finite values for example_id=([^\\s;]+)",
    "skip_train_batch": r"Skipping train batch \\d+ for example_id=(.+?) due to NaN:",
    "skip_validation_batch": r"Skipping validation batch \\d+ on dataset=.+? for example_id=(.+?) due to NaN:",
}

def normalize_example_id(raw: str) -> str:
    value = str(raw).strip()
    value = re.sub(r"\\.+$", "", value)
    return value

counter = Counter()
source_map = {}
for source_name, pattern in patterns.items():
    for match in re.findall(pattern, text):
        example_id = normalize_example_id(match)
        if not example_id:
            continue
        counter[example_id] += 1
        source_map.setdefault(example_id, set()).add(source_name)

matches = set(counter.keys())
repeat_offenders = sorted(
    [example_id for example_id, count in counter.items() if count >= repeat_threshold]
)
if auto_bad_path.is_file():
    payload = json.loads(auto_bad_path.read_text(encoding="utf-8"))
    existing = set(map(str, payload.get("bad_example_ids", []))) if isinstance(payload, dict) else set(map(str, payload))
else:
    payload = {}
    existing = set()
to_add = matches | set(repeat_offenders)
new_ids = sorted(to_add - existing)
merged = sorted(existing | to_add)
if to_add:
    auto_bad_path.write_text(
        json.dumps(
            {
                **payload,
                "bad_example_ids": merged,
                "last_update_from_log": str(attempt_log_path),
                "newly_added_bad_example_ids": new_ids,
                "high_frequency_bad_example_ids": repeat_offenders,
                "high_frequency_threshold": repeat_threshold,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
summary_path.write_text(
    json.dumps(
        {
            "log_path": str(attempt_log_path),
            "parsed_unique_example_ids": sorted(matches),
            "parsed_unique_count": len(matches),
            "high_frequency_bad_example_ids": repeat_offenders,
            "high_frequency_threshold": repeat_threshold,
            "match_counts": dict(sorted(counter.items())),
            "match_sources": {
                key: sorted(value) for key, value in sorted(source_map.items())
            },
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)
print(len(new_ids), len(matches), len(merged), len(repeat_offenders))
PY
}

train_override_args() {
  case "${TRAIN_CROP_MODE}" in
    contiguous)
      printf '%s\n' \
        "datasets.global_transform_args.keep_full_binder_in_spatial_crop=false" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_contiguous_probability=1.0" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_spatial_probability=0.0"
      ;;
    mixed)
      printf '%s\n' \
        "datasets.global_transform_args.keep_full_binder_in_spatial_crop=false" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_contiguous_probability=0.7" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_spatial_probability=0.3"
      ;;
    spatial)
      printf '%s\n' \
        "datasets.global_transform_args.keep_full_binder_in_spatial_crop=${KEEP_FULL_BINDER_IN_SPATIAL_CROP}" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_contiguous_probability=0.0" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_spatial_probability=1.0" \
        "datasets.train.pdb.sub_datasets.interface.dataset.transform.crop_center_cutoff_distance=100.0"
      ;;
    *)
      echo "unknown TRAIN_CROP_MODE=${TRAIN_CROP_MODE}" >&2
      return 1
      ;;
  esac
}

ATTEMPT=1
while [ "${ATTEMPT}" -le "${MAX_AUTO_RETRIES}" ]; do
  RUN_DIR="${OUTPUT_ROOT}/run_${TRAIN_TAG}_try$(printf '%02d' "${ATTEMPT}")"
  mkdir -p "${RUN_DIR}"
  LOG_FILE="${RUN_DIR}/train.log"
  FAILED_EXAMPLES_DIR="${RUN_DIR}/failed_examples"
  mkdir -p "${FAILED_EXAMPLES_DIR}"

  start_step "训练前预检"
  PREFLIGHT_ASSET_SOURCE="preflight_refreshed_in_bubble"
  SHOULD_AUTORUN_PREFLIGHT="${AUTO_RUN_PREPARE_PREFLIGHT_SCRIPT}"
  if [ "${ATTEMPT}" -gt 1 ]; then
    SHOULD_AUTORUN_PREFLIGHT="1"
  fi
  PREFLIGHT_REUSE_STATUS="unchecked"
  if [ "${REUSE_PREPARED_PREFLIGHT}" = "1" ] && [ "${ATTEMPT}" = "1" ]; then
    if runtime_preflight_assets_reusable; then
      PREFLIGHT_ASSET_SOURCE="prepared_preflight"
      PREFLIGHT_REUSE_STATUS="reused_existing_preflight"
    else
      PREFLIGHT_REUSE_STATUS="$(describe_runtime_preflight_asset_status)"
      echo "preflight_reuse_status=${PREFLIGHT_REUSE_STATUS}"
      if [ -f "${PREPARE_FULL_PREFLIGHT_SCRIPT}" ]; then
        SHOULD_AUTORUN_PREFLIGHT="1"
      fi
    fi
  fi
  if [ "${PREFLIGHT_ASSET_SOURCE}" = "prepared_preflight" ]; then
    :
  elif [ "${SHOULD_AUTORUN_PREFLIGHT}" = "1" ] && [ -f "${PREPARE_FULL_PREFLIGHT_SCRIPT}" ]; then
    echo "preflight_reuse_status=${PREFLIGHT_REUSE_STATUS}"
    bash "${PREPARE_FULL_PREFLIGHT_SCRIPT}" || fail_now "训练前预检脚本执行失败: ${PREPARE_FULL_PREFLIGHT_SCRIPT}"
    if [ "${ATTEMPT}" -gt 1 ] && [ "${AUTO_RUN_PREPARE_PREFLIGHT_SCRIPT}" != "1" ]; then
      PREFLIGHT_ASSET_SOURCE="preflight_retry_autorun"
    else
      PREFLIGHT_ASSET_SOURCE="preflight_autorun"
    fi
  elif [ ! -f "${PREPARE_FULL_PREFLIGHT_SCRIPT}" ]; then
    fail_now "缺少训练前预检脚本: ${PREPARE_FULL_PREFLIGHT_SCRIPT}"
  else
    fail_now "缺少可复用的训练前预检产物: ${PREFLIGHT_REUSE_STATUS}；请先运行 04b_preflight_full_dataset_training.sh 或设置 AUTO_RUN_PREPARE_PREFLIGHT_SCRIPT=1"
  fi
  runtime_preflight_assets_ready || fail_now "训练前预检产物缺失: ${RUNTIME_PREFLIGHT_SUMMARY_FILE}"
  PREFLIGHT_VALUES=$(read_preflight_summary_values) || fail_now "读取训练前预检摘要失败"
  read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT EFFECTIVE_EXAMPLES_PER_EPOCH EFFECTIVE_VAL_DEV_IDS_FILE HOTSPOT_PREFLIGHT_CHECKED HOTSPOT_PREFLIGHT_SUCCESS RUNTIME_ASSET_SOURCE <<< "${PREFLIGHT_VALUES}"
  EFFECTIVE_VAL_DEV_IDS_FILE="$(remap_full_dataset_path "${EFFECTIVE_VAL_DEV_IDS_FILE}")"
  RUNTIME_ASSET_SOURCE="${RUNTIME_ASSET_SOURCE:-${PREFLIGHT_ASSET_SOURCE}}"
  echo "runtime_preflight_summary=${RUNTIME_PREFLIGHT_SUMMARY_FILE}"
  echo "preflight_asset_source=${PREFLIGHT_ASSET_SOURCE}"
  finish_step "训练前预检已就绪 train=${ACTUAL_TRAIN_DATASET_LEN} val_dev=${ACTUAL_VAL_DEV_DATASET_LEN} val_strict=${ACTUAL_VAL_STRICT_DATASET_LEN} hotspot_success=${HOTSPOT_PREFLIGHT_SUCCESS}/${HOTSPOT_PREFLIGHT_CHECKED}"

  SAMPLED_RUNTIME_TRAIN_IDS_FILE="${FIXED_SAMPLE_SET_DIR}/runtime_train_ids_${TARGET_TRAIN_SET_SIZE}.json"
  SAMPLED_VAL_DEV_IDS_FILE="${FIXED_SAMPLE_SET_DIR}/runtime_val_dev_ids_${TARGET_VAL_DEV_SET_SIZE}.json"
  SAMPLED_VAL_STRICT_IDS_FILE="${FIXED_SAMPLE_SET_DIR}/runtime_val_strict_ids_${TARGET_VAL_STRICT_SET_SIZE}.json"
  if [ "${ATTEMPT}" = "1" ]; then
    start_step "首轮训练前固定抽取 train/dev/strict 样本集"
    mkdir -p "${FIXED_SAMPLE_SET_DIR}"
    TRAIN_SAMPLE_OUTPUT=$(materialize_sampled_ids_file "${RUNTIME_TRAIN_IDS_FILE}" "${TARGET_TRAIN_SET_SIZE}" "${SAMPLED_RUNTIME_TRAIN_IDS_FILE}" "${SPLIT_SEED}") || fail_now "固定抽取训练集 ids 失败"
    VAL_DEV_SAMPLE_OUTPUT=$(materialize_sampled_ids_file "${EFFECTIVE_VAL_DEV_IDS_FILE}" "${TARGET_VAL_DEV_SET_SIZE}" "${SAMPLED_VAL_DEV_IDS_FILE}" "$((SPLIT_SEED + 1))") || fail_now "固定抽取 val_dev ids 失败"
    VAL_STRICT_SAMPLE_OUTPUT=$(materialize_sampled_ids_file "${RUNTIME_VAL_STRICT_IDS_FILE}" "${TARGET_VAL_STRICT_SET_SIZE}" "${SAMPLED_VAL_STRICT_IDS_FILE}" "$((SPLIT_SEED + 2))") || fail_now "固定抽取 val_strict ids 失败"
    TRAIN_SELECTED_COUNT=$(echo "${TRAIN_SAMPLE_OUTPUT}" | awk -F= '/selected_count=/{print $2}' | tail -n 1)
    VAL_DEV_SELECTED_COUNT=$(echo "${VAL_DEV_SAMPLE_OUTPUT}" | awk -F= '/selected_count=/{print $2}' | tail -n 1)
    VAL_STRICT_SELECTED_COUNT=$(echo "${VAL_STRICT_SAMPLE_OUTPUT}" | awk -F= '/selected_count=/{print $2}' | tail -n 1)
    echo "${TRAIN_SAMPLE_OUTPUT}"
    echo "${VAL_DEV_SAMPLE_OUTPUT}"
    echo "${VAL_STRICT_SAMPLE_OUTPUT}"
    finish_step "固定样本集已生成 train=${TRAIN_SELECTED_COUNT} val_dev=${VAL_DEV_SELECTED_COUNT} val_strict=${VAL_STRICT_SELECTED_COUNT}"
  else
    start_step "复用首轮固定样本集"
    [ -f "${SAMPLED_RUNTIME_TRAIN_IDS_FILE}" ] || fail_now "缺少固定训练集 ids: ${SAMPLED_RUNTIME_TRAIN_IDS_FILE}"
    [ -f "${SAMPLED_VAL_DEV_IDS_FILE}" ] || fail_now "缺少固定 val_dev ids: ${SAMPLED_VAL_DEV_IDS_FILE}"
    [ -f "${SAMPLED_VAL_STRICT_IDS_FILE}" ] || fail_now "缺少固定 val_strict ids: ${SAMPLED_VAL_STRICT_IDS_FILE}"
    TRAIN_SELECTED_COUNT=$(count_ids_file "${SAMPLED_RUNTIME_TRAIN_IDS_FILE}") || fail_now "读取固定训练集 ids 数量失败"
    VAL_DEV_SELECTED_COUNT=$(count_ids_file "${SAMPLED_VAL_DEV_IDS_FILE}") || fail_now "读取固定 val_dev ids 数量失败"
    VAL_STRICT_SELECTED_COUNT=$(count_ids_file "${SAMPLED_VAL_STRICT_IDS_FILE}") || fail_now "读取固定 val_strict ids 数量失败"
    finish_step "已复用首轮固定样本集"
  fi

  start_step "打印启动前检查"
  echo "========== Preflight Check =========="
  echo "PROJECT_ROOT=${PROJECT_ROOT}"
  echo "DATASET_DIR=${DATASET_DIR}"
  echo "RUN_DIR=${RUN_DIR}"
  echo "fixed_sample_set_dir=${FIXED_SAMPLE_SET_DIR}"
  echo "attempt=${ATTEMPT}/${MAX_AUTO_RETRIES}"
  echo "Combined_PDBs=${PDB_DATA_DIR}"
  echo "train_parquet=${SOURCE_PARQUET}"
  echo "runtime_train_ids=${RUNTIME_TRAIN_IDS_FILE}"
  echo "runtime_val_dev_ids=${RUNTIME_VAL_DEV_IDS_FILE}"
  echo "effective_val_dev_ids=${EFFECTIVE_VAL_DEV_IDS_FILE}"
  echo "runtime_val_strict_ids=${RUNTIME_VAL_STRICT_IDS_FILE}"
  echo "selected_runtime_train_ids=${SAMPLED_RUNTIME_TRAIN_IDS_FILE}"
  echo "selected_val_dev_ids=${SAMPLED_VAL_DEV_IDS_FILE}"
  echo "selected_val_strict_ids=${SAMPLED_VAL_STRICT_IDS_FILE}"
  echo "runtime_cleaning_summary=${RUNTIME_CLEANING_SUMMARY_FILE}"
  echo "runtime_preflight_summary=${RUNTIME_PREFLIGHT_SUMMARY_FILE}"
  echo "runtime_asset_source=${RUNTIME_ASSET_SOURCE}"
  echo "finetune_from_pretrain=${FINETUNE_FROM_PRETRAIN}"
  echo "pretrain_checkpoint=${CKPT_PATH}"
  echo "train_rows_raw=${ACTUAL_TRAIN_DATASET_LEN}"
  echo "effective_examples_per_epoch_raw=${EFFECTIVE_EXAMPLES_PER_EPOCH}"
  echo "val_dev_rows_raw=${ACTUAL_VAL_DEV_DATASET_LEN}"
  echo "val_strict_rows_raw=${ACTUAL_VAL_STRICT_DATASET_LEN}"
  echo "train_rows_selected=${TRAIN_SELECTED_COUNT}"
  echo "effective_examples_per_epoch=${TRAIN_SELECTED_COUNT}"
  echo "val_dev_rows_selected=${VAL_DEV_SELECTED_COUNT}"
  echo "val_strict_rows_selected=${VAL_STRICT_SELECTED_COUNT}"
  echo "filtered_bad_count=${FILTERED_BAD_COUNT}"
  echo "biological_excluded_count=${BIOLOGICAL_EXCLUDED_COUNT}"
  echo "engineering_unstable_count=${ENGINEERING_UNSTABLE_COUNT}"
  echo "filtered_train_query_count=${FILTERED_TRAIN_QUERY_COUNT}"
  echo "filtered_val_dev_query_count=${FILTERED_VAL_DEV_QUERY_COUNT}"
  echo "filtered_val_strict_query_count=${FILTERED_VAL_STRICT_QUERY_COUNT}"
  echo "hotspot_preflight_success=${HOTSPOT_PREFLIGHT_SUCCESS}/${HOTSPOT_PREFLIGHT_CHECKED}"
  echo "residue_cache=${RESIDUE_CACHE_DIR}"
  echo "cif_cache=${CIF_CACHE_DIR}"
  echo "ppi_metadata_cache=${PPI_METADATA_CACHE_DIR}"
  echo "validation_transform_cache=${VALIDATION_TRANSFORM_CACHE_DIR}"
  echo "validation_profile=${FOUNDRY_VALIDATION_PROFILE}"
  echo "train_crop_mode=${TRAIN_CROP_MODE}"
  echo "train_fallback_retries=${TRAIN_FALLBACK_RETRIES}"
  echo "val_fallback_retries=${VAL_FALLBACK_RETRIES}"
  echo "train_num_workers=${TRAIN_NUM_WORKERS}"
  echo "val_num_workers=${VAL_NUM_WORKERS}"
  echo "train_persistent_workers=${TRAIN_PERSISTENT_WORKERS}"
  echo "val_persistent_workers=${VAL_PERSISTENT_WORKERS}"
  echo "checkpoint_every_n_epochs=${CHECKPOINT_EVERY_N_EPOCHS}"
  echo "validate_every_n_epochs=${VALIDATE_EVERY_N_EPOCHS}"
  echo "ppi_cross_attn_enabled=${PPI_CROSS_ATTN_ENABLED}"
  echo "interface_loss_weight=${INTERFACE_LOSS_WEIGHT}"
  echo "interface_hotspot_weight=${INTERFACE_HOTSPOT_WEIGHT}"
  echo "interface_anchor_weight=${INTERFACE_ANCHOR_WEIGHT}"
  echo "interface_target_weight=${INTERFACE_TARGET_WEIGHT}"
  echo "enable_cif_cache=${ENABLE_CIF_CACHE}"
  echo "enable_residue_cache=${ENABLE_RESIDUE_CACHE}"
  echo "purge_cif_cache_before_run=${PURGE_CIF_CACHE_BEFORE_RUN}"
  echo "purge_residue_cache_before_run=${PURGE_RESIDUE_CACHE_BEFORE_RUN}"
  echo "purge_val_transform_cache_before_run=${PURGE_VAL_TRANSFORM_CACHE_BEFORE_RUN}"
  echo "log_chunked_pairwise=${FOUNDRY_LOG_CHUNKED_PAIRWISE}"
  echo "log_full_binder_crop_decisions=${FOUNDRY_LOG_FULL_BINDER_CROP_DECISIONS}"
  echo "log_val_per_example=${FOUNDRY_LOG_VAL_PER_EXAMPLE}"
  echo "dry_run=${DRY_RUN}"
  echo "===================================="
  print_run_checklist
  finish_step "启动前检查打印完成"

  mapfile -t TRAIN_CROP_OVERRIDES < <(train_override_args) || fail_now "训练裁剪模式非法: ${TRAIN_CROP_MODE}"
  TRAIN_INIT_MODE="resume_full_checkpoint"
  TRAIN_CHECKPOINT_OVERRIDES=()
  if [ "${FINETUNE_FROM_PRETRAIN}" = "1" ]; then
    TRAIN_INIT_MODE="finetune_weights_only"
    TRAIN_CHECKPOINT_OVERRIDES+=(
      "trainer.skip_optimizer_loading=true"
    )
  fi
  
  if [ "${DRY_RUN}" = "1" ]; then
    END_TIME=$(date +%s)
    log "DRY_RUN=1，跳过训练启动"
    log "train_time_sec=$((END_TIME-START_TIME))"
    exit 0
  fi

  start_step "启动训练 attempt ${ATTEMPT}/${MAX_AUTO_RETRIES}"
  log "checkpoint_init_mode=${TRAIN_INIT_MODE}"
  set +e
  "${PYTHON_BIN}" "models/rfd3/src/rfd3/train.py" \
    experiment=pretrain \
    datasets="${DATASETS_CONFIG}" \
    paths/data=idp_binder \
    paths.data.pdb_data_dir="${PDB_DATA_DIR}" \
    paths.data.pdb_parquet_dir="${PDB_PARQUET_DIR}" \
    paths.data.residue_cache_dir="${RESIDUE_CACHE_DIR}" \
    paths.data.cif_cache_dir="${CIF_CACHE_DIR}" \
    paths.log_dir="${RUN_DIR}" \
    paths.output_dir="${RUN_DIR}" \
    paths.data.failed_examples_dir="${FAILED_EXAMPLES_DIR}" \
    hydra.run.dir="${RUN_DIR}" \
    ckpt_path="${CKPT_PATH}" \
    "${TRAIN_CHECKPOINT_OVERRIDES[@]}" \
    trainer.precision="${TRAIN_PRECISION}" \
    model.lr_scheduler.base_lr=1e-4 \
    model.lr_scheduler.warmup_steps=10 \
    model.lr_scheduler.decay_steps=2000 \
    trainer.grad_accum_steps="${GRAD_ACCUM_STEPS}" \
    +trainer.skip_nan_grad=true \
    trainer.error_if_grad_nonfinite=true \
    dataloader.train.dataloader_params.batch_size=1 \
    dataloader.val.dataloader_params.batch_size=1 \
    dataloader.train.dataloader_params.num_workers=${TRAIN_NUM_WORKERS} \
    dataloader.val.dataloader_params.num_workers=${VAL_NUM_WORKERS} \
    +dataloader.train.dataloader_params.persistent_workers=${TRAIN_PERSISTENT_WORKERS} \
    +dataloader.val.dataloader_params.persistent_workers=${VAL_PERSISTENT_WORKERS} \
    dataloader.train.n_fallback_retries="${TRAIN_FALLBACK_RETRIES}" \
    dataloader.val.n_fallback_retries="${VAL_FALLBACK_RETRIES}" \
    datasets.diffusion_batch_size_train="${DIFFUSION_BATCH_SIZE_TRAIN:-4}" \
    datasets.diffusion_batch_size_inference="${DIFFUSION_BATCH_SIZE_INFERENCE:-4}" \
    datasets.crop_size="${CROP_SIZE}" \
    datasets.max_atoms_in_crop="${MAX_ATOMS_IN_CROP}" \
    model.net.diffusion_module.n_attn_keys="${DIFFUSION_N_ATTN_KEYS}" \
    model.net.diffusion_module.n_attn_seq_neighbours="${DIFFUSION_N_ATTN_SEQ_NEIGHBOURS}" \
    model.net.inference_sampler.num_timesteps="${INFERENCE_NUM_TIMESTEPS}" \
    callbacks.log_af3_training_losses_callback.log_every_n=100 \
    callbacks.log_learning_rate_callback.log_every_n=100 \
    datasets.global_transform_args.residue_cache_dir=${RESIDUE_CACHE_OVERRIDE} \
    datasets.global_transform_args.train_conditions.ppi.frequency=5.0 \
    datasets.global_transform_args.train_conditions.ppi.binder_pn_unit_colname=pn_unit_2_iid \
    datasets.global_transform_args.train_conditions.unconditional.frequency=0.1 \
    datasets.global_transform_args.train_conditions.island.frequency=0.1 \
    datasets.global_transform_args.train_conditions.tipatom.frequency=0.1 \
    datasets.global_transform_args.keep_full_binder_in_spatial_crop="${KEEP_FULL_BINDER_IN_SPATIAL_CROP}" \
    datasets.val.dev.dataset.transform.crop_contiguous_probability=0.0 \
    datasets.val.dev.dataset.transform.crop_spatial_probability=1.0 \
    datasets.val.dev.dataset.transform.crop_center_cutoff_distance=100.0 \
    datasets.val.strict.dataset.transform.crop_contiguous_probability=0.0 \
    datasets.val.strict.dataset.transform.crop_spatial_probability=1.0 \
    datasets.val.strict.dataset.transform.crop_center_cutoff_distance=100.0 \
    "${TRAIN_CROP_OVERRIDES[@]}" \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.load_from_cache="${ENABLE_CIF_CACHE}" \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.save_to_cache="${ENABLE_CIF_CACHE}" \
    datasets.val.dev.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.val.dev.dataset.cif_parser_args.load_from_cache="${ENABLE_CIF_CACHE}" \
    datasets.val.dev.dataset.cif_parser_args.save_to_cache="${ENABLE_CIF_CACHE}" \
    datasets.val.strict.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.val.strict.dataset.cif_parser_args.load_from_cache="${ENABLE_CIF_CACHE}" \
    datasets.val.strict.dataset.cif_parser_args.save_to_cache="${ENABLE_CIF_CACHE}" \
    datasets.train.pdb.sub_datasets.interface.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.val.dev.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.val.strict.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.subset_to_example_ids_file="${SAMPLED_RUNTIME_TRAIN_IDS_FILE}" \
    datasets.val.dev.subset_to_example_ids_file="${SAMPLED_VAL_DEV_IDS_FILE}" \
    datasets.val.strict.subset_to_example_ids_file="${SAMPLED_VAL_STRICT_IDS_FILE}" \
    trainer.loss.diffusion_loss.weight=2.0 \
    trainer.loss.diffusion_loss.lddt_weight=0.5 \
    trainer.loss.diffusion_loss.unindexed_t_alpha=0.75 \
    trainer.loss.sequence_loss.weight=0.5 \
    trainer.loss.sequence_loss.max_t=1 \
    model.net.diffusion_module.ppi_cross_attention.enabled="${PPI_CROSS_ATTN_ENABLED}" \
    model.net.diffusion_module.ppi_cross_attention.direction="${PPI_CROSS_ATTN_DIRECTION}" \
    model.net.diffusion_module.ppi_cross_attention.n_head="${PPI_CROSS_ATTN_N_HEAD}" \
    model.net.diffusion_module.ppi_cross_attention.c_hidden="${PPI_CROSS_ATTN_C_HIDDEN}" \
    model.net.diffusion_module.ppi_cross_attention.dropout="${PPI_CROSS_ATTN_DROPOUT}" \
    model.net.diffusion_module.ppi_cross_attention.use_pair_bias="${PPI_CROSS_ATTN_USE_PAIR_BIAS}" \
    model.net.diffusion_module.ppi_cross_attention.gated_residual="${PPI_CROSS_ATTN_GATED_RESIDUAL}" \
    model.net.diffusion_module.ppi_cross_attention.n_blocks="${PPI_CROSS_ATTN_N_BLOCKS}" \
    model.net.diffusion_module.ppi_cross_attention.use_hotspot_bias="${PPI_CROSS_ATTN_USE_HOTSPOT_BIAS}" \
    model.net.diffusion_module.ppi_cross_attention.use_idr_anchor_bias="${PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS}" \
    model.net.diffusion_module.ppi_cross_attention.use_idr_score_bias="${PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS}" \
    +model.net.diffusion_module.ppi_cross_attention.hotspot_bias_scale="${PPI_CROSS_ATTN_HOTSPOT_BIAS_SCALE}" \
    +model.net.diffusion_module.ppi_cross_attention.anchor_bias_scale="${PPI_CROSS_ATTN_ANCHOR_BIAS_SCALE}" \
    +model.net.diffusion_module.ppi_cross_attention.idr_score_bias_scale="${PPI_CROSS_ATTN_IDR_SCORE_BIAS_SCALE}" \
    trainer.loss.interface_aware_loss.weight="${INTERFACE_LOSS_WEIGHT}" \
    trainer.loss.interface_aware_loss.hotspot_contact_weight="${INTERFACE_HOTSPOT_WEIGHT}" \
    trainer.loss.interface_aware_loss.anchor_contact_weight="${INTERFACE_ANCHOR_WEIGHT}" \
    trainer.loss.interface_aware_loss.target_contact_weight="${INTERFACE_TARGET_WEIGHT}" \
    trainer.loss.interface_aware_loss.hotspot_contact_cutoff="${INTERFACE_HOTSPOT_CUTOFF}" \
    trainer.loss.interface_aware_loss.anchor_contact_cutoff="${INTERFACE_ANCHOR_CUTOFF}" \
    trainer.loss.interface_aware_loss.target_contact_cutoff="${INTERFACE_TARGET_CUTOFF}" \
    trainer.n_examples_per_epoch="${TRAIN_SELECTED_COUNT}" \
    trainer.max_epochs="${MAX_EPOCHS}" \
    trainer.validate_every_n_epochs="${VALIDATE_EVERY_N_EPOCHS}" \
    trainer.checkpoint_every_n_epochs="${CHECKPOINT_EVERY_N_EPOCHS}" \
    2>&1 | tee -a "${LOG_FILE}"
  TRAIN_EXIT_CODE=${PIPESTATUS[0]}
  set -e
  start_step "汇总 cache 统计"
  VALIDATION_CACHE_STATS_FILE="${RUN_DIR}/validation_transform_cache_stats.json"
  METADATA_CACHE_STATS_FILE="${RUN_DIR}/ppi_metadata_cache_stats.json"
  CIF_CACHE_INVENTORY_FILE="${RUN_DIR}/cif_cache_inventory.json"
  RESIDUE_CACHE_INVENTORY_FILE="${RUN_DIR}/residue_cache_inventory.json"
  write_validation_transform_cache_stats "${VALIDATION_TRANSFORM_CACHE_DIR}" "${VALIDATION_CACHE_STATS_FILE}" || log "WARN validation transform cache 统计失败"
  write_metadata_cache_stats "${PPI_METADATA_CACHE_DIR}" "${METADATA_CACHE_STATS_FILE}" || log "WARN ppi metadata cache 统计失败"
  write_directory_inventory "${CIF_CACHE_DIR}" "${CIF_CACHE_INVENTORY_FILE}" "cif" || log "WARN cif cache 清单统计失败"
  write_directory_inventory "${RESIDUE_CACHE_DIR}" "${RESIDUE_CACHE_INVENTORY_FILE}" "residue" || log "WARN residue cache 清单统计失败"
  echo "validation_transform_cache_stats=${VALIDATION_CACHE_STATS_FILE}"
  echo "ppi_metadata_cache_stats=${METADATA_CACHE_STATS_FILE}"
  echo "cif_cache_inventory=${CIF_CACHE_INVENTORY_FILE}"
  echo "residue_cache_inventory=${RESIDUE_CACHE_INVENTORY_FILE}"
  finish_step "cache 统计摘要已写出"
  start_step "训练后解析坏样本日志"
  BAD_PARSE_OUTPUT=$(extract_new_bad_examples "${LOG_FILE}") || fail_now "训练后坏样本日志解析异常"
  read -r NEW_BAD_COUNT PARSED_BAD_COUNT TOTAL_BAD_COUNT REPEAT_BAD_COUNT <<< "${BAD_PARSE_OUTPUT}"
  echo "new_bad_count=${NEW_BAD_COUNT}"
  echo "parsed_bad_count=${PARSED_BAD_COUNT}"
  echo "total_bad_count=${TOTAL_BAD_COUNT}"
  echo "repeat_bad_count=${REPEAT_BAD_COUNT}"
  finish_step "训练后坏样本日志解析完成"
  if [ "${TRAIN_EXIT_CODE}" = "0" ]; then
    if [ "${NEW_BAD_COUNT}" -gt 0 ]; then
      start_step "训练成功后刷新 runtime ids"
      ID_COUNTS=$(build_runtime_ids) || fail_now "训练成功后刷新运行 ids 失败"
      read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT <<< "${ID_COUNTS}"
      finish_step "训练成功后 runtime ids 已刷新 train=${ACTUAL_TRAIN_DATASET_LEN} val_dev=${ACTUAL_VAL_DEV_DATASET_LEN} val_strict=${ACTUAL_VAL_STRICT_DATASET_LEN} filtered=${FILTERED_BAD_COUNT}"
    fi
    finish_step "训练成功完成"
    END_TIME=$(date +%s)
    print_post_run_checklist
    log "train_time_sec=$((END_TIME-START_TIME))"
    exit 0
  fi
  log "训练进程退出码=${TRAIN_EXIT_CODE}"

  start_step "基于坏样本日志自动修复"
  if [ "${NEW_BAD_COUNT}" -gt 0 ]; then
    ID_COUNTS=$(build_runtime_ids) || fail_now "自动修复阶段刷新运行 ids 失败"
    read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT <<< "${ID_COUNTS}"
    rm -f "${SAMPLED_RUNTIME_TRAIN_IDS_FILE}" "${SAMPLED_VAL_DEV_IDS_FILE}" "${SAMPLED_VAL_STRICT_IDS_FILE}"
    finish_step "已自动加入 ${NEW_BAD_COUNT} 个坏样本，将继续从固定基座 checkpoint 重试"
  else
    fail_now "训练失败且未能自动修复，请检查 ${LOG_FILE}"
  fi

  ATTEMPT=$((ATTEMPT + 1))
done

fail_now "超过最大自动重试次数 ${MAX_AUTO_RETRIES}"
