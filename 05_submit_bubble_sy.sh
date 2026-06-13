#!/bin/bash
#SBATCH --job-name=05_submit_bubble_sy
#SBATCH --partition=debuga100
#SBATCH --qos=debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1              #若使用 2 块卡，就给 gres=gpu:2
#SBATCH --output=05_submit_bubble_sy%j.out
#SBATCH --error=05_submit_bubble_sy%j.err
set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
cd "${SCRIPT_DIR}"
source "${SCRIPT_DIR}/pipeline/bioinf_pipeline_common.sh"

export PROJECT_ROOT="${SCRIPT_DIR}"
export DATASET_DIR="${OUTPUT_DIR}"
export SOURCE_PARQUET="${SOURCE_PARQUET}"
export PDB_PARQUET_DIR="${OUTPUT_DIR}"
export PDB_DATA_DIR="${OUTPUT_DIR}/Combined_PDBs"
export IDR_SOURCE_DIR="${OUTPUT_DIR}/IDR_PDBs"
export AUTO_BAD_EXAMPLES_JSON="${AUTO_BAD_EXAMPLES_JSON}"
export MANUAL_BAD_EXAMPLES_JSON="${MANUAL_BAD_EXAMPLES_JSON}"
export BIOLOGICAL_EXCLUDED_IDS_FILE="${BIOLOGICAL_EXCLUDED_IDS_FILE}"
export ENGINEERING_UNSTABLE_IDS_FILE="${ENGINEERING_UNSTABLE_IDS_FILE}"
export RUNTIME_TRAIN_IDS_FILE="${RUNTIME_TRAIN_IDS_FILE}"
export RUNTIME_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE}"
export RUNTIME_VAL_STRICT_IDS_FILE="${RUNTIME_VAL_STRICT_IDS_FILE}"
export RUNTIME_CLEANING_SUMMARY_FILE="${RUNTIME_CLEANING_SUMMARY_FILE}"
export RUNTIME_CANDIDATE_IDS_FILE="${RUNTIME_CANDIDATE_IDS_FILE}"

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

print_run_checklist() {
  log "===== 运行前检查清单 ====="
  [ -n "${RUN_DIR:-}" ] && log "RUN_DIR=${RUN_DIR}"
  [ -n "${LOG_FILE:-}" ] && log "LOG_FILE=${LOG_FILE}"
  log "重点确认: crop_size=${CROP_SIZE}, train_crop_mode=${TRAIN_CROP_MODE}, precision=${TRAIN_PRECISION}"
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
if conda env list | awk '{print $1}' | grep -qx "${TRAIN_CONDA_ENV}"; then
  conda activate "${TRAIN_CONDA_ENV}"
elif conda env list | awk '{print $1}' | grep -qx "foundry"; then
  log "未找到 conda 环境 ${TRAIN_CONDA_ENV}，自动回退到 foundry"
  conda activate foundry
else
  fail_now "未找到可用 conda 环境：${TRAIN_CONDA_ENV} 或 foundry"
fi
PYTHON_BIN=$(command -v python)
export DISABLE_CUEQUIVARIANCE="${DISABLE_CUEQUIVARIANCE:-1}"
export PYTHONPATH="${PROJECT_ROOT}/models/rfd3/src:${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TMPDIR="${PROJECT_ROOT}/system_tmp"
mkdir -p "${TMPDIR}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
finish_step "训练环境就绪"

start_step "解析固定路径与默认参数"
TRAIN_TAG="${TRAIN_TAG:-v10_bubble_$(date +%Y%m%d_%H%M%S)}"
CKPT_PATH="${CKPT_PATH:-${PROJECT_ROOT}/checkpoints/rfd3_latest_with_idp_tokens.ckpt}"
OUTPUT_ROOT="${PROJECT_ROOT}/outputs_train"
mkdir -p "${OUTPUT_ROOT}"
SOURCE_PARQUET="${SOURCE_PARQUET:-${DATASET_DIR}/interfaces_df_train_strict.parquet}"
PDB_DATA_DIR="${PDB_DATA_DIR:-${DATASET_DIR}/Combined_PDBs}"
PDB_PARQUET_DIR="${PDB_PARQUET_DIR:-${DATASET_DIR}}"
RESIDUE_CACHE_DIR="${RESIDUE_CACHE_DIR:-${PROJECT_ROOT}/v10_train_part2000_tmp/residue_cache}"
CIF_CACHE_DIR="${CIF_CACHE_DIR:-${PROJECT_ROOT}/v10_train_part2000_tmp/cif_cache}"
mkdir -p "${RESIDUE_CACHE_DIR}" "${CIF_CACHE_DIR}"
CROP_SIZE="${CROP_SIZE:-32}"
MAX_ATOMS_IN_CROP="${MAX_ATOMS_IN_CROP:-320}"
DIFFUSION_BATCH_SIZE_TRAIN="${DIFFUSION_BATCH_SIZE_TRAIN:-1}"
DIFFUSION_BATCH_SIZE_INFERENCE="${DIFFUSION_BATCH_SIZE_INFERENCE:-1}"
TRAIN_PRECISION="${TRAIN_PRECISION:-bf16-mixed}"
MAX_EPOCHS="${MAX_EPOCHS:-620}"
MAX_AUTO_RETRIES="${MAX_AUTO_RETRIES:-10}"
TRAIN_FALLBACK_RETRIES="${TRAIN_FALLBACK_RETRIES:-1}"
VAL_FALLBACK_RETRIES="${VAL_FALLBACK_RETRIES:-1}"
VALIDATE_EVERY_N_EPOCHS="${VALIDATE_EVERY_N_EPOCHS:-2}"
CHECKPOINT_EVERY_N_EPOCHS="${CHECKPOINT_EVERY_N_EPOCHS:-10}"
TRAIN_CROP_MODE="${TRAIN_CROP_MODE:-spatial}"
PPI_CROSS_ATTN_ENABLED="${PPI_CROSS_ATTN_ENABLED:-true}"
PPI_CROSS_ATTN_DIRECTION="${PPI_CROSS_ATTN_DIRECTION:-binder_to_target}"
PPI_CROSS_ATTN_N_HEAD="${PPI_CROSS_ATTN_N_HEAD:-4}"
PPI_CROSS_ATTN_C_HIDDEN="${PPI_CROSS_ATTN_C_HIDDEN:-null}"
PPI_CROSS_ATTN_DROPOUT="${PPI_CROSS_ATTN_DROPOUT:-0.0}"
PPI_CROSS_ATTN_USE_PAIR_BIAS="${PPI_CROSS_ATTN_USE_PAIR_BIAS:-true}"
PPI_CROSS_ATTN_GATED_RESIDUAL="${PPI_CROSS_ATTN_GATED_RESIDUAL:-true}"
PPI_CROSS_ATTN_N_BLOCKS="${PPI_CROSS_ATTN_N_BLOCKS:-3}"
PPI_CROSS_ATTN_USE_HOTSPOT_BIAS="${PPI_CROSS_ATTN_USE_HOTSPOT_BIAS:-true}"
PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS="${PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS:-true}"
PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS="${PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS:-true}"
PPI_CROSS_ATTN_HOTSPOT_BIAS_SCALE="${PPI_CROSS_ATTN_HOTSPOT_BIAS_SCALE:-1.0}"
PPI_CROSS_ATTN_ANCHOR_BIAS_SCALE="${PPI_CROSS_ATTN_ANCHOR_BIAS_SCALE:-0.75}"
PPI_CROSS_ATTN_IDR_SCORE_BIAS_SCALE="${PPI_CROSS_ATTN_IDR_SCORE_BIAS_SCALE:-0.5}"
INTERFACE_LOSS_WEIGHT="${INTERFACE_LOSS_WEIGHT:-0.35}"
INTERFACE_HOTSPOT_WEIGHT="${INTERFACE_HOTSPOT_WEIGHT:-0.0}"
INTERFACE_ANCHOR_WEIGHT="${INTERFACE_ANCHOR_WEIGHT:-0.0}"
INTERFACE_TARGET_WEIGHT="${INTERFACE_TARGET_WEIGHT:-0.5}"
INTERFACE_HOTSPOT_CUTOFF="${INTERFACE_HOTSPOT_CUTOFF:-1.75}"
INTERFACE_ANCHOR_CUTOFF="${INTERFACE_ANCHOR_CUTOFF:-1.0}"
INTERFACE_TARGET_CUTOFF="${INTERFACE_TARGET_CUTOFF:-1.0}"
DRY_RUN="${DRY_RUN:-0}"
DATASETS_CONFIG="${DATASETS_CONFIG:-idp_binder_v10}"
SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-${DATASET_DIR}/split_part_2000}"
IDR_SOURCE_DIR="${IDR_SOURCE_DIR:-${DATASET_DIR}/IDR_PDBs}"
if [ ! -d "${IDR_SOURCE_DIR}" ]; then
  IDR_SOURCE_DIR="${PROJECT_ROOT}/dataset_full/IDR_PDBs"
fi
DEV_RATIO="${DEV_RATIO:-0.20}"
STRICT_RATIO="${STRICT_RATIO:-0.00}"
SPLIT_SEED="${SPLIT_SEED:-42}"
BUBBLE_REUSE_VAL_DEV_FOR_STRICT="${BUBBLE_REUSE_VAL_DEV_FOR_STRICT:-1}"
USE_PREPARED_RUNTIME_ASSETS="${USE_PREPARED_RUNTIME_ASSETS:-1}"
REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED="${REFRESH_RUNTIME_ASSETS_IF_BLACKLIST_CHANGED:-1}"
PREWARM_HISTORICAL_BAD_EXAMPLES="${PREWARM_HISTORICAL_BAD_EXAMPLES:-0}"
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
N_EXAMPLES_PER_EPOCH_CAP="${N_EXAMPLES_PER_EPOCH_CAP:-512}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
INFERENCE_NUM_TIMESTEPS="${INFERENCE_NUM_TIMESTEPS:-10}"
BIOLOGICAL_EXCLUDED_IDS_FILE="${BIOLOGICAL_EXCLUDED_IDS_FILE:-${SPLIT_OUTPUT_DIR}/excluded_ids.json}"
ENGINEERING_UNSTABLE_IDS_FILE="${ENGINEERING_UNSTABLE_IDS_FILE:-${SPLIT_OUTPUT_DIR}/unstable_ids.json}"
RUNTIME_TRAIN_IDS_FILE="${RUNTIME_TRAIN_IDS_FILE:-${DATASET_DIR}/runtime_train_ids.json}"
RUNTIME_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE:-${DATASET_DIR}/runtime_val_dev_ids.json}"
RUNTIME_VAL_STRICT_IDS_FILE="${RUNTIME_VAL_STRICT_IDS_FILE:-${DATASET_DIR}/runtime_val_strict_ids.json}"
RUNTIME_CLEANING_SUMMARY_FILE="${RUNTIME_CLEANING_SUMMARY_FILE:-${DATASET_DIR}/runtime_cleaning_summary.json}"
RUNTIME_CANDIDATE_IDS_FILE="${RUNTIME_CANDIDATE_IDS_FILE:-${DATASET_DIR}/runtime_candidate_example_ids.json}"
RUNTIME_CACHE_PREWARM_SUMMARY_FILE="${RUNTIME_CACHE_PREWARM_SUMMARY_FILE:-${DATASET_DIR}/runtime_cache_prewarm_summary.json}"
BASE_TRAIN_IDS_FILE="${DATASET_DIR}/train_ids.json"
BASE_VAL_DEV_IDS_FILE="${DATASET_DIR}/val_dev_ids.json"
BASE_VAL_STRICT_IDS_FILE="${DATASET_DIR}/val_strict_ids.json"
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
[ -d "${SPLIT_OUTPUT_DIR}" ] || mkdir -p "${SPLIT_OUTPUT_DIR}"
[ -f "${MANUAL_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${MANUAL_BAD_EXAMPLES_JSON}"
[ -f "${AUTO_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${AUTO_BAD_EXAMPLES_JSON}"
[ -f "${BIOLOGICAL_EXCLUDED_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BIOLOGICAL_EXCLUDED_IDS_FILE}"
[ -f "${ENGINEERING_UNSTABLE_IDS_FILE}" ] || echo '{"example_ids": []}' > "${ENGINEERING_UNSTABLE_IDS_FILE}"
[ -f "${BASE_VAL_STRICT_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BASE_VAL_STRICT_IDS_FILE}"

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

target_ids = set(load_bad_ids(target))
merged = set(target_ids)
for path in candidates:
    merged.update(load_bad_ids(path))

if merged != target_ids:
    target.write_text(
        json.dumps({"bad_example_ids": sorted(merged)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
print(f"seeded_bad_examples={len(merged)}")
PY
finish_step "坏样本 blacklist 已预热"

finish_step "关键输入文件检查通过"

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

build_runtime_ids() {
  "${PYTHON_BIN}" "${PROJECT_ROOT}/prepare_runtime_training_assets.py" \
    --source-parquet "${SOURCE_PARQUET}" \
    --base-train-ids "${BASE_TRAIN_IDS_FILE}" \
    --base-val-dev-ids "${BASE_VAL_DEV_IDS_FILE}" \
    --base-val-strict-ids "${BASE_VAL_STRICT_IDS_FILE}" \
    --manual-bad-examples-json "${MANUAL_BAD_EXAMPLES_JSON}" \
    --auto-bad-examples-json "${AUTO_BAD_EXAMPLES_JSON}" \
    --biological-excluded-ids-file "${BIOLOGICAL_EXCLUDED_IDS_FILE}" \
    --engineering-unstable-ids-file "${ENGINEERING_UNSTABLE_IDS_FILE}" \
    --runtime-train-ids-out "${RUNTIME_TRAIN_IDS_FILE}" \
    --runtime-val-dev-ids-out "${RUNTIME_VAL_DEV_IDS_FILE}" \
    --runtime-val-strict-ids-out "${RUNTIME_VAL_STRICT_IDS_FILE}" \
    --runtime-cleaning-summary-out "${RUNTIME_CLEANING_SUMMARY_FILE}" \
    --runtime-candidate-example-ids-out "${RUNTIME_CANDIDATE_IDS_FILE}" \
    --base-cleaning-profile "${BASE_CLEANING_PROFILE}" > /dev/null

  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

def load_ids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("example_ids", []))
    return list(payload)

summary = json.loads(Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}").read_text(encoding="utf-8"))
print(
    summary.get("runtime_train_count", len(load_ids(Path(r"${RUNTIME_TRAIN_IDS_FILE}")))),
    summary.get("runtime_val_dev_count", len(load_ids(Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")))),
    summary.get("runtime_val_strict_count", len(load_ids(Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")))),
    summary.get("engineering_unstable_count", 0),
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
print(
    summary.get("runtime_train_count", len(load_ids(Path(r"${RUNTIME_TRAIN_IDS_FILE}")))),
    summary.get("runtime_val_dev_count", len(load_ids(Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")))),
    summary.get("runtime_val_strict_count", len(load_ids(Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")))),
    summary.get("engineering_unstable_count", 0),
    summary.get("biological_excluded_count", 0),
    summary.get("engineering_unstable_count", 0),
    summary.get("filtered_train_query_count", 0),
    summary.get("filtered_val_dev_query_count", 0),
    summary.get("filtered_val_strict_query_count", 0),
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
        "datasets.global_transform_args.keep_full_binder_in_spatial_crop=true" \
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
  start_step "准备本轮运行 ids"
  RUNTIME_ASSET_SOURCE="rebuilt_in_bubble"
  if [ "${USE_PREPARED_RUNTIME_ASSETS}" = "1" ] && [ "${ATTEMPT}" = "1" ] && prepared_runtime_assets_ready && ! prepared_runtime_assets_stale; then
    RUNTIME_ASSET_SOURCE="prepared_part2000"
    ID_COUNTS=$(read_runtime_summary_counts) || fail_now "读取 prepare 产物失败"
  elif [ "${USE_PREPARED_RUNTIME_ASSETS}" = "1" ] && [ "${ATTEMPT}" = "1" ] && prepared_runtime_assets_ready && prepared_runtime_assets_stale; then
    RUNTIME_ASSET_SOURCE="refreshed_because_blacklist_changed"
    ID_COUNTS=$(build_runtime_ids) || fail_now "blacklist 更新后运行 ids 刷新失败"
  else
    ID_COUNTS=$(build_runtime_ids) || fail_now "运行 ids 生成失败"
  fi
  read -r ACTUAL_TRAIN_DATASET_LEN ACTUAL_VAL_DEV_DATASET_LEN ACTUAL_VAL_STRICT_DATASET_LEN FILTERED_BAD_COUNT BIOLOGICAL_EXCLUDED_COUNT ENGINEERING_UNSTABLE_COUNT FILTERED_TRAIN_QUERY_COUNT FILTERED_VAL_DEV_QUERY_COUNT FILTERED_VAL_STRICT_QUERY_COUNT <<< "${ID_COUNTS}"
  EFFECTIVE_EXAMPLES_PER_EPOCH="${ACTUAL_TRAIN_DATASET_LEN}"
  if [ "${EFFECTIVE_EXAMPLES_PER_EPOCH}" -gt "${N_EXAMPLES_PER_EPOCH_CAP}" ]; then
    EFFECTIVE_EXAMPLES_PER_EPOCH="${N_EXAMPLES_PER_EPOCH_CAP}"
  fi
  finish_step "运行 ids 已就绪 source=${RUNTIME_ASSET_SOURCE} train=${ACTUAL_TRAIN_DATASET_LEN} val_dev=${ACTUAL_VAL_DEV_DATASET_LEN} val_strict=${ACTUAL_VAL_STRICT_DATASET_LEN} filtered=${FILTERED_BAD_COUNT}"

  EFFECTIVE_VAL_DEV_IDS_FILE="${RUNTIME_VAL_DEV_IDS_FILE}"
  start_step "检查并扩充最小可用 val_dev"
  VAL_DEV_REBALANCE_OUTPUT=$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
import pandas as pd

source_parquet = Path(r"${SOURCE_PARQUET}")
val_dev_path = Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")
val_strict_path = Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")
effective_path = Path(r"${DATASET_DIR}/runtime_val_dev_effective_ids.json")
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
    for item in items:
        if isinstance(item, dict) and str(item.get("tag", "")).strip():
            return True
    return False

def has_hotspot_high_conf(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    for residue_features in payload.values():
        if (
            isinstance(residue_features, dict)
            and bool(residue_features.get("hotspot_high_conf", 0))
        ):
            return True
    return False

df = pd.read_parquet(source_parquet, columns=["example_id", "select_hotspots_json", "idr_features_json"])
df["example_id"] = df["example_id"].astype(str)
positive_ids = set(
    df.loc[
        df["select_hotspots_json"].map(has_structured_hotspot_items)
        | df["idr_features_json"].map(has_hotspot_high_conf),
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
  finish_step "val_dev 已检查/扩充"

  start_step "统计 train/dev/strict 热点正例概况"
  HOTSPOT_SPLIT_STATS=$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
import pandas as pd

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
    for item in items:
        if isinstance(item, dict) and str(item.get("tag", "")).strip():
            return True
    return False

def has_hotspot_high_conf(raw):
    if raw in {None, ""}:
        return False
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    for residue_features in payload.values():
        if (
            isinstance(residue_features, dict)
            and bool(residue_features.get("hotspot_high_conf", 0))
        ):
            return True
    return False

df = pd.read_parquet(source_parquet, columns=["example_id", "select_hotspots_json", "idr_features_json"])
df["example_id"] = df["example_id"].astype(str)
df["json_items_nonempty"] = df["select_hotspots_json"].map(has_structured_hotspot_items)
df["hotspot_positive"] = (
    df["json_items_nonempty"]
    | df["idr_features_json"].map(has_hotspot_high_conf)
)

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
  finish_step "热点正例概况统计完成"

  RUN_DIR="${OUTPUT_ROOT}/run_${TRAIN_TAG}_try$(printf '%02d' "${ATTEMPT}")"
  mkdir -p "${RUN_DIR}"
  LOG_FILE="${RUN_DIR}/train.log"
  FAILED_EXAMPLES_DIR="${RUN_DIR}/failed_examples"
  mkdir -p "${FAILED_EXAMPLES_DIR}"

  start_step "打印启动前检查"
  echo "========== Preflight Check =========="
  echo "PROJECT_ROOT=${PROJECT_ROOT}"
  echo "DATASET_DIR=${DATASET_DIR}"
  echo "RUN_DIR=${RUN_DIR}"
  echo "attempt=${ATTEMPT}/${MAX_AUTO_RETRIES}"
  echo "Combined_PDBs=${PDB_DATA_DIR}"
  echo "train_parquet=${SOURCE_PARQUET}"
  echo "base_train_ids=${BASE_TRAIN_IDS_FILE}"
  echo "base_val_dev_ids=${BASE_VAL_DEV_IDS_FILE}"
  echo "base_val_strict_ids=${BASE_VAL_STRICT_IDS_FILE}"
  echo "runtime_train_ids=${RUNTIME_TRAIN_IDS_FILE}"
  echo "runtime_val_dev_ids=${RUNTIME_VAL_DEV_IDS_FILE}"
  echo "effective_val_dev_ids=${EFFECTIVE_VAL_DEV_IDS_FILE}"
  echo "runtime_val_strict_ids=${RUNTIME_VAL_STRICT_IDS_FILE}"
  echo "runtime_cleaning_summary=${RUNTIME_CLEANING_SUMMARY_FILE}"
  echo "runtime_candidate_ids=${RUNTIME_CANDIDATE_IDS_FILE}"
  echo "runtime_cache_prewarm_summary=${RUNTIME_CACHE_PREWARM_SUMMARY_FILE}"
  echo "runtime_asset_source=${RUNTIME_ASSET_SOURCE}"
  echo "base_cleaning_profile=${BASE_CLEANING_PROFILE}"
  echo "train_rows=${ACTUAL_TRAIN_DATASET_LEN}"
  echo "effective_examples_per_epoch=${EFFECTIVE_EXAMPLES_PER_EPOCH}"
  echo "val_dev_rows=${ACTUAL_VAL_DEV_DATASET_LEN}"
  echo "val_strict_rows=${ACTUAL_VAL_STRICT_DATASET_LEN}"
  echo "filtered_bad_count=${FILTERED_BAD_COUNT}"
  echo "biological_excluded_count=${BIOLOGICAL_EXCLUDED_COUNT}"
  echo "engineering_unstable_count=${ENGINEERING_UNSTABLE_COUNT}"
  echo "filtered_train_query_count=${FILTERED_TRAIN_QUERY_COUNT}"
  echo "filtered_val_dev_query_count=${FILTERED_VAL_DEV_QUERY_COUNT}"
  echo "filtered_val_strict_query_count=${FILTERED_VAL_STRICT_QUERY_COUNT}"
  echo "finetune_checkpoint=random_init_for_bubble_validation"
  echo "residue_cache=${RESIDUE_CACHE_DIR}"
  echo "cif_cache=${CIF_CACHE_DIR}"
  echo "train_crop_mode=${TRAIN_CROP_MODE}"
  echo "train_fallback_retries=${TRAIN_FALLBACK_RETRIES}"
  echo "val_fallback_retries=${VAL_FALLBACK_RETRIES}"
  echo "checkpoint_every_n_epochs=${CHECKPOINT_EVERY_N_EPOCHS}"
  echo "validate_every_n_epochs=${VALIDATE_EVERY_N_EPOCHS}"
  echo "ppi_cross_attn_enabled=${PPI_CROSS_ATTN_ENABLED}"
  echo "ppi_cross_attn_direction=${PPI_CROSS_ATTN_DIRECTION}"
  echo "ppi_cross_attn_n_head=${PPI_CROSS_ATTN_N_HEAD}"
  echo "ppi_cross_attn_c_hidden=${PPI_CROSS_ATTN_C_HIDDEN}"
  echo "ppi_cross_attn_dropout=${PPI_CROSS_ATTN_DROPOUT}"
  echo "ppi_cross_attn_use_pair_bias=${PPI_CROSS_ATTN_USE_PAIR_BIAS}"
  echo "ppi_cross_attn_gated_residual=${PPI_CROSS_ATTN_GATED_RESIDUAL}"
  echo "ppi_cross_attn_n_blocks=${PPI_CROSS_ATTN_N_BLOCKS}"
  echo "ppi_cross_attn_use_hotspot_bias=${PPI_CROSS_ATTN_USE_HOTSPOT_BIAS}"
  echo "ppi_cross_attn_use_idr_anchor_bias=${PPI_CROSS_ATTN_USE_IDR_ANCHOR_BIAS}"
  echo "ppi_cross_attn_use_idr_score_bias=${PPI_CROSS_ATTN_USE_IDR_SCORE_BIAS}"
  echo "interface_loss_weight=${INTERFACE_LOSS_WEIGHT}"
  echo "interface_hotspot_weight=${INTERFACE_HOTSPOT_WEIGHT}"
  echo "interface_anchor_weight=${INTERFACE_ANCHOR_WEIGHT}"
  echo "interface_target_weight=${INTERFACE_TARGET_WEIGHT}"
  echo "dry_run=${DRY_RUN}"
  echo "===================================="
  print_run_checklist
  finish_step "启动前检查打印完成"

  mapfile -t TRAIN_CROP_OVERRIDES < <(train_override_args) || fail_now "训练裁剪模式非法: ${TRAIN_CROP_MODE}"
  if [ "${DRY_RUN}" = "1" ]; then
    END_TIME=$(date +%s)
    log "DRY_RUN=1，跳过训练启动"
    log "train_time_sec=$((END_TIME-START_TIME))"
    exit 0
  fi

  start_step "启动训练 attempt ${ATTEMPT}/${MAX_AUTO_RETRIES}"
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
    trainer.precision="${TRAIN_PRECISION}" \
    model.lr_scheduler.base_lr=1e-4 \
    model.lr_scheduler.warmup_steps=10 \
    model.lr_scheduler.decay_steps=2000 \
    trainer.grad_accum_steps="${GRAD_ACCUM_STEPS}" \
    +trainer.skip_nan_grad=true \
    trainer.error_if_grad_nonfinite=true \
    dataloader.train.dataloader_params.batch_size=1 \
    dataloader.val.dataloader_params.batch_size=1 \
    dataloader.train.dataloader_params.num_workers=6 \
    dataloader.val.dataloader_params.num_workers=2 \
    dataloader.train.n_fallback_retries="${TRAIN_FALLBACK_RETRIES}" \
    dataloader.val.n_fallback_retries="${VAL_FALLBACK_RETRIES}" \
    datasets.diffusion_batch_size_train="${DIFFUSION_BATCH_SIZE_TRAIN:-4}" \
    datasets.diffusion_batch_size_inference="${DIFFUSION_BATCH_SIZE_INFERENCE:-4}" \
    datasets.crop_size="${CROP_SIZE}" \
    datasets.max_atoms_in_crop="${MAX_ATOMS_IN_CROP}" \
    model.net.inference_sampler.num_timesteps="${INFERENCE_NUM_TIMESTEPS}" \
    callbacks.log_af3_training_losses_callback.log_every_n=100 \
    callbacks.log_learning_rate_callback.log_every_n=100 \
    datasets.global_transform_args.residue_cache_dir="${RESIDUE_CACHE_DIR}" \
    datasets.global_transform_args.train_conditions.ppi.frequency=5.0 \
    datasets.global_transform_args.train_conditions.ppi.binder_pn_unit_colname=pn_unit_2_iid \
    datasets.global_transform_args.train_conditions.unconditional.frequency=0.1 \
    datasets.global_transform_args.train_conditions.island.frequency=0.1 \
    datasets.global_transform_args.train_conditions.tipatom.frequency=0.1 \
    datasets.global_transform_args.keep_full_binder_in_spatial_crop=true \
    datasets.val.dev.dataset.transform.crop_contiguous_probability=0.0 \
    datasets.val.dev.dataset.transform.crop_spatial_probability=1.0 \
    datasets.val.dev.dataset.transform.crop_center_cutoff_distance=100.0 \
    datasets.val.strict.dataset.transform.crop_contiguous_probability=0.0 \
    datasets.val.strict.dataset.transform.crop_spatial_probability=1.0 \
    datasets.val.strict.dataset.transform.crop_center_cutoff_distance=100.0 \
    "${TRAIN_CROP_OVERRIDES[@]}" \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.load_from_cache=true \
    datasets.train.pdb.sub_datasets.interface.dataset.cif_parser_args.save_to_cache=true \
    datasets.val.dev.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.val.dev.dataset.cif_parser_args.load_from_cache=true \
    datasets.val.dev.dataset.cif_parser_args.save_to_cache=true \
    datasets.val.strict.dataset.cif_parser_args.cache_dir="${CIF_CACHE_DIR}" \
    datasets.val.strict.dataset.cif_parser_args.load_from_cache=true \
    datasets.val.strict.dataset.cif_parser_args.save_to_cache=true \
    datasets.train.pdb.sub_datasets.interface.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.val.dev.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.val.strict.dataset.dataset.data="${SOURCE_PARQUET}" \
    datasets.subset_to_example_ids_file="${RUNTIME_TRAIN_IDS_FILE}" \
    datasets.val.dev.subset_to_example_ids_file="${EFFECTIVE_VAL_DEV_IDS_FILE}" \
    datasets.val.strict.subset_to_example_ids_file="${RUNTIME_VAL_STRICT_IDS_FILE}" \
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
    trainer.n_examples_per_epoch="${EFFECTIVE_EXAMPLES_PER_EPOCH}" \
    trainer.max_epochs="${MAX_EPOCHS}" \
    trainer.validate_every_n_epochs="${VALIDATE_EVERY_N_EPOCHS}" \
    trainer.checkpoint_every_n_epochs="${CHECKPOINT_EVERY_N_EPOCHS}" \
    2>&1 | tee -a "${LOG_FILE}"
  TRAIN_EXIT_CODE=${PIPESTATUS[0]}
  set -e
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
    finish_step "已自动加入 ${NEW_BAD_COUNT} 个坏样本，将继续从固定基座 checkpoint 重试"
  else
    fail_now "训练失败且未能自动修复，请检查 ${LOG_FILE}"
  fi

  ATTEMPT=$((ATTEMPT + 1))
done

fail_now "超过最大自动重试次数 ${MAX_AUTO_RETRIES}"
