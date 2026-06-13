#!/bin/bash
#SBATCH --job-name=04_prepare_full_dataset_runtime
#SBATCH --partition=cpu
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --output=04_prepare_full_dataset_runtime_%j.out
#SBATCH --error=04_prepare_full_dataset_runtime_%j.err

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
export AUTO_BAD_EXAMPLES_JSON="${DATASET_DIR}/auto_bad_train_examples.json"
export MANUAL_BAD_EXAMPLES_JSON="${DATASET_DIR}/manual_bad_examples.json"
export BIOLOGICAL_EXCLUDED_IDS_FILE="${SPLIT_OUTPUT_DIR}/excluded_ids.json"
export ENGINEERING_UNSTABLE_IDS_FILE="${SPLIT_OUTPUT_DIR}/unstable_ids.json"
export RUNTIME_TRAIN_IDS_FILE="${DATASET_DIR}/runtime_train_ids.json"
export RUNTIME_VAL_DEV_IDS_FILE="${DATASET_DIR}/runtime_val_dev_ids.json"
export RUNTIME_VAL_STRICT_IDS_FILE="${DATASET_DIR}/runtime_val_strict_ids.json"
export RUNTIME_CLEANING_SUMMARY_FILE="${DATASET_DIR}/runtime_cleaning_summary.json"
export RUNTIME_CANDIDATE_IDS_FILE="${DATASET_DIR}/runtime_candidate_example_ids.json"
export RUNTIME_PREP_SUMMARY_FILE="${DATASET_DIR}/runtime_prep_summary.json"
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
ENABLE_CIF_CACHE="${ENABLE_CIF_CACHE:-1}"
ENABLE_RESIDUE_CACHE="${ENABLE_RESIDUE_CACHE:-1}"
PURGE_CIF_CACHE_BEFORE_RUN="${PURGE_CIF_CACHE_BEFORE_RUN:-0}"
PURGE_RESIDUE_CACHE_BEFORE_RUN="${PURGE_RESIDUE_CACHE_BEFORE_RUN:-0}"
RESIDUE_CACHE_DIR="${RESIDUE_CACHE_DIR:-${AUTODL_TMP_ROOT}/residue_cache/${DATASET_BASENAME}}"
CIF_CACHE_DIR="${CIF_CACHE_DIR:-${AUTODL_TMP_ROOT}/cif_cache/${DATASET_BASENAME}}"
PPI_METADATA_CACHE_DIR="${PPI_METADATA_CACHE_DIR:-${AUTODL_TMP_ROOT}/ppi_metadata_cache/${DATASET_BASENAME}}"
RUNTIME_METADATA_CACHE_SUMMARY_FILE="${RUNTIME_METADATA_CACHE_SUMMARY_FILE:-${DATASET_DIR}/runtime_metadata_cache_summary.json}"
mkdir -p "${RESIDUE_CACHE_DIR}" "${CIF_CACHE_DIR}" "${PPI_METADATA_CACHE_DIR}"
export FOUNDRY_PPI_METADATA_CACHE_DIR="${PPI_METADATA_CACHE_DIR}"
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
PREWARM_HISTORICAL_BAD_EXAMPLES="${PREWARM_HISTORICAL_BAD_EXAMPLES:-0}"
AUTO_BAD_MAX_TRAIN_BLOCK_RATIO="${AUTO_BAD_MAX_TRAIN_BLOCK_RATIO:-0.25}"
ALLOW_LARGE_AUTO_BAD_BLACKLIST="${ALLOW_LARGE_AUTO_BAD_BLACKLIST:-0}"
PINNED_NAN_OFFENDER_PDB_IDS="${PINNED_NAN_OFFENDER_PDB_IDS:-1jsw,3lss}"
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
[ -d "${SPLIT_OUTPUT_DIR}" ] || mkdir -p "${SPLIT_OUTPUT_DIR}"
[ -f "${MANUAL_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${MANUAL_BAD_EXAMPLES_JSON}"
[ -f "${AUTO_BAD_EXAMPLES_JSON}" ] || echo '{"bad_example_ids": []}' > "${AUTO_BAD_EXAMPLES_JSON}"
[ -f "${BIOLOGICAL_EXCLUDED_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BIOLOGICAL_EXCLUDED_IDS_FILE}"
[ -f "${ENGINEERING_UNSTABLE_IDS_FILE}" ] || echo '{"example_ids": []}' > "${ENGINEERING_UNSTABLE_IDS_FILE}"
[ -f "${BASE_VAL_STRICT_IDS_FILE}" ] || echo '{"example_ids": []}' > "${BASE_VAL_STRICT_IDS_FILE}"
finish_step "关键输入文件检查通过"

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
    print("base_split_reused=1")
    print(f"base_train_ids={len(existing_train)}")
    print(f"base_val_dev_ids={len(existing_val_dev)}")
    print(f"base_val_strict_ids={len(existing_val_strict)}")
    raise SystemExit(0)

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

for aux_path in [split_dir / "excluded_ids.json", split_dir / "unstable_ids.json"]:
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
print("base_split_reused=0")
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

summary = json.loads(Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}").read_text(encoding="utf-8"))
payload = {
    "runtime_train_count": summary.get("runtime_train_count", 0),
    "runtime_val_dev_count": summary.get("runtime_val_dev_count", 0),
    "runtime_val_strict_count": summary.get("runtime_val_strict_count", 0),
    "engineering_unstable_count": summary.get("engineering_unstable_count", 0),
    "biological_excluded_count": summary.get("biological_excluded_count", 0),
    "filtered_train_query_count": summary.get("filtered_train_query_count", 0),
    "filtered_val_dev_query_count": summary.get("filtered_val_dev_query_count", 0),
    "filtered_val_strict_query_count": summary.get("filtered_val_strict_query_count", 0),
}
print(json.dumps(payload, ensure_ascii=False))
PY
}

start_step "生成 runtime ids"
RUNTIME_COUNTS_JSON=$(build_runtime_ids) || fail_now "运行 ids 生成失败"
echo "${RUNTIME_COUNTS_JSON}"
finish_step "runtime ids 已生成"

start_step "预热 hotspot/IDR 元数据解析缓存"
"${PYTHON_BIN}" - <<PY || fail_now "预热 hotspot/IDR 元数据缓存失败"
import json
from pathlib import Path

import pandas as pd

from rfd3.transforms.ppi_transforms import (
    _load_json_metadata_cached,
    normalize_select_hotspots,
)

source_parquet = Path(r"${SOURCE_PARQUET}")
cache_root = Path(r"${PPI_METADATA_CACHE_DIR}")
cache_root.mkdir(parents=True, exist_ok=True)

requested_columns = [
    "example_id",
    "select_hotspots",
    "select_hotspots_json",
    "idr_features_json",
]
try:
    import pyarrow.parquet as pq

    available_columns = set(pq.ParquetFile(source_parquet).schema.names)
except Exception:
    available_columns = set(requested_columns)

columns = [col for col in requested_columns if col in available_columns]
if "example_id" not in columns:
    raise SystemExit(f"missing required parquet column: example_id in {source_parquet}")

df = pd.read_parquet(source_parquet, columns=columns)

stats = {
    "rows": int(len(df)),
    "loaded_columns": columns,
    "select_hotspots_json_nonempty": 0,
    "idr_features_json_nonempty": 0,
    "normalized_select_hotspots_nonempty": 0,
}

for row in df.itertuples(index=False):
    raw_select = getattr(row, "select_hotspots", None)
    raw_select_json = getattr(row, "select_hotspots_json", None)
    raw_idr = getattr(row, "idr_features_json", None)

    if raw_select_json not in (None, ""):
        stats["select_hotspots_json_nonempty"] += 1
        _load_json_metadata_cached(raw_select_json, "select_hotspots")
    if raw_idr not in (None, ""):
        stats["idr_features_json_nonempty"] += 1
        _load_json_metadata_cached(raw_idr, "idr_features")

    normalized = normalize_select_hotspots(
        raw_select,
        raw_select_json,
        raw_idr,
    )
    if normalized:
        stats["normalized_select_hotspots_nonempty"] += 1

payload = {
    "source_parquet": str(source_parquet),
    "ppi_metadata_cache_dir": str(cache_root),
    **stats,
}
Path(r"${RUNTIME_METADATA_CACHE_SUMMARY_FILE}").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False))
PY
finish_step "hotspot/IDR 元数据解析缓存已预热"

start_step "写出训练前准备摘要"
"${PYTHON_BIN}" - <<PY || fail_now "写出 runtime_prep_summary.json 失败"
import json
from pathlib import Path

summary = json.loads(Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}").read_text(encoding="utf-8"))
payload = {
    "dataset_dir": r"${DATASET_DIR}",
    "source_parquet": r"${SOURCE_PARQUET}",
    "split_output_dir": r"${SPLIT_OUTPUT_DIR}",
    "base_train_ids_file": r"${BASE_TRAIN_IDS_FILE}",
    "base_val_dev_ids_file": r"${BASE_VAL_DEV_IDS_FILE}",
    "base_val_strict_ids_file": r"${BASE_VAL_STRICT_IDS_FILE}",
    "runtime_train_ids_file": r"${RUNTIME_TRAIN_IDS_FILE}",
    "runtime_val_dev_ids_file": r"${RUNTIME_VAL_DEV_IDS_FILE}",
    "runtime_val_strict_ids_file": r"${RUNTIME_VAL_STRICT_IDS_FILE}",
    "runtime_cleaning_summary_file": r"${RUNTIME_CLEANING_SUMMARY_FILE}",
    "runtime_candidate_ids_file": r"${RUNTIME_CANDIDATE_IDS_FILE}",
    "auto_bad_examples_json": r"${AUTO_BAD_EXAMPLES_JSON}",
    "manual_bad_examples_json": r"${MANUAL_BAD_EXAMPLES_JSON}",
    "cif_cache_dir": r"${CIF_CACHE_DIR}",
    "residue_cache_dir": r"${RESIDUE_CACHE_DIR}",
    "ppi_metadata_cache_dir": r"${PPI_METADATA_CACHE_DIR}",
    "runtime_metadata_cache_summary_file": r"${RUNTIME_METADATA_CACHE_SUMMARY_FILE}",
    "runtime_train_count": summary.get("runtime_train_count", 0),
    "runtime_val_dev_count": summary.get("runtime_val_dev_count", 0),
    "runtime_val_strict_count": summary.get("runtime_val_strict_count", 0),
}
Path(r"${RUNTIME_PREP_SUMMARY_FILE}").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
finish_step "训练前准备摘要已写出"

END_TIME=$(date +%s)
log "prepare_runtime_time_sec=$((END_TIME-START_TIME))"
cat <<EOF
========== Full Runtime Prepare ==========
[OK] dataset_dir: ${DATASET_DIR}
[OK] source_parquet: ${SOURCE_PARQUET}
[OK] split_output_dir: ${SPLIT_OUTPUT_DIR}
[OK] runtime_train_ids: ${RUNTIME_TRAIN_IDS_FILE}
[OK] runtime_val_dev_ids: ${RUNTIME_VAL_DEV_IDS_FILE}
[OK] runtime_val_strict_ids: ${RUNTIME_VAL_STRICT_IDS_FILE}
[OK] runtime_summary: ${RUNTIME_CLEANING_SUMMARY_FILE}
[OK] prep_summary: ${RUNTIME_PREP_SUMMARY_FILE}
[OK] ppi_metadata_cache: ${PPI_METADATA_CACHE_DIR}
[OK] metadata_cache_summary: ${RUNTIME_METADATA_CACHE_SUMMARY_FILE}
[NEXT] 现在可以提交 05_submit_bubble_sy_medium.sh
==========================================
EOF
