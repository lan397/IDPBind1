#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
source "${SCRIPT_DIR}/bioinf_pipeline_common.sh"

if [ ! -f "${RUNTIME_CLEANING_SUMMARY_FILE}" ]; then
  echo "未找到 runtime summary: ${RUNTIME_CLEANING_SUMMARY_FILE}" >&2
  echo "请先运行 03_prepare_bioinf_runtime.sh" >&2
  exit 1
fi

echo "[STEP] 输出 coverage_overview 与 runtime id 数量"
python - <<PY
import json
from pathlib import Path

summary_path = Path(r"${RUNTIME_CLEANING_SUMMARY_FILE}")
summary = json.loads(summary_path.read_text(encoding="utf-8"))
cov = summary.get("coverage_overview", {})
print("== coverage_overview ==")
print(json.dumps(cov, indent=2, ensure_ascii=False))

for name in [
    ("runtime_train_ids.json", Path(r"${RUNTIME_TRAIN_IDS_FILE}")),
    ("runtime_val_dev_ids.json", Path(r"${RUNTIME_VAL_DEV_IDS_FILE}")),
    ("runtime_val_strict_ids.json", Path(r"${RUNTIME_VAL_STRICT_IDS_FILE}")),
]:
    label, path = name
    if not path.exists():
        print(f"{label}: MISSING")
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        total = sum(len(v) for v in data.values() if isinstance(v, list))
    else:
        total = len(data)
    print(f"{label}: {total}")
PY
