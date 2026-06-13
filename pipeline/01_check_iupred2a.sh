#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
source "${SCRIPT_DIR}/bioinf_pipeline_common.sh"

TEST_FASTA="${TEST_FASTA:-/tmp/test_iupred2a_rfd3.fasta}"

cat > "${TEST_FASTA}" <<'EOF'
>test
MSEQQARKKAAAPAPAPAPAPAPVVVVGGGGSSSSTTTNNNQQQRRR
EOF

echo "[INFO] IUPRED2A_PY=${IUPRED2A_PY}"
echo "[INFO] TEST_FASTA=${TEST_FASTA}"
echo "[STEP] disorder: python ${IUPRED2A_PY} ${TEST_FASTA} ${IUPRED_TYPE}"
python "${IUPRED2A_PY}" "${TEST_FASTA}" "${IUPRED_TYPE}"

echo
echo "[STEP] anchor: python ${IUPRED2A_PY} -a ${TEST_FASTA} ${IUPRED_TYPE}"
python "${IUPRED2A_PY}" -a "${TEST_FASTA}" "${IUPRED_TYPE}"

echo
echo "[DONE] IUPred2A 与 anchor 模式检查完成"
