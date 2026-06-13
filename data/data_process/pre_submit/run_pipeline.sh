#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

echo "=========================================================="
echo " Starting RFdiffusion3 Data Processing Pipeline (SLURM)"
echo "=========================================================="

echo "1. Submitting Preparation Job (Step 1 & 2)..."
JOB1_ID=$(sbatch --parsable "${SCRIPT_DIR}/slurm/slurm_1_prep.slurm")
echo "   -> Submitted Prep Job ID: ${JOB1_ID}"

echo "2. Submitting Array Processing Job (Step 4, 20 batches)..."
JOB2_ID=$(sbatch --parsable --dependency=afterok:${JOB1_ID} "${SCRIPT_DIR}/slurm/slurm_2_array.slurm")
# 依赖 JOB1 成功后执行
JOB2_ID=$(sbatch --parsable --dependency=afterok:${JOB1_ID} "${SCRIPT_DIR}/slurm/slurm_2_array.slurm")
echo "   -> Submitted Array Job ID: ${JOB2_ID}"

echo "3. Submitting Merge Job (Step 4.5 & 5)..."
JOB3_ID=$(sbatch --parsable --dependency=afterok:${JOB2_ID} "${SCRIPT_DIR}/slurm/slurm_3_merge.slurm")
# 依赖 JOB2 成功后执行
JOB3_ID=$(sbatch --parsable --dependency=afterok:${JOB2_ID} "${SCRIPT_DIR}/slurm/slurm_3_merge.slurm")
echo "   -> Submitted Merge Job ID: ${JOB3_ID}"

echo "=========================================================="
echo "All jobs successfully submitted to the SLURM queue!"
echo "Use 'squeue -u \$USER' to monitor their status."
echo "=========================================================="
