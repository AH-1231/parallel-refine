#!/bin/bash
# Generic single-GPU job: sbatch slurm/run.sbatch <script.py> [args...]
# Partition/account come from SBATCH_PARTITION / SBATCH_ACCOUNT (see slurm/local.env.example).
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/src"
nvidia-smi --query-gpu=name --format=csv,noheader
"${PYTHON:-python}" "$@"
