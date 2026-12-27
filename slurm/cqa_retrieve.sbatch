#!/bin/bash
#SBATCH --job-name=r1-cqa-idx
#SBATCH --partition=normal
#SBATCH --array=0-11%4
#SBATCH --cpus-per-task=16
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0
exec env/native/bin/python -u repo/scripts/cqa_retrieve.py --root . --index "$SLURM_ARRAY_TASK_ID"
