#!/bin/bash
#SBATCH --job-name=r1-fields
#SBATCH --partition=A100
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=45G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0
export PYTHONPATH="$PWD/repo"
exec env/native/bin/python -u -m "fieldlab.$@"
