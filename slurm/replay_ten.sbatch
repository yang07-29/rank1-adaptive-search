#!/bin/bash
#SBATCH --job-name=r1-ten
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export TEN_REPO="$PWD/repo" HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
exec env/native/bin/python -u "${TEN_SCRIPT:-repo/train_ext/replay_ten.py}" --root . --parts 6 --shard "$SLURM_ARRAY_TASK_ID"
