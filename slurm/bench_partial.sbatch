#!/bin/bash
#SBATCH --job-name=r1-partial
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close OMP_PLACES=cores PARTIAL_REPO="$PWD/repo"
"$PWD/env/native/bin/python" -u "${PARTIAL_SCRIPT:-repo/train_ext/bench_partial.py}" \
    --root "$PWD" --out "${PARTIAL_OUT:-results/16-partial-cpu}"
