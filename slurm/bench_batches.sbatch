#!/bin/bash
#SBATCH --job-name=r1-batches
#SBATCH --partition=A40
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
"$PWD/env/native/bin/python" -u repo/train_ext/bench_batches.py --root . \
    --out "results/14-batches-$SLURM_JOB_ID"
