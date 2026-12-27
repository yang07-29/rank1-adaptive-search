#!/bin/bash
#SBATCH --job-name=r1-live
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
SCRIPT_DIR="${LIVE_SCRIPT_DIR:-repo/scripts}"
args=(--root . --config repo/reports/02-fiqa-hybrid/config.json)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    args+=(--parts "$SLURM_ARRAY_TASK_COUNT" --shard "$SLURM_ARRAY_TASK_ID")
else
    args+=(--parts "${PARTS:-4}" --merge)
fi
env/native/bin/python -u "$SCRIPT_DIR/live_index.py" "${args[@]}"
