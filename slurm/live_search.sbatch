#!/bin/bash
#SBATCH --job-name=r1-live
#SBATCH --partition=normal
#SBATCH --cpus-per-task=24
#SBATCH --mem=36G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0
exec env/native/bin/python -u repo/scripts/live_search.py --root . --budget 10 --fusion original \
    --query "Why can two index funds tracking the same benchmark deliver different returns?" \
    --query "How does a bond's duration affect its price when interest rates rise?" \
    --query "Does paying a credit card before the statement date change the reported utilization?" \
    --out "results/18-live-$SLURM_JOB_ID/trace.jsonl"
