#!/bin/bash
#SBATCH --job-name=r1-cpu-eval
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CPU=1 TOKENS=512
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
exec bash repo/slurm/eval_merged.sbatch "$@"
