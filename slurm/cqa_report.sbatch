#!/bin/bash
#SBATCH --job-name=r1-cqa-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
case "$1" in
  predict|verify) exec env/native/bin/python -u repo/scripts/cqa_predict.py "$1" --folder results/24-cqa ;;
  evaluate) exec env/native/bin/python -u repo/scripts/cqa_evaluate.py evaluate --folder results/24-cqa --root . --expected-sha256 "$2" ;;
  *) exit 2 ;;
esac
