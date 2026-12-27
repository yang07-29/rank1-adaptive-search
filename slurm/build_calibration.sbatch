#!/bin/bash
#SBATCH --job-name=r1-calibrate
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/repo/scripts"
env/native/bin/python -u "${CALIBRATION_ENTRY:-repo/scripts/build_calibration.py}" --root . --workers "$SLURM_CPUS_PER_TASK"
