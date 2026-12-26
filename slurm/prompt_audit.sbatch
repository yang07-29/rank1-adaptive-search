#!/bin/bash
#SBATCH --job-name=r1-prompt
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 HF_HOME="$PWD/cache/hf"
export HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES=""
env/native/bin/python -u repo/scripts/check_prompt_tokens.py
