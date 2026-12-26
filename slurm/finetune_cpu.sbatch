#!/bin/bash
#SBATCH --job-name=r1-cpu-lora
#SBATCH --partition=normal
#SBATCH --cpus-per-task=20
#SBATCH --mem=54G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%j.log
# FP32 alternative for queues without a free A100. Choose one backend per arm.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="" WANDB_DISABLED=true
export OMP_PROC_BIND=close OMP_PLACES=cores
MODE="${MODE:-label}"
VARIANT="${VARIANT:-standard}"
case "$VARIANT-$MODE" in standard-label|standard-reasoning|hard-reasoning) ;; *) exit 2;; esac
OUT="$PWD/results/05-$VARIANT-$MODE"
"$PWD/env/native/bin/python" -u repo/train_ext/train_lora.py --cpu \
  --data-dir "$PWD/results/04-data/$VARIANT" --model "$PWD/models/Qwen2.5-1.5B" \
  --out-dir "$OUT" --mode "$MODE" --rank 32 --batch-size 2 --accumulation 8 \
  --steps 128 --max-length 2500 --seed 12345 --merge
