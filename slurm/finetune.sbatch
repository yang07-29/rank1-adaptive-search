#!/bin/bash
#SBATCH --job-name=r1-lora
#SBATCH --partition=A100
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 WANDB_DISABLED=true
PY="$PWD/env/native/bin/python"
MODE="${MODE:-label}"
VARIANT="${VARIANT:-standard}"
case "$MODE" in label|reasoning) ;; *) exit 2 ;; esac
case "$VARIANT" in standard|hard) ;; *) exit 2 ;; esac
OUT="$PWD/results/05-$VARIANT-$MODE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PY" -u repo/train_ext/train_lora.py --data-dir "$PWD/results/04-data/$VARIANT" \
  --model "$PWD/models/Qwen2.5-1.5B" --out-dir "$OUT" --mode "$MODE" --rank 32 \
  --batch-size "${BATCH:-4}" --accumulation "${ACCUM:-4}" --steps "${STEPS:-128}" \
  --max-length 2500 --seed 12345 --merge
