#!/bin/bash
#SBATCH --job-name=r1-cpu-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:24:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HOME="$PWD/cache/hf" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY="$PWD/env/native/bin/python"
OUT="$PWD/results/${RUN_ID:-01-cpu-check}"
K="${K:-10}"
N="${LIMIT:-2}"
"$PY" -u repo/scripts/run_rank1.py --root . --out-dir "$OUT" --cpu --backend transformers \
  --model "${MODEL:-rank1-1.5b}" --top-k "$K" --limit "$N" --shard-size "$K" \
  --batch-size "$K" --max-tokens "${TOKENS:-512}"
"$PY" repo/scripts/evaluate.py --run data/runs/SciFact_default_predictions.json \
  --qrels data/scifact/qrels/test.tsv --scores "$OUT/scores.jsonl" --top-k "$K" --limit "$N" \
  --out-dir "$OUT/eval"
