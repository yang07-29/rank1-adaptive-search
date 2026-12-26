#!/bin/bash
#SBATCH --job-name=r1-baseline
#SBATCH --partition=A100
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
ROOT="${ROOT:-$SLURM_SUBMIT_DIR}"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export HF_HOME="$ROOT/cache/hf" TRITON_CACHE_DIR="$ROOT/cache/triton"
export XDG_CACHE_HOME="$ROOT/cache" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
BACKEND="${BACKEND:-vllm}"
MODEL="${MODEL:-rank1-1.5b}"
RUN_ID="${RUN_ID:-01-scifact-rank1}"
K="${K:-100}"
DATASET="${DATASET:-SciFact}"
DATA_DIR=scifact
if [[ "$DATASET" = FiQA2018 ]]; then DATA_DIR=fiqa; fi
PY="$ROOT/env/runtime/bin/python"
if [[ "$BACKEND" = transformers ]]; then PY="$ROOT/env/native/bin/python"; fi
OUT="$ROOT/results/$RUN_ID"
RUN="${RUN:-$ROOT/data/runs/${DATASET}_default_predictions.json}"
FLAGS=()
if [[ -n "${LIMIT:-}" ]]; then FLAGS+=(--limit "$LIMIT"); fi
RESUME=()
if [[ -n "${PILOT:-}" ]]; then RESUME+=(--reuse-pilot "$ROOT/results/$PILOT"); fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -u repo/scripts/run_rank1.py --root "$ROOT" --out-dir "$OUT" --model "$MODEL" \
  --run "$RUN" --backend "$BACKEND" --dataset "$DATASET" --top-k "$K" "${FLAGS[@]}" \
  --batch-size "${BATCH:-32}" --shard-size "${SHARD:-500}" --max-tokens "${TOKENS:-8192}" "${RESUME[@]}"
"$PY" repo/scripts/evaluate.py --run "$RUN" --qrels "$ROOT/data/$DATA_DIR/qrels/test.tsv" \
  --scores "$OUT/scores.jsonl" --top-k "$K" "${FLAGS[@]}" --out-dir "$OUT/eval"
