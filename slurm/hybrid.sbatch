#!/bin/bash
#SBATCH --job-name=r1-hybrid
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=26G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
PY="$PWD/env/native/bin/python"
DATASET="${DATASET:-SciFact}"
case "$DATASET" in SciFact) DIR=scifact;; FiQA2018) DIR=fiqa;; *) exit 2;; esac
OUT="$PWD/results/02-$DIR-hybrid"
QRELS="$PWD/data/$DIR/qrels/test.tsv"
"$PY" -u repo/scripts/hybrid.py --root . --out-dir "$OUT" --device "${DEVICE:-cpu}" \
  --batch-size "${BATCH:-32}" --data-dir "data/$DIR" --run "data/runs/${DATASET}_default_predictions.json"
for source in dense rrf; do
  "$PY" repo/scripts/evaluate.py --run "$OUT/$source.json" --qrels "$QRELS" --depths 10,20,50,100 \
      --out-dir "$OUT/$source"
  "$PY" repo/scripts/compare_runs.py --reference "results/00-$DIR-bm25" --experiment "$OUT/$source" \
      --out-dir "$OUT/$source-vs-bm25"
done
"$PY" repo/scripts/compare_runs.py --reference "$OUT/dense" --experiment "$OUT/rrf" --out-dir "$OUT/rrf-vs-dense"
