#!/bin/bash
#SBATCH --job-name=r1-transfer
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/env/native/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
OUT=results/02-fusion-transfer
if [[ "${1:-both}" != apply ]]; then
  "$PY" repo/scripts/weighted_rrf.py fit --bm25 data/runs/SciFact_default_predictions.json \
    --dense results/02-scifact-hybrid/dense.json --qrels data/scifact/qrels/test.tsv --out-dir "$OUT/source"
  "$PY" repo/scripts/evaluate.py --run "$OUT/source/oof.json" --qrels data/scifact/qrels/test.tsv \
    --depths 10,20,50,100 --out-dir "$OUT/source/oof"
  "$PY" repo/scripts/compare_runs.py --reference results/02-scifact-hybrid/rrf \
    --experiment "$OUT/source/oof" --out-dir "$OUT/source/vs-equal"
fi
if [[ "${1:-both}" == fit ]]; then exit 0; fi
"$PY" repo/scripts/weighted_rrf.py apply --bm25 data/runs/FiQA2018_default_predictions.json \
  --dense results/02-fiqa-hybrid/dense.json --weights "$OUT/source/weights.json" --out-dir "$OUT/target"
"$PY" repo/scripts/evaluate.py --run "$OUT/target/transfer.json" --qrels data/fiqa/qrels/test.tsv \
    --depths 10,20,50,100 --out-dir "$OUT/target/frozen"
for ref in rrf dense; do
  "$PY" repo/scripts/compare_runs.py --reference "results/02-fiqa-hybrid/$ref" \
    --experiment "$OUT/target/frozen" --out-dir "$OUT/target/vs-$ref"
done
# How much candidate recall survives if the downstream capacity is halved?
for domain in scifact fiqa; do
  "$PY" repo/scripts/compare_runs.py --reference "results/00-$domain-bm25" --reference-name candidate@100 \
    --experiment "results/02-$domain-hybrid/rrf" --experiment-name candidate@50 \
    --primary candidate_recall --out-dir "$OUT/$domain-half-depth"
done
