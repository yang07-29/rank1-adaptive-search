#!/bin/bash
#SBATCH --job-name=r1-replay
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
# Reuse the exact same logit cache for every budget, including five-fold source diagnostics.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
PY="$PWD/env/native/bin/python"
RUN=data/runs/SciFact_default_predictions.json
QRELS=data/scifact/qrels/test.tsv
CACHE=results/01-scifact-rank1/scores.jsonl
OUT=results/07-scifact-replay
"$PY" repo/scripts/policy.py --run "$RUN" --qrels "$QRELS" --scores "$CACHE" --out-dir "$OUT/controls"
"$PY" repo/scripts/learned_router.py --source-name SciFact --source-run "$RUN" --source-qrels "$QRELS" \
    --scores "$CACHE" --target-run data/runs/FiQA2018_default_predictions.json --target-name FiQA2018 \
    --out-dir "$OUT/fit"
"$PY" repo/scripts/evaluate.py --run "$RUN" --qrels "$QRELS" --scores "$CACHE" \
    --policy "$OUT/fit/oof_policy.json" --out-dir "$OUT/oof"
for method in fixed@36 adaptive random_expected; do
    "$PY" repo/scripts/compare_runs.py --reference "$OUT/controls" --reference-name "$method" \
        --experiment "$OUT/oof" --experiment-name policy --require-matched --out-dir "$OUT/vs-$method"
done
