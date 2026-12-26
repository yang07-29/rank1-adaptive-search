#!/bin/bash
#SBATCH --job-name=r1-blend
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --output=logs/%x-%j.log
# Each run uses the complete, hash-verified score cache for one model and retrieval source.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/env/native/bin/python"
RUN=data/runs/SciFact_default_predictions.json
case "$1" in
    bm25-label) SRC=06-scifact-label; K=20 ;;
    rrf-label) SRC=06-scifact-rrf-label; K=20; RUN=results/02-scifact-hybrid/rrf.json ;;
    bm25-rank1) SRC=01-scifact-rank1; K=100 ;;
    *) echo "Choose bm25-label, rrf-label or bm25-rank1" >&2; exit 2 ;;
esac
SOURCE="results/$SRC"
OUT="results/08-blend-$1"
QRELS=data/scifact/qrels/test.tsv
"$PY" - "$SOURCE" "$RUN" "$QRELS" "$K" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "repo/scripts")
from evaluate import digest, read_json
src, run, qrels = map(Path, sys.argv[1:4])
k = int(sys.argv[4])
original = read_json(src / "eval/summary.json")
meta = read_json(src / "telemetry.json")
if (meta["pairs"] != 300*k or original["n_queries"] != 300 or original["top_k"] != k
        or original["sha256"] != {"scores": digest(src / "scores.jsonl"), "run": digest(run), "qrels": digest(qrels)}
        or meta["scores_sha256"] != original["sha256"]["scores"]):
    raise SystemExit("Expected a verified full SciFact score cache at the specified depth")
PY
"$PY" repo/scripts/evaluate.py --run "$RUN" --qrels "$QRELS" --scores "$SOURCE/scores.jsonl" \
    --top-k "$K" --blend-initial --out-dir "$OUT/eval"
"$PY" repo/scripts/compare_runs.py --reference "$SOURCE/eval" --reference-name "rerank@$K" \
    --experiment "$OUT/eval" --experiment-name "blend@$K" --require-matched --out-dir "$OUT/vs-model"
"$PY" repo/scripts/compare_runs.py --reference "$SOURCE/eval" --reference-name initial \
    --experiment "$OUT/eval" --experiment-name "blend@$K" --out-dir "$OUT/vs-initial"
