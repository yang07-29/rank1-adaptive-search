#!/bin/bash
#SBATCH --job-name=r1-pairwise
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
# The target labels are opened only after all predicted margins have been written.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/env/native/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
FIT=results/11-pairwise
"$PY" repo/scripts/pairwise_rank.py --root . --out-dir "$FIT"
for ds in scifact fiqa; do
    SRC=results/06-$ds-rrf-bf16
    OUT=results/10-$ds-transfer
    HYBRID=results/02-$ds-hybrid
    REL=data/$ds/qrels/test.tsv
    "$PY" repo/scripts/evaluate.py --run "$HYBRID/rrf.json" --scores "$SRC/scores.jsonl" \
        --top-k 20 --qrels "$REL" --blend-initial --rank-scores "$FIT/$ds/margins.json" --out-dir "$SRC/eval"
    "$PY" repo/scripts/evaluate.py --run "$FIT/$ds/retrieval_only.json" \
        --top-k 20 --qrels "$REL" --out-dir "$OUT/retrieval-only"
    compare_rankings() {
        local ref_dir="$1" ref="$2" exp="$3" target="$4"
        shift 4
        "$PY" repo/scripts/compare_runs.py --reference "$ref_dir" --reference-name "$ref" \
            --experiment "$SRC/eval" --experiment-name "$exp" --out-dir "$OUT/$target" "$@"
    }
    compare_rankings "$SRC/eval" initial blend@20 vs-rrf
    compare_rankings "$SRC/eval" rerank@20 blend@20 vs-model --require-matched
    compare_rankings "$HYBRID/dense" initial blend@20 vs-dense
    compare_rankings "$SRC/eval" blend@20 learned@20 learned-vs-blend --require-matched
    compare_rankings "$HYBRID/dense" initial learned@20 learned-vs-dense
    compare_rankings "$OUT/retrieval-only" initial learned@20 learned-vs-retrieval
    if [[ "$ds" == scifact ]]; then
        compare_rankings results/08-blend-rrf-label/eval blend@20 blend@20 bf16-vs-fp32
    fi
    "$PY" - "$REL" "$SRC" "$HYBRID" "$OUT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"repo/scripts")
from evaluate import load_qrels, read_json, load_scores
from run_rank1 import atomic_json
from replay_demo import offsets
rel, source, hybrid, out = map(Path, sys.argv[1:])
run = read_json(hybrid / "rrf.json")
positions = offsets(run, load_qrels(rel), load_scores(source / "scores.jsonl", run))
atomic_json(out / "positive_ranks.json", positions)
PY
done
