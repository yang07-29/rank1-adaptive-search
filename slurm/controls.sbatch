#!/bin/bash
#SBATCH --job-name=r1-controls
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
PY="$PWD/env/native/bin/python"
SRC=data/runs/SciFact_default_predictions.json
TGT=data/runs/FiQA2018_default_predictions.json
SQ=data/scifact/qrels/test.tsv
TQ=data/fiqa/qrels/test.tsv
OUT=results/03-budget
"$PY" repo/scripts/policy.py --run "$SRC" --qrels "$SQ" --out-dir "$OUT/scifact"
"$PY" repo/scripts/learned_router.py --source-run "$SRC" --source-qrels "$SQ" --source-name SciFact \
    --target-run "$TGT" --target-name FiQA2018 --out-dir "$OUT/transfer"
"$PY" repo/scripts/policy.py --run "$TGT" --qrels "$TQ" --out-dir "$OUT/fiqa"
"$PY" repo/scripts/evaluate.py --run "$TGT" --qrels "$TQ" --policy "$OUT/transfer/policy.json" \
    --depths 20,36,100 --out-dir "$OUT/learned-fiqa"
uniform=$("$PY" - <<'PY'
from pathlib import Path
import json
def read(name):
    return json.loads((Path('results/03-budget')/name/'summary.json').read_text())
control, frozen, trial = read("fiqa"), read("transfer")["target"], read("learned-fiqa")
assert control["mode"] == trial["mode"] == "candidate_only"
assert trial["sha256"]["run"] == frozen["run_sha256"] == control["sha256"]["run"]
assert trial["sha256"]["policy"] == frozen["policy_sha256"]
assert trial["n_queries"] == control["n_queries"] == frozen["n_queries"]
assert not frozen["labels_used"]
print(control["policy"]["matched_uniform"])
PY
)
for name in adaptive "$uniform" random_expected; do
    "$PY" repo/scripts/compare_runs.py --reference "$OUT/fiqa" --reference-name "$name" \
        --experiment "$OUT/learned-fiqa" --experiment-name policy --out-dir "$OUT/vs-$name" \
        --require-matched --primary candidate_recall
done
