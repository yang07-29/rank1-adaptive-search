#!/bin/bash
#SBATCH --job-name=r1-label-full
#SBATCH --partition=normal
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=02:15:00
#SBATCH --output=logs/%x-%j.log
# Evaluate the merged label-only model on the entire SciFact query set.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1 HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false OMP_PROC_BIND=close OMP_PLACES=cores
PY="$PWD/env/native/bin/python"
OUT="results/${RUN_ID:-06-scifact-label}"
TRAIN="$PWD/results/05-standard-label"
RUN=data/runs/SciFact_default_predictions.json
FLAGS=()
if [[ "${DEVICE:-cpu}" = cpu ]]; then export CUDA_VISIBLE_DEVICES=""; FLAGS+=(--cpu); fi
"$PY" -u repo/train_ext/score_labels.py --root . --model "$TRAIN/merged" --run "$RUN" \
    --dataset SciFact --top-k 20 --out-dir "$OUT" --batch-size "${BATCH:-4}" "${FLAGS[@]}"
"$PY" repo/scripts/evaluate.py --run "$RUN" --qrels data/scifact/qrels/test.tsv \
    --scores "$OUT/scores.jsonl" --top-k 20 --depths 10,20 --out-dir "$OUT/eval"
"$PY" repo/scripts/compare_runs.py --reference "$OUT/eval" --reference-name initial \
    --experiment "$OUT/eval" --experiment-name rerank@20 --out-dir "$OUT/vs-initial"
"$PY" - "$OUT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "repo/scripts")
from run_rank1 import digest, read_json, atomic_json
out = Path(sys.argv[1])
train = Path('results/05-standard-label')
metrics = read_json(train / 'metrics.json')
assert metrics['merged'] and metrics['mode'] == 'label'
assert metrics['manifest_sha256'] == digest(Path('results/04-data/standard/manifest.json'))
assert read_json(out/'eval/summary.json')['systems']['rerank@20']['scored_pairs'] == 6000
atomic_json(out / "protocol.json", dict(training_metrics_sha256=digest(train/'metrics.json'),
    candidate_source="Rank1 BM25 top 20", comparison="all 300 SciFact queries, top 20 fixed"))
PY
