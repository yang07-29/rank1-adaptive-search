#!/bin/bash
#SBATCH --job-name=r1-transfer
#SBATCH --partition=A100
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=44G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
# Produce two matched BF16 score caches. This stage does not open any test judgments.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/env/native/bin/python"
export PYTHONNOUSERSITE=1 HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
for dataset in SciFact FiQA2018; do
    if [[ "$dataset" == SciFact ]]; then short=scifact; n=300; else short=fiqa; n=648; fi
    RUN=results/02-$short-hybrid/rrf.json
    OUT=results/06-$short-rrf-bf16
    if [[ ! -f "$OUT/telemetry.json" ]]; then
        "$PY" -u repo/train_ext/score_labels.py --root . --model "$PWD/results/05-standard-label/merged" \
            --run "$RUN" --dataset "$dataset" --top-k 20 --batch-size 16 --out-dir "$OUT"
    fi
    "$PY" - "$OUT" "$RUN" "$n" "$dataset" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,"repo/scripts")
from run_rank1 import atomic_json, digest, select, verify_rows, read_json
out, run, n, dataset = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
source = Path("results/06-scifact-rrf-label")
old, cfg = [read_json(p / "config.json") for p in (source, out)]
stats = read_json(out / "telemetry.json")
if (cfg["dataset"] != dataset or cfg["source"] != digest(run) or cfg["model_files"] != old["model_files"]
        or cfg["model"] != old["model"] or cfg["batch_size"] != 16 or cfg["dtype"] != "torch.bfloat16"
        or cfg["query_count"] != n or cfg["top_k"] != 20 or stats["pairs"] != 20*n
        or digest(out / "scores.jsonl") != stats["scores_sha256"]):
    raise ValueError("Wrong checkpoint, runtime or candidate cache")
verify_rows(out / "scores.jsonl", select(read_json(run), 20))
atomic_json(out / "protocol.json", dict(arm="standard-label", training_metrics_sha256=digest(
    Path("results/05-standard-label/metrics.json")), frozen_from=digest(source / "config.json"),
    candidate_source="equal-weight RRF at 20", dataset=dataset, target_labels_used_in_scoring=False))
PY
done
