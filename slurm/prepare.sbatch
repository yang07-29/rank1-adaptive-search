#!/bin/bash
#SBATCH --job-name=r1-data
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/env/native/bin/python"
DATA="$PWD/data/training/train.json"
OUT="$PWD/results/04-data"
for variant in standard hard; do
  EXTRA=()
  if [[ "$variant" = hard ]]; then EXTRA+=(--hard-fraction 0.5); fi
  "$PY" -u repo/train_ext/prepare.py --source "$DATA" --exclude-queries data/scifact/queries.jsonl \
    --exclude-queries data/fiqa/queries.jsonl --model "$PWD/models/Qwen2.5-1.5B" \
    --train-size "${TRAIN_SIZE:-2048}" --dev-size "${DEV_SIZE:-256}" \
    --out-dir "$OUT/$variant" "${EXTRA[@]}"
done
"$PY" - <<'PY'
import json
from pathlib import Path
a,b=(json.loads((Path("results/04-data")/name/"manifest.json").read_text()) for name in ("standard","hard"))
assert a["splits"]["dev"] == b["splits"]["dev"]
assert a["splits"]["train"]["labels"] == b["splits"]["train"]["labels"]
assert all(a["data_sha256"][k]==b["data_sha256"][k] for k in ("reasoning_dev","label_dev"))
assert a["query_overlap"] == b["query_overlap"] == 0
print("Matched development data, class counts and disjoint query groups")
PY
