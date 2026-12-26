#!/bin/bash
#SBATCH --job-name=r1-train-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=42G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
# Verify actual tokenizer alignment, LoRA updates and tied embeddings before long training.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES="" HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
PY="$PWD/env/native/bin/python"
OUT=results/04-train-check
"$PY" -u - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "repo/train_ext")
from train_lora import TAGS, load_pairs
from prepare import file_hash, save_json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/Qwen2.5-1.5B", local_files_only=True)
tok.add_special_tokens({"additional_special_tokens": TAGS}, replace_additional_special_tokens=False)
out = Path("results/04-train-check/fixture")
out.mkdir(parents=True, exist_ok=True)
stats = {}
for variant in ("standard", "hard"):
    data = Path("results/04-data") / variant
    stats[variant] = {"source_manifest": file_hash(data / "manifest.json")}
    for split in ("train", "dev"):
        long, dropped = load_pairs(data, split, "reasoning", tok, 2500)
        short, discarded = load_pairs(data, split, "label", tok, 2500)
        assert dropped == discarded and [p for p, _ in long] == [p for p, _ in short]
        stats[variant][split] = {"valid": len(long), "dropped": dropped,
            "max_length": max(len(p) + len(t) for p, t in long)}
        if variant == "standard":
            for mode in ("label", "reasoning"):
                file = f"{mode}_{split}.jsonl"
                head = (data / file).read_bytes().splitlines(keepends=True)[:2]
                (out / file).write_bytes(b"".join(head))
save_json(out / "manifest.json", dict(corpus=stats, subset="first two standard examples per split"))
print(json.dumps(stats))
PY
for mode in label reasoning; do
  "$PY" -u repo/train_ext/train_lora.py --cpu --data-dir "$OUT/fixture" --mode "$mode" \
    --model "$PWD/models/Qwen2.5-1.5B" --out-dir "$OUT/$mode" --batch-size 1 \
    --steps 2 --accumulation 1 --max-length 2500 --rank 32 --seed 12345
done
