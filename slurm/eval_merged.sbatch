#!/bin/bash
#SBATCH --job-name=r1-eval-lora
#SBATCH --partition=A100
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# Submit from the experiment root, after the reference and the selected merges finish.
# sbatch repo/slurm/eval_merged.sbatch standard-label
# TOKENS=512 sbatch repo/slurm/eval_merged.sbatch standard-reasoning hard-reasoning
# sbatch repo/slurm/eval_merged.sbatch all
set -euo pipefail
cd "${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [[ "${CPU:-0}" == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export PYTHONDONTWRITEBYTECODE=1
"$PWD/env/native/bin/python" -u - "$@" <<'PY'
import fcntl
import math
import os
import re
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
repo = root / "repo"
results = root / "results"
sys.path.insert(0, str(repo / "scripts"))
from run_rank1 import UPSTREAM, atomic_json, digest, read_json, select, verify_rows

choices = ["standard-label", "standard-reasoning", "hard-reasoning"]
arms = sys.argv[1:] or ["standard-label"]
if arms == ["all"]:
    arms = choices
if not set(arms) <= set(choices) or len(set(arms)) != len(arms):
    raise SystemExit("Use all or any distinct subset of " + ", ".join(choices))
cpu = os.environ.get("CPU") == "1"
tokens = int(os.environ.get("TOKENS", 512 if cpu else 8192))
tag = os.environ.get("EVAL_TAG", "")
if not 1 <= tokens <= 8192 or not re.fullmatch(r"[A-Za-z0-9_-]{0,40}", tag):
    raise SystemExit("TOKENS must be within [1, 8192]. EVAL_TAG must be a short filename suffix.")

ref = results / ("01-cpu-matched" if cpu else "01-native-rank1")
run = root / "data/runs/SciFact_default_predictions.json"
data = root / "data/scifact"
qrels = data / "qrels/test.tsv"
pairs = select(read_json(run), 20, 10)
common = dict(upstream=UPSTREAM, dataset="SciFact", top_k=20, limit=10, batch_size=20,
              pair_count=200, query_count=10, source=digest(run), queries=digest(data / "queries.jsonl"),
              corpus=digest(data / "corpus.jsonl"))


def check_fields(obj, expected, source):
    for key, value in expected.items():
        if key not in obj or obj[key] != value:
            raise ValueError(f"{source}: incompatible {key}: {obj.get(key)!r}, expected {value!r}")


def verify(folder, expected):
    config = read_json(folder / "config.json")
    check_fields(config, {**common, **expected}, folder)
    rows = verify_rows(folder / "scores.jsonl", pairs)
    telemetry = read_json(folder / "telemetry.json")
    check_fields(telemetry, {"pairs": len(pairs), "tokens": sum(x["tokens"] for x in rows),
                             "scores_sha256": digest(folder / "scores.jsonl")}, folder)
    if not all(math.isfinite(x["seconds"]) and x["seconds"] >= 0 for x in rows):
        raise ValueError(f"Invalid timing in {folder}")
    return config, telemetry


base, base_stats = verify(ref, dict(backend="transformers", max_tokens=512 if cpu else 8192, shard_size=20))
if (base["gpu"] is None) != cpu:
    raise ValueError("Reference device does not match requested hardware")
report = read_json(ref / "eval/summary.json")
check_fields(report["sha256"], dict(run=common["source"], qrels=digest(qrels),
                                    scores=base_stats["scores_sha256"]), ref)
check_fields(report, dict(n_queries=10, top_k=20, limit=10, mode="rerank"), ref)
if "rerank@20" not in report["systems"] or base.get("policy") is not None:
    raise SystemExit("Expected an unmodified Top-20 reference evaluation")
context = base["context"]
print("Locked reference:", ref.name, base["model"], base["dtype"], base_stats["scores_sha256"])
if tokens != base["max_tokens"]:
    print("WARNING: shorter reasoning budget than reference; do not attribute the difference to training alone.")


def launch(script, *params):
    # A fresh process releases all CUDA state before the next arm.
    subprocess.run([sys.executable, "-u", str(repo / script), *map(str, params)], check=True)


def evaluate(arm):
    variant, mode = arm.split("-")
    label = mode == "label"
    train = results / f"05-{arm}"
    merged = train / "merged"
    meta = read_json(train / "metrics.json")
    manifest = results / "04-data" / variant / "manifest.json"
    check_fields(meta, dict(mode=mode, model="Qwen2.5-1.5B", merged=True, manifest_sha256=digest(manifest)), train)
    if not (merged / "tokenizer.json").is_file() or not any(merged.glob("*.safetensors")):
        raise FileNotFoundError(f"Incomplete merged checkpoint: {merged}")
    suffix = ("" if label else f"-t{tokens}") + ("-" + tag if tag else "")
    out = results / f"06-{'cpu' if cpu else 'native'}-{arm}{suffix}"
    cap = 1 if label else tokens
    expected = dict(backend="label-transformers" if label else "transformers",
                    max_tokens=cap, context=context)
    if not label:
        expected["shard_size"] = 20
    with (results / f".{out.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Evaluating", arm, "on the same 200 pairs, token limit", cap, "output", out.name)
        flags = ["--run", run, "--top-k", 20, "--limit", 10]
        scoring = [*flags, "--dataset", "SciFact", "--root", root, "--out-dir", out,
                   "--model", merged, "--batch-size", 20, "--context", context]
        if cpu:
            scoring.append("--cpu")
        if (out / "telemetry.json").exists():
            # Do not reuse a prior model if a merge was replaced under the same directory.
            saved = read_json(out / "config.json")
            files = {x.name: digest(x) for x in merged.iterdir() if x.suffix in {".json", ".txt", ".safetensors"}}
            check_fields(saved, {"model_files": files}, out)
        elif label:
            if out.exists() and any(out.iterdir()):
                raise RuntimeError("Partial label output found. Set a fresh EVAL_TAG; existing results are preserved.")
            launch("train_ext/score_labels.py", *scoring)
        else:
            launch("scripts/run_rank1.py", *scoring, "--backend", "transformers",
                   "--shard-size", 20, "--max-tokens", cap)
        config, stats = verify(out, expected)
        launch("scripts/evaluate.py", *flags, "--qrels", qrels, "--scores", out / "scores.jsonl",
               "--out-dir", out / "eval")
        launch("scripts/compare_runs.py", "--reference", ref / "eval", "--reference-name", "rerank@20",
               "--experiment", out / "eval", "--experiment-name", "rerank@20", "--out-dir", out / "vs-rank1")
        audit = dict(arm=arm, reference=ref.name, reference_model=base["model"],
                     training_metrics_sha256=digest(train / "metrics.json"), reference_top_k=20,
                     query_prefix=10, same_ordered_pairs=True, reference_max_tokens=base["max_tokens"],
                     max_tokens=cap, lowered_reasoning_cap=not label and cap != base["max_tokens"],
                     dtype=config["dtype"], reference_dtype=base["dtype"],
                     capped_pairs=stats["capped"], repaired_pairs=stats["retries"],
                     tokens=stats["tokens"], generation_seconds=stats["generation_seconds"],
                     scope="Prefix smoke test. Batch shares do not measure online latency.")
        atomic_json(out / "protocol.json", audit)
        print("Complete:", out.name, audit)


failed = []
for arm in arms:
    try:
        evaluate(arm)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        failed.append(arm)
        print(f"FAILED {arm}: {exc}", file=sys.stderr, flush=True)
if failed:
    raise SystemExit("Incomplete evaluation: " + ", ".join(failed))
PY
