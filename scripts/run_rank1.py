"""Score a pinned Rank1 candidate run offline, with independently checkable shards."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import sys
import time
from pathlib import Path

from evaluate import digest, read_json

UPSTREAM = "30585c2f3166b3df03e3b8f2d496d6dc5db68a9b"
CHECKS = {
    "rank1.py": "7fd2b172ab11a231dd59c449a8fe81ef4505f0b81940379718956b785433203d",
    "prompts.py": "015ef3810ce93f4a62f9bb27cbaee62213e8dde096484577d923e0a085475258",
}


def load_source(path, backend):
    for filename, sha in CHECKS.items():
        if hashlib.sha256((path / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha:
            raise RuntimeError(f"Check out orionw/rank1@{UPSTREAM}: {filename} differs.")
    sys.path.insert(0, str(path.resolve()))
    from prompts import get_prompt
    if backend == "vllm":
        from rank1 import rank1
    else:
        from hf_backend import rank1_with_transformers
        rank1 = rank1_with_transformers(path / "rank1.py")
    return rank1, get_prompt


def load_texts(filename, need, passage=False):
    result = {}
    with filename.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = str(row["_id"])
            if key in need:
                if key in result:
                    raise ValueError(f"Duplicate {key} in {filename}")
                prefix = (row.get("title") or "") + " " if passage else ""
                result[key] = prefix + row["text"]
    if need - result.keys():
        raise KeyError(f"Missing {len(need - result.keys())} texts in {filename}")
    return result


def select(run, k, limit=None, policy=None):
    if k < 1 or (limit is not None and not 1 <= limit <= len(run)):
        raise ValueError("Invalid depth or query count")
    rows = []
    for q in list(run)[:limit]:
        scores = run[q]
        depth = policy[q] if policy is not None else k
        if type(depth) is not int or not 0 <= depth <= k or len(scores) < depth:
            raise ValueError(f"Bad depth for query {q}")
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError(f"Nonfinite score for {q}")
        rows.extend((q, d) for d in sorted(scores, key=scores.get, reverse=True)[:depth])
    if not rows:
        raise ValueError("No document pairs selected")
    return rows


class TokenMeter:
    """Measure both generation passes without changing the upstream score."""
    def __init__(self, model, true_id, false_id):
        self.inner, self.ids = model, (true_id, false_id)
        self.reset()

    def reset(self):
        self.tokens, self.retry, self.truncated = [], [], []
        self.missing = []

    def generate(self, prompts, params):
        result = self.inner.generate(prompts, params)
        if len(result) != len(prompts):
            raise ValueError("Generation length mismatch")
        if not self.tokens:
            for i, r in enumerate(result):
                o = r.outputs[0]
                self.tokens.append(len(o.token_ids))
                self.truncated.append(getattr(o, "finish_reason", "") == "length")
                logits = (o.logprobs or [{}])[-1] or {}
                if any(t not in logits for t in self.ids):
                    self.missing.append(i)
                self.retry.append(False)
        else:
            if len(self.missing) != len(result):
                raise ValueError("Repair records do not match the initial batch")
            for i, r in zip(self.missing, result):
                self.tokens[i] += len(r.outputs[0].token_ids)
                self.retry[i] = True
        return result


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def verify_rows(path, pairs):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if [(r['qid'], r['docid']) for r in rows] != pairs:
        raise ValueError(f"Unexpected pair sequence in {path}")
    if any(not 0 <= row['score'] <= 1 or row['tokens'] < 1 for row in rows):
        raise ValueError(f"Invalid score or token count in {path}")
    return rows


def reuse_pilot(source, out, config, pairs):
    """Reuse completed batches only when every inference setting is unchanged."""
    old = read_json(source / "config.json")
    ignore = {"limit", "query_count", "pair_count"}
    invariant = lambda c: {k: v for k, v in c.items() if k not in ignore}
    if invariant(old) != invariant(config):
        raise ValueError("Pilot and destination differ in model, inputs or decoding settings")
    size, n = old["shard_size"], old["pair_count"]
    if not 0 < n < len(pairs) or n % size:
        raise ValueError("Require a shorter pilot with complete shards")
    scores = source / "scores.jsonl"
    stats = read_json(source / "telemetry.json")
    if stats["pairs"] != n or digest(scores) != stats["scores_sha256"]:
        raise ValueError("Pilot is incomplete or its score cache has changed")
    rows = verify_rows(scores, pairs[:n])
    for i in range(0, n, size):
        path = out / "shards" / f"{i:07d}.jsonl"
        if path.exists():
            if verify_rows(path, pairs[i:i+size]) != rows[i:i+size]:
                raise ValueError("Existing shard disagrees with pilot")
            continue
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            for row in rows[i:i+size]:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        temp.replace(path)
    atomic_json(out / "provenance.json", {"prefix_pairs": n, "source_scores": digest(scores),
                                           "source_config": digest(source / "config.json")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", choices=["SciFact", "FiQA2018"], default="SciFact")
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--cpu", action="store_true", help="Explicit CPU diagnostic with the Transformers backend")
    p.add_argument("--model", default="rank1-1.5b")
    p.add_argument("--run", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--context", type=int, default=16000)
    p.add_argument("--batch-size", type=int, default=32, help="Transformers microbatch")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--reuse-pilot", type=Path, help="Completed, strictly matching prefix evaluation")
    args = p.parse_args()
    if args.cpu:
        if args.backend != "transformers":
            p.error("--cpu requires --backend transformers")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if min(args.shard_size, args.batch_size, args.max_tokens) < 1 or args.context <= args.max_tokens:
        p.error("Check batch size, shard size and context length")
    root, out = args.root.resolve(), args.out_dir
    data = root / "data" / {"SciFact": "scifact", "FiQA2018": "fiqa"}[args.dataset]
    run = args.run or root / "data/runs" / (args.dataset + "_default_predictions.json")
    model_path = root / "models" / args.model
    pairs = select(read_json(run), args.top_k, args.limit, read_json(args.policy) if args.policy else None)
    queries = load_texts(data / "queries.jsonl", {q for q, _ in pairs})
    docs = load_texts(data / "corpus.jsonl", {d for _, d in pairs}, True)
    config = dict(upstream=UPSTREAM, dataset=args.dataset, source=digest(run),
                  corpus=digest(data / "corpus.jsonl"), queries=digest(data / "queries.jsonl"),
                  policy=digest(args.policy) if args.policy else None, model=model_path.name,
                  backend=args.backend, pair_count=len(pairs), query_count=len(queries),
                  top_k=args.top_k, limit=args.limit, max_tokens=args.max_tokens,
                  context=args.context, shard_size=args.shard_size, dtype="float32" if args.cpu else "float16",
                  batch_size=args.batch_size if args.backend == "transformers" else None)
    print(json.dumps(config), flush=True)
    if args.plan_only:
        return
    if not model_path.is_dir() or not list(model_path.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing model weights at {model_path}")
    config["model_files"] = {p.name: digest(p) for p in sorted(model_path.iterdir())
                             if p.suffix in {".json", ".safetensors", ".txt"}}
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      RANK1_HF_BATCH=str(args.batch_size))
    import torch
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("A CUDA worker is required")
    config["gpu"] = None if args.cpu else torch.cuda.get_device_name()
    packages = ["torch", "transformers"] + (["vllm", "mteb"] if args.backend == "vllm" else [])
    config["versions"] = {pkg: metadata.version(pkg) for pkg in packages}
    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / "config.json"
    if manifest.exists() and read_json(manifest) != config:
        raise RuntimeError("Config changed. Use a new output directory.")
    atomic_json(manifest, config)
    if args.reuse_pilot:
        reuse_pilot(args.reuse_pilot, out, config, pairs)
    model = None
    stats = dict(pairs=0, tokens=0, retries=0, capped=0, generation_seconds=0.0)
    for i in range(0, len(pairs), args.shard_size):
        batch = pairs[i:i+args.shard_size]
        path = shard_dir / f"{i:07d}.jsonl"
        if not path.exists():
            if model is None:
                cls, get_prompt = load_source(root / "upstream/rank1", args.backend)
                model = cls(model_name_or_path=str(model_path), num_gpus=1,
                            dataset_prompt=get_prompt(args.dataset), max_output_tokens=args.max_tokens,
                            context_size=args.context, fp_options="float16")
                model.model = TokenMeter(model.model, model.true_token, model.false_token)
            meter = model.model
            meter.reset()
            inputs = [(queries[q], docs[d], None) for q, d in batch]
            if not args.cpu:
                torch.cuda.synchronize()
            started = time.perf_counter()
            scores = model.predict(inputs)
            if not args.cpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for j, (q, d) in enumerate(batch):
                    row = dict(qid=q, docid=d, score=float(scores[j]), tokens=meter.tokens[j],
                               repaired=meter.retry[j], capped=meter.truncated[j], seconds=elapsed/len(batch))
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            verify_rows(tmp, batch)
            tmp.replace(path)
        rows = verify_rows(path, batch)
        stats["pairs"] += len(rows)
        stats["tokens"] += sum(r["tokens"] for r in rows)
        stats["retries"] += sum(r['repaired'] for r in rows)
        stats["capped"] += sum(r['capped'] for r in rows)
        stats["generation_seconds"] += sum(r["seconds"] for r in rows)
        atomic_json(out / "progress.json", {**stats, "expected": len(pairs)})
        print("PROGRESS", stats, flush=True)
    tmp = out / "scores.tmp"
    with tmp.open("wb") as f:
        for i in range(0, len(pairs), args.shard_size):
            f.write((shard_dir / f"{i:07d}.jsonl").read_bytes())
    tmp.replace(out / "scores.jsonl")
    atomic_json(out / "telemetry.json", {**stats, "scores_sha256": digest(out / "scores.jsonl")})


if __name__ == "__main__":
    main()
