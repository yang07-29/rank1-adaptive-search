"""Score label-only merged Qwen models locally, without generating reasoning tokens."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__:
    from .train_lora import collate, encode, label_ids
else:
    from train_lora import collate, encode, label_ids


def prompt(cls, task, query, passage):
    raw = cls.return_prompt(None, query, passage, task)
    if not raw.endswith("\n<think>"):
        raise ValueError("Unexpected upstream prompt boundary")
    return raw.removesuffix("<think>")


def scores(model, tok, prompts, max_length):
    """Conditional P(true | prediction is true or false). All prompts are scored intact."""
    import torch
    choices = label_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples = [(encode(tok, text), [tok.eos_token_id]) for text in prompts]
    if any(not p or len(p) >= max_length for p, _ in examples):
        raise ValueError("Invalid prompt length. Review the candidate text or increase --max-length.")
    # collate drops the sole dummy target and returns the last input position.
    inputs, _ = collate(examples, pad, model.device)
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits[:, -1, choices].float()
        pred = logits.softmax(dim=-1)[:, 1]
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Non-finite label scores")
        return pred.tolist()


def cached_pairs(folder, config, desired):
    """Select by query and document IDs only after validating model, text and inference settings."""
    import hashlib
    import math
    previous = json.loads((folder / "config.json").read_text())
    variable = {"source", "pair_count", "query_count", "top_k", "limit"}
    if {k: v for k, v in previous.items() if k not in variable} != {
            k: v for k, v in config.items() if k not in variable}:
        raise ValueError("Cached inference settings or model differ")
    payload = (folder / "scores.jsonl").read_bytes()
    telemetry = json.loads((folder / "telemetry.json").read_text())
    fingerprint = hashlib.sha256(payload).hexdigest()
    if fingerprint != telemetry["scores_sha256"]:
        raise ValueError("Corrupt score cache")
    rows = {}
    for line in payload.splitlines():
        row = json.loads(line)
        key = row["qid"], row["docid"]
        if (key in rows or not 0 <= row["score"] <= 1 or row["tokens"] != 1 or
                not math.isfinite(row["seconds"]) or row["seconds"] < 0):
            raise ValueError("Invalid or duplicate cached decision")
        rows[key] = row
    if not len(rows) == telemetry["pairs"] == previous["pair_count"]:
        raise ValueError("Incomplete cache")
    return {key: rows[key] for key in desired if key in rows}, fingerprint


def main():
    started = time.perf_counter()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_rank1 import UPSTREAM, atomic_json, digest, load_source, load_texts, read_json, select, verify_rows

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "root", "out-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--run", type=Path)
    p.add_argument("--dataset", choices=["SciFact", "FiQA2018"], default="SciFact")
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", "--context", type=int, default=16000)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--reuse", type=Path, help="Reuse matching decisions from another candidate source")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_length < 2 or args.top_k < 1:
        p.error("Invalid batch size, candidate depth or maximum length")
    if not args.model.is_absolute():
        p.error("--model must be the absolute path to the merged label model")
    root, out = args.root.resolve(), args.out_dir
    data = root / "data" / {"SciFact": "scifact", "FiQA2018": "fiqa"}[args.dataset]
    run = args.run or root / "data/runs" / (args.dataset + "_default_predictions.json")
    pairs = select(read_json(run), args.top_k, args.limit)
    queries = load_texts(data / "queries.jsonl", {q for q, _ in pairs})
    docs = load_texts(data / "corpus.jsonl", {d for _, d in pairs}, True)
    config = dict(upstream=UPSTREAM, dataset=args.dataset, source=digest(run),
                  corpus=digest(data / "corpus.jsonl"), queries=digest(data / "queries.jsonl"),
                  model=args.model.parent.name + "/" + args.model.name, backend="label-transformers",
                  pair_count=len(pairs), query_count=len(queries), top_k=args.top_k, limit=args.limit,
                  max_tokens=1, context=args.max_length, batch_size=args.batch_size)
    print(json.dumps(config), flush=True)
    if args.plan_only:
        return
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    if not args.model.is_dir() or not list(args.model.glob("*.safetensors")):
        raise FileNotFoundError("Missing merged model weights")
    if (args.model / "adapter_config.json").exists():
        raise ValueError("Pass the merged model, not the adapter")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0")
    import torch
    import transformers
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("A BF16 GPU is required unless --cpu is selected")
    cls, get_prompt = load_source(root / "upstream/rank1", "transformers")
    task = get_prompt(args.dataset)
    if not task:
        raise ValueError("No upstream task prompt")
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    dtype = torch.float32 if args.cpu else torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, local_files_only=True)
    model.to("cpu" if args.cpu else "cuda:0")
    config.update(dtype=str(dtype), versions={"torch": torch.__version__, "transformers": transformers.__version__},
                  gpu=None if args.cpu else torch.cuda.get_device_name(),
                  model_files={f.name: digest(f) for f in sorted(args.model.iterdir())
                               if f.suffix in (".safetensors", ".json", ".txt")})
    out.mkdir(parents=True, exist_ok=True)
    decisions = {}
    if args.reuse:
        decisions, fingerprint = cached_pairs(args.reuse, config, pairs)
        atomic_json(out / "provenance.json", dict(source_scores=fingerprint,
            source_config=digest(args.reuse / "config.json"), reused=len(decisions),
            new_pairs=len(pairs)-len(decisions), key=["qid", "docid"]))
    missing = [pair for pair in pairs if pair not in decisions]
    reused_seconds = sum(row["seconds"] for row in decisions.values())
    atomic_json(out / "config.json", config)
    temp = out / "scores.tmp"
    elapsed = 0.
    context = min(args.max_length, model.config.max_position_embeddings)
    with temp.open("x", encoding="utf-8") as f:
        for i in range(0, len(missing), args.batch_size):
            batch = missing[i:i + args.batch_size]
            if not args.cpu:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            inputs = [prompt(cls, task, queries[q], docs[d]) for q, d in batch]
            values = scores(model, tok, inputs, context)
            if not args.cpu:
                torch.cuda.synchronize()
            duration = time.perf_counter() - t0
            elapsed += duration
            for (q, d), value in zip(batch, values, strict=True):
                item = dict(qid=q, docid=d, score=value, tokens=1, seconds=duration / len(batch),
                            repaired=False, capped=False)
                decisions[q, d] = item
            if i % (100 * args.batch_size) == 0:
                print(f"Scored {i + len(batch)} / {len(missing)} new pairs", flush=True)
        for key in pairs:
            print(json.dumps(decisions[key], allow_nan=False), file=f)
    verify_rows(temp, pairs)
    temp.replace(out / "scores.jsonl")
    stats = dict(pairs=len(pairs), tokens=len(pairs), retries=0, capped=0, generation_seconds=elapsed+reused_seconds,
                 new_scoring_seconds=elapsed, reused_batch_shares_seconds=reused_seconds,
                 scores_sha256=digest(out / "scores.jsonl"), total_seconds=time.perf_counter() - started)
    atomic_json(out / "telemetry.json", stats)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
