"""Compare two batch layouts on the same frozen label model and the same FiQA inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(BASE / "train_ext"))
from run_rank1 import atomic_json, digest, load_source, load_texts, read_json, select
from score_labels import prompt
from train_lora import collate, encode, label_ids


def selected(run, count):
    """Sample by ID, retain the original run order in the baseline."""
    if not 0 < count <= len(run):
        raise ValueError("Invalid sample size")
    ids = sorted(run, key=lambda q: hashlib.sha256(("batch-42:" + q).encode()).digest())
    keep = set(ids[:count])
    return select({q: v for q, v in run.items() if q in keep}, 20)


def schedule(lengths, size, window):
    """Sort within each fixed-size pool, not across the entire corpus."""
    if size < 1 or window < 0 or window % size or not lengths or min(lengths) < 1:
        raise ValueError("Invalid batch size, window, or input lengths")
    order = list(range(len(lengths)))
    if window:
        for i in range(0, len(order), window):
            order[i:i+window] = sorted(order[i:i+window], key=lengths.__getitem__)
    return [order[i:i+size] for i in range(0, len(order), size)]


def restore(n, groups, values):
    result = [None] * n
    for batch, outputs in zip(groups, values, strict=True):
        for i, score in zip(batch, outputs, strict=True):
            if not 0 <= i < n or result[i] is not None or not 0 <= score <= 1:
                raise ValueError("Incorrect batch mapping or score")
            result[i] = score
    if None in result:
        raise ValueError("Missing scores")
    return result


def padded_slots(lengths, groups):
    return sum(len(row)*max(lengths[i] for i in row) for row in groups)


def run(root, out, count, size, window, repeats):
    import torch
    import transformers
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A GPU with BF16 support is required")
    if repeats < 2 or repeats % 2 or window <= size:
        raise ValueError("Choose an even repeat count and a pool larger than a batch")
    artifacts = root / "results"
    path = artifacts / "05-standard-label/merged"
    data = root / "data/fiqa"
    run_path = artifacts / "02-fiqa-hybrid/rrf.json"
    cfg = read_json(BASE / "reports/06-fiqa-rrf-bf16/config.json")
    for file, key in [(run_path, "source"), (data/"queries.jsonl", "queries"), (data/"corpus.jsonl", "corpus")]:
        if digest(file) != cfg[key]:
            raise ValueError("Input snapshot mismatch: "+key)
    for name, sha in cfg["model_files"].items():
        if digest(path / name) != sha:
            raise ValueError("Frozen model mismatch")
    pairs = selected(read_json(run_path), count)
    queries = load_texts(data / "queries.jsonl", {q for q, _ in pairs})
    docs = load_texts(data / "corpus.jsonl", {d for _, d in pairs}, True)
    cls, template = load_source(root / "upstream/rank1", "transformers")
    task = template("FiQA2018")
    tok = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    choices = label_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True).to("cuda:0").eval()
    t0 = time.perf_counter()
    examples = [(encode(tok, prompt(cls, task, queries[q], docs[d])), [tok.eos_token_id]) for q, d in pairs]
    encoding_seconds = time.perf_counter()-t0
    lengths = [len(x) for x, _ in examples]
    if max(lengths) >= min(model.config.max_position_embeddings, cfg["context"]):
        raise ValueError("Refusing to truncate prompts")
    arms = {"original": 0, "bucketed": window}

    def infer(batch):
        inputs, _ = collate([examples[i] for i in batch], pad, model.device)
        logits = model(**inputs, use_cache=False).logits[:, -1, choices].float()
        return logits.softmax(dim=-1)[:, 1].tolist()

    summary = dict(queries=count, pairs=len(pairs), batch=size, window=window, repeats=repeats,
                   gpu=torch.cuda.get_device_name(), dtype="bfloat16", torch=str(torch.__version__),
                   transformers=transformers.__version__, useful_tokens=sum(lengths),
                   encoding_seconds=encoding_seconds, config_sha256=digest(BASE/"reports/06-fiqa-rrf-bf16/config.json"),
                   sample="SHA256(batch-42:qid), then original order", calls=[], arms={})
    with torch.inference_mode():
        for name, pool in arms.items():
            batches = schedule(lengths, size, pool)
            for batch in (batches[0], batches[-1]):
                infer(batch)
            summary["arms"][name] = {"padded_slots": padded_slots(lengths, batches), "seconds": [],
                                      "peak_allocated_bytes": [], "max_repeat_drift": 0.0}
        torch.cuda.synchronize()
        scores = {}
        for rep in range(repeats):
            for name in (list(arms) if rep % 2 == 0 else list(arms)[::-1]):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                batches = schedule(lengths, size, arms[name])
                current = restore(len(pairs), batches, map(infer, batches))
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                row = summary["arms"][name]
                row["seconds"].append(elapsed)
                row["peak_allocated_bytes"].append(torch.cuda.max_memory_allocated())
                ref = scores.setdefault(name, current)
                row["max_repeat_drift"] = max(row["max_repeat_drift"], max(
                    abs(a-b) for a, b in zip(ref, current, strict=True)))
                summary["calls"].append(name)
                print(rep, name, round(elapsed, 3), flush=True)
    for row in summary["arms"].values():
        row["median_seconds"] = statistics.median(row["seconds"])
    out.mkdir(parents=True, exist_ok=True)
    with (out/"pairs.jsonl").open("w", encoding="utf8", newline="\n") as fp:
        for i, (q, d) in enumerate(pairs):
            fp.write(json.dumps(dict(qid=q, docid=d, length=lengths[i],
                                     **{k: s[i] for k, s in scores.items()}), allow_nan=False)+"\n")
    summary["pairs_sha256"] = digest(out/"pairs.jsonl")
    atomic_json(out/"timing.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--window", type=int, default=160)
    p.add_argument("--repeats", type=int, default=4)
    a = p.parse_args()
    run(a.root.resolve(), a.out, a.count, a.batch, a.window, a.repeats)
