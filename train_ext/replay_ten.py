"""Score only the ten permitted documents per query, from raw text and model weights.

No archived probabilities or judgments are read. An interrupted shard may resume
from its last complete batch. A separate merge verifies all 6,480 scored pairs.
"""
import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("TEN_REPO", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(BASE/"scripts"), str(BASE/"train_ext")]
from evaluate import digest, read_json
from run_rank1 import atomic_json, load_source, load_texts
from score_labels import prompt
from train_lora import collate, encode, label_ids


def check(ok, message):
    if not ok:
        raise ValueError(message)


def plan(reports):
    file = reports/"17-partial/plan.json"
    cfg = reports/"06-fiqa-rrf-bf16/config.json"
    frozen = read_json(file.parent/"frozen.json")
    manifest = read_json(reports/"11-pairwise/manifest.json")["fiqa"]
    check(digest(file) == frozen["plan_sha256"] and digest(cfg) == manifest["config"], "Input mismatch")
    original = read_json(file)
    check(len(original) == 648 and all(len(row["head"]) == len(set(row["head"])) == 20
          and sorted(row["head"]) == sorted(row["rrf"]) for row in original.values()), "Invalid plan")
    return ({q: original[q]["head"][:10] for q in sorted(original)}, read_json(cfg),
            dict(plan_sha256=digest(file), config_sha256=digest(cfg), script_sha256=digest(Path(__file__))))


def partition(calls, shard, parts):
    check(0 <= shard < parts <= len(calls), "Shard outside partition")
    return {q: calls[q] for q in sorted(calls)[shard::parts]}


def batches(lengths, size):
    check(size > 0 and all(k > 0 for k in lengths.values()), "Bad batch")
    order = sorted(lengths, key=lambda p: (lengths[p], p))
    return [order[i:i+size] for i in range(0, len(order), size)]


def check_scores(calls, scores):
    check(calls.keys() == scores.keys(), "Coverage mismatch")
    for q, docs in calls.items():
        check(len(docs) == 10 and list(scores[q]) == docs and all(
            type(v) is float and 0 <= v <= 1 for v in scores[q].values()), "Wrong score list for "+q)


def run_shard(root, folder, shard, parts, batch, device):
    import resource
    import torch
    import transformers

    calls, cfg, fingerprints = plan(BASE/"reports")
    tasks = partition(calls, shard, parts)
    data, model_path = root/"data/fiqa", root/"results"/cfg["model"]
    queries, corpus = data/"queries.jsonl", data/"corpus.jsonl"
    for file, sha in [(queries, cfg["queries"]), (corpus, cfg["corpus"])] + [
            (model_path/name, value) for name, value in cfg["model_files"].items()]:
        check(digest(file) == sha, "Input changed: "+file.name)
    cls, template = load_source(root/"upstream/rank1", "transformers")
    task = template("FiQA2018")
    tok = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    choices = label_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, local_files_only=True).to(device).eval()
    qt = load_texts(queries, set(tasks))
    dt = load_texts(corpus, {d for ds in tasks.values() for d in ds}, True)
    tokens = {(q,d): encode(tok, prompt(cls, task, qt[q], dt[d])) for q, ds in tasks.items() for d in ds}
    lengths = {p: len(ids) for p, ids in tokens.items()}
    check(max(lengths.values()) < min(cfg["context"], model.config.max_position_embeddings),
          "Overlength prompt; truncation disabled")
    schedule = batches(lengths, batch)
    meta = dict(**fingerprints, shard=shard, parts=parts, batch=batch, device=device, dtype=str(dtype),
                hardware=os.uname().machine if device == "cpu" else torch.cuda.get_device_name(),
                threads=torch.get_num_threads(), torch=str(torch.__version__), transformers=transformers.__version__,
                task_sha256=hashlib.sha256(task.encode()).hexdigest(), answer_ids=choices,
                upstream=cfg["upstream"], corpus_sha256=cfg["corpus"], queries_sha256=cfg["queries"],
                model=cfg["model"], max_tokens=max(lengths.values()), pairs=len(tokens), queries=len(tasks),
                useful_tokens=sum(lengths.values()), padded_slots=sum(
                    len(b)*max(lengths[p] for p in b) for b in schedule), batches=len(schedule))
    config = folder/"config.json"
    if config.exists():
        check(read_json(config) == meta, "Incompatible resume")
    else:
        atomic_json(config, meta)
    values, seconds = {}, []
    print("shard", shard, "batches", len(schedule), "max", meta["max_tokens"], flush=True)
    with torch.inference_mode():
        for index, keys in enumerate(schedule):
            path = folder/f"batch-{index:05d}.json"
            if path.exists():
                row = read_json(path)
            else:
                start = time.perf_counter()
                inputs, _ = collate([(tokens[p], [tok.eos_token_id]) for p in keys], pad, device)
                check(inputs["logits_to_keep"] == 1, "Last token required")
                logits = model(**inputs, use_cache=False).logits[:, -1, choices].float()
                scores = logits.softmax(dim=-1)[:, 1].tolist()
                elapsed = time.perf_counter() - start
                row = dict(ids=[list(p) for p in keys], scores=scores, seconds=elapsed)
                atomic_json(path, row)
            check(row["ids"] == [list(p) for p in keys] and row["seconds"] > 0 and all(
                type(v) is float and 0 <= v <= 1 for v in row["scores"]), "Corrupt batch")
            values.update(zip(keys, row["scores"], strict=True))
            seconds.append(row["seconds"])
            if index % 50 == 0:
                print(index+1, "batches", len(values), "pairs", round(sum(seconds), 1), "s", flush=True)
    scores = {q: {d: values[q,d] for d in ds} for q, ds in tasks.items()}
    check_scores(tasks, scores)
    atomic_json(folder/"scores.json", scores)
    meta.update(seconds=math.fsum(seconds), scores_sha256=digest(folder/"scores.json"),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic_json(folder/"meta.json", meta)
    print("done", shard, len(values), meta["seconds"], flush=True)


def merge(out, parts):
    calls, _, fingerprints = plan(BASE/"reports")
    all_scores, shards = {}, []
    for i in range(parts):
        folder = out/"parts"/str(i)
        meta = read_json(folder/"meta.json")
        scores = read_json(folder/"scores.json")
        check_scores(partition(calls, i, parts), scores)
        check(meta["scores_sha256"] == digest(folder/"scores.json") and
              all(meta[k] == v for k,v in fingerprints.items()) and meta["shard"] == i and meta["parts"] == parts
              and meta["queries"] == len(scores) and meta["pairs"] == 10*len(scores)
              and not all_scores.keys() & scores.keys(), "Shard mismatch")
        if shards:
            check(all(meta[k] == shards[0][k] for k in ("dtype", "batch", "device", "task_sha256",
                "answer_ids", "threads", "torch", "transformers")), "Incompatible shards")
        all_scores.update(scores)
        shards.append(meta)
    check_scores(calls, all_scores)
    atomic_json(out/"scores.json", {q: all_scores[q] for q in calls})
    totals = {k: sum(m[k] for m in shards) for k in ("queries","pairs","batches","useful_tokens","padded_slots","seconds")}
    result = dict(**fingerprints, **totals, shards=shards, scores_sha256=digest(out/"scores.json"),
        schedule="sorted qid round robin; ascending token length within shard",
        timing="Sum of per-batch seconds across shards, including first batch, padding, forward and extraction. "
               "Excludes loading, tokenization, job queue and file I/O. Not wall time.",
        logits_to_keep=1, warmup_pairs=0, truncated_pairs=0)
    atomic_json(out/"meta.json", result)
    print(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("results/21-ten-forward"))
    p.add_argument("--parts", type=int, default=6)
    p.add_argument("--shard", type=int)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = p.parse_args()
    if args.merge == (args.shard is not None):
        p.error("Specify exactly one of --shard and --merge")
    if args.merge:
        merge(args.out, args.parts)
    else:
        import fcntl
        check(0 <= args.shard < args.parts <= 648, "Invalid partition")
        folder = args.out/"parts"/str(args.shard)
        folder.mkdir(exist_ok=True, parents=True)
        with (folder/"run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_shard(args.root, folder, args.shard, args.parts, args.batch, args.device)


if __name__ == "__main__":
    main()
