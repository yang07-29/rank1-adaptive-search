"""Search a local corpus using previously unseen text and a strict Qwen budget.

The retriever and classifier are run on demand. There is no qid argument,
cached query run, qrels loader or document-score fallback in this path.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"train_ext"))
from evaluate import digest, read_json
from fusion import BASIC, FITTED, reweight
from partial_rank import admission, check, combine, decode, expected_features, inputs, observe, posterior
from run_rank1 import load_source
from score_labels import prompt, scores


def bundle(reports):
    pair = reports/"11-pairwise"
    student = reports/"17-partial"
    check(digest(pair/"model.json") == read_json(pair/"manifest.json")["model"], "Rank model changed")
    check(digest(student/"student.json") == read_json(student/"training.json")["model_sha256"],
          "Student snapshot changed")
    weights = read_json(pair/"model.json")
    return (weights["full"]["weights"], weights["retrieval_only"]["full"]["weights"],
            decode(read_json(student/"student.json")))


class Classifier:
    def __init__(self, root, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cls, template = load_source(root/"upstream/rank1", "transformers")
        self.task = template("FiQA2018")
        path = root/"results/05-standard-label/merged"
        for name, sha in cfg["model_files"].items():
            check(digest(path/name) == sha, "Wrong model file: "+name)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, local_files_only=True).to("cpu").eval()
        self.limit = min(cfg["context"], self.model.config.max_position_embeddings)

    def __call__(self, text, selected):
        prompts = {d: prompt(self.cls, self.task, text, doc) for d, doc in selected.items()}
        ids = sorted(prompts, key=lambda d: len(prompts[d]))
        result = {}
        for i in range(0, len(ids), 2):
            keys = ids[i:i+2]
            values = scores(self.model, self.tok, [prompts[d] for d in keys], self.limit)
            result.update(zip(keys, values, strict=True))
        return result


def gate(reports):
    folder = reports/"23-fusion"
    path = folder/"model.json"
    check(digest(path) == read_json(folder/"archive/frozen.json")["model_sha256"], "Gate changed")
    return read_json(path)


def search(query, budget, index, corpus, classifier, models, *, fusion="original", fitted=None):
    query = " ".join(query.split())
    check(0 < len(query) <= 1000 and type(budget) is int and 0 <= budget <= 20, "Invalid query or budget")
    check(fusion in BASIC+FITTED and (fusion == "original" or budget == 10),
          "Experimental fusion requires budget 10")
    check(fusion not in FITTED or fitted is not None, "Provide a trained FiQA gate")
    weights, retrieval, nets = models
    start = perf_counter()
    positions, evidence = index.retrieve(query)
    ids = list(positions)
    x = inputs(positions, evidence)
    selected = admission(ids, x, retrieval, budget)
    split = perf_counter()
    raw = classifier(query, {d: corpus[d] for d in selected}) if selected else {}
    check(set(raw) == set(selected), "Missing or unpaid model output")
    visible = observe(ids, selected, raw.__getitem__)
    cut = perf_counter()
    dist = posterior(x, visible, nets).mean(0)
    disc, p = expected_features(ids, visible, dist)
    original = combine(ids, x, weights, (disc, p))
    final = reweight(fusion, weights, x, visible, fitted)
    order = original if fusion == "original" else combine(ids, x, final, (disc, p))
    result = []
    for d in order:
        i = ids.index(d)
        result.append(dict(docid=d, rrf=i+1, original=original.index(d)+1, positions=positions[d], evidence=evidence[d],
                           observed=raw.get(d), expected_score=float(p[i]), expected_discount=float(disc[i])))
    end = perf_counter()
    return dict(query=query, requested=budget, called=selected, results=result, fusion=fusion, weights=final,
                seconds=dict(retrieve_and_plan=split-start, classify=cut-split,
                             fuse=end-cut, request=end-start))


def load(root, budget):
    from live_index import LiveIndex

    reports = BASE/"reports"
    index = LiveIndex(root)
    cfg = read_json(reports/"06-fiqa-rrf-bf16/config.json")
    source = root/"data/fiqa/corpus.jsonl"
    check(digest(source) == cfg["corpus"], "Wrong corpus")
    corpus = {}
    with source.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            corpus[str(row["_id"])] = (row.get("title") or "")+" "+row["text"]
    return index, corpus, Classifier(root, cfg) if budget else None, bundle(reports)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=BASE.parent, type=Path)
    p.add_argument("--budget", type=int, default=10, choices=range(21))
    p.add_argument("--fusion", choices=BASIC+FITTED,
                   help="Default: anchor for ten calls, original otherwise. Trained gates: static/context.")
    p.add_argument("--query", action="append", help="Repeat to reuse loaded models; omit for interactive mode.")
    p.add_argument("--out", type=Path, help="Optional local JSONL with query text, IDs and numeric traces")
    args = p.parse_args()
    policy = args.fusion or ("anchor" if args.budget == 10 else "original")
    if policy != "original" and args.budget != 10:
        p.error("The fusion study covers exactly ten scores. Use --fusion original at other budgets.")
    fitted = gate(BASE/"reports") if policy in FITTED else None
    if args.out and not args.query:
        p.error("Saving query text is only available for explicit --query requests.")
    start = perf_counter()
    ctx = load(args.root.resolve(), args.budget)
    print(f"Ready in {perf_counter()-start:.2f} s. Enter an English question. Empty input quits.", flush=True)
    records = []
    pending = iter(args.query or [])
    while True:
        try:
            q = next(pending, "") if args.query else input("FiQA > ")
        except EOFError:
            break
        if not q.strip():
            break
        try:
            row = search(q, args.budget, *ctx, fusion=policy, fitted=fitted)
        except ValueError as exc:
            if args.query:
                raise
            print("Request rejected:", exc)
            continue
        if args.out:
            records.append(row)
        print(f"\n{q} | {policy} | Qwen {len(row['called'])}/20 | {row['seconds']['request']:.3f} s")
        for i, item in enumerate(row["results"][:5], 1):
            d = item["docid"]
            label = "Qwen" if item["observed"] is not None else "estimated"
            text = " ".join(ctx[1][d].split())[:165]
            print(f"{i}. [{d}] RRF {item['rrf']} | original {item['original']} | {label} {item['expected_score']:.3f} | {text}")
        print(flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="\n") as out:
            for row in records:
                out.write(json.dumps(row, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
