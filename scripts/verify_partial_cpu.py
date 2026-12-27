"""Replay the CPU forward passes without substituting any old A100 probabilities."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from eval_partial import judgments
from evaluate import digest, metrics, read_json
from partial_rank import admission, check, inputs
from run_partial import one, resources


def replay(root):
    cpu = root/"16-partial-cpu"
    meta = read_json(cpu/"summary.json")
    check(digest(cpu/"rows.json") == meta["rows_sha256"], "Wrong CPU trace")
    data = json.loads((cpu/"rows.json").read_text(encoding="utf8"))
    positions, raw, w, retr, _, nets = resources(root, root/"17-partial")
    unique = {}
    for row in data:
        mode, q = row["mode"], row["qid"]
        ids = list(positions[q])
        x = inputs(positions[q], raw[q])
        head = admission(ids, x, retr, 20)
        obs = {p["docid"]: p["score"] for p in row["pairs"]}
        check(len(obs) == len(row["pairs"]) == row["scored_pairs"], "Duplicate CPU pairs")
        check(mode in ("head","prefix","whole","full") and (q, mode) not in unique, "Unexpected mode")
        if mode in ("head", "prefix"):
            check(list(obs) == (head[:10] if mode == "head" else ids[:10]), "Unexpected admission")
        else:
            check(set(obs) == set(ids) or (mode == "whole" and not obs), "Not an all-or-none request")
        order = one(ids, x, list(obs), obs.__getitem__, nets, w)[0] if obs else head
        unique[q, mode] = order
    queries = sorted({q for q, _ in unique})
    check(len(queries) == 12 and len(unique) == 48, "Incomplete run")
    rels = judgments(positions, read_json(root/"10-fiqa-transfer/positive_ranks.json"))
    result = {}
    for mode in ("full", "head", "prefix", "whole"):
        part = [r for r in data if r["mode"] == mode]
        calls = sum(r["scored_pairs"] for r in part)
        check(calls == (240 if mode == "full" else 120), "Wrong total")
        result[mode] = {"pairs": calls,
                        "ndcg@10": fmean(metrics(unique[q,mode], rels[q])["ndcg@10"] for q in queries),
                        "changed_first_vs_cpu_full": sum(unique[q,mode][0]!=unique[q,"full"][0] for q in queries),
                        "first_ids": [unique[q,mode][0] for q in queries]}
    return {"queries": queries, "results": result, "rows_sha256": meta["rows_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(replay(args.reports), indent=2)+"\n"
    if args.out:
        args.out.write_text(result, encoding="utf8", newline="\n")
    print(result)
