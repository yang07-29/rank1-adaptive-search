"""Freeze a pre-Qwen query budget on SciFact, then replay it on archived FiQA rankings."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from evaluate import digest, paired_bootstrap, read_json
from pairwise_rank import K, discount
from replay_transfer import reconstruct, require

BUDGETS = (0, 25, 50, 75, 100)
FEATURES = ("disagreement", "head_bm25", "head_bge", "rrf_gap", "both_top5", "both_top20")
L2 = 0.2
SEED, SAMPLES = 42, 5000


def signals(docs):
    """The input order is the hybrid order. Zero is absent from that top-100 list."""
    pairs = list(docs.values())
    require(len(pairs) == K and all(len(p) == 2 and
            all(type(r) is int and 0 <= r <= 100 for r in p) and any(p) for p in pairs),
            "Expected twenty rank pairs")
    rrf = [sum(1 / (60+r) for r in p if r) for p in pairs]
    require(rrf == sorted(rrf, reverse=True), "Expected descending RRF order")
    both = [bool(a and b) for a, b in pairs]
    return [fmean(abs(discount(a)-discount(b)) for a, b in pairs[:5]),
            *map(discount, pairs[0]), rrf[0]-rrf[1], fmean(both[:5]), fmean(both)]


def endpoints(record):
    """Both systems use the same 20 candidates. Source observations are out-of-fold."""
    return tuple(record[2][s]["ndcg@10"] for s in ("retrieval_only", "learned@20"))


def fit(positions, source):
    require(source.keys() == positions.keys(), "Source queries differ")
    ids = sorted(source)
    x = np.array([signals(positions[q]) for q in ids])
    y = np.array([high-low for low, high in (endpoints(source[q]) for q in ids)])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = (x-mean)/scale
    coef = np.linalg.solve(z.T @ z + L2*len(ids)*np.eye(len(FEATURES)), z.T @ (y-y.mean()))
    return {"source": "SciFact", "oof_queries": len(ids), "l2": L2, "features": list(FEATURES),
            "intercept": round(float(y.mean()), 12), "mean": mean.round(12).tolist(),
            "scale": scale.round(12).tolist(), "coef": coef.round(12).tolist()}


def priorities(positions, model):
    """No target labels, model logits, generated tokens or latency are inputs."""
    require(model["features"] == list(FEATURES), "Wrong gate features")
    rows = {}
    for q in sorted(positions):
        x = signals(positions[q])
        score = model["intercept"] + math.fsum(
            w*(v-m)/s for w, v, m, s in zip(model["coef"], x, model["mean"], model["scale"], strict=True))
        rows[q] = [round(score, 12), round(x[0], 12)]
    return rows


def ranks(scores):
    require(all(math.isfinite(v) for v in scores.values()), "Invalid score")
    order = sorted(scores, key=lambda q: (-scores[q], q))
    return {q: i for i, q in enumerate(order, 1)}


def choose(scores, quota):
    require(type(quota) is int and 0 <= quota <= len(scores), "Invalid quota")
    return {q for q, rank in ranks(scores).items() if rank <= quota}


def write(path, obj, compact=False):
    path.write_text(json.dumps(obj, indent=None if compact else 2, allow_nan=False)+"\n",
                    encoding="utf8", newline="\n")


def freeze(root, out):
    """Commit the entire order of admission to disk before opening target outcomes."""
    out.mkdir(parents=True, exist_ok=True)
    pair = root / "11-pairwise"
    source = reconstruct(root, "scifact")
    model = fit(read_json(pair / "scifact/positions.json"), source)
    write(out / "gate.json", model)
    target = pair / "fiqa/positions.json"
    require(digest(target) == read_json(pair / "manifest.json")["fiqa"]["positions"],
            "Mismatched target candidate positions")
    rows = priorities(read_json(target), read_json(out / "gate.json"))
    write(out / "priority.json", rows, compact=True)
    write(out / "frozen.json", {
        "gate_sha256": digest(out / "gate.json"), "priority_sha256": digest(out / "priority.json"),
        "positions_sha256": digest(target), "manifest_sha256": digest(pair / "manifest.json"),
        "source_labels_sha256": digest(root / "10-scifact-transfer/positive_ranks.json"),
        "columns": ["ridge", "disagreement"], "budget_percent": list(BUDGETS),
        "tie_break": "ascending query ID as text", "queries": len(rows), "depth": K})


def replay(rows, outcomes):
    require(rows.keys() == outcomes.keys(), "Target queries differ")
    ids = sorted(rows)
    low, high = zip(*(endpoints(outcomes[q]) for q in ids))
    gains = {q: b-a for q, a, b in zip(ids, low, high)}
    results = []
    for pct in BUDGETS:
        count = len(ids)*pct//100
        routes = {"ridge": {q: row[0] for q, row in rows.items()},
                  "disagreement": {q: row[1] for q, row in rows.items()},
                  "oracle": gains}
        values = {"random_expected": [a + count/len(ids)*gains[q] for q, a in zip(ids, low)]}
        for name, scores in routes.items():
            selected = choose(scores, count)
            values[name] = [b if q in selected else a for q, a, b in zip(ids, low, high)]
        row = {"percent": pct, "qwen_queries": count, "qwen_pairs": count*K,
               "ndcg@10": {name: fmean(v) for name, v in values.items()}}
        if 0 < count < len(ids):
            for key in ("random_expected", "disagreement", "full"):
                ref = high if key == "full" else values[key]
                diff = [a-b for a, b in zip(values["ridge"], ref)]
                row["ridge_minus_"+key] = paired_bootstrap(diff, SAMPLES, SEED)
        results.append(row)
    return results


def evaluate(root, out, qid=None):
    pair = root / "11-pairwise"
    frozen = read_json(out / "frozen.json")
    for key, path in (("gate", out / "gate.json"), ("priority", out / "priority.json"),
                      ("positions", pair / "fiqa/positions.json"), ("manifest", pair / "manifest.json"),
                      ("source_labels", root / "10-scifact-transfer/positive_ranks.json")):
        require(digest(path) == frozen[key+"_sha256"], f"Changed {key} after freeze")
    rows = read_json(out / "priority.json")
    require(frozen["budget_percent"] == list(BUDGETS) and frozen["depth"] == K and
            frozen["queries"] == len(rows) and frozen["columns"] == ["ridge", "disagreement"] and
            rows == priorities(read_json(pair / "fiqa/positions.json"), read_json(out / "gate.json")),
            "Priority or budget mismatch")
    # The first target-side call that reads labels or classification scores.
    outcomes = reconstruct(root, "fiqa")
    require(qid is None or qid in rows, "Unknown FiQA query")
    results = replay(rows, outcomes)
    ridge, simple = (ranks({q: v[i] for q, v in rows.items()}) for i in (0, 1))
    with (out / "decisions.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["qid", "ridge_rank", "disagreement_rank", "predicted_gain", "retrieval_ndcg",
                         "qwen_ndcg", "observed_gain"])
        for q in sorted(rows):
            low, high = endpoints(outcomes[q])
            writer.writerow([q, ridge[q], simple[q], rows[q][0], low, high, high-low])
    write(out / "evaluation.json", {
        "scope": "Post-hoc FiQA replay. Pair counts are planned, not online timing measurements.",
        "frozen_sha256": digest(out / "frozen.json"),
        "decisions_sha256": digest(out / "decisions.csv"),
        "target_labels_sha256": digest(root / "10-fiqa-transfer/positive_ranks.json"),
        "queries": len(rows), "seed": SEED, "resamples": SAMPLES, "budgets": results})
    print("quota    pairs   ridge     disagreement   uniform E     hindsight")
    for row in results:
        m = row["ndcg@10"]
        print(f"{row['percent']:3}%   {row['qwen_pairs']:6}   {m['ridge']:.6f}  "
              f"{m['disagreement']:.6f}       {m['random_expected']:.6f}      {m['oracle']:.6f}")
    if qid is not None:
        low, high = endpoints(outcomes[qid])
        print(f"qid {qid}: ridge rank {ridge[qid]}, disagreement rank {simple[qid]}; "
              f"predicted {rows[qid][0]:+.6f}, observed {high-low:+.6f} ({low:.6f} -> {high:.6f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("reports/13-query-gate"))
    parser.add_argument("--qid", help="Explain one query after evaluation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.plan_only and args.qid is not None:
        parser.error("--qid requires evaluation")
    if not args.evaluate_only:
        freeze(args.reports, args.out)
    if not args.plan_only:
        evaluate(args.reports, args.out, args.qid)
