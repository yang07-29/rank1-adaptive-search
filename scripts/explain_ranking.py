"""Decompose a frozen FiQA pairwise score gap into the five additive terms."""
import argparse
import math
from pathlib import Path

from evaluate import load_scores, read_json
from pairwise_rank import NAMES, features
from replay_transfer import reconstruct, require


def ledger(root):
    """Check archived model, score and ranking fingerprints before making explanations."""
    results = reconstruct(root, "fiqa")
    pairwise = root / "11-pairwise"
    positions = read_json(pairwise / "fiqa/positions.json")
    scores = load_scores(root / "06-fiqa-rrf-bf16/scores.jsonl", positions)
    rows = features(positions, scores)
    weights = read_json(pairwise / "model.json")["full"]["weights"]
    saved = read_json(pairwise / "fiqa/margins.json")
    return results, rows, weights, saved


def contrast(data, qid, doc=None, other=None):
    """Default to the best judged document versus the highest-ranked alternative."""
    results, rows, weights, saved = data
    require(qid in results, "Unknown FiQA query")
    orders, positives, _ = results[qid]
    order = orders["learned@20"]
    if doc is None:
        doc = next((d for d in order if d in positives), None)
        require(doc is not None, "No judged positive in the top 20. Set --doc to compare candidates.")
    if other is None:
        other = next(d for d in order if d != doc)
    require(doc in order and other in order and doc != other, "Choose two distinct top-20 candidates")
    a, b = rows[qid][doc], rows[qid][other]
    parts = {k: weights[k] * (v - u) for k, v, u in zip(NAMES, a, b, strict=True)}
    margin = saved[qid][doc] - saved[qid][other]
    require(math.isclose(math.fsum(parts.values()), margin, abs_tol=1e-11), "Score gap mismatch")
    return doc, other, parts, margin


def coverage(results):
    ties = reordered = missed = 0
    for orders, positives, metrics in results.values():
        a, b = "blend@20", "learned@20"
        if metrics[a]["ndcg@10"] == metrics[b]["ndcg@10"]:
            ties += 1
            reordered += orders[a][:10] != orders[b][:10]
            missed += not set(orders[b]).intersection(positives)
    return ties, reordered, missed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--qid", default="4968")
    p.add_argument("--doc", help="first document ID, defaults to the best ranked positive")
    p.add_argument("--other", help="second document ID, defaults to the top alternative")
    args = p.parse_args()
    data = ledger(args.reports)
    try:
        doc, rival, parts, gap = contrast(data, args.qid, args.doc, args.other)
    except ValueError as exc:
        p.error(str(exc))
    results, rows, weights, scores = data
    order = results[args.qid][0]["learned@20"]
    print(f"FiQA query {args.qid}, first document minus second")
    for d in (doc, rival):
        print(f"{d}: rank {order.index(d)+1}, score {scores[args.qid][d]:.6f}")
    print(f"{'feature':<23} {doc:>10} {rival:>10} {'weight':>10} {'difference':>12}")
    for i, name in enumerate(NAMES):
        print(f"{name:<23} {rows[args.qid][doc][i]:10.6f} {rows[args.qid][rival][i]:10.6f} "
              f"{weights[name]:10.6f} {parts[name]:+12.6f}")
    print(f"Score gap: {gap:+.6f}. This is a linear decomposition, not a causal effect.")
    ties, reordered, missed = coverage(results)
    print(f"All {len(results)} queries vs. equal blend: {ties} nDCG@10 ties, "
          f"{reordered} with changed top 10, {missed} without a judged positive in 20.")


if __name__ == "__main__":
    main()
