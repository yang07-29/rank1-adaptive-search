"""Reconstruct a 300-query SciFact experiment offline from numeric, ordered scores."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from evaluate import blend_order, digest, load_qrels, load_scores, metrics, read_json

SYSTEMS = ("initial", "rerank@20", "blend@20")


def offsets(run, qrels, scores):
    """Only retain positive positions and counts. Never publish a query, passage or model response."""
    if run.keys() != qrels.keys() or run.keys() != scores.keys():
        raise ValueError("Inconsistent query sets")
    positions = {}
    for q, values in run.items():
        prior = sorted(values, key=lambda d: (values[d], d), reverse=True)[:20]
        if list(scores[q]) != prior or len(prior) != 20:
            raise ValueError(f"Scores are not in hybrid ranking order for {q}")
        if not qrels[q] or set(qrels[q].values()) != {1}:
            raise ValueError("This compact demonstration assumes positive-only binary SciFact judgments")
        positions[q] = {"positives": len(qrels[q]),
                        "ranks": [i for i, d in enumerate(prior, 1) if d in qrels[q]]}
    return positions


def replay(scores, labels):
    prior = list(scores)
    model = sorted(prior, key=lambda d: (scores[d][0], d), reverse=True)
    mixed = blend_order(prior, model)
    ranks, count = labels["ranks"], labels["positives"]
    if (len(prior) != 20 or not all(type(i) is int and 1 <= i <= 20 for i in ranks)
            or ranks != sorted(set(ranks)) or type(count) is not int or not 1 <= count
            or count < len(ranks)):
        raise ValueError("Malformed judgment offsets")
    relevant = {prior[i-1]: 1 for i in ranks}
    # Keep missing positives in the nDCG and recall denominators.
    relevant.update({("outside", i): 1 for i in range(count - len(ranks))})
    orders = dict(zip(SYSTEMS, (prior, model, mixed)))
    return orders, relevant, {key: metrics(order, relevant) for key, order in orders.items()}


def run(root, qid, build_from=None):
    source = root / "06-scifact-rrf-label" / "scores.jsonl"
    folder = root / "08-blend-rrf-label"
    summary = read_json(folder / "eval/summary.json")
    if digest(source) != summary["sha256"]["scores"] or summary["n_queries"] != 300:
        raise ValueError("Wrong score cache or incomplete experiment")
    path = folder / "positive_ranks.json"
    if build_from:
        runs, labels = build_from
        if any(digest(p) != summary["sha256"][k] for p, k in zip(build_from, ("run", "qrels"))):
            raise ValueError("Use the original SciFact RRF run and test judgments")
        prior = read_json(runs)
        data = offsets(prior, load_qrels(labels), load_scores(source, prior))
    else:
        data = read_json(path)
    scores = load_scores(source, data)
    if qid not in data:
        raise ValueError("Unknown SciFact query ID")
    results = {q: replay(scores[q], labels) for q, labels in data.items()}
    with (folder / "eval/per_query.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if (len(results) != 300 or len(rows) != 900 or
            {(r["qid"], r["system"]) for r in rows} != {(q, k) for q in results for k in SYSTEMS}):
        raise ValueError("Incomplete query coverage")
    for row in rows:
        values = results[row["qid"]][2][row["system"]]
        for k, x in values.items():
            if (x is None and row[k]) or (x is not None and not math.isclose(x, float(row[k]), abs_tol=1e-12)):
                raise ValueError(f'Inconsistent {k} for query {row["qid"]}')
    if build_from:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("SciFact | 300 queries | 6,000 label scores | 900 query rankings verified")
    for name in SYSTEMS:
        score = fmean(r[2][name]["ndcg@10"] for r in results.values())
        if not math.isclose(score, summary["systems"][name]["ndcg@10"], abs_tol=1e-12):
            raise ValueError("Inconsistent summary")
        print(f"{name:>10}  nDCG@10 = {score:.6f}")
    orders, relevant, _ = results[qid]
    print(f"\nQuery {qid} | {len(relevant)} known positive(s) in the corpus | * = positive")
    print(" docid        initial    model    blend     P(true | true,false)")
    for doc in orders["blend@20"]:
        star = "*" if doc in relevant else " "
        a, b, c = (orders[name].index(doc) + 1 for name in SYSTEMS)
        print(f"{star}{doc:<12} {a:>7d} {b:>8d} {c:>8d}     {scores[qid][doc][0]:.6f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--qid", default="1292")
    p.add_argument("--build-from", type=Path, nargs=2, metavar=("RRF_RUN", "QRELS"),
                   help="Regenerate positive offsets after validating the original source files")
    args = p.parse_args()
    run(args.reports, args.qid, args.build_from)
