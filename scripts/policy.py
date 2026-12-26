"""Replay a label-free batch policy and its same-pair-budget controls.

Select the floor of fraction * N queries with the smallest relative first/second
score gap for deep reranking. The label file is opened only after all assignments
are fixed. Without --scores this measures candidate coverage, not inference.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from fractions import Fraction
from pathlib import Path

if __package__:
    from . import evaluate as ev
else:
    import evaluate as ev


def make_plans(run, low, high, fraction, seeds):
    """Use only first-stage scores and IDs, never qrels or reranker scores."""
    if not 1 <= low < high or not 0 < fraction < 1:
        raise ValueError("require 1 <= low-k < high-k and 0 < fraction < 1")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide a nonempty list of distinct random seeds")
    docs, gaps = {}, {}
    for qid, raw in run.items():
        if not isinstance(raw, dict) or len(raw) < high:
            raise ValueError(f"{qid}: need at least {high} candidates")
        if any(not d or not ev.finite(value) for d, value in raw.items()):
            raise ValueError(f"{qid}: invalid first-stage score or document ID")
        docs[qid] = sorted(raw, key=raw.get, reverse=True)[:high]
        first, second = (raw[d] for d in docs[qid][:2])
        gaps[qid] = (first - second) / max(abs(first), 1e-8)
        if not math.isfinite(gaps[qid]):
            raise ValueError(f"{qid}: nonfinite relative gap")

    n = len(run)
    count = math.floor(fraction * n)
    hardest = sorted(run, key=lambda q: (gaps[q], q))[:count]
    adaptive = dict.fromkeys(run, low)
    adaptive.update(dict.fromkeys(hardest, high))
    pairs = sum(adaptive.values())
    fixed_k = round(low + fraction * (high - low))
    plans = {
        "initial": dict.fromkeys(run, 0),
        **{f"fixed@{k}": dict.fromkeys(run, k) for k in (low, fixed_k, high)},
        "adaptive": adaptive,
    }
    uniform_name = f"fixed@{fixed_k}"
    if pairs != n * fixed_k:
        # e.g. N=648 cannot have exactly 20% deep queries. Keep nominal K=36
        # for context and add a near-uniform control matched to the exact budget.
        base, extra = divmod(pairs, n)
        order = sorted(run, key=lambda q: hashlib.sha256(q.encode()).digest())
        uniform_name = "balanced"
        plans[uniform_name] = {q: base + int(i < extra) for i, q in enumerate(order)}
    population = sorted(run)
    for seed in seeds:
        deep = set(random.Random(seed).sample(population, count))
        plans[f"random@{seed}"] = {q: high if q in deep else low for q in run}
    config = {
        "low_k": low, "high_k": high, "target_fraction": float(fraction),
        "deep_queries": count, "effective_fraction": count / n,
        "planned_pairs": pairs, "fixed_k": fixed_k, "matched_uniform": uniform_name,
        "seeds": seeds, "feature": "(score1 - score2) / max(abs(score1), 1e-8)",
        "tie_break": "ascending text query ID", "scope": "offline batch",
    }
    return docs, gaps, plans, config


def expectation(shallow, deep, p):
    """Exact query-level marginal under uniform assignment without replacement."""
    row = {}
    for key, a in shallow.items():
        b = deep[key]
        if key == "qid" or p == 0:
            row[key] = a
        elif key == "first_rank" or a is None or b is None:
            row[key] = None
        else:
            row[key] = a + p * (b - a)
    return row


def compare(rows, baseline, n_resamples, seed):
    result = {}
    for key in ("ndcg@10", "recall@10", "candidate_recall", "oracle_ndcg@10"):
        diff = [x[key] - y[key] for x, y in zip(rows, baseline)]
        stats = ev.paired_bootstrap(diff, n_resamples, seed)
        stats["delta"] = stats.pop("delta_ndcg@10")
        result[key] = stats
    return result


def evaluate(args):
    run = ev.read_json(args.run)
    total = len(run)
    if args.limit is not None:
        if not 1 <= args.limit <= total:
            raise ValueError("limit must be within the input run")
        run = {q: run[q] for q in list(run)[:args.limit]}
    seeds = [int(v) for v in args.seeds.split(",")]
    docs, gaps, plans, config = make_plans(run, args.low_k, args.high_k, args.fraction, seeds)

    rels = ev.load_qrels(args.qrels)
    if (args.limit is None and run.keys() != rels.keys()) or not run.keys() <= rels.keys():
        raise ValueError("run and qrels do not cover the same query set")
    scores = ev.load_scores(args.scores, run)
    rows = {name: [] for name in plans}
    rows["random_expected"] = []
    for qid in run:
        # Scoring the high-depth control validates every required cached pair.
        cache = {}
        for name, plan in plans.items():
            k = plan[qid]
            if k not in cache:
                cache[k] = ev.evaluate_query(
                    qid, docs[qid], run[qid], rels[qid], scores[qid], k, bool(args.scores)
                )
            rows[name].append(cache[k])
        rows["random_expected"].append(
            expectation(cache[args.low_k], cache[args.high_k], config["effective_fraction"])
        )

    systems = {k: ev.summarize(v) for k, v in rows.items()}
    for key in ("planned_pairs", "scored_pairs", "candidate_pairs"):
        systems["random_expected"][key] = round(systems["random_expected"][key])
    comparisons = {}
    for name in dict.fromkeys([config["matched_uniform"], f"fixed@{config['fixed_k']}",
                               "random_expected", f"fixed@{args.high_k}"]):
        difference = config["planned_pairs"] - systems[name]["planned_pairs"]
        comparisons[name] = {
            "same_pair_budget": difference == 0, "delta_planned_pairs": difference,
            **compare(rows["adaptive"], rows[name], args.bootstrap, args.seed),
        }
    report = {
        "mode": "rerank" if args.scores else "candidate_only",
        "n_queries": len(run), "n_run_queries": total, "limit": args.limit,
        "sha256": {k: ev.digest(getattr(args, k)) for k in ("run", "qrels", "scores")
                   if getattr(args, k)},
        "policy": config, "systems": systems, "comparisons": comparisons,
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed, "unit": "query"},
        "notes": [
            "Comparisons are adaptive minus each named reference. CIs condition on fixed assignments.",
            "Random expectation is analytic across all uniform subsets of the same size. Seeds are examples.",
            "Pair budgets do not equal token, wall-time or dollar budgets. Seconds are allocated batch shares.",
            "Without model scores, top-10 metrics reflect the initial order within each selected prefix.",
            "Oracle nDCG is a candidate ceiling. Query selection uses a batch quota, not an online threshold.",
        ],
    }
    return report, rows, plans, gaps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--qrels", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--scores", type=Path, help="full high-k JSONL score cache")
    parser.add_argument("--low-k", type=int, default=20)
    parser.add_argument("--high-k", type=int, default=100)
    parser.add_argument("--fraction", type=Fraction, default=Fraction(1, 5))
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--limit", type=int, help="first N queries in run insertion order")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42, help="paired bootstrap seed")
    args = parser.parse_args(argv)
    try:
        report, rows, plans, gaps = evaluate(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for file, obj in (("policy", plans["adaptive"]), ("assignments", plans), ("summary", report)):
        payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
        (args.out_dir / f"{file}.json").write_text(payload + "\n", encoding="utf-8")
    with (args.out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["system", "relative_gap", *rows["initial"][0]])
        writer.writeheader()
        for name, group in rows.items():
            for row in group:
                writer.writerow({"system": name, "relative_gap": gaps[row["qid"]], **row})
    print(f"mode={report['mode']}  n={report['n_queries']}  report={args.out_dir / 'summary.json'}")
    print("system              planned  scored    nDCG@10    R@10  candidate_recall")
    for name, s in report["systems"].items():
        print(f"{name:18} {s['planned_pairs']:8} {s['scored_pairs']:7} "
              f"{s['ndcg@10']:10.5f} {s['recall@10']:7.5f} {s['candidate_recall']:17.5f}")


if __name__ == "__main__":
    main()
