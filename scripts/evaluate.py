"""Evaluate Rank1-style rerankers and replay candidate budgets with the stdlib.

The initial run is a JSON object {qid: {docid: score}}. Qrels use BEIR TSV.
Model output is one JSON object per pair, with qid, docid, score, and optional
tokens/seconds. A policy is a JSON object {qid: depth}; 0 skips the reranker.
Without a score file, only first-stage rankings and candidate coverage are known.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def read_json(path):
    with path.open(encoding="utf-8-sig") as f:
        obj = json.load(f, object_pairs_hook=unique_object)
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"{path.name}: expected a nonempty JSON object")
    return obj


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_qrels(path):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, docid = row["query-id"], row["corpus-id"]
            value = int(row["score"])
            docs = labels.setdefault(qid, {})
            if not qid or not docid or docid in docs:
                raise ValueError(f"empty or duplicate qrel {qid!r}/{docid!r}")
            docs[docid] = max(value, 0)
    return labels


def load_scores(path, selected):
    scores = {qid: {} for qid in selected}
    if path is None:
        return scores
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            row = json.loads(line, object_pairs_hook=unique_object)
            qid, docid = str(row["qid"]), str(row["docid"])
            if qid not in scores:
                continue  # A full cache can also be evaluated on a query prefix.
            if docid in scores[qid]:
                raise ValueError(f"duplicate score for {qid}/{docid} at line {number}")
            score = row["score"]
            tokens, seconds = row.get("tokens"), row.get("seconds")
            if not finite(score):
                raise ValueError(f"invalid score at line {number}")
            if tokens is not None and (type(tokens) is not int or tokens < 0):
                raise ValueError(f"invalid tokens at line {number}")
            if seconds is not None and (not finite(seconds) or seconds < 0):
                raise ValueError(f"invalid seconds at line {number}")
            scores[qid][docid] = (score, tokens, seconds)
    return scores


def dcg(grades):
    # trec_eval's ndcg_cut uses linear gains, including graded qrels.
    return sum(grade / math.log2(i + 2) for i, grade in enumerate(grades[:10]))


def metrics(order, rel):
    positives = [v for v in rel.values() if v > 0]
    if not positives:
        raise ValueError("query has no positive judgment")
    grades = [rel.get(d, 0) for d in order]
    hit_ranks = [i for i, g in enumerate(grades, 1) if g > 0]
    ideal = dcg(sorted(positives, reverse=True))
    first = hit_ranks[0] if hit_ranks else None
    return {
        "ndcg@10": dcg(grades) / ideal,
        "mrr@10": 1 / first if first and first <= 10 else 0.0,
        "recall@10": sum(rank <= 10 for rank in hit_ranks) / len(positives),
        "candidate_recall": len(hit_ranks) / len(positives),
        "candidate_hit": int(first is not None),
        "oracle_ndcg@10": dcg(sorted(grades, reverse=True)) / ideal,
        "first_rank": first,
    }


def optional_sum(values):
    items = list(values)
    return None if None in items else sum(items)


def blend_order(initial_order, model_order):
    """Give the initial rank and the model rank one vote each, retaining prior order on ties."""
    prior = {doc: i for i, doc in enumerate(initial_order, 1)}
    model = {doc: i for i, doc in enumerate(model_order, 1)}
    if prior.keys() != model.keys() or len(prior) != len(initial_order) or len(model) != len(model_order):
        raise ValueError("Fusion needs two permutations of exactly the same candidates")
    return sorted(initial_order, key=lambda d: 1 / (60 + prior[d]) + 1 / (60 + model[d]), reverse=True)


def evaluate_query(qid, docs, initial, rel, scores, depth, use_scores, blend=False):
    # docs already has the requested maximum depth. Zero preserves that ranking.
    selected = docs[:depth] if depth else docs
    if use_scores and depth:
        missing = [d for d in selected if d not in scores]
        if missing:
            raise ValueError(f"{qid}: missing {len(missing)} of {depth} scores, e.g. {missing[0]}")
        used = [scores[d] for d in selected]
        order = sorted(selected, key=lambda d: (scores[d][0], d), reverse=True)
        if blend:
            prior = sorted(selected, key=lambda d: (initial[d], d), reverse=True)
            order = blend_order(prior, order)
    else:
        used = []
        order = sorted(selected, key=lambda d: (initial[d], d), reverse=True)
    return {
        "qid": qid,
        "candidate_pairs": len(order),
        "planned_pairs": depth,
        "scored_pairs": len(used),
        "tokens": optional_sum(x[1] for x in used),
        "seconds": optional_sum(x[2] for x in used),
        **metrics(order, rel),
    }


def summarize(rows):
    sums = ("candidate_pairs", "planned_pairs", "scored_pairs", "tokens", "seconds")
    averages = ("ndcg@10", "mrr@10", "recall@10", "candidate_recall", "oracle_ndcg@10")
    return {
        **{k: fmean(r[k] for r in rows) for k in averages},
        **{k: optional_sum(r[k] for r in rows) for k in sums},
        "candidate_hit_queries": sum(r["candidate_hit"] for r in rows),
        "reranked_queries": sum(r["scored_pairs"] > 0 for r in rows),
    }


def paired_bootstrap(deltas, n_resamples, seed):
    """Percentile CI on the mean paired nDCG difference. Sample queries, not documents."""
    if not deltas or n_resamples <= 0:
        raise ValueError("positive bootstrap count and nonempty deltas required")
    rng = random.Random(seed)
    if min(deltas) == max(deltas):
        low = high = deltas[0]
    else:
        samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(n_resamples))
        low, high = (samples[round(q * (n_resamples - 1))] for q in (0.025, 0.975))
    wins = sum(d > 1e-12 for d in deltas)
    losses = sum(d < -1e-12 for d in deltas)
    return {
        "delta_ndcg@10": fmean(deltas),
        "ci95": [low, high],
        "wins": wins,
        "ties": len(deltas) - wins - losses,
        "losses": losses,
    }


def plans(args, qids):
    blend = getattr(args, "blend_initial", False)
    if blend and (not args.scores or args.policy):
        raise ValueError("Rank fusion requires scores and fixed candidate depths")
    default = [] if args.policy else [args.top_k]
    depths = [int(v) for v in args.depths.split(",")] if args.depths else default
    if any(not 1 <= k <= args.top_k for k in depths):
        raise ValueError("fixed depths must be within [1, top-k]")
    learned = getattr(args, "rank_scores", None)
    if learned and (not args.scores or args.limit is not None or args.policy or depths != [args.top_k]):
        raise ValueError("Learned ranking requires a full score cache at one fixed depth")
    prefix = "rerank" if args.scores else "candidate"
    result = {"initial": dict.fromkeys(qids, 0)}
    for k in depths:
        result[f"{prefix}@{k}"] = dict.fromkeys(qids, k)
        if blend:
            result[f"blend@{k}"] = dict.fromkeys(qids, k)
        if learned:
            result[f"learned@{k}"] = dict.fromkeys(qids, k)
    if args.policy:
        policy = read_json(args.policy)
        for qid in qids:
            k = policy.get(qid)
            if type(k) is not int or not 0 <= k <= args.top_k:
                raise ValueError(f"{qid}: missing or invalid policy depth {k!r}")
        result["policy"] = policy
    return result


def evaluate(args):
    run, rels = read_json(args.run), load_qrels(args.qrels)
    if args.top_k < 1 or (args.limit is not None and not 1 <= args.limit <= len(run)):
        raise ValueError("invalid top-k or limit for input run")
    qids = list(run)[:args.limit]
    if args.limit is None and set(run) != set(rels):
        raise ValueError("query sets differ; use --limit explicitly for a prefix evaluation")
    if not set(qids) <= rels.keys():
        raise ValueError("qrels missing for one or more selected queries")
    systems = plans(args, qids)
    scores = load_scores(args.scores, qids)
    learned = read_json(args.rank_scores) if getattr(args, "rank_scores", None) else None
    if learned and learned.keys() != run.keys():
        raise ValueError("Learned scores do not cover exactly the evaluation queries")
    rows = {name: [] for name in systems}
    for qid in qids:
        raw = run[qid]
        if not isinstance(raw, dict) or len(raw) < args.top_k:
            raise ValueError(f"{qid}: insufficient candidates for top-k={args.top_k}")
        if any(not d or not finite(value) for d, value in raw.items()):
            raise ValueError(f"{qid}: invalid run scores or document ID")
        # The MTEB submodule uses stable descending sort for choosing the prefix.
        docs = sorted(raw, key=raw.get, reverse=True)[:args.top_k]
        for name, plan in systems.items():
            scoring = scores[qid]
            if name.startswith("learned@"):
                values = learned[qid]
                if (not isinstance(values, dict) or values.keys() != set(docs) or scoring.keys() != set(docs)
                        or not all(finite(x) for x in values.values())):
                    raise ValueError(f"{qid}: learned ranking needs the same scored candidates")
                scoring = {d: (values[d], *scoring[d][1:]) for d in docs}
            row = evaluate_query(qid, docs, raw, rels[qid], scoring, plan[qid], bool(args.scores),
                                 blend=name.startswith("blend@"))
            row["system"] = name
            rows[name].append(row)
    if args.reference not in rows:
        raise ValueError(f"reference must be one of {list(rows)}")
    baseline = rows[args.reference]
    comparisons = {}
    for name, group in rows.items():
        if name == args.reference:
            continue
        diffs = [r["ndcg@10"] - b["ndcg@10"] for r, b in zip(group, baseline)]
        comparisons[name] = paired_bootstrap(diffs, args.bootstrap, args.seed)
    sources = {k: digest(getattr(args, k)) for k in ("run", "qrels", "scores", "policy")
               if getattr(args, k)}
    if learned:
        sources["rank_scores"] = digest(args.rank_scores)
    report = {
        "n_queries": len(qids), "n_run_queries": len(run), "n_qrels_queries": len(rels),
        "top_k": args.top_k, "limit": args.limit,
        "mode": "rerank" if args.scores else "candidate_only",
        "sha256": sources,
        "reference": args.reference,
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed, "unit": "query"},
        "systems": {name: summarize(group) for name, group in rows.items()},
        "comparisons": comparisons,
        "notes": [
            "Stable score sort selects candidates. Final ties use descending text document ID.",
            "Zero policy depth preserves the initial top-k. Positive depths return only that prefix.",
            "Candidate-only scores use the first-stage order. Oracle nDCG is an upper bound.",
            "Seconds sum batch shares for consumed pairs. Replays do not measure end-to-end latency.",
            "Unknown telemetry is null. Planned pairs count requested model calls before cache reuse.",
        ],
    }
    if getattr(args, "blend_initial", False):
        report["fusion"] = {"method": "reciprocal_rank", "constant": 60, "weights": [1, 1],
                            "tie_break": "initial_order", "rank_origin": 1}
    return report, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--qrels", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--rank-scores", type=Path,
                        help="Learned margins on the exact same candidates. Reuse model token counts.")
    parser.add_argument("--blend-initial", action="store_true",
                        help="Add a fixed equal-vote RRF of the initial and model ranks at each depth")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--depths", help="comma-separated fixed prefix sizes, e.g. 10,20,100")
    parser.add_argument("--limit", type=int, help="first N queries in run insertion order")
    parser.add_argument("--reference", default="initial", help="reference system, e.g. rerank@100")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        report, rows = evaluate(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows["initial"][0]))
        writer.writeheader()
        for group in rows.values():
            writer.writerows(group)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (args.out_dir / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
