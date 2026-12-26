"""Select one dense weight by source nDCG@10, then apply it without target labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

if __package__:
    from . import evaluate as ev
    from .hybrid import fuse, write_json
else:
    import evaluate as ev
    from hybrid import fuse, write_json

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
FOLDS = 5
RRF_K = 60
VERSION = "weighted-rrf-v1"


def source_prefix(scores, depth, qid):
    if not isinstance(scores, dict) or len(scores) < depth:
        raise ValueError(f"{qid}: need at least {depth} documents per source")
    if any(not did or not ev.finite(score) for did, score in scores.items()):
        raise ValueError(f"{qid}: bad document ID or score")
    # A stable cutoff reproduces Rank1's initial BM25 candidate set.
    return {d: scores[d] for d in sorted(scores, key=scores.get, reverse=True)[:depth]}


def load_inputs(bm25_path, dense_path, depth):
    if type(depth) is not int or depth < 1:
        raise ValueError("top-k must be positive")
    sparse, dense = ev.read_json(bm25_path), ev.read_json(dense_path)
    if sparse.keys() != dense.keys():
        raise ValueError("BM25 and dense query sets differ")
    return {q: (source_prefix(sparse[q], depth, q), source_prefix(dense[q], depth, q))
            for q in sparse}


def weighted(sparse, dense, weight):
    """Both input dictionaries are ordered, already truncated, and duplicate-free."""
    if not ev.finite(weight) or weight not in GRID:
        raise ValueError("out-of-grid weight")
    if weight == 0 or weight == 1:
        return sparse if weight == 0 else dense
    if weight == 0.5:
        scores = fuse(sparse, dense, RRF_K)
    else:
        scores = {}
        for source, coefficient in [(sparse, 2 * (1 - weight)), (dense, 2 * weight)]:
            for rank, did in enumerate(source, 1):
                scores[did] = scores.get(did, 0.0) + coefficient / (RRF_K + rank)
        scores = dict(sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True))
    return dict(list(scores.items())[:len(sparse)])


def make_folds(qids, seed):
    if len(qids) < FOLDS:
        raise ValueError("need at least five queries for five folds")
    def key(qid):
        return hashlib.sha256(f"{seed}:{qid}".encode()).digest(), qid
    return {q: i % FOLDS for i, q in enumerate(sorted(qids, key=key))}


def select(means):
    best = max(means.values())
    # Tolerate rounding only. Prefer equal-weight fusion, then the lower weight.
    return min((w for w in GRID if best - means[w] <= 1e-12),
               key=lambda w: (abs(w - 0.5), w))


def crossfit(pairs, rels, seed):
    if pairs.keys() != rels.keys():
        raise ValueError("source queries and qrels differ")
    folds = make_folds(pairs, seed)
    values = {}
    for q, (sparse, dense) in pairs.items():
        values[q] = {}
        for w in GRID:
            ranking = weighted(sparse, dense, w)
            order = sorted(ranking, key=lambda d: (ranking[d], d), reverse=True)
            values[q][w] = ev.metrics(order, rels[q])["ndcg@10"]

    def means(ids):
        return {w: fmean(values[q][w] for q in ids) for w in GRID}

    diagnostics, selected = [], {}
    for i in range(FOLDS):
        train = [q for q in pairs if folds[q] != i]
        holdout = [q for q in pairs if folds[q] == i]
        training = means(train)
        weight = select(training)
        selected[i] = weight
        held = means(holdout)
        diagnostics.append({"fold": i, "n_fit": len(train), "n_held_out": len(holdout),
                            "dense_weight": weight, "fit_grid_ndcg@10": training,
                            "held_out_grid_ndcg@10": held, "oof_ndcg@10": held[weight],
                            "delta_vs_equal": held[weight] - held[0.5]})

    rows, predictions = [], {}
    for q, (sparse, dense) in pairs.items():
        weight = selected[folds[q]]
        predictions[q] = weighted(sparse, dense, weight)
        rows.append({"qid": q, "fold": folds[q], "dense_weight": weight,
                     "oof_ndcg@10": values[q][weight],
                     "delta_vs_equal": values[q][weight] - values[q][0.5],
                     **{f"ndcg@10_w{w}": values[q][w] for w in GRID}})
    source_grid = means(list(pairs))
    summary = {"n_queries": len(rows), "seed": seed, "folds": diagnostics,
               "oof_ndcg@10": fmean(row["oof_ndcg@10"] for row in rows),
               "oof_delta_vs_equal": fmean(row["delta_vs_equal"] for row in rows),
               "full_source_grid_ndcg@10": source_grid,
               "frozen_dense_weight": select(source_grid)}
    return predictions, rows, summary


def fit(args):
    pairs = load_inputs(args.bm25, args.dense, args.top_k)
    oof, rows, report = crossfit(pairs, ev.load_qrels(args.qrels), args.seed)
    model = {"version": VERSION, "dense_weight": report["frozen_dense_weight"],
             "grid": list(GRID), "rrf_k": RRF_K, "top_k": args.top_k,
             "selection": "Maximize full-source macro nDCG@10 after OOF diagnostics.",
             "tie_break": "Nearest to 0.5, then lower weight, tolerance 1e-12",
             "source_sha256": {k: ev.digest(getattr(args, k)) for k in ("bm25", "dense", "qrels")}}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "weights.json", model, pretty=True)
    write_json(out / "oof.json", oof)
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report["sha256"] = {k: ev.digest(out / k) for k in ("oof.json", "weights.json", "per_query.csv")}
    write_json(out / "cv.json", report, pretty=True)
    return report


def apply(args):
    model = ev.read_json(args.weights)
    if (model["version"] != VERSION or model["grid"] != list(GRID) or model["rrf_k"] != RRF_K):
        raise ValueError("incompatible fusion configuration")
    pairs = load_inputs(args.bm25, args.dense, model["top_k"])
    weight = model["dense_weight"]
    predictions = {q: weighted(s, d, weight) for q, (s, d) in pairs.items()}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "transfer.json", predictions)
    report = {"n_queries": len(pairs), "dense_weight": weight,
              "top_k": model["top_k"], "rrf_k": RRF_K,
              "input_sha256": {k: ev.digest(getattr(args, k)) for k in ("bm25", "dense", "weights")},
              "prediction_sha256": ev.digest(out / "transfer.json")}
    write_json(out / "transfer_config.json", report, pretty=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, func in (("fit", fit), ("apply", apply)):
        p = sub.add_parser(name, allow_abbrev=False)
        p.set_defaults(func=func)
        for opt in ("bm25", "dense", "out-dir"):
            p.add_argument("--" + opt, required=True, type=Path)
        if name == "fit":
            p.add_argument("--qrels", required=True, type=Path)
            p.add_argument("--top-k", type=int, default=100)
            p.add_argument("--seed", type=int, default=42)
        else:
            p.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(args.func(args), indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
