"""Learn which retrieval views to trust with leave-one-community-out development.

Train on *query groups*, not independent document rows. A document may be
absent from one top-100 list. Missing is distinct from a measured zero score.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from .io import GROUPS, REPO, OUT, fingerprint, read, require, selected, write
from .pools import OLD, load_runs, rrf
from evaluate import metrics

FIELDS = ["reciprocal", "log_discount", "present", "relative", "deficit"]
MODES = ("full_bge", "full_rrf", "full_weighted", "linear_full", "linear_both")
REGULARIZATION = 0.003


def features(runs):
    """Align columns by document ID. Every transformation uses a single query only."""
    ids = sorted({d for r in runs for d in r}, reverse=True)
    index = {d: i for i, d in enumerate(ids)}
    x = np.zeros((len(ids), len(runs), len(FIELDS)))
    for j, run in enumerate(runs):
        if not run:
            continue
        score = np.asarray(list(run.values()), dtype=np.float64)
        require(np.all(np.isfinite(score)) and not (np.diff(score) > 0).any(), "Unordered field scores")
        rows = np.array([index[d] for d in run], dtype=int)
        rank = np.arange(1, len(run) + 1)
        x[rows, j, 0] = 10 / (9 + rank)
        x[rows, j, 1] = 1 / np.log2(rank + 1)
        x[rows, j, 2] = 1
        x[rows, j, 3] = (score - score[-1]) / max(score[0] - score[-1], 1e-8)
        x[rows, j, 4] = (score - score[0]) / max(abs(score[0]), 1e-8)
    return ids, x.reshape(len(ids), -1)


def order(ids, score):
    # ids are already in descending string order for deterministic ties.
    return [ids[i] for i in np.argsort(-score, kind="stable")[:20]]


def differences(ids, x, relevance):
    """DCG-discounted negative exposure, with equal total weight per usable query.

    Missing judgments are treated as nonrelevant for this surrogate only. The
    clean QQP loss uses explicitly annotated negatives and is a different experiment.
    """
    pos = np.array([d in relevance for d in ids], dtype=bool)
    if not pos.any() or pos.all():
        return None
    weight = x[~pos, 1 :: len(FIELDS)].max(axis=1)
    delta = x[pos, None, :] - x[None, ~pos, :]
    w = np.tile(weight / weight.sum() / pos.sum(), pos.sum())
    return delta.reshape(-1, x.shape[1]), w


def objective(w, delta, prob, reg):
    from scipy.special import expit

    margin = delta @ w
    loss = np.logaddexp(0, -margin) @ prob + reg * (w @ w) / 2
    gradient = -(prob * expit(-margin)) @ delta + reg * w
    return loss, gradient


def fit(examples, excluded=None):
    from scipy.optimize import minimize

    data = [
        x for group, subset in examples.items() if group != excluded for x in subset if x is not None
    ]
    require(bool(data), "No trainable comparisons")
    delta = np.concatenate([a for a, b in data])
    weights = np.concatenate([b for a, b in data]) / len(data)
    result = minimize(
        objective,
        np.zeros(delta.shape[1]),
        args=(delta, weights, REGULARIZATION),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=150, gtol=1e-7),
    )
    require(result.success and abs(weights.sum() - 1) < 1e-8, "Rank training failed")
    return dict(
        weights=result.x.tolist(),
        queries=len(data),
        comparisons=len(delta),
        objective=float(result.fun),
        gradient_norm=float(np.linalg.norm(result.jac)),
    )


def options(runs, weights):
    lexical, dense = runs[:2]
    orders = dict(
        full_bge=list(dense)[:20],
        full_rrf=rrf(runs[:2], [1, 1]),
        full_weighted=rrf(runs[:2], [0.2, 0.8]),
    )
    for mode, count in [("linear_full", 2), ("linear_both", 4)]:
        ids, x = features(runs[:count])
        orders[mode] = order(ids, x @ weights[mode])
    require(all(len(set(v)) == 20 for v in orders.values()), "Too few candidates")
    return orders


def learn(root):
    folder = root / OUT
    splits = selected(root)
    dev = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    examples = {m: defaultdict(list) for m in ("linear_full", "linear_both")}
    groups = {}
    for g, split in splits.items():
        source = load_runs(folder, g, OLD, split["dev"] + split["test"])
        groups[g] = {q: [source[c][q] for c in OLD] for q in split["dev"]}
        for q, runs in groups[g].items():
            for mode, count in [("linear_full", 2), ("linear_both", 4)]:
                example = differences(*features(runs[:count]), dev[g + "/" + q])
                examples[mode][g].append(example)
    oof, folds = {}, {}
    for g in GROUPS:
        folds[g] = {mode: fit(x, g) for mode, x in examples.items()}
        weights = {m: p["weights"] for m, p in folds[g].items()}
        for q, runs in groups[g].items():
            oof[g + "/" + q] = options(runs, weights)
    require(oof.keys() == dev.keys(), "Incomplete validation")
    report = {}
    for m in MODES:
        values = [metrics(oof[q][m], dev[q]) for q in dev]
        report[m] = {
            k: fmean(row[k] for row in values)
            for k in ("ndcg@10", "candidate_hit", "candidate_recall", "oracle_ndcg@10")
        }
        print(m, report[m], flush=True)
    # Dev macro equals the simple mean for the balanced historic selection.
    best = max(MODES, key=lambda m: report[m]["ndcg@10"])
    final = {mode: fit(x) for mode, x in examples.items()}
    info = dict(
        best=best,
        oof=report,
        final=final,
        folds=folds,
        labels_sha256=fingerprint(dev),
        fields=FIELDS,
        channels=OLD,
        penalty=REGULARIZATION,
    )
    write(folder / "joint" / "dev.json", info)
    write(folder / "joint" / "oof.json.gz", oof)
    print("Leave-one-community-out selection", best, flush=True)
    return info


def build(root):
    folder = root / OUT
    info = learn(root)
    weights = {m: p["weights"] for m, p in info["final"].items()}
    oof = read(folder / "joint" / "oof.json.gz")
    for g, split in selected(root).items():
        queries = split["dev"] + split["test"]
        source = load_runs(folder, g, OLD, queries)
        rows, results = {}, {}
        for q in queries:
            runs = [source[c][q] for c in OLD]
            # The development scores for downstream tuning must also be out of fold.
            choices = oof[g + "/" + q] if q in split["dev"] else options(runs, weights)
            ids = choices[info["best"]]
            require(q not in ids, "Self match")
            rows[q] = dict(order=ids, fields=[[r.get(d) for r in runs] for d in ids])
            results[q] = choices
        write(folder / "joint" / f"{g}.json.gz", rows)
        write(folder / "joint-orders" / f"{g}.json.gz", results)
        print(g, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    build(p.parse_args().root)
