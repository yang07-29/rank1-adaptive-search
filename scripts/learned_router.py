"""Train a budget router on one collection and allocate depth on an unlabeled run.

Fit ridge regression to per-query changes in candidate Recall (or nDCG@10 when
--scores is supplied). Only the source collection contributes labels and scaling
statistics. The saved policy is compatible with evaluate.py --policy.
"""

import argparse
import csv
import json
import math
import platform
import random
from fractions import Fraction
from pathlib import Path
from statistics import fmean

import numpy as np

if __package__:
    from . import evaluate as ev
else:
    import evaluate as ev


VERSION = "ridge-budget-v1"
FEATURES = {
    "first_gap": "s[1] - s[2]",
    "head_drop": "s[1] - s[low]",
    "boundary_gap": "s[low] - s[low+1]",
    "tail_drop": "s[low+1] - s[high]",
    "head_excess": "mean(s[1:low]) - s[low]",
    "tail_std": "population_std(s[low+1:high])",
}


def read_run(path, limit):
    run = ev.read_json(path)
    if limit is None:
        return run
    if not 1 <= limit <= len(run):
        raise ValueError(f"invalid limit for {path.name}")
    return {q: run[q] for q in list(run)[:limit]}


def extract(run, low, high):
    """Use normalized first-stage scores only. ID order breaks ties in routing."""
    if not 2 <= low < high:
        raise ValueError("require 2 <= low-k < high-k")
    docs, rows = {}, []
    for qid, raw in run.items():
        if not isinstance(raw, dict) or len(raw) < high:
            raise ValueError(f"{qid}: need at least {high} candidates")
        if any(not doc or not ev.finite(v) for doc, v in raw.items()):
            raise ValueError(f"{qid}: invalid first-stage scores or document ID")
        docs[qid] = sorted(raw, key=raw.get, reverse=True)[:high]
        s = np.array([raw[d] for d in docs[qid]], dtype=np.float64)
        s /= max(abs(s[0]), abs(s[-1]), 1e-8)
        rows.append([s[0] - s[1], s[0] - s[low - 1], s[low - 1] - s[low],
                     s[low] - s[-1], s[:low].mean() - s[low - 1], s[low:].std()])
    return docs, np.asarray(rows)


def fit(x, y, l2):
    """Minimize mean squared error + l2 * ||coef||^2 with an unpenalized intercept."""
    if not math.isfinite(l2) or l2 <= 0:
        raise ValueError("l2 must be finite and positive")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + l2 * len(y) * np.eye(z.shape[1]), z.T @ (y - intercept))
    return {
        "l2": l2, "intercept": intercept,
        "features": [
            {"name": name, "expression": expression, "mean": float(mu), "scale": float(s),
             "coefficient": float(w)}
            for (name, expression), mu, s, w in zip(FEATURES.items(), mean, scale, coef)
        ],
        "constant_target": bool(np.ptp(y) < 1e-12),
    }


def predict(x, model):
    """Reproduce predictions directly from the JSON parameters, without a pickle."""
    if [f["name"] for f in model["features"]] != list(FEATURES):
        raise ValueError("incompatible feature order")
    mu, scale, coef = (np.array([f[key] for f in model["features"]])
                       for key in ("mean", "scale", "coefficient"))
    return model["intercept"] + ((x - mu) / scale) @ coef


def choose(qids, predictions, count):
    ranked = sorted(range(len(qids)), key=lambda i: (-predictions[i], qids[i]))
    selected = np.zeros(len(qids), dtype=bool)
    selected[ranked[:count]] = True
    return selected


def utilities(args, run, docs):
    rels = ev.load_qrels(args.source_qrels)
    if not run.keys() <= rels.keys() or (args.source_limit is None and run.keys() != rels.keys()):
        raise ValueError("source run and qrels query sets do not match")
    scores = ev.load_scores(args.scores, run)
    metric = "ndcg@10" if args.scores else "candidate_recall"
    values = []
    for qid, initial in run.items():
        values.append([
            ev.evaluate_query(qid, docs[qid], initial, rels[qid], scores[qid],
                              k, bool(args.scores))[metric]
            for k in (args.low_k, args.high_k)
        ])
    return metric, np.asarray(values).T


def fold_layout(qids, folds, seed, fraction):
    """Quota rounding uses only fold sizes. No target statistics affect folds."""
    if not 2 <= folds <= len(qids):
        raise ValueError("require 2 <= folds <= source queries, or set --folds 0")
    shuffled = sorted(range(len(qids)), key=qids.__getitem__)
    random.Random(seed).shuffle(shuffled)
    groups = [np.asarray(shuffled[f::folds]) for f in range(folds)]
    desired = [fraction * len(group) for group in groups]
    quota = [math.floor(k) for k in desired]
    extra = math.floor(fraction * len(qids)) - sum(quota)
    order = sorted(range(folds), key=lambda f: desired[f] - quota[f], reverse=True)
    for f in order[:extra]:
        quota[f] += 1
    return list(zip(groups, quota))


def out_of_fold(qids, x, gains, folds, seed, fraction, l2):
    """Each held-out query competes only with others held out from the same fit."""
    n = len(qids)
    prediction, probability = np.zeros(n), np.zeros(n)
    chosen, gap_chosen = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    fold_ids = np.zeros(n, dtype=int)
    diagnostics = []
    for fid, (valid, quota) in enumerate(fold_layout(qids, folds, seed, fraction)):
        train = np.ones(n, dtype=bool)
        train[valid] = False
        local = fit(x[train], gains[train], l2)
        prediction[valid] = predict(x[valid], local)
        ids = [qids[i] for i in valid]
        chosen[valid] = choose(ids, prediction[valid], quota)
        gap_chosen[valid] = choose(ids, -x[valid, 0], quota)
        probability[valid] = quota / len(valid)
        fold_ids[valid] = fid
        diagnostics.append({"fold": fid, "train": int(train.sum()), "held_out": len(valid),
                            "deep": quota, "constant_training_target": local["constant_target"]})
    return prediction, chosen, gap_chosen, probability, fold_ids, diagnostics


def oof_report(args, qids, x, shallow, deep):
    gains = deep - shallow
    pred, chosen, gap, probability, fold_ids, info = out_of_fold(
        qids, x, gains, args.folds, args.seed, args.fraction, args.l2
    )
    routed = shallow + gains * chosen
    controls = {"random_expected": shallow + gains * probability, "first_gap": shallow + gains * gap}
    comparisons = {}
    for name, reference in controls.items():
        stats = ev.paired_bootstrap((routed - reference).tolist(), args.bootstrap, args.seed)
        stats["delta"] = stats.pop("delta_ndcg@10")
        comparisons[name] = stats
    rows = [
        {"qid": q, "fold": int(fold_ids[i]), "predicted_gain": float(pred[i]),
         "k": args.high_k if chosen[i] else args.low_k, "gap_k": args.high_k if gap[i] else args.low_k,
         "shallow": float(shallow[i]), "deep": float(deep[i]),
         "actual_gain": float(gains[i]), "selected_utility": float(routed[i])}
        for i, q in enumerate(qids)
    ]
    report = {
        "folds": info, "planned_pairs": sum(row["k"] for row in rows),
        "means": {"shallow": fmean(shallow), "deep": fmean(deep), "learned": fmean(routed),
                  **{k: fmean(v) for k, v in controls.items()}},
        "learned_minus": comparisons,
        "bootstrap": {"seed": args.seed, "resamples": args.bootstrap,
                      "scope": "paired query deltas conditional on fixed out-of-fold assignments"},
    }
    return report, rows


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if not 0 < args.fraction < 1:
        raise ValueError("fraction must be between zero and one")
    src = read_run(args.source_run, args.source_limit)
    tgt = read_run(args.target_run, args.target_limit)
    if args.source_run.resolve() == args.target_run.resolve() or any(
        src[q] == tgt[q] for q in src.keys() & tgt.keys()
    ):
        raise ValueError("source and target share an identical run or query ranking")
    docs, x = extract(src, args.low_k, args.high_k)
    metric, (shallow, deep) = utilities(args, src, docs)
    gains = deep - shallow
    model = fit(x, gains, args.l2)
    model.update({
        "version": VERSION, "objective": metric, "source": args.source_name,
        "source_queries": len(src), "low_k": args.low_k, "high_k": args.high_k,
        "normalization": "s = score / max(abs(score[1]), abs(score[high]), 1e-8), one-based inclusive",
        "formula": "intercept + sum(coefficient * (feature - mean) / scale)",
        "sha256": {k: ev.digest(getattr(args, k)) for k in ("source_run", "source_qrels", "scores")
                   if getattr(args, k)},
    })
    _, tx = extract(tgt, args.low_k, args.high_k)
    pred = predict(tx, model)
    n_deep = math.floor(args.fraction * len(tgt))
    selected = choose(list(tgt), pred, n_deep)
    policy = {q: args.high_k if selected[i] else args.low_k for i, q in enumerate(tgt)}
    target_rows = [
        {"qid": q, "k": policy[q], "predicted_gain": float(pred[i]), **dict(zip(FEATURES, tx[i]))}
        for i, q in enumerate(tgt)
    ]
    summary = {
        "version": VERSION, "objective": metric,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "script_sha256": ev.digest(Path(__file__)), "evaluator_sha256": ev.digest(Path(ev.__file__))},
        "source": {"name": args.source_name, "n_queries": len(src), "sha256": model["sha256"],
                   "mean_gain": fmean(gains), "positive": int((gains > 1e-12).sum()),
                   "negative": int((gains < -1e-12).sum()), "constant_target": model["constant_target"],
                   "model_scored_pairs": len(src) * args.high_k if args.scores else 0},
        "target": {"name": args.target_name, "run_sha256": ev.digest(args.target_run),
                   "n_queries": len(tgt), "labels_used": False, "model_scored_pairs": 0,
                   "deep_queries": n_deep, "planned_pairs": sum(policy.values()),
                   "mean_planned_depth": fmean(policy.values())},
        "allocation": {"low_k": args.low_k, "high_k": args.high_k, "fraction": float(args.fraction),
                       "rule": "descending estimated gain, ascending text query ID, floor(fraction * N)"},
        "notes": [
            "Source labels are development data. The source out-of-fold analysis is diagnostic.",
            "Predicted gains are unconstrained regression values. A fixed quota may select negative gains.",
            "Target policies contain no measured target quality or inference costs.",
        ],
    }
    if args.folds:
        summary["source_oof"], oof_rows = oof_report(args, list(src), x, shallow, deep)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if not args.folds and (out / "oof_policy.json").exists():
        raise ValueError("use a fresh output directory to avoid retaining previous OOF results")
    write_json(out / "model.json", model)
    write_json(out / "policy.json", policy)
    write_rows(out / "target_predictions.csv", target_rows)
    if args.folds:
        write_json(out / "oof_policy.json", {r["qid"]: r["k"] for r in oof_rows})
        write_rows(out / "oof_predictions.csv", oof_rows)
    summary["target"]["policy_sha256"] = ev.digest(out / "policy.json")
    summary["model_sha256"] = ev.digest(out / "model.json")
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--source-qrels", type=Path, required=True)
    parser.add_argument("--target-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-name", default="source")
    parser.add_argument("--target-name", default="target")
    parser.add_argument("--source-limit", type=int, help="debug only; first N source queries")
    parser.add_argument("--target-limit", type=int, help="debug only; first N target queries")
    parser.add_argument("--scores", type=Path, help="full source high-k score cache switches target to delta nDCG")
    parser.add_argument("--low-k", type=int, default=20)
    parser.add_argument("--high-k", type=int, default=100)
    parser.add_argument("--fraction", type=Fraction, default=Fraction(1, 5))
    parser.add_argument("--l2", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5, help="source diagnostic folds, 0 disables")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
