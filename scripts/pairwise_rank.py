"""Fit query-balanced pairwise logistic ranking on SciFact, then freeze scores for FiQA.

The only judgment input is SciFact. The target prediction function takes no labels.
The four rank features and the classifier probability all lie in [0,1].
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from evaluate import digest, finite, load_qrels, load_scores, read_json
from run_rank1 import CHECKS, atomic_json, select, verify_rows

NAMES = ("bm25_discount", "bge_discount", "rrf_discount", "classifier_discount", "p_true")
L2 = 0.01
K = 20


def discount(rank):
    return 0.0 if rank == 0 else 1.0 / math.log2(rank + 1)


def ranks(raw):
    """Use stable top-100 retrieval order. Missing from this prefix means no vote."""
    if len(raw) < 100 or not all(finite(value) for value in raw.values()):
        raise ValueError("Need a complete finite retrieval prefix")
    return {d: i for i, d in enumerate(sorted(raw, key=raw.get, reverse=True)[:100], 1)}


def features(positions, scores):
    """Reconstruct every feature from two short rank lists and the ordered model cache."""
    if scores.keys() != positions.keys():
        raise ValueError("Wrong feature queries")
    result = {}
    for q, docs in scores.items():
        prior = positions[q]
        if len(docs) != K or list(docs) != list(prior):
            raise ValueError("Inconsistent top-20 order")
        if not all(0 <= x[0] <= 1 for x in docs.values()):
            raise ValueError("Invalid classifier probability")
        order = sorted(docs, key=lambda d: (docs[d][0], d), reverse=True)
        model = {d: i for i, d in enumerate(order, 1)}
        result[q] = {}
        for i, (d, (a, b)) in enumerate(prior.items(), 1):
            if not all(type(x) is int and 0 <= x <= 100 for x in (a, b)) or a + b == 0:
                raise ValueError("Invalid rank or document missing from both sources")
            result[q][d] = [discount(a), discount(b), discount(i), discount(model[d]), docs[d][0]]
    return result


def design(rows, judgments, queries):
    import numpy as np
    deltas, masses, used = [], [], 0
    for q in sorted(queries):
        positives = [v for d, v in rows[q].items() if judgments[q].get(d, 0) > 0]
        negatives = [v for d, v in rows[q].items() if judgments[q].get(d, 0) <= 0]
        if not positives or not negatives:
            continue
        used += 1
        block = (np.asarray(positives)[:, None, :] - np.asarray(negatives)[None, :, :]).reshape(
            -1, len(NAMES))
        deltas.append(block)
        masses.extend([1.0 / len(block)] * len(block))
    if not used:
        raise ValueError("No source query has both classes")
    return np.concatenate(deltas), np.array(masses) / used, used


def fit(rows, judgments, queries):
    """Damped Newton on weighted log(1+exp(-delta.w)) + L2/2 * ||w||^2."""
    import numpy as np
    x, mass, used = design(rows, judgments, queries)
    w = np.zeros(x.shape[1])

    def loss(v):
        return mass @ np.logaddexp(0.0, -(x @ v)) + (L2 / 2) * (v @ v)

    for step in range(50):
        p = np.exp(-np.logaddexp(0.0, x @ w))
        gradient = L2 * w - x.T @ (mass * p)
        if np.max(np.abs(gradient)) < 1e-9:
            break
        hessian = (x.T * (mass * p * (1 - p))) @ x + L2 * np.eye(len(w))
        direction = np.linalg.solve(hessian, gradient)
        rate = 1.0
        while loss(w - rate * direction) > loss(w) - 1e-4 * rate * (gradient @ direction):
            rate *= 0.5
            if rate < 1e-10:
                raise ArithmeticError("Line search failed")
        w -= rate * direction
    else:
        raise ArithmeticError("No convergence")
    return {"weights": dict(zip(NAMES, w.tolist())), "queries": len(queries), "effective_queries": used,
            "pairs": len(x), "steps": step, "objective": float(loss(w)), "max_gradient": float(max(abs(gradient)))}


def predict(rows, model):
    weights = [model["weights"][name] for name in NAMES]
    if not all(finite(x) for x in weights):
        raise ValueError("Invalid learned coefficients")
    return {q: {d: math.fsum(a * b for a, b in zip(x, weights, strict=True))
                for d, x in docs.items()} for q, docs in rows.items()}


def retrieval_only(rows):
    """Keep retrieval evidence alone for a separately fitted, no-classifier control."""
    return {q: {d: x[:3] + [0.0, 0.0] for d, x in docs.items()} for q, docs in rows.items()}


def crossfit(rows, labels, folds=5):
    if rows.keys() != labels.keys() or not 2 <= folds <= len(rows):
        raise ValueError("Source query sets or fold count do not match")
    order = sorted(rows, key=lambda q: hashlib.sha256(("42:" + q).encode()).digest())
    models, predictions = [], {}
    for i in range(folds):
        held_out = order[i::folds]
        training = set(order) - set(held_out)
        model = fit(rows, labels, training)
        models.append({**model, "held_out": held_out})
        predictions.update(predict({q: rows[q] for q in held_out}, model))
    return models, predictions


def prepare(root, output, short, name, count):
    res = root / "results"
    hybrid = res / f"02-{short}-hybrid"
    cache = res / f"06-{short}-rrf-bf16"
    paths = dict(bm25=root / f"data/runs/{name}_default_predictions.json", dense=hybrid / "dense.json",
                 run=hybrid / "rrf.json", scores=cache / "scores.jsonl", config=cache / "config.json")
    hashes = {key: digest(path) for key, path in paths.items()}
    config = read_json(paths["config"])
    if (config["source"] != hashes["run"] or config["dataset"] != name
            or config["corpus"] != digest(root / f"data/{short}/corpus.jsonl")
            or config["queries"] != digest(root / f"data/{short}/queries.jsonl")
            or read_json(cache / "telemetry.json")["scores_sha256"] != hashes["scores"]):
        raise ValueError("Candidate or text snapshot mismatch")
    bm, dense, run = [read_json(paths[key]) for key in ("bm25", "dense", "run")]
    if len(run) != count or not run.keys() == dense.keys() == bm.keys():
        raise ValueError("Unexpected query coverage")
    verify_rows(paths["scores"], select(run, K))
    positions = {}
    for q, raw in run.items():
        sparse, semantic = ranks(bm[q]), ranks(dense[q])
        docs = sorted(raw, key=lambda d: (raw[d], d), reverse=True)[:K]
        positions[q] = {d: [sparse.get(d, 0), semantic.get(d, 0)] for d in docs}
        for d, pair in positions[q].items():
            if not math.isclose(raw[d], sum(1 / (60+r) for r in pair if r), abs_tol=1e-12):
                raise ValueError("The two lists do not reconstruct the declared RRF scores")
    data = features(positions, load_scores(paths["scores"], run))
    output.mkdir(exist_ok=True, parents=True)
    atomic_json(output / "positions.json", positions)
    hashes["positions"] = digest(output / "positions.json")
    return data, config, hashes


def main(root, out):
    for filename, expected in CHECKS.items():
        if hashlib.sha256((root / "upstream/rank1" / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError("Unexpected upstream source")
    src, a, sha_a = prepare(root, out / "scifact", "scifact", "SciFact", 300)
    judgments = root / "data/scifact/qrels/test.tsv"
    labels = load_qrels(judgments)
    folds, oof = crossfit(src, labels)
    full = fit(src, labels, set(src))
    control_src = retrieval_only(src)
    ctl_folds, ctl_oof = crossfit(control_src, labels)
    control = {"full": fit(control_src, labels, set(src)), "folds": ctl_folds}
    atomic_json(out / "model.json", {"l2": L2, "folds": folds, "full": full, "source": "SciFact",
                                     "retrieval_only": control, "source_qrels": digest(judgments),
                                     "upstream_sha256": CHECKS})
    atomic_json(out / "scifact/margins.json", oof)
    atomic_json(out / "scifact/retrieval_only.json", ctl_oof)
    frozen = read_json(out / "model.json")
    target, b, sha_b = prepare(root, out / "fiqa", "fiqa", "FiQA2018", 648)
    for k in ("model_files", "model", "context", "batch_size", "dtype", "versions", "gpu", "top_k", "backend"):
        if a[k] != b[k]:
            raise ValueError(f"Mismatched {k} across scoring caches")
    atomic_json(out / "fiqa/margins.json", predict(target, frozen["full"]))
    atomic_json(out / "fiqa/retrieval_only.json", predict(retrieval_only(target), frozen["retrieval_only"]["full"]))
    for short, hashes in (("scifact", sha_a), ("fiqa", sha_b)):
        hashes["rank_scores"] = digest(out / short / "margins.json")
        hashes["retrieval_only"] = digest(out / short / "retrieval_only.json")
    atomic_json(out / "manifest.json", dict(scifact=sha_a, fiqa=sha_b, target_labels_used=False,
                                             model=digest(out / "model.json"), script=digest(Path(__file__))))
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("results/11-pairwise"))
    args = p.parse_args()
    main(args.root, args.out_dir)
