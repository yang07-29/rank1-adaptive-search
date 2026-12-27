"""Train retrieval-only softmax gates on FiQA train, selecting L2 on dev. NumPy/CPU."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from evaluate import digest, metrics, read_json
from fusion import COLUMNS, context, shares
from pairwise_rank import NAMES
from partial_rank import check, inputs, ranked

REG = (.001, .01, .1)


def design(data):
    x, contrasts, owner, mass = [], [], [], []
    for i, (q, row) in enumerate(data.items()):
        ids = list(row["positions"])
        a = inputs(row["positions"], row["evidence"])
        x.append(context(a))
        y = np.isin(ids, row["positive"])
        if y.all() or not y.any():
            continue
        diffs = (a[y, None, :3]-a[None, ~y, :3]).reshape(-1, 3)
        contrasts.extend(diffs)
        owner.extend([i]*len(diffs))
        mass.extend([1/len(diffs)]*len(diffs))
    check(bool(contrasts), "Empty preference set")
    return np.asarray(x), (np.asarray(contrasts), np.array(owner), np.array(mass)/sum(mass))


def objective(theta, z, design, base, reg):
    """Mean over queries, then uniform over each query's positive-negative pairs."""
    dx, owner, mass = design
    p = shares(z, theta, base/base.sum())
    margin = base.sum()*np.einsum("ij,ij->i", p[owner], dx)
    loss = np.dot(mass, np.logaddexp(0., -margin)) + .5*reg*(theta**2).sum()
    factors = -base.sum()*mass/(1+np.exp(margin))
    dp = np.column_stack([np.bincount(owner, factors*col, minlength=len(z)) for col in dx.T])
    dlog = p*(dp-(p*dp).sum(1, keepdims=True))
    return float(loss), z.T @ dlog + reg*theta


def train(z, design, base, reg):
    # Full-batch Adam with fixed initialization; no random sampling or test-time refit.
    theta = np.zeros((z.shape[1], 3))
    mom = sq = 0.
    for t in range(1, 201):
        _, g = objective(theta, z, design, base, reg)
        mom, sq = .9*mom+.1*g, .999*sq+.001*g*g
        theta -= .04*(mom/(1-.9**t))/(np.sqrt(sq/(1-.999**t))+1e-8)
    return theta, objective(theta, z, design, base, reg)[0]


def select(data, dev, base):
    raw, design_mats = design(data)
    mu, scale = raw.mean(0), raw.std(0)
    scale[scale < 1e-10] = 1.
    prior = base/base.sum()
    gate = dict(columns=list(COLUMNS), mean=mu.tolist(), scale=scale.tolist(), prior=prior.tolist(),
                training=len(data), dev=len(dev), effective=len(set(design_mats[1].tolist())),
                pairs=len(design_mats[1]), epochs=200, learning_rate=.04)
    cases = []
    for r in dev.values():
        x = inputs(r["positions"], r["evidence"])
        cases.append((list(r["positions"]), x, {d: 1 for d in r["positive"]}))
    valid = np.array([context(x) for _, x, _ in cases])

    def features(a, name):
        return (np.column_stack([np.ones(len(a)), np.clip((a-mu)/scale, -4, 4)])
                if name == "context" else np.ones((len(a), 1)))

    for name in ("static", "context"):
        z, zv = features(raw, name), features(valid, name)
        trials = []
        for reg in REG:
            theta, loss = train(z, design_mats, base, reg)
            probs = shares(zv, theta, prior)
            value = fmean(metrics(ranked(ids, x[:, :3] @ p), rel)["ndcg@10"]
                          for (ids, x, rel), p in zip(cases, probs, strict=True))
            trials.append(dict(l2=reg, objective=loss, dev_ndcg=value, theta=theta.tolist()))
        best = max(trials, key=lambda t: (t["dev_ndcg"], t["l2"]))
        gate[name] = {**best, "grid": [{k: v for k, v in t.items() if k != "theta"} for t in trials]}
    return gate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    meta = read_json(args.data/"meta.json")
    for k in ("train", "dev"):
        check(digest(args.data/f"{k}.json") == meta["outputs"][k], "Changed calibration data")
    src = args.reports/"11-pairwise"
    test = read_json(src/"fiqa/positions.json")
    tr, dev = [read_json(args.data/f"{k}.json") for k in ("train", "dev")]
    check(not (set(tr) & set(dev) or (set(tr) | set(dev)) & set(test)), "Query split overlap")
    model = read_json(src/"model.json")["full"]["weights"]
    result = select(tr, dev, np.array([model[k] for k in NAMES[:3]]))
    result["inputs"] = meta["outputs"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print("Trained on", result["effective"], "queries and", result["pairs"], "pairs.",
          "Dev", *(result[n]["dev_ndcg"] for n in ("static", "context")))


if __name__ == "__main__":
    main()
