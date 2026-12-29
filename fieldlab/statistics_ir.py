"""Paired inference for unequal forum sizes. The benchmark question and the forum are distinct units."""

from math import log2
from statistics import fmean
import numpy as np

from .io import require

REPS = 10000
SEED = 42
EPS = 1e-12
DISCOUNT = [1 / log2(r + 2) for r in range(10)]
IDEAL = [sum(DISCOUNT[:i]) for i in range(11)]
COLUMNS = ("ndcg10", "mrr10", "recall10", "recall20", "hit20", "top1", "oracle10", "ap20")


def measure(order, rel):
    """Binary evaluation with a denominator that includes positives outside the retrieved set."""
    n = len(rel)
    require(n > 0 and len(order) == 20 and len(set(order)) == 20, "Missing qrels or invalid ranking")
    ranks = [i for i, d in enumerate(order) if d in rel]
    top = [r for r in ranks if r < 10]
    idcg = IDEAL[min(10, n)]
    return (
        sum(DISCOUNT[r] for r in top) / idcg,
        1 / (top[0] + 1) if top else 0.0,
        len(top) / n,
        len(ranks) / n,
        int(bool(ranks)),
        int(0 in top),
        IDEAL[min(10, len(ranks))] / idcg,
        sum((j + 1) / (r + 1) for j, r in enumerate(ranks)) / min(n, 20),
    )


def connected(positives):
    """Union questions with a common judged-positive document, within one forum only."""
    parent = list(range(len(positives)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, docs in enumerate(positives):
        for d in docs:
            if d in seen:
                parent[find(i)] = find(seen[d])
            else:
                seen[d] = i
    _, group = np.unique([find(i) for i in range(len(parent))], return_inverse=True)
    return group


def grouped_bootstrap(blocks, groupings=None, reps=REPS, seed=SEED):
    """Use a common paired draw for every column. Reweight clusters by actual sampled size."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((reps, blocks[0].shape[1]), dtype=np.float64)
    for i, values in enumerate(blocks):
        n = len(values)
        labels = np.arange(n) if groupings is None else groupings[i]
        require(len(labels) == n and np.isfinite(values).all() and n > 0, "Bad resampling units")
        sizes = np.bincount(labels)
        count = len(sizes)
        require(np.all(sizes > 0), "Cluster IDs must be contiguous")
        totals = np.zeros((count, values.shape[1]))
        np.add.at(totals, labels, values)
        for start in range(0, reps, 256):
            m = min(reps - start, 256)
            picked = rng.integers(count, size=(m, count))
            offsets = picked + np.arange(m)[:, None] * count
            freq = np.bincount(offsets.ravel(), minlength=m * count).reshape(m, count).astype(float)
            draws[start : start + m] += (freq @ totals) / (freq @ sizes)[:, None] / len(blocks)
    return np.quantile(draws, [0.025, 0.975], axis=0).T


def comparisons(data, rels, unshared=None, reps=REPS):
    """data[g][name] is the query-wise difference vector for method pair name."""
    groups = list(data)
    names = list(data[groups[0]])
    require(all(list(d) == names for d in data.values()), "Mismatched comparison keys")
    blocks = [np.column_stack(list(data[g].values())) for g in groups]
    clusters = [connected(rels[g]) for g in groups]
    ci = grouped_bootstrap(blocks, reps=reps)
    sensitivity = grouped_bootstrap(blocks, clusters, reps=reps, seed=SEED + 1)
    means = np.stack([x.mean(0) for x in blocks])
    macro = means.mean(0)
    micro = np.concatenate(blocks)
    result = {}
    for j, key in enumerate(names):
        delta = micro[:, j]
        loo = (means[:, j].sum() - means[:, j]) / (len(groups) - 1) if len(groups) > 1 else None
        entry = dict(
            delta=float(macro[j]),
            interval=ci[j].tolist(),
            cluster_interval=sensitivity[j].tolist(),
            micro=float(delta.mean()),
            positive_forums=int((means[:, j] > EPS).sum()),
            by_forum=dict(zip(groups, means[:, j].tolist(), strict=True)),
            wins=int((delta > EPS).sum()),
            ties=int((np.abs(delta) <= EPS).sum()),
            losses=int((delta < -EPS).sum()),
        )
        if loo is not None:
            entry["leave_one_out"] = dict(zip(groups, loo.tolist(), strict=True))
            entry["passes_rule"] = bool(ci[j, 0] > 0 and entry["positive_forums"] >= 8 and min(loo) > 0)
        if unshared is not None:
            entry["no_shared_positive_with_dev"] = fmean(
                float(a[unshared[g], j].mean()) for g, a in zip(groups, blocks, strict=True)
            )
        result[key] = entry
    return result


def metrics_summary(groups, columns=COLUMNS):
    """groups[g] has dimensions (queries, policies, metrics)."""
    means = np.stack([arr.mean(0) for arr in groups.values()])
    macro = means.mean(0)
    micro = np.concatenate(list(groups.values())).mean(0)
    return [
        dict(
            macro=dict(zip(columns, x.tolist(), strict=True)),
            micro=dict(zip(columns, y.tolist(), strict=True)),
            by_forum={
                g: dict(zip(columns, z.tolist(), strict=True))
                for g, z in zip(groups, means[:, i, :], strict=True)
            },
        )
        for i, (x, y) in enumerate(zip(macro, micro, strict=True))
    ]
