"""Retrieval reweighting. This module accepts no query IDs, teacher cache or labels."""
import math
import numpy as np

from pairwise_rank import NAMES
from partial_rank import check, combine, expected_features, observe, posterior

BASIC = ("original", "anchor", "feedback", "dense")
FITTED = ("static", "context")
COLUMNS = ("discount_gap_top5", "bm25_at_rrf1", "bge_at_rrf1", "overlap5", "overlap20",
           "bm25_margin", "bge_margin", "bge_spread")


def context(x):
    """All summaries are computed before consulting the teacher."""
    check(x.shape == (20, 9) and np.isfinite(x).all(), "Expected 20 retrieval feature rows")
    both = x[:, 3]*x[:, 4]
    bm = np.sort(x[x[:, 3] == 1, 5])
    dense = np.sort(x[x[:, 4] == 1, 6])
    return np.array([np.abs(x[:5, 0]-x[:5, 1]).mean(), x[0, 0], x[0, 1],
                     both[:5].mean(), both.mean(), bm[-1]-bm[-2] if len(bm) > 1 else 0.,
                     dense[-1]-dense[-2] if len(dense) > 1 else 0.,
                     dense.std() if len(dense) else 0.])


def shares(z, theta, prior):
    logits = z @ theta + np.log(prior)
    prob = np.exp(logits-logits.max(-1, keepdims=True))
    return prob/prob.sum(-1, keepdims=True)


def feedback(x, visible, w):
    """Only score gaps on disputed, observed pairs vote. Two units of prior per side."""
    obs = np.isfinite(visible)
    a = x[obs, :3] @ w
    b = x[obs, 1]
    y = visible[obs]
    i, j = np.triu_indices(len(a), 1)
    disputed = (a[i]-a[j])*(b[i]-b[j]) < 0
    margin = (y[i]-y[j])*np.sign(b[i]-b[j])
    votes = margin[disputed]
    return float((2 + votes.clip(min=0).sum())/(4 + np.abs(votes).sum()))


def reweight(policy, weights, x, visible, fitted=None):
    """Change only the first three coefficients. RRF admission is never recomputed."""
    w = np.array([weights[k] for k in NAMES[:3]], dtype=float)
    check((w > 0).all() and np.isfinite(w).all(), "Bad retrieval coefficients")
    check(visible.shape == (len(x),) and not np.isinf(visible).any() and
          np.all((np.isnan(visible)) | ((visible >= 0) & (visible <= 1))), "Bad observations")
    if policy in BASIC:
        alpha = (feedback(x, visible, w) if policy == "feedback"
                 else {"original": 0., "anchor": .5, "dense": 1.}[policy])
        out = (1-alpha)*w
        out[1] += alpha*w.sum()
    else:
        check(policy in FITTED and fitted is not None and fitted["columns"] == list(COLUMNS),
              "Missing or incompatible gate")
        check(np.allclose(fitted["prior"], w/w.sum(), rtol=0, atol=1e-10), "Different ranker")
        z = np.clip((context(x)-fitted["mean"])/fitted["scale"], -4, 4)
        z = np.r_[1., z] if policy == "context" else np.ones(1)
        out = w.sum()*shares(z, np.asarray(fitted[policy]["theta"]), w/w.sum())
    check(out.shape == (3,) and (out >= 0).all() and math.isclose(out.sum(), w.sum()),
          "Invalid retrieval allocation")
    return {**weights, **dict(zip(NAMES[:3], map(float, out), strict=True))}


def rank_ten(ids, x, admitted, observed, weights, nets, fitted=None):
    """A shared observation and posterior for all methods, independent of the qrels."""
    check(len(ids) == len(set(ids)) == 20 and len(admitted) == 10 and set(observed) == set(admitted),
          "Supply exactly ten planned scores")
    visible = observe(ids, admitted, observed.__getitem__)
    dist = posterior(x, visible, nets).mean(axis=0)
    features = expected_features(ids, visible, dist)
    variants = BASIC + (FITTED if fitted is not None else ())
    result = {}
    for name in variants:
        w = reweight(name, weights, x, visible, fitted)
        result[name] = (combine(ids, x, w, features), [w[k] for k in NAMES[:3]])
    return result
