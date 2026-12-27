"""Frozen student & Bayesian rank features. NumPy only; no access to qrels or a score cache."""
import math

import numpy as np

from pairwise_rank import discount, NAMES

GRID = np.linspace(0., 1., 17)
COLS = ("bm25_discount", "bge_discount", "rrf_discount", "bm25_seen", "bge_seen",
        "bm25_relative", "cosine", "cosine_gap", "bm25_gap", "model_seen", "model_value")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def inputs(positions, evidence):
    """Row order = archived RRF order. No absolute BM25 scale across queries."""
    check(list(positions) == list(evidence) and len(positions) == 20, "Misaligned evidence")
    raw = np.asarray(list(evidence.values()), dtype=float)
    ranks = np.array(list(positions.values()))
    check(raw.shape == ranks.shape == (20, 2) and (np.isnan(raw) == (ranks == 0)).all()
          and np.isfinite(raw[ranks > 0]).all(), "Bad rank/score pair")
    peaks = np.max(np.where(np.isnan(raw), -np.inf, raw), axis=0)
    peaks[~np.isfinite(peaks)] = 0
    rows = []
    for i, ((a, b), (s, c)) in enumerate(zip(ranks, raw, strict=True)):
        rows.append([discount(a), discount(b), discount(i+1), int(a > 0), int(b > 0),
                     s/max(abs(peaks[0]), 1e-6) if a else 0., c if b else 0.,
                     (peaks[1]-c) if b else 0., (peaks[0]-s) if a else 0.])
    return np.array(rows)


def interpolate(y):
    """Two adjacent atoms. The mass and the first moment are conserved."""
    y = np.asarray(y, dtype=float)
    check(np.all((y >= 0) & (y <= 1)), "Probability out of range")
    return np.maximum(0, 1 - np.abs(y[..., None]-GRID) * (len(GRID)-1))


def forward(x, params):
    """Permutation-equivariant Deep Sets. Keep inference independent of PyTorch."""
    def linear(a, k):
        return a @ params[k+".weight"].T + params[k+".bias"]
    local = np.tanh(linear(x, "item"))
    group = np.broadcast_to(local.mean(-2, keepdims=True), local.shape)
    logits = linear(np.tanh(linear(np.concatenate([local, group], -1), "hidden")), "out")
    e = np.exp(logits-logits.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def decode(saved):
    check(saved["columns"] == list(COLS) and np.array_equal(saved["grid"], GRID), "Wrong student")
    return [{n: np.array(t) for n, t in state.items()} for state in saved["states"]]


def posterior(x, visible, nets):
    """Only scores requested by the caller are present. NaN = no call, 0 is valid evidence."""
    mask = np.isfinite(visible)
    z = np.concatenate([x, mask[..., None], np.where(mask, visible, 0)[..., None]], -1)
    return np.array([forward(z, net) for net in nets])


def expected_features(ids, visible, pmf):
    """Return E[1/log2(1+rank)] and E[p], exact under the discrete product model.

    Each known probability is an unrounded point mass. Unknown rows have PMFs
    on a uniform grid. Ties are broken by descending string ID, as in pairwise_rank.
    Given i's score, the number of competitors ahead is Poisson-binomial.
    """
    n = len(ids)
    p = np.asarray(visible, dtype=float)
    pmf = np.asarray(pmf, dtype=float)
    check(n > 0 and len(set(ids)) == n and all(isinstance(s, str) for s in ids), "Duplicate/invalid id")
    check(p.shape == (n,) and pmf.ndim == 2 and pmf.shape[0] == n and pmf.shape[1] >= 2, "Wrong shape")
    known = ~np.isnan(p)
    check(np.all((p[known] >= 0) & (p[known] <= 1)), "Invalid observation")
    check(np.all(pmf >= 0) and np.allclose(pmf.sum(1), 1., rtol=0, atol=1e-9), "Invalid PMF")
    grid = np.linspace(0, 1, pmf.shape[1])
    # Enumerate only nonzero atoms, one per known document.
    src = np.where(known[:, None], np.eye(1, len(grid)), pmf)
    own, slot = np.nonzero(src)
    value = np.where(known[own], p[own], grid[slot])
    mass = src[own, slot]
    # With a tied score, only the lexicographically larger ID goes first.
    left = np.searchsorted(grid, value, side="left")
    right = np.searchsorted(grid, value, side="right")
    tail = np.pad(pmf[:, ::-1].cumsum(1)[:, ::-1], ((0, 0), (0, 1)))
    lex = np.argsort(np.argsort(ids))
    dist = np.zeros((len(own), n+1))
    dist[:, 0] = 1
    for j in range(n):
        wins_tie = lex[j] > lex[own]
        if known[j]:
            beat = ((p[j] > value) | ((p[j] == value) & wins_tie)).astype(float)
        else:
            beat = np.clip(tail[j, np.where(wins_tie, left, right)], 0., 1.)
        beat[own == j] = 0.
        # Move probability mass from r competitors ahead to r+1.
        shift = dist[:, :j+1] * beat[:, None]
        dist[:, :j+1] -= shift
        dist[:, 1:j+2] += shift
    check(np.allclose(dist.sum(1), 1.) and np.all(dist[:, n] == 0), "Rank mass lost")
    discounts = np.array([discount(i+1) for i in range(n)])
    expected = np.bincount(own, weights=mass*(dist[:, :n] @ discounts), minlength=n)
    return expected, np.where(known, p, pmf @ grid)


def ranked(ids, values):
    check(len(ids) == len(values) and np.isfinite(values).all(), "Incomplete or nonfinite scores")
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (values[i], ids[i]), reverse=True)]


def exact_features(ids, p):
    order = ranked(ids, p)
    return np.array([discount(order.index(d)+1) for d in ids]), np.asarray(p)


def combine(ids, x, weights, rank_and_prob):
    rows = np.column_stack((x[:, :3], *rank_and_prob))
    w = [weights[k] for k in NAMES]
    values = [math.fsum(a*b for a, b in zip(row, w, strict=True)) for row in rows]
    return ranked(ids, values)


def admission(ids, x, retrieval, k, policy="head"):
    """Critical ordering boundary: this function accepts no Qwen scores."""
    check(type(k) is int and 0 <= k <= len(ids) and policy in ("head", "rrf"), "Invalid admission")
    zeros = np.zeros(len(ids))
    head = combine(ids, x, retrieval, (zeros, zeros)) if policy == "head" else list(ids)
    return head[:k]


def observe(ids, admitted, score):
    """Execute exactly one lookup per admitted doc. Forbidden docs need not even exist."""
    check(len(set(admitted)) == len(admitted) and set(admitted) <= set(ids), "Bad admission")
    p = np.full(len(ids), np.nan)
    for d in admitted:
        value = score(d)
        check(type(value) in (float, int) and 0 <= value <= 1, "Bad model probability")
        p[ids.index(d)] = value
    return p


def partial_order(ids, x, admitted, visible, pmf, weights, method):
    """The full score cache and the outcome labels never enter this interface."""
    check(len(set(admitted)) == len(admitted) and {d for d, y in zip(ids, visible, strict=True)
          if not np.isnan(y)} == set(admitted), "Unpaid or missing observation")
    if method == "cascade":
        check(len(admitted) > 0, "Cascade needs a score")
        all_obs = list(admitted) + [d for d in ids if d not in admitted]
        # Unscored documents retain the original RRF order. At k=10 they all fall outside @10.
        idx = [ids.index(d) for d in admitted]
        a, b = exact_features(admitted, visible[idx])
        head = combine(admitted, x[idx], weights, (a, b))
        return head + all_obs[len(head):]
    if method == "mean":
        fp = np.where(np.isnan(visible), pmf @ GRID, visible)
        f = exact_features(ids, fp)
    elif method == "integrate":
        f = expected_features(ids, visible, pmf)
    else:
        raise ValueError("Unknown scoring rule")
    return combine(ids, x, weights, f)
