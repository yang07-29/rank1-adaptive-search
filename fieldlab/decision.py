"""Five reader depths. Train through a soft budget and deploy an exact discrete allocation."""

import heapq
import numpy as np

from .io import require
from .policy import FEATURES, OBSERVED, design

COST = np.arange(5, dtype=float)
COUNTS = (2, 4, 6, 8, 10)
TEMPERATURE = 0.04
PULL = 4.0
RIDGE = 0.1
SCALE = 1_000_000
HEADS = ("ridge_dp", "ridge_greedy", "decision_dp")


def constrained(values, temperature=TEMPERATURE):
    """One Lagrange multiplier for a forum. Each row is a distribution, not a sample."""
    from scipy.optimize import brentq

    values = np.asarray(values, dtype=np.float64)
    require(
        values.ndim == 2
        and len(values) > 0
        and values.shape[1] == 5
        and temperature > 0
        and np.isfinite(values).all(),
        "Invalid soft allocation",
    )

    def prob(price):
        logits = values - price * COST
        mass = np.exp((logits - logits.max(1, keepdims=True)) / temperature)
        return mass / mass.sum(1, keepdims=True)

    def excess(price):
        return float((prob(price) @ COST).mean() - 2)

    bound = 2 * float(np.abs(values).max()) + 32 * temperature
    price = brentq(excess, -bound, bound, xtol=1.0e-14)
    p = prob(price)
    require(abs((p @ COST).mean() - 2) < 1.0e-9, "Unbalanced expected budget")
    return p, float(price)


def gain_gradient(values, targets, temperature=TEMPERATURE):
    """d(sum p*y)/d(values), including the adjustment in the resource price.

    The global correction makes the gradient orthogonal to an equal increase in
    action price across all queries. Ignoring it optimizes a different problem.
    """
    p, price = constrained(values, temperature)
    y = np.asarray(targets, dtype=float)
    require(y.shape == p.shape and np.isfinite(y).all(), "Invalid learning targets")
    resid = y - (p * y).sum(1, keepdims=True)
    offset = COST - (p @ COST)[:, None]
    variance = (p * offset**2).sum()
    require(variance > 1e-13, "Soft budget saturated")
    slope = (p * resid * offset).sum() / variance
    g = p * (resid - slope * offset) / temperature
    return float((p * y).sum()), g, price


def append_reference(values):
    return np.column_stack([np.zeros(len(values)), values])


def objective(theta, x, truth, blocks, anchor, penalty=PULL):
    w = theta.reshape(anchor.shape)
    score = append_reference(x @ w)
    gain = 0.0
    grad = np.zeros_like(score)
    for group in blocks:
        value, g, _ = gain_gradient(score[group], truth[group])
        gain += value
        grad[group] = g
    change = w - anchor
    loss = -gain / len(x) + 0.5 * penalty * (change**2).sum()
    dw = -x.T @ grad[:, 1:] / len(x) + penalty * change
    return float(loss), dw.ravel()


def standardize(probes, config):
    z = np.clip((design(probes, True) - config["mean"]) / config["scale"], -4, 4)
    return np.column_stack([np.ones(len(z)), z])


def learn(probes, truth, communities):
    from scipy.optimize import minimize

    truth = np.asarray(truth, dtype=float)
    require(
        len(probes) == len(communities)
        and truth.shape == (len(probes), 5)
        and np.all(truth[:, 0] == 0)
        and np.isfinite(truth).all(),
        "Use five gains relative to the two-document prefix",
    )
    raw = design(probes, True)
    scale = raw.std(0)
    scale[scale < 1.0e-8] = 1.0
    config = dict(
        mean=raw.mean(0).tolist(),
        scale=scale.tolist(),
        columns=list(FEATURES + OBSERVED),
        depths=list(COUNTS),
        ridge=RIDGE,
        pull=PULL,
        temperature=TEMPERATURE,
    )
    x = standardize(probes, config)
    reg = np.eye(x.shape[1]) * RIDGE
    reg[0, 0] = 0.0
    # Total squared prediction error per query, averaged across questions.
    w = np.linalg.solve(x.T @ x / len(x) + reg, x.T @ truth[:, 1:] / len(x))
    forums = np.asarray(communities)
    blocks = [np.flatnonzero(forums == g) for g in sorted(set(communities))]
    args = x, truth, blocks, w
    start = objective(w.ravel(), *args)[0]
    fit = minimize(
        objective,
        w.ravel(),
        args=args,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=100, gtol=1.0e-8, ftol=1.0e-12),
    )
    require(fit.success and fit.fun <= start + 1.0e-10, "Soft decision training failed")
    tuned = fit.x.reshape(w.shape)
    config.update(
        ridge_heads=w.tolist(),
        decision_heads=tuned.tolist(),
        steps=int(fit.nit),
        gradient_norm=float(np.linalg.norm(fit.jac)),
        loss_before=float(start),
        loss_after=float(fit.fun),
    )
    return config


def predict(probes, config):
    require(
        config["columns"] == list(FEATURES + OBSERVED) and config["depths"] == list(COUNTS),
        "Input schema changed",
    )
    x = standardize(probes, config)
    return {key: append_reference(x @ config[key + "_heads"]) for key in ("ridge", "decision")}


def check(values):
    x = np.asarray(values, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == 5 and len(x) > 0 and np.isfinite(x).all(), "Invalid actions")
    return x


def integral(values):
    """Lexicographic objective. A single rounded gain unit dominates all tie penalties."""
    x = check(values)
    n = len(x)
    bound = (float(np.max(np.abs(x))) * SCALE + 2) * (4 * n + 1) * n
    require(bound < 2**60, "Value could overflow int64")
    primary = np.rint(x * SCALE).astype(np.int64)
    return primary * (4 * n + 1) - (np.arange(5) - 2) ** 2


def exact(values, *, quantized=True):
    """MCKP, one option per query. Extra units cost two reader pairs each.

    Keep only reachable sums that can still be completed by the remaining items.
    The deployment objective uses fixed-point rewards. A separate float mode is
    used exclusively for the hindsight ceiling in the evaluation script.
    """
    benefit = integral(values) if quantized else check(values)
    n = len(benefit)
    budget = 2 * n
    decisions = np.full((n, budget + 1), 255, dtype=np.uint8)
    empty = -(2**62) if quantized else -np.inf
    prev = np.full(budget + 1, empty, dtype=benefit.dtype)
    prev[0] = 0
    left = right = 0
    for i, row in enumerate(benefit):
        lo = max(0, budget - 4 * (n - i - 1))
        hi = min(budget, 4 * (i + 1))
        curr = np.full_like(prev, empty)
        for j in (2, 1, 3, 0, 4):
            a, b = max(lo, left + j), min(hi, right + j) + 1
            if b <= a:
                continue
            candidate = prev[a - j : b - j] + row[j]
            best = curr[a:b]
            keep = candidate > best
            decisions[i, a:b][keep] = j
            np.maximum(best, candidate, out=best)
        prev = curr
        left, right = lo, hi
    actions = [0] * n
    remaining = budget
    for i in range(n - 1, -1, -1):
        j = int(decisions[i, remaining])
        require(0 <= j < 5 and j <= remaining, "Unreachable DP state")
        actions[i] = j
        remaining -= j
    require(remaining == 0, "Incomplete backtrack")
    return [COUNTS[a] for a in actions]


def greedy(values):
    benefit = integral(values)
    n = len(benefit)
    actions = [0] * n
    heap = []

    def offer(i):
        j = actions[i]
        if j < 4:
            heapq.heappush(heap, (int(benefit[i, j]) - int(benefit[i, j + 1]), i))

    for i in range(n):
        offer(i)
    for _ in range(2 * n):
        _, i = heapq.heappop(heap)
        actions[i] += 1
        offer(i)
    return [COUNTS[j] for j in actions]


def allocate(probes, config):
    """Only Probe objects cross the score barrier. Always restore original query order."""
    require(probes and len({p.key for p in probes}) == len(probes), "Duplicate queries")
    ranked = sorted(probes, key=lambda p: p.key)
    values = predict(ranked, config)
    orders = dict(
        ridge_dp=exact(values["ridge"]),
        ridge_greedy=greedy(values["ridge"]),
        decision_dp=exact(values["decision"]),
    )
    require(all(sum(n) == 6 * len(probes) for n in orders.values()), "Wrong total budget")
    index = {p.key: i for i, p in enumerate(ranked)}
    return {
        p.key: dict(
            counts={k: v[index[p.key]] for k, v in orders.items()},
            values={k: v[index[p.key]].tolist() for k, v in values.items()},
        )
        for p in probes
    }
