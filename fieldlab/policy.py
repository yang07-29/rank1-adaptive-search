"""Budget policies. The allocator only accepts probe observations, never a score table."""

from dataclasses import dataclass
from math import log2, log1p
from statistics import fmean

import numpy as np
from .io import require

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
VARIABLE = ("blind6", "probe6", "token_cap")
FIXED = (0, 2, 4, 6, 8, 10)
CHEAP = ("joint-title-quora", "joint-title-bge", "joint-full-bge")
READERS = (
    "joint-title-base",
    "joint-title-point-42",
    "joint-title-masked-42",
    "joint-full-base",
    "joint-full-masked-42",
    "joint-full-random-42",
    "joint-full-mined-42",
    "joint-full-screened-42",
)
FEATURES = (
    "dense_gap",
    "lexical_gap",
    "dense_range",
    "lexical_range",
    "dense_missing",
    "lexical_missing",
    "lexical_dense_same_winner",
    "cheap_displacement",
    "cheap_gap",
    "cheap_span",
    "log_tokens",
    "longest_share",
)
OBSERVED = ("signed_gap", "gap_size", "first", "second", "reader_disagrees")
RIDGE = 0.1


def mix(sequence, observed, weight):
    """Rerank the visible prefix. Equal scores and equal fused values retain the prior order."""
    n = len(observed)
    require(0 <= n <= min(10, len(sequence)) and 0 <= weight <= 1, "Wrong score budget or weight")
    if weight == 0 or n < 2:
        return list(sequence)
    discount = [1 / log2(i + 2) for i in range(n)]
    model_order = sorted(range(n), key=lambda i: -observed[i])
    fused = [(1 - weight) * v for v in discount]
    for rank, index in enumerate(model_order):
        fused[index] += weight * discount[rank]
    order = sorted(range(n), key=lambda i: -fused[i])
    return [sequence[i] for i in order] + list(sequence[n:])


def by_doc(order, reference, values):
    """values is in the unique original ten-document order, possibly not in cheap-score order."""
    require(len(values) == 10 and len(set(reference[:10])) == 10, "Invalid score support")
    return [values[reference.index(d)] for d in order]


def utility(order, positives):
    require(positives and set(positives.values()) == {1}, "Expected binary judgments")
    ideal = sum(1 / log2(r + 2) for r in range(min(len(positives), 10)))
    return sum(1 / log2(i + 2) for i, d in enumerate(order[:10]) if d in positives) / ideal


def tune(orderings, observations, judgments, weights=GRID):
    """Only balanced historical development queries may be passed in."""
    require(orderings.keys() == judgments.keys() == observations.keys(), "Wrong development set")
    values = [
        fmean(utility(mix(orderings[q], observations[q], w), judgments[q]) for q in judgments)
        for w in weights
    ]
    idx = max(range(len(weights)), key=values.__getitem__)
    return dict(weight=weights[idx], score=values[idx], grid=list(weights), values=values)


def cheap_order(row, config):
    front = config["front"]
    base = row["orders"]["joint"]
    return mix(base, row["scores"][front], config["front_weight"]) if front else list(base)


@dataclass(frozen=True)
class Probe:
    key: str
    order: tuple
    visible: tuple
    lengths: tuple
    before: tuple
    after: tuple

    @property
    def extra_tokens(self):
        return sum(self.lengths[2:])


def field_stats(values):
    pairs = [(i, s) for i, s in enumerate(values) if s is not None]
    if not pairs:
        return 0.0, 0.0, 1.0, -1
    pairs.sort(key=lambda p: -p[1])
    peak = max(abs(pairs[0][1]), 1e-6)
    return (
        (pairs[0][1] - pairs[min(1, len(pairs) - 1)][1]) / peak,
        (pairs[0][1] - pairs[-1][1]) / peak,
        1 - len(pairs) / len(values),
        pairs[0][0],
    )


def probe(key, order, original, fields, cheap, lengths, lookup):
    """The only two reader calls permitted before the budget decision."""
    require(
        len(order) == len(set(order)) == 20
        and set(order[:10]) == set(original[:10])
        and len(lengths) == 10
        and min(lengths) > 0
        and len(fields) == 10
        and len(cheap) == 10,
        "Bad probe inputs",
    )
    a, b = (float(lookup(d)) for d in order[:2])
    dense = field_stats([x[1] for x in fields])
    lex = field_stats([x[0] for x in fields])
    gap, span, _, _ = field_stats(cheap)
    change = sum(abs(original.index(d) - i) for i, d in enumerate(order[:10])) / 50.0
    before = (
        dense[0],
        lex[0],
        dense[1],
        lex[1],
        dense[2],
        lex[2],
        float(lex[3] == dense[3] and lex[3] >= 0),
        change,
        gap,
        span,
        log1p(sum(lengths)),
        max(lengths) / sum(lengths),
    )
    after = (a - b, abs(a - b), a, b, float(a < b))
    return Probe(key, tuple(order), (a, b), tuple(lengths), before, after)


def finish(p, count, weight, lookup):
    require(count in FIXED and count >= 2, "Invalid expansion budget")
    extension = [lookup(d) for d in p.order[2:count]]
    return mix(p.order, list(p.visible) + extension, weight)


def design(probes, reveal):
    return np.array([p.before + (p.after if reveal else ()) for p in probes], dtype=float)


def regression(probes, gains, reveal):
    """Predict improvement from expanding two observed pairs to ten. Negative targets are valid."""
    x = design(probes, reveal)
    y = np.asarray(gains, dtype=float)
    require(len(x) == len(y) and len(x) > 0 and np.isfinite(y).all(), "Invalid gain targets")
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1.0
    z = np.clip((x - mean) / scale, -4, 4)
    w = np.linalg.solve(z.T @ z / len(y) + RIDGE * np.eye(z.shape[1]), z.T @ (y - y.mean()) / len(y))
    return dict(
        reveal=reveal,
        features=list(FEATURES + (OBSERVED if reveal else ())),
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
        intercept=float(y.mean()),
    )


def estimate(probes, fitted):
    z = np.clip((design(probes, fitted["reveal"]) - fitted["mean"]) / fitted["scale"], -4, 4)
    out = z @ fitted["weights"] + fitted["intercept"]
    require(np.isfinite(out).all(), "Invalid expansion values")
    return out.tolist()


def allocate_six(probes, estimates):
    """Per forum: two calls up front, then eight more on high-value queries. Odd N has one six."""
    require(
        len(probes) == len(estimates) > 0 and len({p.key for p in probes}) == len(probes), "Bad batch"
    )
    order = sorted(range(len(probes)), key=lambda i: (-estimates[i], probes[i].key))
    counts = [2] * len(probes)
    for i in order[: len(probes) // 2]:
        counts[i] = 10
    if len(probes) % 2:
        counts[order[len(probes) // 2]] = 6
    require(sum(counts) == 6 * len(probes), "Unspent call budget")
    return counts


def allocate_tokens(probes, estimates):
    """Greedy by predicted gain per extra token. The hard cap is the uniform-six token bill."""
    require(len(probes) == len(estimates) > 0, "Bad batch")
    remaining = sum(sum(p.lengths[2:6]) for p in probes)
    order = sorted(
        range(len(probes)), key=lambda i: (-estimates[i] / probes[i].extra_tokens, probes[i].key)
    )
    counts = [2] * len(probes)
    for i in order:
        cost = probes[i].extra_tokens
        if estimates[i] > 0 and cost <= remaining:
            counts[i] = 10
            remaining -= cost
    require(remaining >= 0, "Token overspend")
    return counts
