"""Exact five-depth allocation with a bounded repair. See docs/batch-resampling.md.

Every comparison includes the original reverse-row action tie order. All prices
are exact integer multiples of 1/12. The unquantized hindsight mode is outside
the contract. The only input here is the prediction matrix.
"""

from functools import lru_cache
from math import lcm
import numpy as np

from .decision import integral
from .io import require

ORDER = np.array([2, 1, 3, 0, 4], dtype=np.intp)
PRIORITY = np.array([1, 3, 4, 2, 0], dtype=np.int64)
DEN = lcm(1, 2, 3, 4)
LIMIT = 7
MAX_CORE = 8 * LIMIT
DEAD = -(2**62)


def thresholds(score):
    """For each cut k find max_{b>=k} min_{a<k} (value[b]-value[a])/(b-a)."""
    # integral() bounds n times a single absolute score by 2**60.
    # Only n<=3 can trigger this path. Those instances go directly to repair.
    require(np.max(np.abs(score)) <= np.iinfo(np.int64).max // (2 * DEN), "Price overflow")
    a_price = np.empty((len(score), 4), dtype=np.int64)
    a_tie = np.empty_like(a_price)
    # Slopes are (primary, secondary). Multiplying by 12 also makes
    # comparisons across non-adjacent and tied actions exact.
    points = {}
    for a in range(4):
        for b in range(a + 1, 5):
            scale = DEN // (b - a)
            points[a, b] = (score[:, b] - score[:, a]) * scale, (PRIORITY[b] - PRIORITY[a]) * scale
    for k in range(1, 5):
        for b in range(k, 5):
            p, t = points[0, b]
            for a in range(1, k):
                q, u = points[a, b]
                take = (q < p) | ((q == p) & (u < t))
                p, t = np.where(take, q, p), np.where(take, u, t)
            if b == k:
                best, tie = p, t
            else:
                take = (p > best) | ((p == best) & (t > tie))
                best, tie = np.where(take, p, best), np.where(take, t, tie)
        a_price[:, k - 1] = best
        a_tie[:, k - 1] = tie
    require(not np.any(a_tie == 0), "Distinct action priorities required")
    return a_price, a_tie


def anchor(prices, ties):
    """Take the units strictly above the highest excluded symbolic price."""
    n = len(prices)
    pivot = np.partition(prices.ravel(), 2 * n - 1)[2 * n - 1]
    before = prices > pivot
    spare = 2 * n - int(before.sum())
    if spare:
        ii, jj = np.nonzero(prices == pivot)
        slope = ties[ii, jj]
        # At the last row where the two options differ, the sign of
        # that row's priority change breaks a tie between distinct rows.
        keys = (ii + 1) * np.sign(slope)
        order = np.lexsort((-slope, -keys))
        stop = order[spare]
        first = order[:spare]
        # Never split a jump between two exposed points of the same row.
        keep = first[(ii[first] != ii[stop]) | (slope[first] != slope[stop])]
        before[ii[keep], jj[keep]] = True
    base = before.sum(axis=1, dtype=np.intp)
    gap = 2 * n - int(base.sum())
    require(0 <= gap <= 3, "Invalid price cut")
    return base, gap


def candidates(score, base):
    """Keep only the best seven changes of each nonzero signed length."""
    selected = []
    for d in (-4, -3, -2, -1, 1, 2, 3, 4):
        rows = np.flatnonzero(base >= -d if d < 0 else base <= 4 - d)
        if len(rows) > LIMIT:
            a = base[rows]
            gain = score[rows, a + d] - score[rows, a]
            cutoff = np.partition(gain, -LIMIT)[-LIMIT]
            selected.append(rows[gain > cutoff])
            ties = rows[gain == cutoff]
            left = LIMIT - len(selected[-1])
            if len(ties) > left:
                p = base[ties]
                better = PRIORITY[p + d] > PRIORITY[p]
                # Positive changes prefer the latest row. Negative
                # changes prefer the earliest row, behind all positives.
                ties = np.concatenate([ties[better][::-1], ties[~better]])[:left]
            selected.append(ties)
        else:
            selected.append(rows)
    return np.unique(np.concatenate(selected))


@lru_cache(maxsize=4 * MAX_CORE + 1)
def transitions(total):
    cols = np.arange(total + 1, dtype=np.intp)
    src = cols[None, :] - ORDER[:, None]
    # The last cell is reserved for invalid predecessors.
    src[src < 0] = -1
    return cols, src


def repair(score, total):
    """Run the original exact objective locally. Never rescale by core size."""
    n = len(score)
    require(0 < n <= MAX_CORE and 0 <= total <= 4 * n, "Invalid repair")
    col, src = transitions(total)
    prev = np.full(total + 2, DEAD, dtype=np.int64)
    prev[0] = 0
    choices = np.empty((n, total + 1), dtype=np.int8)
    for i, row in enumerate(score[:, ORDER]):
        values = prev[src] + row[:, None]
        k = values.argmax(axis=0)
        prev[:-1] = values[k, col]
        choices[i] = ORDER[k]
    require(prev[total] > DEAD // 2, "No admissible plan")
    result = np.empty(n, dtype=np.intp)
    for i in range(n - 1, -1, -1):
        result[i] = choices[i, total]
        total -= result[i]
    require(total == 0, "Broken repair path")
    return result


class Bank:
    """Cache hulls for repeated samples of the *same* size and new tie order."""

    def __init__(self, values):
        self.score = integral(values)
        self.n = len(self.score)
        if self.n > 3:
            self.prices, self.ties = thresholds(self.score)

    def plan(self, sample=None):
        n = self.n
        if sample is not None:
            sample = np.asarray(sample)
            require(
                sample.shape == (n,)
                and sample.dtype.kind in "iu"
                and sample.min() >= 0
                and sample.max() < n,
                "Expected N valid row indices (replacement allowed)",
            )

        def pick(x):
            return x if sample is None else x[sample]

        if n <= 3:
            return repair(pick(self.score), 2 * n), dict(core=n, gap=None, edits=None)
        base, gap = anchor(pick(self.prices), pick(self.ties))
        if not gap:
            return base, dict(core=0, gap=0, edits=0)
        score = pick(self.score)
        rows = candidates(score, base)
        size = len(rows)
        old = base[rows]
        part = repair(score[rows], int(old.sum()) + gap)
        edits = int(np.count_nonzero(part != old))
        base[rows] = part
        require(edits <= LIMIT and int(base.sum()) == 2 * n, "Proximity bound or spend violated")
        return base, dict(core=size, gap=gap, edits=edits)


def exact(values):
    """Return the same reader depths as decision.exact in quantized mode."""
    actions, _ = Bank(values).plan()
    return (2 + 2 * actions).tolist()
