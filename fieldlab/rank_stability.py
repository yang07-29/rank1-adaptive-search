"""Exact top-1 changes under independent reader-score intervals and stable fusion.

All reader comparisons use integer or rational arithmetic. Per-rank utilities follow
the production binary64 discount table. No labels or model weights are required.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, lcm, log2
from typing import Sequence

from .io import require

Number = int | float | Fraction


def rational(x: Number) -> Fraction:
    require(
        type(x) in (int, float, Fraction) and (type(x) is not float or isfinite(x)),
        "Expected a finite scalar",
    )
    return Fraction(x)


def _utilities(n, weight):
    require(1 <= n <= 10 and 0 <= weight <= 1, "Bad reading depth or fusion weight")
    discount = [1 / log2(i + 2) for i in range(n)]
    return [[(1 - weight) * a + weight * b for b in discount] for a in discount]


def _first(scores, table):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    # max on ascending front position implements the second stable tie.
    return max(range(len(order)), key=lambda i: table[i][order.index(i)])


def fused_winner(scores: Sequence[Number], weight=0.5) -> int:
    """Input is in the order of the front end. Output is a zero-based position."""
    return _first(tuple(map(rational, scores)), _utilities(len(scores), weight))


def _changes(lo, hi, current, table):
    """Return one assignment with another winner, or None.

    Endpoints are integer and even, so a strict midpoint always exists when needed.
    For each rival fix its best possible score and the incumbent's worst. A third
    item has just three relevant positions. Keep one witness per pair of ranks.
    """
    n = len(lo)
    w = current
    for c in range(n):
        if c == w:
            continue
        cw, cc = (lo[w], -w), (hi[c], -c)
        # If even these independent rank bounds cannot win, skip the DP.
        best_c = sum((lo[k], -k) > cc for k in range(n) if k != c)
        worst_w = sum((hi[k], -k) > cw for k in range(n) if k != w)
        if (table[c][best_c], -c) <= (table[w][worst_w], -w):
            continue
        choices = {(int(cc > cw), int(cw > cc)): ()}
        others = [k for k in range(n) if k != w and k != c]
        for k in others:
            moves = {}
            for x in (lo[k], hi[k], lo[w], hi[c], (lo[w] + hi[c]) // 2):
                if lo[k] <= x <= hi[k]:
                    moves.setdefault((int((x, -k) > cw), int((x, -k) > cc)), x)
            updated = {}
            for (a, b), prefix in choices.items():
                for (dw, dc), x in moves.items():
                    updated.setdefault((a + dw, b + dc), prefix + (x,))
            choices = updated
        for (rw, rc), picked in choices.items():
            if (table[c][rc], -c) <= (table[w][rw], -w):
                continue
            scores = list(lo)
            scores[c] = hi[c]
            for k, value in zip(others, picked, strict=True):
                scores[k] = value
            require(_first(scores, table) != w, "Inconsistent change witness")
            return tuple(scores)
    return None


def box_change(scores, errors, weight=0.5):
    """Can any independent displacement |d_i| <= errors[i] change the winner?

    Return a concrete score vector if possible. This is a worst case in the box,
    not an assertion that a device can produce the vector.
    """
    center, span = tuple(map(rational, scores)), tuple(map(rational, errors))
    require(len(center) == len(span) and all(e >= 0 for e in span), "Invalid error box")
    table = _utilities(len(center), weight)
    den = 2 * lcm(*(v.denominator for v in (*center, *span)))
    scaled = [(int(den * x), int(den * e)) for x, e in zip(center, span)]
    result = _changes(
        [x - e for x, e in scaled],
        [x + e for x, e in scaled],
        _first(center, table),
        table,
    )
    return None if result is None else tuple(Fraction(x, den) for x in result)


@dataclass(frozen=True)
class Radius:
    winner: int
    distance: Fraction | None  # None denotes +infinity
    attained: bool
    example: tuple[Fraction, ...] | None

    def protects(self, cap):
        """Does every displacement in the closed ball preserve the first document?"""
        cap = rational(cap)
        require(cap >= 0, "Negative perturbation")
        return (
            self.distance is None
            or cap < self.distance
            or (not self.attained and cap == self.distance)
        )


def radius(scores: Sequence[Number], weight=0.5) -> Radius:
    """Infimum L-infinity displacement that allows ANY other document to finish first.

    Read scores as exact binary rationals. Reader permutations can first become
    feasible only at zero or at half a pairwise gap, possibly just after a tie.
    Test the boundary and an interior point separately.
    """
    values = tuple(map(rational, scores))
    table = _utilities(len(values), weight)
    w = _first(values, table)
    den = lcm(*(v.denominator for v in values))
    units = [int(v * den) for v in values]
    gaps = sorted({abs(x - y) for i, x in enumerate(units) for y in units[i:]})
    base = [v * 8 for v in units]

    def try_gap(index, opened):
        # The smallest positive difference between distinct doubled radii in units
        # is one. A step of 2/8 is inside the next interval, never at its far end.
        r = gaps[index] * 4 + 2 * int(opened)
        return _changes([x - r for x in base], [x + r for x in base], w, table)

    left, right = -1, len(gaps)
    while right - left > 1:
        mid = (left + right) // 2
        if try_gap(mid, True) is None:
            left = mid
        else:
            right = mid
    if right == len(gaps):
        return Radius(w, None, False, None)
    exact = try_gap(right, False)
    example = exact or try_gap(right, True)
    require(example is not None, "Missing a change certificate")
    return Radius(
        w,
        Fraction(gaps[right], 2 * den),
        exact is not None,
        tuple(Fraction(x, 8 * den) for x in example),
    )
