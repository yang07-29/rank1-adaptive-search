"""Best achievable binary DCG under frozen, evenly weighted rank fusion.

This catalogue has no access to judgments, queries, predictions or the fitted policy.
A row corresponds only to the binary pattern of relevant front-end positions.
"""

import argparse
from fractions import Fraction
from itertools import islice, permutations
from math import factorial, log2
from pathlib import Path

from .io import REPO, read, require, write

DEFAULT = REPO / "reports/examples/fusion-catalogue.json"
DEPTHS = (2, 4, 6, 8, 10)
DISCOUNT = tuple(1 / log2(i + 2) for i in range(10))


def dcg(mask):
    """Sum of the binary64 discounts as exact dyadic rationals."""
    return sum((Fraction(d) for i, d in enumerate(DISCOUNT) if mask >> i & 1), Fraction(0))


def positions(order, mask):
    return sum(1 << i for i, key in enumerate(order) if mask >> key & 1)


def fused(order):
    n = len(order)
    require(sorted(order) == list(range(n)), "Invalid document permutation")
    return sorted(range(n), key=lambda i: -(DISCOUNT[i] * 0.5 + DISCOUNT[order.index(i)] * 0.5))


def permutation(n, index):
    """Undo the lexicographic serial number kept in the streaming search."""
    require(0 <= index < factorial(n), "Invalid order number")
    available = list(range(n))
    order = []
    for count in range(n - 1, -1, -1):
        selected, index = divmod(index, factorial(count))
        order.append(available.pop(selected))
    return order


def table(n, chunk=16384):
    """One fusion per reader permutation, updating all positive-prefix lengths."""
    import numpy as np

    require(1 <= n <= 10 and chunk > 0, "Invalid enumeration size")
    count = factorial(n)
    ranks = sorted(range(1 << n), key=dcg)
    require(len({dcg(k) for k in ranks}) == len(ranks), "Use an equal-reward bucket for ties")
    ordinal = np.argsort(ranks).astype(np.int64)
    # Gaps between arbitrary utility values are irrelevant. Sort the small table
    # once using the very same scalar arithmetic and tie key as policy.mix.
    keys = [[(-(DISCOUNT[f] * 0.5 + DISCOUNT[r] * 0.5), f) for r in range(n)] for f in range(n)]
    ordered = {v: i for i, v in enumerate(sorted({x for row in keys for x in row}))}
    code = np.array([[ordered[v] for v in row] for row in keys], dtype=np.int16)
    best = np.full(1 << n, -1, dtype=np.int64)
    best[0] = count
    cols = np.arange(n)
    stream = permutations(range(n))
    seen = 0
    while block := list(islice(stream, chunk)):
        perm = np.asarray(block, dtype=np.int16)
        # In the reader's order, column i contains the original position of its i-th item.
        # For each column, compute its zero-based position in the final order.
        final = np.argsort(np.argsort(code[perm, cols], axis=1), axis=1)
        front_masks = np.bitwise_or.accumulate(1 << perm, axis=1)
        final_masks = np.bitwise_or.accumulate(1 << final, axis=1)
        tie = count - np.arange(seen, seen + len(block), dtype=np.int64)
        # Prefer more DCG, then a smaller lexicographic permutation index.
        ballot = ordinal[final_masks] * (count + 1) + tie[:, None]
        np.maximum.at(best, front_masks, ballot)
        seen += len(block)
    require(seen == count and best.min() >= 0, "Missing permutation or relevance pattern")
    rows = []
    for value in best.tolist():
        rank, rev = divmod(value, count + 1)
        rows.append([ranks[rank], permutation(n, count - rev)])
    check(n, rows)
    return rows


def check(n, rows):
    """Check feasibility only. Rebuild table() to verify the global optimum."""
    require(len(rows) == 1 << n, "Missing relevance patterns")
    for mask, (after, reader) in enumerate(rows):
        require(
            type(after) is int
            and 0 <= after < 1 << n
            and len(reader) == n
            and all(type(i) is int for i in reader)
            and positions(fused(reader), mask) == after
            and positions(reader, mask) == (1 << mask.bit_count()) - 1
            and dcg(mask) <= dcg(after) <= dcg((1 << mask.bit_count()) - 1),
            "Invalid optimum witness",
        )


def load(path=DEFAULT):
    data = read(path)
    require(set(data) == {str(x) for x in DEPTHS}, "Unexpected depth")
    for n in DEPTHS:
        check(n, data[str(n)])
    return data


def make():
    return {str(n): table(n) for n in DEPTHS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=DEFAULT)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--record", action="store_true", help="Enumerate and create a new catalogue")
    g.add_argument("--rebuild", action="store_true", help="Run the entire search and compare")
    a = p.parse_args()
    if a.record:
        require(not a.path.exists(), "Do not replace an existing catalogue")
        write(a.path, make())
    data = load(a.path)
    if a.rebuild:
        require(data == make(), "Optimal orders changed")
    for n in DEPTHS:
        rows = data[str(n)]
        reached = sum(m == (1 << i.bit_count()) - 1 for i, (m, _) in enumerate(rows))
        print(
            n,
            "documents",
            len(rows),
            "binary patterns",
            reached,
            "can reach the unrestricted ideal",
        )
    print("Reader orders when rebuilding:", sum(factorial(n) for n in DEPTHS))


if __name__ == "__main__":
    main()
