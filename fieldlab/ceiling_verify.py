"""Independent full-size audit: score every relevance mask on every reachable order.

This route deliberately does not use the positive-prefix reduction, cached utilities,
the vectorized fused-rank computation, or the permutation serial numbers.
"""

import argparse
from fractions import Fraction
from itertools import permutations
from math import factorial, log2
from pathlib import Path

from .fusion_ceiling import DEFAULT
from .io import read, require
from .policy import mix


def direct(n, rows, block=8192):
    import numpy as np

    require(0 < n <= 10 and block > 0 and len(rows) == 1 << n, "Invalid audit size")
    front = list(range(n))
    # Enumerate rank values in front order. All entries are distinct, so this
    # covers every stable reader order, including those with negatives first.
    orders = {bytes(mix(front, margins, 0.5)) for margins in permutations(front)}
    require(orders and len(orders) <= factorial(n), "Invalid production orders")
    discounts = [Fraction(1 / log2(i + 2)) for i in front]
    rewards = [
        sum((v for i, v in enumerate(discounts) if k >> i & 1), Fraction(0)) for k in range(1 << n)
    ]
    ladder = {v: i for i, v in enumerate(sorted(set(rewards)))}
    ordinal = np.array([ladder[v] for v in rewards], dtype=np.int16)
    # 'masks[b,t]' is the set of final positions occupied by documents in t.
    # Add one front document at a time, doubling the sets covered by each row.
    reachable = np.frombuffer(b"".join(orders), dtype=np.uint8).reshape(-1, n)
    best = np.full(1 << n, -1, dtype=np.int16)
    for offset in range(0, len(orders), block):
        inverse = np.argsort(reachable[offset : offset + block], axis=1)
        masks = np.empty((len(inverse), 1 << n), dtype=np.int16)
        masks[:, 0] = 0
        for i in front:
            k = 1 << i
            masks[:, k : 2 * k] = masks[:, :k] + (1 << inverse[:, i : i + 1])
        best = np.maximum(best, ordinal[masks].max(axis=0))
    for c, (after, reader) in enumerate(rows):
        require(0 <= after < 1 << n and sorted(reader) == front, "Malformed witness")
        actual = mix(front, [-reader.index(i) for i in front], 0.5)
        measured = sum(1 << i for i, doc in enumerate(actual) if c >> doc & 1)
        require(
            measured == after and ordinal[measured] == best[c],
            f"Wrong constrained maximum at {n}/{c}",
        )
    return len(orders)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=DEFAULT)
    raw = read(p.parse_args().path)
    for n in (2, 4, 6, 8, 10):
        total = direct(n, raw[str(n)])
        print(
            n,
            "depth,",
            factorial(n),
            "reader orders,",
            total,
            "unique fused orders,",
            1 << n,
            "masks verified",
            flush=True,
        )
