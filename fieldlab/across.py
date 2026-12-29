"""Allocate LoRA directions exactly across three parameter prices, without any labels.

The primary objective is the captured energy of the recorded binary64 spectrum.
On ties minimize the number of expensive, then medium-price additions.
"""

import argparse
from collections import Counter
from itertools import accumulate
from math import fsum, gcd, isfinite
from pathlib import Path

from .io import REPO, digest, read, require

SIZES = (1792, 3072, 10496)
BUDGET = 4_616_192
SEEDS = (42, 137, 2026)
FOLDER = REPO / "reports/25-fields"
PARENT = "ed62e01fafa14c2e9d0a26db2005fcb1ec4bd2cbb7c038c12a9b6dbc2f1e505b"


def prepare(spectrum, widths, budget):
    """Use a common binary denominator for additions, after taking the first of every row."""
    require(spectrum and spectrum.keys() == widths.keys(), "Unmatched spectra")
    require(
        all(type(w) is int and w > 0 for w in widths.values()) and type(budget) is int,
        "Positive integer widths and an integer budget required",
    )
    unit = gcd(*widths.values())
    cost = {k: w // unit for k, w in widths.items()}
    prices = sorted(set(cost.values()))
    require(len(prices) == 3, "Expected three distinct prices")
    available = budget - sum(widths.values())
    require(available >= 0 and available % unit == 0, "Unreachable budget after first directions")
    denominator = 1
    ratios = {}
    for key, vals in spectrum.items():
        require(isinstance(key, str) and vals, "Empty row")
        row = []
        prev = float("inf")
        for value in vals:
            require(
                type(value) in (float, int) and isfinite(value) and value >= 0,
                "Invalid direction value",
            )
            require(value <= prev + 1e-12 * max(1.0, prev), "Increasing marginal value")
            prev = min(prev, value)
            num, den = prev.as_integer_ratio()
            denominator = max(den, denominator)
            row.append((num, den))
        ratios[key] = row[1:]
    values = {k: [num * (denominator // den) for num, den in z] for k, z in ratios.items()}
    capacity = available // unit
    require(
        capacity <= sum(cost[k] * len(z) for k, z in values.items()),
        "Budget exceeds available directions",
    )
    return unit, capacity, cost, prices, values, denominator


def line(left, right, px, py, amount):
    """Find the best bounded solution to px*x + py*y = amount, preferring smaller y."""
    if amount < 0:
        return None
    step = gcd(px, py)
    if amount % step:
        return None
    px, py, amount = px // step, py // step, amount // step
    # y has one residue modulo px. For each step of px we give up py items on the left.
    lower = max(0, -((px * (len(left) - 1) - amount) // py))
    upper = min(len(right) - 1, amount // py)
    y = lower + ((amount - py * lower) * pow(py, -1, px)) % px
    if y > upper:
        return None
    x = (amount - py * y) // px

    def score(t):
        return left[x - py * t] + right[y + px * t]

    lo, hi = 0, (upper - y) // px
    while lo < hi:
        mid = (lo + hi) // 2
        if score(mid + 1) > score(mid):
            lo = mid + 1
        else:
            hi = mid
    return score(lo), x - py * lo, y + px * lo


def knapsack(cost, values, capacity):
    """Slow independent check. At each projection either take 0 or one legal prefix.

    The two less significant digits cannot overflow, so exactly encode both tie breaks.
    No sorting of the marginal values, gcd-based line searches or floats are used here.
    """
    pa, pb, pc = sorted(set(cost.values()))
    digit = 1 + sum(map(len, values.values()))
    scale = digit * digit
    dp = [None] * (capacity + 1)
    dp[0] = 0
    reachable = 0
    for name in sorted(values):
        price = cost[name]
        penalty = {pa: 0, pb: 1, pc: digit}[price]
        gain = [v * scale - n * penalty for n, v in enumerate(accumulate(values[name]), 1)]
        future = dp.copy()
        for j in range(reachable + 1):
            before = dp[j]
            if before is None:
                continue
            end = j
            for added in gain:
                end += price
                if end > capacity:
                    break
                value = before + added
                if future[end] is None or value > future[end]:
                    future[end] = value
        reachable = min(capacity, reachable + price * len(gain))
        dp = future
    require(dp[capacity] is not None, "No exact solution in knapsack")
    score = -(-dp[capacity] // scale)
    c, b = divmod(score * scale - dp[capacity], digit)
    a = (capacity - c * pc - b * pb) // pa
    return score, [a, b, c]


def solve(spectrum, widths, budget, *, independent=False):
    unit, cap, cost, prices, values, den = prepare(spectrum, widths, budget)
    blocks = [
        sorted(
            (-v, k, j) for k, arr in values.items() if cost[k] == p for j, v in enumerate(arr, 2)
        )
        for p in prices
    ]
    prefix = [list(accumulate((-v for v, _, _ in rows), initial=0)) for rows in blocks]
    pa, pb, pc = prices
    best = None
    feasible = 0
    for c, value in enumerate(prefix[2]):
        if pc * c > cap:
            break
        choice = line(prefix[0], prefix[1], pa, pb, cap - pc * c)
        if choice is None:
            continue
        feasible += 1
        score, a, b = choice
        candidate = (value + score, -c, -b, a)
        if best is None or candidate > best:
            best = candidate
    require(best is not None, "No exact solution")
    total, nc, nb, a = best
    counts = [a, -nb, -nc]
    if independent:
        require(knapsack(cost, values, cap) == (total, counts), "Knapsack disagrees")
    ranks = dict.fromkeys(sorted(widths), 1)
    for count, rows in zip(counts, blocks, strict=True):
        for _, key, j in rows[:count]:
            require(ranks[key] == j - 1, "Non-prefix solution")
            ranks[key] += 1
    require(
        sum(widths[k] * r for k, r in ranks.items()) == budget
        and sum(sum(values[k][: r - 1]) for k, r in ranks.items()) == total,
        "Budget or objective mismatch",
    )
    return dict(
        ranks=ranks,
        unit=unit,
        prices=prices,
        additional_units=cap,
        added=counts,
        feasible_outer_counts=feasible,
        energy_numerator=str(total),
        energy_denominator=str(den),
    )


def plan(row, *, independent=False):
    widths = row["dimensions"]
    require(
        Counter(widths.values()) == Counter(dict(zip(SIZES, [56, 56, 84], strict=True))),
        "Wrong model widths",
    )
    # The diagnostic channel is deliberately inaccessible to the optimizer.
    spectrum = {k: r["response"]["response"] for k, r in row["evidence"].items()}
    require(all(len(v) == 8 for v in spectrum.values()), "Wrong source rank")
    return solve(spectrum, widths, BUDGET, independent=independent)


def error(row, ranks, label):
    vals = {k: x["response"][label] for k, x in row["evidence"].items()}
    require(ranks.keys() == vals.keys(), "Missing projection")
    return fsum(fsum(v[ranks[k] :]) for k, v in vals.items()) / fsum(map(fsum, vals.values()))


def inventory(folder, expected):
    path = folder / "rank-frozen.json"
    require(digest(path) == expected, "Wrong source compression study")
    parent = read(path)
    cal = folder / "rank-calibration.json.gz"
    require(digest(cal) == parent["files"][cal.name], "Different response record")
    return read(cal)


def inspect(folder, expected, deep=False):
    data = inventory(folder, expected)
    for seed in SEEDS:
        row = data[str(seed)]
        result = plan(row, independent=deep)
        stats = Counter()
        for k, r in result["ranks"].items():
            stats[k.split(".")[-1]] += r
        print(
            seed,
            result["added"],
            dict(stats),
            "calibration residual",
            error(row, result["ranks"], "response"),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--parent", default=PARENT)
    p.add_argument("--independent", action="store_true", help="Also run exact grouped knapsack")
    args = p.parse_args()
    inspect(args.folder, args.parent, args.independent)
