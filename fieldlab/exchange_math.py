"""Exact forced-depth explanations for a fixed five-action batch plan.

One forward table, a rolling backward table, and sparse traceback pointers.
No scores, labels or model calls are needed beyond the original predictions.
"""

import numpy as np

from .decision import integral
from .io import require

PREFERENCE = (2, 1, 3, 0, 4)
EMPTY = -(2**62)


class Trace:
    """Store only the last changed position on a path to each DP cell.

    Local actions 0..4 cost that many extra two-read units. An unchanged
    run has the known prefix sums of the reference plan and can be skipped.
    """

    def __init__(self, reference):
        self.n = n = len(reference)
        self.budget = 2 * n
        self.reference = reference
        self.prefix = [0]
        for action in reference:
            self.prefix.append(self.prefix[-1] + int(action))
        self.last = np.full((n + 1, self.budget + 1), -1, dtype=np.int32)
        self.row = np.full(self.budget + 1, EMPTY, dtype=np.int64)
        self.row[0] = 0
        self.used = 0

    def bounds(self, length):
        return max(0, self.budget - 4 * (self.n - length)), min(4 * length, self.budget)

    def extend(self, values):
        i = self.used
        lo, hi = self.bounds(i + 1)
        prev_lo, prev_hi = self.bounds(i)
        out = np.full_like(self.row, EMPTY)
        for a in PREFERENCE:
            start, end = max(lo, prev_lo + a), min(hi, prev_hi + a) + 1
            if start >= end:
                continue
            source = slice(start - a, end - a)
            target = slice(start, end)
            candidate = self.row[source] + values[a]
            old = out[target]
            better = candidate > old
            if a == self.reference[i]:
                self.last[i + 1, target][better] = self.last[i, source][better]
            else:
                self.last[i + 1, target][better] = 5 * i + a
            np.maximum(old, candidate, out=old)
        self.row = out
        self.used += 1

    def changes(self, length, cost):
        """Walk backward once per changed row, not once per row."""
        while length:
            code = int(self.last[length, cost])
            if code == -1:
                break
            j, action = divmod(code, 5)
            require(j < length and action != self.reference[j], "Invalid jump")
            yield j, action
            cost -= self.prefix[length] - self.prefix[j + 1] + action
            length = j
            require(0 <= cost <= self.budget, "Invalid residual")
        require(cost == self.prefix[length], "Inconsistent unchanged run")


def forced(values, reference):
    """Yield (index, action, witness) in reverse index order.

    A witness lists changed (row, action) pairs, including the forced edit.
    None denotes an unreachable action. Among tied production optima minimize
    the number of changed rows, then use the first split and fixed arc order.
    """
    merit = integral(values)
    n = len(merit)
    ref = list(reference)
    require(
        len(ref) == n and all(type(k) is int and k in range(5) for k in ref) and sum(ref) == 2 * n,
        "Infeasible reference",
    )
    # The old integer objective is primary. Only its exact ties receive
    # the new explanation preference. Prove the bound before multiplying.
    peak = max(abs(int(np.max(merit))), abs(int(np.min(merit))))
    require((peak * (n + 1) + 1) * n < 2**60 and n * 5 < 2**31, "Trace may overflow")
    reward = merit * (n + 1) - (np.arange(5) != np.asarray(ref)[:, None])
    budget = 2 * n
    left = Trace(ref)
    forward = np.empty_like(left.last, dtype=np.int64)
    forward[0] = left.row
    for i, row in enumerate(reward):
        left.extend(row)
        forward[i + 1] = left.row
    target = int(forward[-1, budget])
    require(target == sum(int(reward[i, a]) for i, a in enumerate(ref)), "Reference not optimal")

    right = Trace(ref[::-1])
    for i in range(n - 1, -1, -1):
        rem = n - 1 - i
        for a in range(5):
            # s units before i, and budget-a-s units strictly after i.
            b = budget - a
            lo, hi = max(0, b - 4 * rem), min(4 * i, b)
            if lo > hi:
                yield i, a, None
                continue
            combined = forward[i, lo : hi + 1] + right.row[b - hi : b - lo + 1][::-1]
            off = int(np.argmax(combined))
            split = lo + off
            score = int(combined[off]) + int(reward[i, a])
            edits = list(left.changes(i, split))
            edits.reverse()
            if a != ref[i]:
                edits.append((i, a))
            edits.extend((n - 1 - j, k) for j, k in right.changes(rem, b - split))
            require(sum(k - ref[j] for j, k in edits) == 0, "Unbalanced edit")
            rebuilt = target + sum(int(reward[j, k]) - int(reward[j, ref[j]]) for j, k in edits)
            require(rebuilt == score <= target, "Trace lost optimality")
            require((target - score) % (n + 1) == len(edits), "Minimum-change trace mismatch")
            yield i, a, edits
        right.extend(reward[i])
    require(right.row[budget] == target, "Reverse value mismatch")
